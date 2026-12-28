//! The hot operations of the objective (spec §7). `ops` holds the operations; they reach the hardware only through
//! the primitives of a `Kernel`. `scalar` is the reference; `avx2`, `neon` and `simd128` follow it bit for bit.
#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;
pub mod ops;
pub mod scalar;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd128;

/// A kernel implementation (`--kernel`, recorded in the manifest).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    Scalar,
    Avx2,
    Neon,
    Simd128,
}

impl Kernel {
    pub fn as_str(self) -> &'static str {
        match self {
            Kernel::Scalar => "scalar",
            Kernel::Avx2 => "avx2",
            Kernel::Neon => "neon",
            Kernel::Simd128 => "simd128",
        }
    }

    /// Whether this kernel runs here (AVX2 detected at run time; NEON on every aarch64; simd128 when compiled in).
    pub fn is_available(self) -> bool {
        match self {
            Kernel::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => std::arch::is_x86_feature_detected!("avx2"),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => true,
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Kernel::Simd128 => true,
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    pub fn available() -> Vec<Kernel> {
        [Kernel::Scalar, Kernel::Avx2, Kernel::Neon, Kernel::Simd128]
            .into_iter()
            .filter(|k| k.is_available())
            .collect()
    }

    /// The fastest kernel that runs here.
    pub fn auto() -> Kernel {
        *Kernel::available().last().unwrap()
    }

    /// `scalar | avx2 | neon | simd128 | auto`; a kernel that does not run here is refused.
    pub fn parse(s: &str) -> Result<Kernel, String> {
        let k = match s {
            "auto" => return Ok(Kernel::auto()),
            "scalar" => Kernel::Scalar,
            "avx2" => Kernel::Avx2,
            "neon" => Kernel::Neon,
            "simd128" => Kernel::Simd128,
            _ => {
                return Err(format!(
                    "kernel '{s}' is not supported; choose from scalar, avx2, neon, simd128, auto"
                ))
            }
        };
        if k.is_available() {
            Ok(k)
        } else {
            Err(format!("kernel '{s}' does not run on this machine"))
        }
    }
}

macro_rules! dispatch {
    ($k:expr, $f:ident ( $($a:expr),* )) => {
        match $k {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: a Kernel::Avx2 exists only where AVX2 was detected (`parse`, `auto`, `is_available`).
            Kernel::Avx2 => unsafe { avx2::$f($($a),*) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is part of every aarch64 target.
            Kernel::Neon => unsafe { neon::$f($($a),*) },
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Kernel::Simd128 => simd128::$f($($a),*),
            _ => scalar::$f($($a),*),
        }
    };
}

impl Kernel {
    /// dst = a·x
    #[inline]
    pub fn mul(self, dst: &mut [f64], a: f64, x: &[f64]) {
        dispatch!(self, mul(dst, a, x))
    }
    /// dst += a·x
    #[inline]
    pub fn axpy(self, dst: &mut [f64], a: f64, x: &[f64]) {
        dispatch!(self, axpy(dst, a, x))
    }
    /// dst = a ⊙ x (a per-t weight row)
    #[inline]
    pub fn vmul(self, dst: &mut [f64], a: &[f64], x: &[f64]) {
        dispatch!(self, vmul(dst, a, x))
    }
    /// dst += a ⊙ x
    #[inline]
    pub fn vaxpy(self, dst: &mut [f64], a: &[f64], x: &[f64]) {
        dispatch!(self, vaxpy(dst, a, x))
    }
    /// Σₜ a·b in the 4-accumulator order
    #[inline]
    pub fn dot4(self, a: &[f64], b: &[f64]) -> f64 {
        dispatch!(self, dot4(a, b))
    }
    /// Σₜ v in the 4-accumulator order
    #[inline]
    pub fn sum4(self, v: &[f64]) -> f64 {
        dispatch!(self, sum4(v))
    }
    /// One `resid` row for ρ = d²
    #[inline]
    pub fn resid_square(
        self,
        y: &[f64],
        yhat: &[f64],
        w: &[f64],
        inv_c: f64,
        q: Option<&mut [f64]>,
    ) -> f64 {
        dispatch!(self, resid_square(y, yhat, w, inv_c, q))
    }
}

/// The per-point loss ρ(d) of each preset's losses, with ρ′(d). JAX's convention abs′(0) = 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rho {
    /// d² (kinopt base, weighted; tfopt 0, 5, 6)
    Square,
    /// |d| (tfopt 1)
    Abs,
    /// 2(√(1 + 0.5 d²) − 1) (kinopt softl1)
    SoftL1Half,
    /// ln(1 + 0.5 d²) (kinopt cauchy; `jnp.log`, not log1p)
    CauchyHalf,
    /// 2(√(1 + d²) − 1) (tfopt 2)
    SoftL1,
    /// log1p(d²) (tfopt 3)
    Cauchy,
    /// arctan(d²) (both)
    Arctan,
}

impl Rho {
    #[inline]
    pub fn eval(self, d: f64) -> (f64, f64) {
        let d2 = d * d;
        match self {
            Rho::Square => (d2, 2.0 * d),
            Rho::Abs => (d.abs(), if d >= 0.0 { 1.0 } else { -1.0 }),
            Rho::SoftL1Half => {
                let s = (1.0 + 0.5 * d2).sqrt();
                (2.0 * (s - 1.0), d / s)
            }
            Rho::CauchyHalf => {
                let a = 1.0 + 0.5 * d2;
                (libm::log(a), d / a)
            }
            Rho::SoftL1 => {
                let s = (1.0 + d2).sqrt();
                (2.0 * (s - 1.0), 2.0 * d / s)
            }
            Rho::Cauchy => (libm::log1p(d2), 2.0 * d / (1.0 + d2)),
            Rho::Arctan => (libm::atan(d2), 2.0 * d / (1.0 + d2 * d2)),
        }
    }
}
