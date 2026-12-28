//! The hot operations of the objective (spec §7). `scalar` is the reference; SIMD kernels follow it bit for bit.
pub mod scalar;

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
