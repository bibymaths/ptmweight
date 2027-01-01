//! The random numbers of the starts (spec §4): SplitMix64 keyed by (seed, key), Box–Muller with libm, as
//! phoskintime-core `pkt-fit/src/rng.rs`. The streams differ from NumPy's (accepted by the owner, 2026-12-28).

/// SplitMix64 seeded from (seed, key).
#[derive(Debug, Clone)]
pub struct SplitMix(u64);

impl SplitMix {
    /// The generator of (seed, key).
    pub fn new(seed: u64, key: [u64; 4]) -> Self {
        let mut s = SplitMix(seed ^ 0x9E37_79B9_7F4A_7C15);
        for k in key {
            s.0 ^= k.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            s.next_u64();
        }
        s
    }

    /// The next 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Uniform in (lo, hi), as NumPy's `uniform(lo, hi)`: lo + (hi − lo)·u.
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }

    /// Standard normal (Box–Muller).
    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        libm::sqrt(-2.0 * libm::log(u)) * libm::cos(2.0 * core::f64::consts::PI * v)
    }
}
