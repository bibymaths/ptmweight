//! The numbers KinOpt's figures compute (numpy, scipy, statsmodels, seaborn), ported for the plots.
//!
//! Every function names the Python routine it follows. libm, not std, for the transcendental functions, so the
//! figures have the same bits on every target.

/// `scipy.stats.norm.ppf`: Wichura's AS241 (PPND16), double precision (|rel. error| < 1e-16).
#[allow(clippy::excessive_precision)] // AS241's published coefficients, verbatim
pub fn norm_ppf(p: f64) -> f64 {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    fn horner(c: &[f64; 8], x: f64) -> f64 {
        c.iter().rev().fold(0.0, |acc, &k| acc * x + k)
    }
    const A: [f64; 8] = [
        3.387_132_872_796_366_608,
        133.141_667_891_784_377_45,
        1_971.590_950_306_551_442_7,
        13_731.693_765_509_461_125,
        45_921.953_931_549_871_457,
        67_265.770_927_008_700_853,
        33_430.575_583_588_128_105,
        2_509.080_928_730_122_672_7,
    ];
    const B: [f64; 8] = [
        1.0,
        42.313_330_701_600_911_252,
        687.187_007_492_057_908_3,
        5_394.196_021_424_751_107_7,
        21_213.794_301_586_595_867,
        39_307.895_800_092_710_61,
        28_729.085_735_721_942_674,
        5_226.495_278_852_545_925,
    ];
    const C: [f64; 8] = [
        1.423_437_110_749_683_577_34,
        4.630_337_846_156_545_295_9,
        5.769_497_221_460_691_405_5,
        3.647_848_324_763_204_605_04,
        1.270_458_252_452_368_382_58,
        0.241_780_725_177_450_611_77,
        0.022_723_844_989_269_184_583_3,
        7.745_450_142_783_414_076_4e-4,
    ];
    const D: [f64; 8] = [
        1.0,
        2.053_191_626_637_758_821_87,
        1.676_384_830_183_803_849_4,
        0.689_767_334_985_100_004_55,
        0.148_103_976_427_480_074_59,
        0.015_198_666_563_616_457_196_6,
        5.475_938_084_995_344_946e-4,
        1.050_750_071_644_416_843_24e-9,
    ];
    const E: [f64; 8] = [
        6.657_904_643_501_103_777_2,
        5.463_784_911_164_114_369_9,
        1.784_826_539_917_291_335_8,
        0.296_560_571_828_504_891_23,
        0.026_532_189_526_576_123_093,
        0.001_242_660_947_388_078_438_6,
        2.711_555_568_743_487_578_15e-5,
        2.010_334_399_292_288_132_65e-7,
    ];
    const F: [f64; 8] = [
        1.0,
        0.599_832_206_555_887_937_69,
        0.136_929_880_922_735_805_31,
        0.014_875_361_290_850_614_852_5,
        7.868_691_311_456_132_591e-4,
        1.846_318_317_510_054_681_8e-5,
        1.421_511_758_316_445_888_7e-7,
        2.044_263_103_389_939_785_64e-15,
    ];
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        return q * horner(&A, r) / horner(&B, r);
    }
    let r = libm::sqrt(-libm::log(if q < 0.0 { p } else { 1.0 - p }));
    let v = if r <= 5.0 {
        let r = r - 1.6;
        horner(&C, r) / horner(&D, r)
    } else {
        let r = r - 5.0;
        horner(&E, r) / horner(&F, r)
    };
    if q < 0.0 {
        -v
    } else {
        v
    }
}

/// The arithmetic mean.
pub fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// `np.var(x, ddof=ddof)`.
pub fn var(x: &[f64], ddof: usize) -> f64 {
    let m = mean(x);
    x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (x.len() as f64 - ddof as f64)
}

/// pandas' `groupby(...).sum()`: Kahan-compensated, in row order.
pub fn kahan_sum(x: impl IntoIterator<Item = f64>) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for v in x {
        let y = v - c;
        let t = s + y;
        c = (t - s) - y;
        s = t;
    }
    s
}

/// `np.percentile(x, q)` (linear) of sorted `x`.
pub fn percentile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let h = (n - 1) as f64 * q / 100.0;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let w = h - lo as f64;
    sorted[lo] + w * (sorted[hi] - sorted[lo])
}

/// `matplotlib.cbook.boxplot_stats(x)` (whis 1.5): (whislo, q1, med, q3, whishi, fliers).
pub struct BoxStats {
    /// The lower whisker: the smallest value ≥ q1 − 1.5 IQR (at most q1: never inside the box).
    pub whislo: f64,
    /// The first quartile.
    pub q1: f64,
    /// The median.
    pub med: f64,
    /// The third quartile.
    pub q3: f64,
    /// The upper whisker: the largest value ≤ q3 + 1.5 IQR (at least q3: never inside the box).
    pub whishi: f64,
    /// The values beyond the whiskers.
    pub fliers: Vec<f64>,
}

/// The box statistics of `x`, as matplotlib computes them.
pub fn box_stats(x: &[f64]) -> BoxStats {
    let mut s: Vec<f64> = x.to_vec();
    s.sort_by(f64::total_cmp);
    let (q1, med, q3) = (
        percentile(&s, 25.0),
        percentile(&s, 50.0),
        percentile(&s, 75.0),
    );
    let iqr = q3 - q1;
    let (lo, hi) = (q1 - 1.5 * iqr, q3 + 1.5 * iqr);
    let whishi = s
        .iter()
        .copied()
        .filter(|v| *v <= hi)
        .fold(f64::NAN, |m, v| if m.is_nan() || v > m { v } else { m });
    let whislo = s
        .iter()
        .copied()
        .filter(|v| *v >= lo)
        .fold(f64::NAN, |m, v| if m.is_nan() || v < m { v } else { m });
    // matplotlib: a whisker never sits inside the box
    let whishi = if whishi.is_nan() || whishi < q3 {
        q3
    } else {
        whishi
    };
    let whislo = if whislo.is_nan() || whislo > q1 {
        q1
    } else {
        whislo
    };
    let fliers = s
        .iter()
        .copied()
        .filter(|v| *v < whislo || *v > whishi)
        .collect();
    BoxStats {
        whislo,
        q1,
        med,
        q3,
        whishi,
        fliers,
    }
}

/// `np.linspace(a, b, n)`.
pub fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![a];
    }
    let step = (b - a) / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| a + i as f64 * step).collect();
    if let Some(l) = v.last_mut() {
        *l = b;
    }
    v
}

/// seaborn's KDE (scipy `gaussian_kde`, Scott's factor `n^(-1/5)`, covariance with ddof 1) on the grid
/// `linspace(min - cut*bw, max + cut*bw, gridsize)`. `None` where seaborn skips the estimate: fewer than two
/// values or zero variance.
pub fn kde(x: &[f64], cut: f64, gridsize: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    if x.len() < 2 {
        return None;
    }
    let v = var(x, 1);
    if v.is_nan() || v == 0.0 {
        return None;
    }
    let factor = libm::pow(x.len() as f64, -0.2);
    let cov = v * factor * factor;
    let bw = libm::sqrt(cov);
    let (lo, hi) = x
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    let grid = linspace(lo - bw * cut, hi + bw * cut, gridsize);
    let norm = 1.0 / (x.len() as f64 * libm::sqrt(2.0 * std::f64::consts::PI * cov));
    let dens = grid
        .iter()
        .map(|g| {
            x.iter()
                .map(|xi| libm::exp(-(g - xi) * (g - xi) / (2.0 * cov)))
                .sum::<f64>()
                * norm
        })
        .collect();
    Some((grid, dens))
}

/// `np.histogram(x, bins)`: edges over [min, max] (±0.5 when equal) and counts, the last bin closed.
pub fn histogram(x: &[f64], bins: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut lo, mut hi) = x
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    if lo == hi {
        lo -= 0.5;
        hi += 0.5;
    }
    let edges = linspace(lo, hi, bins + 1);
    let mut counts = vec![0.0; bins];
    let norm = bins as f64 / (hi - lo);
    for &v in x {
        let mut i = (((v - lo) * norm) as isize).clamp(0, bins as isize - 1) as usize;
        if v < edges[i] && i > 0 {
            i -= 1;
        } else if i + 1 < bins && v >= edges[i + 1] {
            i += 1;
        }
        counts[i] += 1.0;
    }
    (edges, counts)
}

/// statsmodels `acf(x, nlags, alpha)` (biased autocovariance, Bartlett's band): the autocorrelations at lags
/// `0..=nlags` and the half-width of the confidence band per lag.
pub fn acf(x: &[f64], nlags: usize, alpha: f64) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let m = mean(x);
    let xo: Vec<f64> = x.iter().map(|v| v - m).collect();
    let acov: Vec<f64> = (0..=nlags)
        .map(|k| (0..n - k).map(|i| xo[i + k] * xo[i]).sum::<f64>() / n as f64)
        .collect();
    let r: Vec<f64> = acov.iter().map(|a| a / acov[0]).collect();
    let mut va = vec![1.0 / n as f64; nlags + 1];
    va[0] = 0.0;
    let mut cum = 0.0;
    for k in 2..=nlags {
        cum += r[k - 1] * r[k - 1];
        va[k] *= 1.0 + 2.0 * cum;
    }
    let z = norm_ppf(1.0 - alpha / 2.0);
    let half = va.iter().map(|v| z * libm::sqrt(*v)).collect();
    (r, half)
}

/// scipy `entropy(p, q)` (KL divergence; both normalised to sum 1 again): `rel_entr` summed.
pub fn entropy(p: &[f64], q: &[f64]) -> f64 {
    let (sp, sq): (f64, f64) = (p.iter().sum(), q.iter().sum());
    p.iter()
        .zip(q)
        .map(|(a, b)| {
            let (x, y) = (a / sp, b / sq);
            if x.is_nan() || y.is_nan() {
                f64::NAN
            } else if x > 0.0 && y > 0.0 {
                x * libm::log(x / y)
            } else if x == 0.0 && y >= 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        })
        .sum()
}

/// The indices of the `k` largest (`largest`) or smallest finite values, pandas `nlargest`/`nsmallest`
/// (`keep="first"`: ties in index order).
pub fn n_extreme(v: &[f64], k: usize, largest: bool) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).filter(|&i| !v[i].is_nan()).collect();
    idx.sort_by(|&a, &b| {
        let o = v[a].total_cmp(&v[b]);
        if largest {
            o.reverse()
        } else {
            o
        }
    });
    idx.truncate(k);
    idx
}

/// numpy `np.isclose(x, round(x), atol)` then `str(int(...))`, else one decimal (`format_timepoints`).
pub fn format_timepoint(x: f64) -> String {
    let r = x.round_ties_even();
    if (x - r).abs() <= 1e-9 + 1e-5 * r.abs() {
        format!("{}", r as i64)
    } else {
        format!("{x:.1}")
    }
}
