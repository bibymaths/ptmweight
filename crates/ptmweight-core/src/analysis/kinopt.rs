//! KinOpt 0.14.0 `kinopt.analysis` (network, readout, similarity): the tables of `analysis_tables`, with KinOpt's
//! columns, rows, order and float operations, before `add_ids` (the bundle appends the ids).
//!
//! NumPy and pandas arithmetic is followed where it decides the bits: `np.sum` is NumPy's pairwise sum, a pandas
//! groupby sum is `np.add.reduceat` (sorted group ids, no NaN) or the Cython Kahan kernel, quantiles are NumPy's
//! linear method. Two departures (rulings): a weighted sum `w @ A` is summed in order without FMA (NumPy calls
//! BLAS), and ties of a one-key sort keep their input order (NumPy's quicksort argsort is unstable and depends on
//! the CPU's SIMD sort).
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::out::kinopt_bundle::{f64s, site, strs};
use crate::out::table::{Col, Table};

/// `EPS` of `kinopt.analysis.network`.
const EPS: f64 = 1e-12;
/// `bound_tol` of the analyses.
const BOUND_TOL: f64 = 1e-9;
/// `np.sqrt(2)`.
const SQRT2: f64 = std::f64::consts::SQRT_2;

/// What `analysis_tables` reads (`RunData`).
pub struct Run<'a> {
    /// The workbook's sheets: Alpha Values.
    pub alpha: &'a Table,
    /// Beta Values.
    pub beta: &'a Table,
    /// Observed.
    pub observed: &'a Table,
    /// Estimated.
    pub estimated: &'a Table,
    /// The series the fit used (`fitted_series.csv`) of each Beta Values row; None: the row has none.
    pub series: &'a [Option<Vec<f64>>],
    /// Time points (min).
    pub times: &'a [f64],
    /// β bounds.
    pub bounds: (f64, f64),
    /// `run_config.control_protein`.
    pub control_protein: Option<&'a str>,
}

// ------------------------------------------------------------------------------------------------ numerics

/// `np.sum` of a 1-D float64 array (pairwise, from -0.0).
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut r = -0.0;
        for x in a {
            r += x;
        }
        r
    } else if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for (j, v) in r.iter_mut().enumerate() {
                *v += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for x in &a[i..] {
            res += x;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

/// `scipy.integrate.trapezoid(y, x)`.
fn trapz(y: &[f64], x: &[f64]) -> f64 {
    let terms: Vec<f64> = (1..y.len())
        .map(|i| (x[i] - x[i - 1]) * (y[i] + y[i - 1]) / 2.0)
        .collect();
    np_sum(&terms)
}

/// `trapezoid(np.abs(y), x)`.
fn auc_abs(y: &[f64], x: &[f64]) -> f64 {
    trapz(&y.iter().map(|v| v.abs()).collect::<Vec<_>>(), x)
}

/// `np.max(np.abs(y))` (NaN if any is NaN).
fn peak_abs(y: &[f64]) -> f64 {
    y.iter().fold(f64::NEG_INFINITY, |m, v| {
        if m.is_nan() || v.is_nan() {
            f64::NAN
        } else {
            m.max(v.abs())
        }
    })
}

/// `np.argmax`: the first maximum, or the first NaN.
fn argmax(v: &[f64]) -> usize {
    let mut j = 0;
    for i in 1..v.len() {
        if v[j].is_nan() {
            break;
        }
        if v[i].is_nan() || v[i] > v[j] {
            j = i;
        }
    }
    j
}

/// `np.nan_to_num(x, nan=0.0)`.
fn nan_to_num(x: f64) -> f64 {
    if x.is_nan() {
        0.0
    } else if x.is_infinite() {
        f64::MAX.copysign(x)
    } else {
        x
    }
}

/// `np.quantile(v, q)` (method "linear"), also pandas' `Series.quantile`.
fn quantile(v: &[f64], q: f64) -> f64 {
    let mut a = v.to_vec();
    a.sort_by(|x, y| x.total_cmp(y));
    let n = a.len();
    let vi = (n - 1) as f64 * q;
    let (p, nx, g) = if vi >= (n - 1) as f64 {
        (n - 1, n - 1, vi + 1.0)
    } else {
        let f = vi.floor();
        (f as usize, f as usize + 1, vi - f)
    };
    let (lo, hi) = (a[p], a[nx]);
    let d = hi - lo;
    if g >= 0.5 {
        hi - d * (1.0 - g)
    } else {
        lo + d * g
    }
}

/// The Cython `group_sum` of pandas: Kahan, NaN skipped.
fn kahan(v: &[f64]) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for &x in v.iter().filter(|x| !x.is_nan()) {
        let y = x - c;
        let t = s + y;
        c = (t - s) - y;
        if c.is_nan() {
            c = 0.0;
        }
        s = t;
    }
    s
}

/// `df.groupby(key)[col].sum()` (sorted keys): `np.add.reduceat` when the rows are sorted by key and no value is
/// NaN, else the Cython kernel.
fn group_sum(keys: &[String], vals: &[f64]) -> Vec<(String, f64)> {
    let mut uniq: Vec<&String> = keys.iter().collect();
    uniq.sort();
    uniq.dedup();
    let id = |k: &String| uniq.binary_search(&k).unwrap();
    let sorted = keys.windows(2).all(|w| id(&w[0]) <= id(&w[1]));
    let reduceat = sorted && !vals.iter().any(|v| v.is_nan());
    uniq.iter()
        .map(|&k| {
            let v: Vec<f64> = keys
                .iter()
                .zip(vals)
                .filter(|(x, _)| *x == k)
                .map(|(_, v)| *v)
                .collect();
            let s = if reduceat {
                v[0] + np_sum(&v[1..])
            } else {
                kahan(&v)
            };
            (k.clone(), s)
        })
        .collect()
}

/// `rank(method="min")`; NaN keeps NaN, or with `nan_bottom` ranks after every number.
fn rank_min(v: &[f64], descending: bool, nan_bottom: bool) -> Vec<f64> {
    let finite = v.iter().filter(|x| !x.is_nan()).count();
    v.iter()
        .map(|&x| {
            if x.is_nan() {
                return if nan_bottom {
                    (finite + 1) as f64
                } else {
                    f64::NAN
                };
            }
            let before = v
                .iter()
                .filter(|&&y| !y.is_nan() && if descending { y > x } else { y < x })
                .count();
            (before + 1) as f64
        })
        .collect()
}

/// Ascending order of floats, NaN last (pandas `sort_values`, `na_position="last"`).
fn asc(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => a.partial_cmp(&b).unwrap(),
    }
}

/// Descending order of floats, NaN last.
fn desc(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, false) => b.partial_cmp(&a).unwrap(),
        _ => asc(a, b),
    }
}

/// Ascending order of optional strings, None last.
fn asc_str(a: &Option<String>, b: &Option<String>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => x.cmp(y),
        (None, None) => Ordering::Equal,
        (None, _) => Ordering::Greater,
        (_, None) => Ordering::Less,
    }
}

fn fo(v: f64) -> Option<f64> {
    (!v.is_nan()).then_some(v)
}

fn fos(v: impl IntoIterator<Item = f64>) -> Col {
    Col::F64(v.into_iter().map(fo).collect())
}

/// `_norm_id`: None, blank, "nan" and "none" are ''.
fn norm_id(x: &Option<String>) -> String {
    let s = x.as_deref().unwrap_or("").trim();
    if matches!(s.to_lowercase().as_str(), "nan" | "none") {
        String::new()
    } else {
        s.to_string()
    }
}

/// `_out_id`: '' is missing.
fn out_id(s: &str) -> Option<String> {
    (!s.is_empty()).then(|| s.to_string())
}

/// `astype(str)` of an identifier column (missing is "nan").
fn as_str(s: &Option<String>) -> String {
    s.clone().unwrap_or_else(|| "nan".into())
}

// ------------------------------------------------------------------------------------------------ model

type Key = (String, String);

struct SiteRow {
    kinase: String,
    psite: Option<String>,
    beta: f64,
    at_bound: Option<bool>,
    has_ts: bool,
    auc: f64,
}

/// `_build` of `kinopt.analysis.network` (normalized time, no |α| filter, bound tolerance 1e-9).
struct Model {
    time: Vec<f64>,
    t_auc: Vec<f64>,
    /// Kinases in Beta-table order, and their activity (NaN without a usable site).
    kinases: Vec<String>,
    act: HashMap<String, Vec<f64>>,
    site_rows: Vec<SiteRow>,
    /// Targets in Alpha-table order: kinases and α.
    targets: Vec<(Key, Vec<String>, Vec<f64>)>,
    observed: HashMap<Key, Vec<f64>>,
    baseline: HashMap<Key, f64>,
}

fn column_values(t: &Table, i: usize) -> Vec<f64> {
    f64s(t, &t.columns[i].0)
        .into_iter()
        .map(|v| v.unwrap_or(f64::NAN))
        .collect()
}

impl Model {
    fn build(run: &Run) -> Model {
        let time = run.times.to_vec();
        let tmax = time.iter().fold(f64::NEG_INFINITY, |m, &t| m.max(t));
        let t_auc = time.iter().map(|t| t / (tmax + EPS)).collect();
        let mut m = Model {
            time,
            t_auc,
            kinases: vec![],
            act: HashMap::new(),
            site_rows: vec![],
            targets: vec![],
            observed: HashMap::new(),
            baseline: HashMap::new(),
        };
        let (lo, hi) = run.bounds;
        let bk: Vec<String> = strs(run.beta, "Kinase").iter().map(norm_id).collect();
        let bp: Vec<String> = strs(run.beta, "Psite").iter().map(norm_id).collect();
        let bv: Vec<f64> = f64s(run.beta, "Beta")
            .iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect();
        for k in &bk {
            if !m.kinases.contains(k) {
                m.kinases.push(k.clone());
            }
        }
        for kin in m.kinases.clone() {
            let mut act = vec![0.0; m.time.len()];
            let mut used = 0;
            for q in (0..bk.len()).filter(|&q| bk[q] == kin) {
                let y = run.series[q].as_deref();
                if let Some(y) = y.filter(|_| !bv[q].is_nan()) {
                    for (a, v) in act.iter_mut().zip(y) {
                        *a += bv[q] * v;
                    }
                    used += 1;
                }
                m.site_rows.push(SiteRow {
                    kinase: kin.clone(),
                    psite: out_id(&bp[q]),
                    beta: bv[q],
                    at_bound: (!bv[q].is_nan())
                        .then(|| bv[q] <= lo + BOUND_TOL || bv[q] >= hi - BOUND_TOL),
                    has_ts: y.is_some(),
                    auc: y.map_or(f64::NAN, |y| auc_abs(y, &m.t_auc)),
                });
            }
            if used == 0 {
                act = vec![f64::NAN; m.time.len()];
            }
            m.act.insert(kin, act);
        }

        let obs = run.observed;
        let (og, op) = (strs(obs, &obs.columns[0].0), strs(obs, &obs.columns[1].0));
        let ov: Vec<Vec<f64>> = (0..m.time.len())
            .map(|i| column_values(obs, 2 + i))
            .collect();
        for r in 0..og.len() {
            let y = ov.iter().map(|c| c[r]).collect();
            m.observed.insert((norm_id(&og[r]), norm_id(&op[r])), y);
        }

        let a = run.alpha;
        let ag: Vec<String> = strs(a, "Gene").iter().map(norm_id).collect();
        let ap: Vec<String> = strs(a, "Psite").iter().map(norm_id).collect();
        let ak: Vec<String> = strs(a, "Kinase").iter().map(norm_id).collect();
        let av: Vec<f64> = f64s(a, "Alpha")
            .iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect();
        if a.get("Baseline Share").is_some() {
            for (r, b) in f64s(a, "Baseline Share").iter().enumerate() {
                m.baseline
                    .insert((ag[r].clone(), ap[r].clone()), b.unwrap_or(f64::NAN));
            }
        }
        let mut index: HashMap<Key, usize> = HashMap::new();
        for r in 0..ag.len() {
            let key = (ag[r].clone(), ap[r].clone());
            let i = *index.entry(key.clone()).or_insert_with(|| {
                m.targets.push((key, vec![], vec![]));
                m.targets.len() - 1
            });
            m.targets[i].1.push(ak[r].clone());
            m.targets[i].2.push(av[r]);
        }
        m
    }

    /// `contribution_matrix`: c_ik(t) = α_ik a_k(t) (× (1 − b_i)), NaN rows for kinases without activity.
    fn contributions(&self, i: usize) -> Vec<Vec<f64>> {
        let (key, kins, alpha) = &self.targets[i];
        let n_t = self.time.len();
        let mut c: Vec<Vec<f64>> = kins
            .iter()
            .zip(alpha)
            .map(|(k, &a)| match self.act.get(k) {
                Some(ak) if !a.is_nan() => ak.iter().map(|v| a * v).collect(),
                _ => vec![f64::NAN; n_t],
            })
            .collect();
        if let Some(b) = self.baseline.get(key) {
            let f = 1.0 - b;
            c.iter_mut().flatten().for_each(|v| *v *= f);
        }
        c
    }
}

fn missing_rows(c: &[Vec<f64>]) -> Vec<bool> {
    c.iter().map(|r| r.iter().all(|v| v.is_nan())).collect()
}

/// `_sum_rows`: sum over kinases, missing rows ignored; all missing gives NaN.
fn sum_rows(c: &[Vec<f64>], n_t: usize) -> Vec<f64> {
    if c.is_empty() || missing_rows(c).iter().all(|&m| m) {
        return vec![f64::NAN; n_t];
    }
    (0..n_t)
        .map(|t| {
            c.iter()
                .fold(-0.0, |s, r| s + if r[t].is_nan() { 0.0 } else { r[t] })
        })
        .collect()
}

/// `_windows(n_t, 4, 4)`.
fn windows(n_t: usize) -> [(&'static str, Vec<usize>); 3] {
    let (ne, nl) = (4usize.clamp(1, n_t.max(1)), 4usize.clamp(1, n_t.max(1)));
    let early: Vec<usize> = (0..ne.min(n_t)).collect();
    let late: Vec<usize> = (n_t.saturating_sub(nl)..n_t).collect();
    let mut mid: Vec<usize> = (0..n_t)
        .filter(|i| !early.contains(i) && !late.contains(i))
        .collect();
    if mid.is_empty() {
        mid = (0..n_t).collect();
    }
    [("early", early), ("mid", mid), ("late", late)]
}

/// One target of `_target_stats`: dominant kinase and share overall, early, mid, late; magnitudes.
struct TargetStats {
    key: Key,
    n_kinases: usize,
    n_missing: usize,
    dominance: [(Option<String>, f64); 4],
    pred_auc: f64,
    pred_peak: f64,
    obs_auc: f64,
    obs_peak: f64,
}

fn target_stats(m: &Model) -> Vec<TargetStats> {
    let n_t = m.time.len();
    let win = windows(n_t);
    (0..m.targets.len())
        .map(|i| {
            let (key, kins, _) = &m.targets[i];
            let c = m.contributions(i);
            let missing = missing_rows(&c);
            let abs_c: Vec<Vec<f64>> = c
                .iter()
                .map(|r| r.iter().map(|v| nan_to_num(*v).abs()).collect())
                .collect();
            let col: Vec<f64> = (0..n_t)
                .map(|t| abs_c.iter().fold(-0.0, |s, r| s + r[t]))
                .collect();
            let frac: Vec<Vec<f64>> = abs_c
                .iter()
                .map(|r| (0..n_t).map(|t| r[t] / (col[t] + EPS)).collect())
                .collect();
            let none = (None, f64::NAN);
            let mut dominance = [none.clone(), none.clone(), none.clone(), none];
            if !kins.is_empty() && !missing.iter().all(|&x| x) {
                let tot: Vec<f64> = abs_c.iter().map(|r| np_sum(r)).collect();
                let j = argmax(&tot);
                let all: Vec<f64> = abs_c.iter().flatten().copied().collect();
                dominance[0] = (Some(kins[j].clone()), tot[j] / (np_sum(&all) + EPS));
                for (w, (_, idx)) in win.iter().enumerate() {
                    let s: Vec<f64> = frac
                        .iter()
                        .map(|r| np_sum(&idx.iter().map(|&t| r[t]).collect::<Vec<_>>()))
                        .collect();
                    let jj = argmax(&s);
                    dominance[w + 1] = (Some(kins[jj].clone()), s[jj] / (np_sum(&s) + EPS));
                }
            }
            let b = m.baseline.get(key).copied().unwrap_or(0.0);
            let pred: Vec<f64> = sum_rows(&c, n_t).iter().map(|v| v + b).collect();
            let obs = m.observed.get(key);
            TargetStats {
                key: key.clone(),
                n_kinases: kins.len(),
                n_missing: missing.iter().filter(|&&x| x).count(),
                dominance,
                pred_auc: auc_abs(&pred, &m.t_auc),
                pred_peak: if pred.iter().all(|v| v.is_nan()) {
                    f64::NAN
                } else {
                    peak_abs(&pred)
                },
                obs_auc: obs.map_or(f64::NAN, |o| auc_abs(o, &m.t_auc)),
                obs_peak: obs.map_or(f64::NAN, |o| peak_abs(o)),
            }
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------ kinase level

fn kinase_activity(m: &Model) -> Table {
    let (mut k, mut t, mut v) = (vec![], vec![], vec![]);
    for kin in &m.kinases {
        for (tt, a) in m.time.iter().zip(&m.act[kin]) {
            k.push(kin.clone());
            t.push(*tt);
            v.push(*a);
        }
    }
    Table::new()
        .col("kinase", Col::str(k))
        .col("time", Col::f64(t))
        .col("activity", fos(v))
}

fn kinase_site_detail(m: &Model) -> Table {
    let d = &m.site_rows;
    let imp: Vec<f64> = d.iter().map(|r| r.beta.abs() * r.auc).collect();
    let keys: Vec<String> = d.iter().map(|r| r.kinase.clone()).collect();
    let sums: HashMap<String, f64> = group_sum(&keys, &imp).into_iter().collect();
    let share: Vec<f64> = (0..d.len())
        .map(|i| imp[i] / (sums[&d[i].kinase] + EPS))
        .collect();
    let korder = |k: &String| m.kinases.iter().position(|x| x == k).unwrap();
    let mut order: Vec<usize> = (0..d.len()).collect();
    order.sort_by(|&a, &b| {
        korder(&d[a].kinase)
            .cmp(&korder(&d[b].kinase))
            .then(d[b].has_ts.cmp(&d[a].has_ts))
            .then(desc(imp[a], imp[b]))
    });
    Table::new()
        .col(
            "kinase",
            Col::str(order.iter().map(|&i| d[i].kinase.clone())),
        )
        .col(
            "psite",
            Col::Str(order.iter().map(|&i| d[i].psite.clone()).collect()),
        )
        .col("beta", fos(order.iter().map(|&i| d[i].beta)))
        .col(
            "beta_at_bound",
            Col::Bool(order.iter().map(|&i| d[i].at_bound).collect()),
        )
        .col(
            "has_timeseries",
            Col::bool(order.iter().map(|&i| d[i].has_ts)),
        )
        .col("site_auc_abs", fos(order.iter().map(|&i| d[i].auc)))
        .col("importance", fos(order.iter().map(|&i| imp[i])))
        .col("importance_share", fos(order.iter().map(|&i| share[i])))
}

/// `bound_pressure`, one row per kinase: sites, at bound, fraction, at lower, at upper.
struct Pressure {
    kinase: String,
    n: i64,
    at: i64,
    frac: f64,
    lower: i64,
    upper: i64,
}

fn bound_pressure(run: &Run) -> Vec<Pressure> {
    let (lo, hi) = run.bounds;
    let bk: Vec<String> = strs(run.beta, "Kinase").iter().map(norm_id).collect();
    let bv = f64s(run.beta, "Beta");
    let mut out: Vec<Pressure> = vec![];
    let mut valid: Vec<i64> = vec![];
    for (k, b) in bk.iter().zip(&bv) {
        let i = match out.iter().position(|p| &p.kinase == k) {
            Some(i) => i,
            None => {
                out.push(Pressure {
                    kinase: k.clone(),
                    n: 0,
                    at: 0,
                    frac: 0.0,
                    lower: 0,
                    upper: 0,
                });
                valid.push(0);
                out.len() - 1
            }
        };
        let p = &mut out[i];
        p.n += 1;
        if let Some(b) = b.filter(|b| !b.is_nan()) {
            valid[i] += 1;
            let (l, u) = (b <= lo + BOUND_TOL, b >= hi - BOUND_TOL);
            p.lower += l as i64;
            p.upper += u as i64;
            p.at += (l || u) as i64;
        }
    }
    for (p, v) in out.iter_mut().zip(valid) {
        p.frac = if v > 0 {
            p.at as f64 / v as f64
        } else {
            f64::NAN
        };
    }
    out
}

fn bound_pressure_table(bp: &[Pressure]) -> Table {
    Table::new()
        .col("kinase", Col::str(bp.iter().map(|p| p.kinase.clone())))
        .col("n_beta_sites", Col::i64(bp.iter().map(|p| p.n)))
        .col("n_beta_at_bound", Col::i64(bp.iter().map(|p| p.at)))
        .col("frac_beta_at_bound", fos(bp.iter().map(|p| p.frac)))
        .col("n_beta_at_lower", Col::i64(bp.iter().map(|p| p.lower)))
        .col("n_beta_at_upper", Col::i64(bp.iter().map(|p| p.upper)))
}

/// `kinase_activity_summary`, one row per kinase.
struct Summary {
    kinase: String,
    p: usize,
    missing: i64,
    top: Option<String>,
    top_share: f64,
    auc: f64,
    peak: f64,
}

fn activity_summary(m: &Model, bp: &[Pressure]) -> Vec<Summary> {
    let mut rows: Vec<Summary> = m
        .kinases
        .iter()
        .map(|kin| {
            let sites: Vec<&SiteRow> = m.site_rows.iter().filter(|r| &r.kinase == kin).collect();
            let mut ok: Vec<(&SiteRow, f64)> = sites
                .iter()
                .filter(|r| r.has_ts)
                .map(|r| (*r, r.beta.abs() * r.auc))
                .collect();
            let (mut top, mut top_share) = (None, f64::NAN);
            if !ok.is_empty() {
                ok.sort_by(|a, b| desc(a.1, b.1));
                top = ok[0].0.psite.clone();
                let imp: Vec<f64> = ok
                    .iter()
                    .map(|x| if x.1.is_nan() { 0.0 } else { x.1 })
                    .collect();
                top_share = ok[0].1 / (np_sum(&imp) + EPS);
            }
            let a = &m.act[kin];
            Summary {
                kinase: kin.clone(),
                p: bp.iter().position(|p| &p.kinase == kin).unwrap(),
                missing: sites.iter().filter(|r| !r.has_ts).count() as i64,
                top,
                top_share,
                auc: auc_abs(a, &m.t_auc),
                peak: if a.iter().all(|v| v.is_nan()) {
                    f64::NAN
                } else {
                    peak_abs(a)
                },
            }
        })
        .collect();
    rows.sort_by(|a, b| desc(a.auc, b.auc).then(desc(bp[a.p].frac, bp[b.p].frac)));
    rows
}

fn activity_summary_table(s: &[Summary], bp: &[Pressure]) -> Table {
    Table::new()
        .col("kinase", Col::str(s.iter().map(|r| r.kinase.clone())))
        .col("n_beta_sites", Col::i64(s.iter().map(|r| bp[r.p].n)))
        .col("n_beta_at_bound", Col::i64(s.iter().map(|r| bp[r.p].at)))
        .col("frac_beta_at_bound", fos(s.iter().map(|r| bp[r.p].frac)))
        .col("n_sites_missing", Col::i64(s.iter().map(|r| r.missing)))
        .col(
            "top_kinase_site",
            Col::Str(s.iter().map(|r| r.top.clone()).collect()),
        )
        .col("top_kinase_site_share", fos(s.iter().map(|r| r.top_share)))
        .col("latent_auc_abs", fos(s.iter().map(|r| r.auc)))
        .col("latent_peak_abs", fos(s.iter().map(|r| r.peak)))
}

// ------------------------------------------------------------------------------------------------ target level

fn contributions(m: &Model) -> Table {
    let (mut p, mut s, mut k, mut t, mut v) = (vec![], vec![], vec![], vec![], vec![]);
    for (i, (key, kins, _)) in m.targets.iter().enumerate() {
        for (kin, row) in kins.iter().zip(m.contributions(i)) {
            for (tt, c) in m.time.iter().zip(row) {
                p.push(key.0.clone());
                s.push(out_id(&key.1));
                k.push(kin.clone());
                t.push(*tt);
                v.push(c);
            }
        }
    }
    Table::new()
        .col("protein", Col::str(p))
        .col("psite", Col::Str(s))
        .col("kinase", Col::str(k))
        .col("time", Col::f64(t))
        .col("contribution", fos(v))
}

fn target_dominance(stats: &[TargetStats]) -> Table {
    let mut t = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for r in stats {
        for (w, (k, s)) in ["overall", "early", "mid", "late"].iter().zip(&r.dominance) {
            t.0.push(r.key.0.clone());
            t.1.push(out_id(&r.key.1));
            t.2.push(w.to_string());
            t.3.push(k.clone());
            t.4.push(*s);
            t.5.push(r.n_kinases as i64);
            t.6.push(r.n_missing as i64);
        }
    }
    Table::new()
        .col("protein", Col::str(t.0))
        .col("psite", Col::Str(t.1))
        .col("window", Col::str(t.2))
        .col("dominant_kinase", Col::Str(t.3))
        .col("share", fos(t.4))
        .col("n_kinases", Col::i64(t.5))
        .col("n_missing_kinases", Col::i64(t.6))
}

/// `target_fragility`: sorted by fragility (descending), then the number of kinases.
fn fragility(stats: &[TargetStats]) -> Vec<&TargetStats> {
    let mut f: Vec<&TargetStats> = stats.iter().collect();
    f.sort_by(|a, b| desc(a.dominance[0].1, b.dominance[0].1).then(a.n_kinases.cmp(&b.n_kinases)));
    f
}

fn fragility_table(f: &[&TargetStats]) -> Table {
    Table::new()
        .col("protein", Col::str(f.iter().map(|r| r.key.0.clone())))
        .col(
            "psite",
            Col::Str(f.iter().map(|r| out_id(&r.key.1)).collect()),
        )
        .col("n_kinases", Col::i64(f.iter().map(|r| r.n_kinases as i64)))
        .col(
            "n_missing_kinases",
            Col::i64(f.iter().map(|r| r.n_missing as i64)),
        )
        .col(
            "dominant_kinase",
            Col::Str(f.iter().map(|r| r.dominance[0].0.clone()).collect()),
        )
        .col("fragility", fos(f.iter().map(|r| r.dominance[0].1)))
        .col("pred_auc_abs", fos(f.iter().map(|r| r.pred_auc)))
        .col("pred_peak_abs", fos(f.iter().map(|r| r.pred_peak)))
        .col("obs_auc_abs", fos(f.iter().map(|r| r.obs_auc)))
        .col("obs_peak_abs", fos(f.iter().map(|r| r.obs_peak)))
}

/// `observed_vs_reconstructed` with the app's defaults (quantile 0.95, the 5 points inside the band nearest to it).
fn observed_vs_reconstructed(f: &[&TargetStats]) -> Table {
    let d: Vec<&&TargetStats> = f
        .iter()
        .filter(|r| !r.pred_auc.is_nan() && !r.obs_auc.is_nan())
        .collect();
    let perp: Vec<f64> = d
        .iter()
        .map(|r| (r.pred_auc - r.obs_auc).abs() / SQRT2)
        .collect();
    let thr = if d.is_empty() {
        f64::NAN
    } else {
        quantile(&perp, 0.95)
    };
    let in_band: Vec<bool> = perp.iter().map(|p| *p <= thr).collect();
    let mut inside: Vec<usize> = (0..d.len()).filter(|&i| in_band[i]).collect();
    inside.sort_by(|&a, &b| asc(perp[a], perp[b]));
    let chosen: HashSet<usize> = inside.into_iter().take(5).collect();
    Table::new()
        .col("protein", Col::str(d.iter().map(|r| r.key.0.clone())))
        .col(
            "psite",
            Col::Str(d.iter().map(|r| out_id(&r.key.1)).collect()),
        )
        .col("obs_auc_abs", fos(d.iter().map(|r| r.obs_auc)))
        .col("pred_auc_abs", fos(d.iter().map(|r| r.pred_auc)))
        .col("perp_dist", fos(perp.clone()))
        .col("in_band", Col::bool(in_band))
        .col(
            "labelled",
            Col::bool((0..d.len()).map(|i| chosen.contains(&i))),
        )
        .col("band_threshold", fos(vec![thr; d.len()]))
        .col("band_offset", fos(vec![thr * SQRT2; d.len()]))
}

// ------------------------------------------------------------------------------------------------ load, knockouts

struct Edge {
    kinase: String,
    key: Key,
    alpha: f64,
    load: f64,
}

fn edge_load(m: &Model) -> (Vec<Edge>, Vec<f64>) {
    let mut e = vec![];
    for (i, (key, kins, alpha)) in m.targets.iter().enumerate() {
        for ((k, a), c) in kins.iter().zip(alpha).zip(m.contributions(i)) {
            e.push(Edge {
                kinase: k.clone(),
                key: key.clone(),
                alpha: *a,
                load: auc_abs(&c, &m.t_auc),
            });
        }
    }
    let ranks = ranks_in_groups(
        &e.iter().map(|x| x.key.clone()).collect::<Vec<_>>(),
        &e.iter().map(|x| x.load).collect::<Vec<_>>(),
    );
    (e, ranks)
}

/// `groupby(["protein", "psite"])[col].rank(ascending=False, method="min")`.
fn ranks_in_groups(keys: &[Key], v: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; v.len()];
    let mut seen: Vec<&Key> = vec![];
    for k in keys {
        if seen.contains(&k) {
            continue;
        }
        seen.push(k);
        let idx: Vec<usize> = (0..v.len()).filter(|&i| &keys[i] == k).collect();
        let r = rank_min(&idx.iter().map(|&i| v[i]).collect::<Vec<_>>(), true, false);
        for (i, x) in idx.into_iter().zip(r) {
            out[i] = x;
        }
    }
    out
}

fn edge_load_table(e: &[Edge], ranks: &[f64]) -> Table {
    Table::new()
        .col("kinase", Col::str(e.iter().map(|x| x.kinase.clone())))
        .col("protein", Col::str(e.iter().map(|x| x.key.0.clone())))
        .col(
            "psite",
            Col::Str(e.iter().map(|x| out_id(&x.key.1)).collect()),
        )
        .col("alpha", fos(e.iter().map(|x| x.alpha)))
        .col("edge_load_auc_abs", fos(e.iter().map(|x| x.load)))
        .col("rank_in_target", fos(ranks.to_vec()))
}

fn kinase_load(e: &[Edge], summ: &[Summary], bp: &[Pressure]) -> Table {
    let el: Vec<&Edge> = e.iter().filter(|x| !x.load.is_nan()).collect();
    let keys: Vec<String> = el.iter().map(|x| x.kinase.clone()).collect();
    let sums = group_sum(&keys, &el.iter().map(|x| x.load).collect::<Vec<_>>());
    let mut rows: Vec<(String, i64, f64, &Summary)> = sums
        .into_iter()
        .map(|(k, s)| {
            let n = keys.iter().filter(|x| **x == k).count() as i64;
            let sm = summ.iter().find(|r| r.kinase == k).unwrap();
            (k, n, s, sm)
        })
        .collect();
    rows.sort_by(|a, b| desc(a.2, b.2).then(b.1.cmp(&a.1)));
    Table::new()
        .col("kinase", Col::str(rows.iter().map(|r| r.0.clone())))
        .col("n_targets", Col::i64(rows.iter().map(|r| r.1)))
        .col("total_load_auc_abs", fos(rows.iter().map(|r| r.2)))
        .col(
            "frac_beta_at_bound",
            fos(rows.iter().map(|r| bp[r.3.p].frac)),
        )
        .col(
            "n_beta_at_bound",
            Col::i64(rows.iter().map(|r| bp[r.3.p].at)),
        )
        .col("latent_auc_abs", fos(rows.iter().map(|r| r.3.auc)))
        .col("latent_peak_abs", fos(rows.iter().map(|r| r.3.peak)))
}

/// One row of `knockouts` (renormalized α, no transform): baseline and knockout AUC and peak.
struct Ko {
    key: Key,
    kinase: String,
    base: (f64, f64),
    ko: (f64, f64),
    rank: f64,
}

impl Ko {
    fn delta_auc_abs(&self) -> f64 {
        self.base.0 - self.ko.0
    }
}

fn knockouts(m: &Model) -> Vec<Ko> {
    let n_t = m.time.len();
    let mut rows: Vec<Ko> = vec![];
    for (i, (key, kins, alpha)) in m.targets.iter().enumerate() {
        let c = m.contributions(i);
        let missing = missing_rows(&c);
        let acts: Vec<Vec<f64>> = kins
            .iter()
            .zip(&missing)
            .map(|(k, &miss)| match m.act.get(k) {
                Some(a) if !miss => a.iter().map(|v| nan_to_num(*v)).collect(),
                _ => vec![0.0; n_t],
            })
            .collect();
        let a0: Vec<f64> = alpha
            .iter()
            .map(|a| if a.is_nan() { 0.0 } else { *a })
            .collect();
        let b = m.baseline.get(key).copied().unwrap_or(0.0);
        let all_missing = missing.iter().all(|&x| x);
        let magnitudes = |w: &[f64]| {
            if all_missing {
                return (f64::NAN, f64::NAN);
            }
            let y: Vec<f64> = (0..n_t)
                .map(|t| {
                    let s = w.iter().zip(&acts).fold(0.0, |s, (wk, ak)| s + wk * ak[t]);
                    (1.0 - b) * s + b
                })
                .collect();
            (auc_abs(&y, &m.t_auc), peak_abs(&y))
        };
        let base = magnitudes(&a0);
        for (j, k) in kins.iter().enumerate() {
            let mut w = a0.clone();
            w[j] = 0.0;
            let s = np_sum(&w);
            if s > EPS {
                w.iter_mut().for_each(|v| *v /= s);
            }
            rows.push(Ko {
                key: key.clone(),
                kinase: k.clone(),
                base,
                ko: magnitudes(&w),
                rank: f64::NAN,
            });
        }
    }
    let ranks = ranks_in_groups(
        &rows.iter().map(|r| r.key.clone()).collect::<Vec<_>>(),
        &rows.iter().map(Ko::delta_auc_abs).collect::<Vec<_>>(),
    );
    for (r, x) in rows.iter_mut().zip(ranks) {
        r.rank = x;
    }
    rows.sort_by(|a, b| {
        a.key
            .0
            .cmp(&b.key.0)
            .then(asc_str(&out_id(&a.key.1), &out_id(&b.key.1)))
            .then(asc(a.rank, b.rank))
    });
    rows
}

fn knockouts_table(ko: &[Ko]) -> Table {
    let f = |g: fn(&Ko) -> f64| fos(ko.iter().map(g));
    Table::new()
        .col("protein", Col::str(ko.iter().map(|r| r.key.0.clone())))
        .col(
            "psite",
            Col::Str(ko.iter().map(|r| out_id(&r.key.1)).collect()),
        )
        .col("kinase", Col::str(ko.iter().map(|r| r.kinase.clone())))
        .col("renormalize_alpha", Col::bool(ko.iter().map(|_| true)))
        .col("baseline_auc_abs", f(|r| r.base.0))
        .col("baseline_peak_abs", f(|r| r.base.1))
        .col("knockout_auc_abs", f(|r| r.ko.0))
        .col("knockout_peak_abs", f(|r| r.ko.1))
        .col("delta_auc", f(|r| r.ko.0 - r.base.0))
        .col("delta_peak", f(|r| r.ko.1 - r.base.1))
        .col("delta_auc_abs", f(|r| r.base.0 - r.ko.0))
        .col("delta_peak_abs", f(|r| r.base.1 - r.ko.1))
        .col("ko_rank_site", f(|r| r.rank))
}

/// `_psite_sort_key`: the first number of the label, then the label (no number: 1e18).
fn psite_sort_key(s: &str) -> (u128, &str) {
    let digits: String = s
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    let n = if digits.is_empty() {
        10u128.pow(18)
    } else {
        digits.parse().unwrap_or(u128::MAX)
    };
    (n, s)
}

/// `knockout_matrix` with the app's defaults (delta_auc_abs, 80 + 80 edges, 60 kinases, 120 targets).
fn knockout_matrix(ko: &[Ko]) -> Table {
    // (protein, psite as text, kinase, effect), the rows with an effect
    let all: Vec<(String, String, String, f64)> = ko
        .iter()
        .map(|r| {
            (
                r.key.0.clone(),
                as_str(&out_id(&r.key.1)),
                r.kinase.clone(),
                r.delta_auc_abs(),
            )
        })
        .filter(|x| !x.3.is_nan())
        .collect();
    let mut pos: Vec<usize> = (0..all.len()).collect();
    pos.sort_by(|&a, &b| desc(all[a].3, all[b].3));
    let mut neg: Vec<usize> = (0..all.len()).collect();
    neg.sort_by(|&a, &b| asc(all[a].3, all[b].3));
    let mut d: Vec<usize> = vec![];
    for i in pos.into_iter().take(80).chain(neg.into_iter().take(80)) {
        let k = |j: usize| (&all[j].0, &all[j].1, &all[j].2);
        if !d.iter().any(|&j| k(j) == k(i)) {
            d.push(i);
        }
    }
    // abs sums per group (sorted keys), then the groups by sum, descending
    fn by_sum<K: Ord + Clone>(rows: &[(K, f64)]) -> Vec<K> {
        let mut keys: Vec<K> = rows.iter().map(|r| r.0.clone()).collect();
        keys.sort();
        keys.dedup();
        let mut s: Vec<(K, f64)> = keys
            .into_iter()
            .map(|k| {
                let v: Vec<f64> = rows
                    .iter()
                    .filter(|r| r.0 == k)
                    .map(|r| if r.1.is_nan() { 0.0 } else { r.1.abs() })
                    .collect();
                (k, np_sum(&v))
            })
            .collect();
        s.sort_by(|a, b| desc(a.1, b.1));
        s.into_iter().map(|x| x.0).collect()
    }
    let kin_rows = |d: &[usize]| -> Vec<(String, f64)> {
        d.iter().map(|&i| (all[i].2.clone(), all[i].3)).collect()
    };
    let kinases: Vec<String> = by_sum(&kin_rows(&d)).into_iter().take(60).collect();
    let tar: Vec<((String, String), f64)> = d
        .iter()
        .map(|&i| ((all[i].0.clone(), all[i].1.clone()), all[i].3))
        .collect();
    let targets: HashSet<(String, String)> = by_sum(&tar).into_iter().take(120).collect();
    d.retain(|&i| {
        kinases.contains(&all[i].2) && targets.contains(&(all[i].0.clone(), all[i].1.clone()))
    });
    let kinases = by_sum(&kin_rows(&d));
    let genes = by_sum(
        &d.iter()
            .map(|&i| (all[i].0.clone(), all[i].3))
            .collect::<Vec<_>>(),
    );
    let mut ordered: Vec<(String, String)> = vec![];
    for g in &genes {
        let mut ps: Vec<&String> = vec![];
        for &i in d.iter().filter(|&&i| &all[i].0 == g) {
            if !ps.contains(&&all[i].1) {
                ps.push(&all[i].1);
            }
        }
        ps.sort_by(|a, b| psite_sort_key(a).cmp(&psite_sort_key(b)));
        ordered.extend(ps.into_iter().map(|p| (g.clone(), p.clone())));
    }
    let mut t = (vec![], vec![], vec![], vec![], vec![], vec![]);
    for (i, k) in kinases.iter().enumerate() {
        for (j, (g, p)) in ordered.iter().enumerate() {
            let v = d
                .iter()
                .find(|&&r| &all[r].2 == k && &all[r].0 == g && &all[r].1 == p)
                .map(|&r| all[r].3);
            t.0.push(k.clone());
            t.1.push(g.clone());
            t.2.push(p.clone());
            t.3.push(i as i64);
            t.4.push(j as i64);
            t.5.push(v);
        }
    }
    let n = t.0.len();
    Table::new()
        .col("kinase", Col::str(t.0))
        .col("protein", Col::str(t.1))
        .col("psite", Col::str(t.2))
        .col("kinase_order", Col::i64(t.3))
        .col("target_order", Col::i64(t.4))
        .col("metric", Col::str(vec!["delta_auc_abs"; n]))
        .col("effect", Col::F64(t.5.clone()))
        .col("selected", Col::bool(t.5.iter().map(Option::is_some)))
}

/// `control_dag` of the protein (app defaults: 17 kinases per site, |effect| > 1e-10); no protein: no rows.
fn control_dag(ko: &[Ko], protein: Option<&str>) -> Table {
    let mut eg: Vec<(String, &Ko)> = ko
        .iter()
        .filter(|r| Some(r.key.0.as_str()) == protein && r.delta_auc_abs().abs() > 1e-10)
        .map(|r| (as_str(&out_id(&r.key.1)), r))
        .collect();
    eg.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then(desc(a.1.delta_auc_abs().abs(), b.1.delta_auc_abs().abs()))
    });
    let mut kept: Vec<(String, &Ko)> = vec![];
    for (p, r) in eg {
        if kept.iter().filter(|x| x.0 == p).count() < 17 {
            kept.push((p, r));
        }
    }
    let mut sites: Vec<&String> = kept.iter().map(|x| &x.0).collect();
    sites.sort();
    sites.dedup();
    let mut t = (
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
    );
    let root = protein.unwrap_or("").to_string();
    for s in sites {
        t.0.push(root.clone());
        t.1.push(format!("site::{s}"));
        t.2.push("protein");
        t.3.push("psite");
        t.4.push(s.clone());
        t.5.push(None);
        t.6.push(Some(0.5));
        t.7.push(Some(1.0));
        t.8.push(None);
    }
    for (p, r) in &kept {
        let v = r.delta_auc_abs();
        t.0.push(format!("site::{p}"));
        t.1.push(format!("kin::{}", r.kinase));
        t.2.push("psite");
        t.3.push("kinase");
        t.4.push(p.clone());
        t.5.push(Some(r.kinase.clone()));
        t.6.push(Some(v.abs()));
        t.7.push(Some(if v > 0.0 { 1.0 } else { -1.0 }));
        t.8.push(fo(v));
    }
    Table::new()
        .col("source", Col::str(t.0))
        .col("target", Col::str(t.1))
        .col("source_kind", Col::str(t.2))
        .col("target_kind", Col::str(t.3))
        .col("psite", Col::str(t.4))
        .col("kinase", Col::Str(t.5))
        .col("weight", Col::F64(t.6))
        .col("sign", Col::F64(t.7))
        .col("delta_auc_abs", Col::F64(t.8))
}

// ------------------------------------------------------------------------------------------------ network tables

/// `network_edges` in alpha mode: one row per Alpha Values row.
fn network_edges(run: &Run, ko: &[Ko], f: &[&TargetStats]) -> Table {
    let a = run.alpha;
    let ag: Vec<String> = strs(a, "Gene").iter().map(norm_id).collect();
    let ap: Vec<String> = strs(a, "Psite").iter().map(norm_id).collect();
    let ak: Vec<String> = strs(a, "Kinase").iter().map(norm_id).collect();
    let av: Vec<f64> = f64s(a, "Alpha")
        .iter()
        .map(|v| v.unwrap_or(f64::NAN))
        .collect();
    let km: HashMap<(&str, &str, &str), f64> = ko
        .iter()
        .map(|r| {
            (
                (r.key.0.as_str(), r.key.1.as_str(), r.kinase.as_str()),
                r.delta_auc_abs(),
            )
        })
        .collect();
    let dm: HashMap<&Key, &Option<String>> =
        f.iter().map(|r| (&r.key, &r.dominance[0].0)).collect();
    let dominant: HashSet<&String> = ag
        .iter()
        .zip(&ap)
        .filter_map(|(g, p)| dm.get(&(g.clone(), p.clone())).and_then(|k| k.as_ref()))
        .collect();
    let delta: Vec<f64> = (0..ag.len())
        .map(|i| {
            km.get(&(ag[i].as_str(), ap[i].as_str(), ak[i].as_str()))
                .copied()
                .unwrap_or(f64::NAN)
        })
        .collect();
    let sign = |d: f64| {
        if d.is_nan() {
            d
        } else if d == 0.0 {
            0.0
        } else {
            d.signum()
        }
    };
    Table::new()
        .col("kinase", Col::str(ak.clone()))
        .col(
            "target",
            Col::str(ag.iter().zip(&ap).map(|(g, p)| format!("{g}|{p}"))),
        )
        .col("protein", Col::str(ag.clone()))
        .col("psite", Col::Str(ap.iter().map(|p| out_id(p)).collect()))
        .col("alpha", fos(av.clone()))
        .col("delta_auc_abs", fos(delta.clone()))
        .col("sign", fos(delta.iter().map(|d| sign(*d))))
        .col("weight", fos(av.iter().map(|v| v.abs())))
        .col(
            "kinase_is_dominant",
            Col::bool(ak.iter().map(|k| dominant.contains(k))),
        )
}

/// `network_nodes`: the kinases (sorted), then the targets in edge order.
fn network_nodes(edges: &Table) -> Table {
    let k = strs(edges, "kinase");
    let target = strs(edges, "target");
    let (prot, ps) = (strs(edges, "protein"), strs(edges, "psite"));
    let dom = crate::out::kinopt_bundle::bools(edges, "kinase_is_dominant");
    let mut kins: Vec<&Option<String>> = k.iter().collect();
    kins.sort();
    kins.dedup();
    let mut t = (vec![], vec![], vec![], vec![], vec![], vec![]);
    for kin in kins {
        let rows: Vec<usize> = (0..k.len()).filter(|&i| &k[i] == kin).collect();
        t.0.push(kin.clone());
        t.1.push("kinase");
        t.2.push(None);
        t.3.push(None);
        t.4.push(dom[rows[0]]);
        t.5.push(rows.len() as i64);
    }
    let mut seen: Vec<&Option<String>> = vec![];
    for tg in &target {
        if seen.contains(&tg) {
            continue;
        }
        seen.push(tg);
        let rows: Vec<usize> = (0..target.len()).filter(|&i| &target[i] == tg).collect();
        let first = |c: &[Option<String>]| rows.iter().find_map(|&i| c[i].clone());
        t.0.push(tg.clone());
        t.1.push("target");
        t.2.push(first(&prot));
        t.3.push(first(&ps));
        t.4.push(None);
        t.5.push(rows.len() as i64);
    }
    Table::new()
        .col("node", Col::Str(t.0))
        .col("kind", Col::str(t.1))
        .col("protein", Col::Str(t.2))
        .col("psite", Col::Str(t.3))
        .col("is_dominant", Col::Bool(t.4))
        .col("degree", Col::i64(t.5))
}

// ------------------------------------------------------------------------------------------------ similarity

/// `frechet_distance`: discrete Fréchet distance of two polylines of 2-D points (NaN if any coordinate is NaN).
pub fn frechet_distance(p: &[(f64, f64)], q: &[(f64, f64)]) -> f64 {
    let nan = |c: &[(f64, f64)]| c.iter().any(|(x, y)| x.is_nan() || y.is_nan());
    if nan(p) || nan(q) {
        return f64::NAN;
    }
    let d = |i: usize, j: usize| {
        let (dx, dy) = (p[i].0 - q[j].0, p[i].1 - q[j].1);
        (-0.0 + dx * dx + dy * dy).sqrt()
    };
    let (n, m) = (p.len(), q.len());
    let mut ca = vec![vec![0.0f64; m]; n];
    ca[0][0] = d(0, 0);
    for i in 1..n {
        ca[i][0] = py_max(ca[i - 1][0], d(i, 0));
    }
    for j in 1..m {
        ca[0][j] = py_max(ca[0][j - 1], d(0, j));
    }
    for i in 1..n {
        for j in 1..m {
            let lo = py_min(py_min(ca[i - 1][j], ca[i - 1][j - 1]), ca[i][j - 1]);
            ca[i][j] = py_max(lo, d(i, j));
        }
    }
    ca[n - 1][m - 1]
}

/// Python's `max(a, b)`: `b` only if it is larger.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// `curve_similarity(observed, estimated, time_points)` (rows matched on protein and psite).
fn curve_similarity(run: &Run) -> Result<Table, String> {
    let (o, e) = (run.observed, run.estimated);
    let n_t = run.times.len();
    if o.rows() != e.rows() {
        return Err(format!(
            "curve_similarity: row count mismatch: observed={} estimated={}",
            o.rows(),
            e.rows()
        ));
    }
    let (og, op) = (strs(o, &o.columns[0].0), strs(o, &o.columns[1].0));
    let (eg, ep) = (strs(e, &e.columns[0].0), strs(e, &e.columns[1].0));
    let yo: Vec<Vec<f64>> = (0..n_t).map(|i| column_values(o, 2 + i)).collect();
    let ye: Vec<Vec<f64>> = (0..n_t).map(|i| column_values(e, 2 + i)).collect();
    let pos: HashMap<(String, String), usize> = (0..eg.len())
        .map(|i| ((as_str(&eg[i]), as_str(&ep[i])), i))
        .collect();
    let tmax = run.times.iter().fold(f64::NEG_INFINITY, |m, &t| m.max(t));
    let x: Vec<f64> = run.times.iter().map(|t| t / tmax).collect();
    let (mut dist, mut has_nan) = (vec![], vec![]);
    for r in 0..og.len() {
        let j = *pos
            .get(&(as_str(&og[r]), as_str(&op[r])))
            .ok_or("curve_similarity: some observed sites are not in the estimated table")?;
        let a: Vec<f64> = yo.iter().map(|c| c[r]).collect();
        let b: Vec<f64> = ye.iter().map(|c| c[j]).collect();
        let nan = a.iter().chain(&b).any(|v| v.is_nan());
        let pts = |y: &[f64]| x.iter().copied().zip(y.iter().copied()).collect::<Vec<_>>();
        dist.push(if nan {
            f64::NAN
        } else {
            frechet_distance(&pts(&a), &pts(&b))
        });
        has_nan.push(nan);
    }
    let rank = rank_min(&dist, false, true);
    let finite: Vec<f64> = dist.iter().copied().filter(|v| v.is_finite()).collect();
    let bucket: Vec<Option<String>> = if finite.is_empty() {
        vec![None; dist.len()]
    } else {
        let (q50, q90, q99) = (
            quantile(&finite, 0.50),
            quantile(&finite, 0.90),
            quantile(&finite, 0.99),
        );
        dist.iter()
            .map(|&v| {
                (!v.is_nan()).then(|| {
                    if v <= q50 {
                        "best_half"
                    } else if v <= q90 {
                        "mid"
                    } else if v <= q99 {
                        "poor"
                    } else {
                        "worst_1pct"
                    }
                    .to_string()
                })
            })
            .collect()
    };
    Ok(Table::new()
        .col("protein", Col::Str(og.clone()))
        .col("psite", Col::Str(op.iter().map(site).collect()))
        .col("row_index", Col::i64(0..og.len() as i64))
        .col("frechet", fos(dist))
        .col("has_nan", Col::bool(has_nan))
        .col("frechet_rank", Col::i64(rank.into_iter().map(|r| r as i64)))
        .col("frechet_bucket", Col::Str(bucket)))
}

// ------------------------------------------------------------------------------------------------ all tables

/// `analysis_tables`: every analysis table of a run, by name, before `add_ids`.
pub fn analysis_tables(run: &Run) -> Result<Vec<(&'static str, Table)>, String> {
    let m = Model::build(run);
    let bp = bound_pressure(run);
    let summ = activity_summary(&m, &bp);
    let stats = target_stats(&m);
    let frag = fragility(&stats);
    let ko = knockouts(&m);
    let (edges, ranks) = edge_load(&m);
    let net = network_edges(run, &ko, &frag);
    let nodes = network_nodes(&net);
    Ok(vec![
        ("kinase_activity", kinase_activity(&m)),
        (
            "kinase_activity_summary",
            activity_summary_table(&summ, &bp),
        ),
        ("kinase_site_detail", kinase_site_detail(&m)),
        ("contributions", contributions(&m)),
        ("knockouts", knockouts_table(&ko)),
        ("knockout_matrix", knockout_matrix(&ko)),
        ("target_dominance", target_dominance(&stats)),
        ("target_fragility", fragility_table(&frag)),
        (
            "observed_vs_reconstructed",
            observed_vs_reconstructed(&frag),
        ),
        ("edge_load", edge_load_table(&edges, &ranks)),
        ("kinase_load", kinase_load(&edges, &summ, &bp)),
        ("bound_pressure", bound_pressure_table(&bp)),
        ("network_edges", net),
        ("network_nodes", nodes),
        ("control_dag", control_dag(&ko, run.control_protein)),
        ("curve_similarity", curve_similarity(run)?),
    ])
}
