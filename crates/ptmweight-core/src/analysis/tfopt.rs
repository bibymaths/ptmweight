//! TFOpt 0.4.0 post-fit analyses: `tfopt.fitanalysis.regulatory.analyze` (signed contributions, TF removal,
//! dominance windows, loads, bound pressure, fit quality), `tfopt.fitanalysis.networks.build_network`
//! (contribution mode, as the bundle's `_network_tables`) and `tfopt.fitanalysis.curves.curve_similarity`.
//! The tables have the bundle's (contract 1.2) column names, rows and order.
//!
//! The original model is attributed to Philomina Lillie Normann; subsequent implementation and architectural
//! improvements are attributed to Abhinav Mishra (TFOpt).

use crate::config::Transform;
use crate::inputs::kinopt::text::np_sum;
use crate::kernels::{ops, Kernel};
use crate::out::table::{Col, Table};

/// One β row of the Beta Values sheet with the series the model used for it.
pub struct Component {
    /// The TF.
    pub tf: String,
    /// "" for the TF-level row.
    pub psite: String,
    /// β.
    pub beta: f64,
    /// The series the model used, at the times.
    pub series: Vec<f64>,
    /// `workbook_signals`' label ("input1 protein", "input1 phosphosite", "input3 mRNA fallback").
    pub source: String,
    /// The row's `site_id` in Beta Values (None where the cell is empty).
    pub site_id: Option<String>,
}

/// One row of the Observed sheet with its Estimated row, baseline share b (0 without) and α edges.
pub struct Target {
    /// The mRNA.
    pub mrna: String,
    /// Its observed series.
    pub observed: Vec<f64>,
    /// Its estimated series.
    pub estimated: Vec<f64>,
    /// Its baseline share b (0 without `baseline_share`).
    pub baseline: f64,
    /// Its edges: (TF, α), in the Alpha Values order.
    pub edges: Vec<(String, f64)>,
}

const BOUND_TOL: f64 = 1e-6;
const KNOCKOUT: &str = "fixed-parameter removal; no refitting";

/// `scipy.integrate.trapezoid(y, x)`: `sum(diff(x) * (y[1:] + y[:-1]) / 2.0)` with NumPy's summation.
pub fn auc(y: &[f64], x: &[f64]) -> f64 {
    let terms: Vec<f64> = (1..y.len())
        .map(|i| (x[i] - x[i - 1]) * (y[i] + y[i - 1]) / 2.0)
        .collect();
    np_sum(&terms)
}

/// `windows`: non-overlapping index windows early, middle, late.
fn windows(n: usize, n_early: usize, n_late: usize) -> [(&'static str, Vec<usize>); 3] {
    let early_end = n_early.min(n);
    let late_start = early_end.max(n.saturating_sub(n_late));
    [
        ("early", (0..early_end).collect()),
        ("middle", (early_end..late_start).collect()),
        ("late", (late_start..n).collect()),
    ]
}

/// `np.max`: NaN if any value is NaN.
fn npmax(v: &[f64]) -> f64 {
    v.iter().fold(f64::NEG_INFINITY, |m, &x| {
        if m.is_nan() || x.is_nan() {
            f64::NAN
        } else if x > m {
            x
        } else {
            m
        }
    })
}

/// Rows summed along axis 0 as NumPy does: the first row, then each next row added; zeros without rows.
fn sum_rows(rows: &[&Vec<f64>], n: usize) -> Vec<f64> {
    let mut out = match rows.first() {
        Some(r) => r.to_vec(),
        None => return vec![0.0; n],
    };
    for r in &rows[1..] {
        out.iter_mut().zip(r.iter()).for_each(|(o, v)| *o += v);
    }
    out
}

fn transform(z: &[f64], tr: Transform) -> Vec<f64> {
    let mut y = vec![0.0; z.len()];
    ops::transform(Kernel::Scalar, z, tr, &mut y, None);
    y
}

/// pandas' `Series.sum()` (NaN skipped: filled with 0, then NumPy's sum).
fn nansum(v: &[f64]) -> f64 {
    np_sum(
        &v.iter()
            .map(|x| if x.is_nan() { 0.0 } else { *x })
            .collect::<Vec<_>>(),
    )
}

fn pick(v: &[f64], idx: &[usize]) -> Vec<f64> {
    idx.iter().map(|&i| v[i]).collect()
}

fn abs(v: &[f64]) -> Vec<f64> {
    v.iter().map(|x| x.abs()).collect()
}

/// NaN is written as null (pyarrow's `from_pandas`).
fn opt(v: f64) -> Option<f64> {
    (!v.is_nan()).then_some(v)
}

fn fcol(v: impl IntoIterator<Item = f64>) -> Col {
    Col::F64(v.into_iter().map(opt).collect())
}

fn psite(p: &str) -> Option<String> {
    (!p.is_empty()).then(|| p.to_string())
}

/// Discrete Fréchet distance between two polylines of (x, y) points (`curves.discrete_frechet`).
pub fn frechet(p: &[(f64, f64)], q: &[(f64, f64)]) -> f64 {
    let mut previous = vec![f64::INFINITY; q.len()];
    for (i, a) in p.iter().enumerate() {
        let mut current = vec![f64::INFINITY; q.len()];
        for (j, b) in q.iter().enumerate() {
            let (dx, dy) = (a.0 - b.0, a.1 - b.1);
            let d = (dx * dx + dy * dy).sqrt();
            current[j] = if i == 0 && j == 0 {
                d
            } else {
                let pred = [
                    previous[j],
                    if j > 0 {
                        previous[j - 1]
                    } else {
                        f64::INFINITY
                    },
                    if j > 0 { current[j - 1] } else { f64::INFINITY },
                ]
                .into_iter()
                .fold(f64::INFINITY, f64::min);
                if pred > d {
                    pred
                } else {
                    d
                }
            };
        }
        previous = current;
    }
    previous[q.len() - 1]
}

/// Indices sorted by `key` with NaN last (pandas `sort_values`; ties keep their order).
fn order(key: &[f64], descending: bool) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..key.len()).collect();
    idx.sort_by(|&a, &b| match (key[a].is_nan(), key[b].is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        _ if descending => key[b].partial_cmp(&key[a]).unwrap(),
        _ => key[a].partial_cmp(&key[b]).unwrap(),
    });
    idx
}

fn reorder(t: Table, idx: &[usize]) -> Table {
    let mut out = Table::new();
    for (name, c) in t.columns {
        let c = match c {
            Col::Str(v) => Col::Str(idx.iter().map(|&i| v[i].clone()).collect()),
            Col::I64(v) => Col::I64(idx.iter().map(|&i| v[i]).collect()),
            Col::F64(v) => Col::F64(idx.iter().map(|&i| v[i]).collect()),
            Col::Bool(v) => Col::Bool(idx.iter().map(|&i| v[i]).collect()),
            Col::Mixed(v) => Col::Mixed(idx.iter().map(|&i| v[i].clone()).collect()),
        };
        out = out.col(&name, c);
    }
    out
}

/// Every analysis table of TFOpt's bundle (`network_readout`, `_network_tables`, `curve_similarity`) and the
/// analysis warnings, from the fitted β and α, the series the model used and the Observed/Estimated rows.
#[allow(clippy::too_many_arguments)]
pub fn analyze(
    times: &[f64],
    tr: Transform,
    lower: f64,
    upper: f64,
    n_early: usize,
    n_late: usize,
    comps: &[Component],
    targets: &[Target],
) -> (Vec<(&'static str, Table)>, Vec<String>) {
    let n = times.len();
    let win = windows(n, n_early, n_late);
    let mut warnings = Vec::new();

    // per TF (Beta Values order): components, effects
    let mut tf_order: Vec<&str> = Vec::new();
    for c in comps {
        if !tf_order.contains(&c.tf.as_str()) {
            tf_order.push(&c.tf);
        }
    }
    let mut effects: Vec<(&str, Vec<f64>)> = Vec::new();
    let mut eff = (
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
    let mut comp_rows: Vec<(usize, bool, bool, f64, f64)> = Vec::new();
    for &tf in &tf_order {
        let rows: Vec<usize> = (0..comps.len()).filter(|&i| comps[i].tf == tf).collect();
        let (mut terms, mut complete, mut missing) = (Vec::new(), true, Vec::new());
        for &i in &rows {
            let c = &comps[i];
            let available = c.series.len() == n && c.series.iter().all(|v| v.is_finite());
            let required_missing = !available && c.beta != 0.0;
            complete = complete && !required_missing;
            let term: Vec<f64> = if available {
                c.series.iter().map(|v| c.beta * v).collect()
            } else if c.beta == 0.0 {
                vec![0.0; n]
            } else {
                vec![f64::NAN; n]
            };
            let finite = term.iter().all(|v| v.is_finite());
            let (s, a) = if finite {
                (auc(&term, times), auc(&abs(&term), times))
            } else {
                (f64::NAN, f64::NAN)
            };
            comp_rows.push((i, available, required_missing, s, a));
            if required_missing {
                missing.push(if c.psite.is_empty() {
                    "protein".to_string()
                } else {
                    c.psite.clone()
                });
            }
            terms.push(term);
        }
        let all: Vec<&Vec<f64>> = terms.iter().collect();
        let values = sum_rows(&all, n);
        if !complete {
            warnings.push(format!(
                "{tf}: unavailable required signals: {}",
                missing.join(", ")
            ));
        }
        let protein: Vec<&Vec<f64>> = rows
            .iter()
            .zip(&terms)
            .filter(|(&i, _)| comps[i].psite.is_empty())
            .map(|(_, t)| t)
            .collect();
        let sites: Vec<&Vec<f64>> = rows
            .iter()
            .zip(&terms)
            .filter(|(&i, _)| !comps[i].psite.is_empty())
            .map(|(_, t)| t)
            .collect();
        eff.0.push(tf.to_string());
        eff.1.push(complete);
        eff.2.push(sites.len() as i64);
        eff.3.push(missing.len() as i64);
        eff.4
            .push(protein.first().map_or(f64::NAN, |t| auc(t, times)));
        eff.5.push(if sites.is_empty() {
            0.0
        } else {
            auc(&sum_rows(&sites, n), times)
        });
        let (es, ea, ep) = if complete {
            (
                auc(&values, times),
                auc(&abs(&values), times),
                npmax(&abs(&values)),
            )
        } else {
            (f64::NAN, f64::NAN, f64::NAN)
        };
        eff.6.push(es);
        eff.7.push(ea);
        eff.8.push(ep);
        if complete {
            effects.push((tf, values));
        }
    }
    let alpha_tfs: Vec<&str> = {
        let mut v: Vec<&str> = Vec::new();
        for (tf, _) in targets.iter().flat_map(|t| &t.edges) {
            if !v.contains(&tf.as_str()) {
                v.push(tf);
            }
        }
        v
    };
    for tf in alpha_tfs.iter().filter(|tf| !tf_order.contains(tf)) {
        warnings.push(format!(
            "{tf}: no fitted beta coefficients; reconstruction unavailable"
        ));
    }
    let effect = |tf: &str| effects.iter().find(|(t, _)| *t == tf).map(|(_, v)| v);
    let at_bound: Vec<bool> = comps
        .iter()
        .map(|c| (c.beta - lower).abs() <= BOUND_TOL || (c.beta - upper).abs() <= BOUND_TOL)
        .collect();

    // per target (Observed order)
    let mut fit = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut asum = (vec![], vec![], vec![], vec![], vec![]);
    let mut dom: (Vec<String>, Vec<bool>, Vec<i64>, Vec<f64>) = (vec![], vec![], vec![], vec![]);
    let mut dom_w: Vec<(Vec<Option<String>>, Vec<f64>)> = vec![(vec![], vec![]); 4];
    // edge rows: mrna, tf, alpha, complete, signed, absolute, activating, suppressing, windows (abs, signed)
    type EdgeRow = (String, String, f64, bool, [f64; 4], Vec<(f64, f64)>);
    let mut edges: Vec<EdgeRow> = Vec::new();
    // knockout rows: mrna, tf, complete, baseline, knockout, delta, delta_peak, peak_effect
    let mut kos: Vec<(String, String, bool, [f64; 5])> = Vec::new();
    for tg in targets {
        let (obs, est) = (&tg.observed, &tg.estimated);
        let finite = obs.iter().chain(est).all(|v| v.is_finite());
        let res: Vec<f64> = obs.iter().zip(est).map(|(o, e)| o - e).collect();
        let mse = np_sum(&res.iter().map(|r| r * r).collect::<Vec<_>>()) / n as f64;
        fit.0.push(tg.mrna.clone());
        fit.1.push(finite);
        fit.2.push(if finite { mse } else { f64::NAN });
        fit.3.push(if finite { mse.sqrt() } else { f64::NAN });
        fit.4.push(if finite {
            np_sum(&abs(&res)) / n as f64
        } else {
            f64::NAN
        });
        fit.5.push(auc(obs, times));
        fit.6.push(auc(est, times));
        let alpha: Vec<f64> = tg.edges.iter().map(|e| e.1).collect();
        asum.0.push(tg.mrna.clone());
        asum.1.push(alpha.len() as i64);
        asum.2.push(np_sum(&alpha));
        asum.3
            .push(alpha.iter().filter(|a| **a == 0.0).count() as i64);
        asum.4.push(if alpha.is_empty() {
            f64::NAN
        } else {
            npmax(&alpha)
        });
        let complete = !tg.edges.is_empty()
            && tg
                .edges
                .iter()
                .all(|(tf, a)| effect(tf).is_some() || *a == 0.0);
        let b = tg.baseline;
        let contributions: Vec<Vec<f64>> = tg
            .edges
            .iter()
            .map(|(tf, a)| {
                let c: Vec<f64> = match effect(tf) {
                    Some(e) => e.iter().map(|v| a * v).collect(),
                    None if *a == 0.0 => vec![0.0; n],
                    None => vec![f64::NAN; n],
                };
                if b != 0.0 {
                    c.iter().map(|v| (1.0 - b) * v).collect()
                } else {
                    c
                }
            })
            .collect();
        let all: Vec<&Vec<f64>> = contributions.iter().collect();
        let signal = sum_rows(&all, n);
        let predicted = if complete {
            if b != 0.0 {
                transform(&signal.iter().map(|s| b + s).collect::<Vec<_>>(), tr)
            } else {
                transform(&signal, tr)
            }
        } else {
            vec![f64::NAN; n]
        };
        let est_finite = est.iter().all(|v| v.is_finite());
        let err = if complete && est_finite {
            npmax(
                &predicted
                    .iter()
                    .zip(est)
                    .map(|(p, e)| (p - e).abs())
                    .collect::<Vec<_>>(),
            )
        } else {
            f64::NAN
        };
        if complete
            && est_finite
            && !predicted
                .iter()
                .zip(est)
                .all(|(p, e)| (p - e).abs() <= 1e-6 + 1e-5 * e.abs())
        {
            warnings.push(format!(
                "{}: reconstructed prediction differs from Estimated; check raw signals, alignment and \
                 configuration.",
                tg.mrna
            ));
        }
        dom.0.push(tg.mrna.clone());
        dom.1.push(complete);
        dom.2.push(tg.edges.len() as i64);
        dom.3.push(err);
        let all_idx: Vec<usize> = (0..n).collect();
        let labelled = [
            ("overall", &all_idx),
            (win[0].0, &win[0].1),
            (win[1].0, &win[1].1),
            (win[2].0, &win[2].1),
        ];
        for (w, (_, idx)) in labelled.iter().enumerate() {
            let scores: Vec<f64> = if complete && !idx.is_empty() {
                contributions
                    .iter()
                    .map(|c| {
                        if idx.len() > 1 {
                            auc(&abs(&pick(c, idx)), &pick(times, idx))
                        } else {
                            c[idx[0]].abs()
                        }
                    })
                    .collect()
            } else {
                vec![f64::NAN; tg.edges.len()]
            };
            let total = np_sum(&scores);
            if complete && !idx.is_empty() && total > 0.0 {
                let d = (0..scores.len()).fold(0, |m, i| if scores[i] > scores[m] { i } else { m });
                dom_w[w].0.push(Some(tg.edges[d].0.clone()));
                dom_w[w].1.push(scores[d] / total);
            } else {
                dom_w[w].0.push(None);
                dom_w[w].1.push(f64::NAN);
            }
        }
        for (index, ((tf, a), c)) in tg.edges.iter().zip(&contributions).enumerate() {
            let known = c.iter().all(|v| v.is_finite());
            let k = |f: &dyn Fn(f64) -> f64| {
                if known {
                    auc(&c.iter().map(|v| f(*v)).collect::<Vec<_>>(), times)
                } else {
                    f64::NAN
                }
            };
            let stats = [
                k(&|v| v),
                k(&|v| v.abs()),
                k(&|v| v.max(0.0)),
                k(&|v| v.min(0.0)),
            ];
            let per_window = win
                .iter()
                .map(|(_, idx)| {
                    if known && !idx.is_empty() {
                        let (cw, tw) = (pick(c, idx), pick(times, idx));
                        (auc(&abs(&cw), &tw), auc(&cw, &tw))
                    } else {
                        (f64::NAN, f64::NAN)
                    }
                })
                .collect();
            edges.push((tg.mrna.clone(), tf.clone(), *a, known, stats, per_window));
            // `remove_regulator` (renormalize = False)
            let knockout = if complete {
                let others: Vec<&Vec<f64>> = contributions
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != index)
                    .map(|(_, r)| r)
                    .collect();
                let remaining = sum_rows(&others, n);
                if b != 0.0 {
                    transform(&remaining.iter().map(|r| b + r).collect::<Vec<_>>(), tr)
                } else {
                    transform(&remaining, tr)
                }
            } else {
                vec![f64::NAN; n]
            };
            let diff: Vec<f64> = predicted
                .iter()
                .zip(&knockout)
                .map(|(p, q)| p - q)
                .collect();
            kos.push((
                tg.mrna.clone(),
                tf.clone(),
                complete,
                [
                    auc(&predicted, times),
                    auc(&knockout, times),
                    auc(&diff, times),
                    npmax(&predicted) - npmax(&knockout),
                    npmax(&abs(&diff)),
                ],
            ));
        }
    }

    // regulatory load: TFs of Beta Values, then those only in Alpha Values
    let mut load_tfs = tf_order.clone();
    for tf in &alpha_tfs {
        if !load_tfs.contains(tf) {
            load_tfs.push(tf);
        }
    }
    let mut load = (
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
    let mut load_w: Vec<Vec<f64>> = vec![vec![]; 3];
    for &tf in &load_tfs {
        let routed: Vec<&EdgeRow> = edges.iter().filter(|e| e.1 == tf).collect();
        let known: Vec<&&EdgeRow> = routed.iter().filter(|e| e.3).collect();
        let complete = routed.iter().all(|e| e.3);
        let col = |f: &dyn Fn(&EdgeRow) -> f64| routed.iter().map(|e| f(e)).collect::<Vec<_>>();
        let nb: Vec<usize> = (0..comps.len()).filter(|&i| comps[i].tf == tf).collect();
        load.0.push(tf.to_string());
        load.1
            .push(routed.iter().filter(|e| e.2 > 0.0).count() as i64);
        load.2.push(known.len() as i64);
        load.3.push(complete);
        load.4.push(if complete {
            nansum(&col(&|e| e.4[1]))
        } else {
            f64::NAN
        });
        load.5
            .push(nansum(&known.iter().map(|e| e.4[1]).collect::<Vec<_>>()));
        load.6.push(if complete {
            nansum(&col(&|e| e.4[2]))
        } else {
            f64::NAN
        });
        load.7.push(if complete {
            nansum(&col(&|e| e.4[3]))
        } else {
            f64::NAN
        });
        load.8.push(if nb.is_empty() {
            f64::NAN
        } else {
            nb.iter().filter(|&&i| at_bound[i]).count() as f64 / nb.len() as f64
        });
        for (w, lw) in load_w.iter_mut().enumerate() {
            let v = col(&|e| e.5[w].0);
            // `sum(min_count=1)`: NaN without a value
            lw.push(
                if complete && !routed.is_empty() && v.iter().any(|x| !x.is_nan()) {
                    nansum(&v)
                } else {
                    f64::NAN
                },
            );
        }
    }
    let load_order = order(&load.4, true);

    // network (contribution mode): edges grouped by their TF node, nodes in insertion order
    let mut nodes: Vec<(String, &str, String)> = Vec::new();
    for e in &edges {
        for (node, kind, label) in [
            (format!("tf::{}", e.1), "TF", &e.1),
            (format!("target::{}", e.0), "mRNA", &e.0),
        ] {
            if !nodes.iter().any(|x| x.0 == node) {
                nodes.push((node, kind, label.clone()));
            }
        }
    }
    let mut net = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for (node, kind, _) in &nodes {
        if *kind != "TF" {
            continue;
        }
        for (i, e) in edges
            .iter()
            .enumerate()
            .filter(|(_, e)| format!("tf::{}", e.1) == *node)
        {
            let effect = e.4[0];
            let finite = effect.is_finite();
            net.0.push(e.1.clone());
            net.1.push(e.0.clone());
            net.2.push(e.2);
            net.3.push(opt(effect));
            net.4.push(opt(kos[i].3[2]));
            net.5.push(finite.then_some(if effect > 0.0 {
                1.0
            } else if effect < 0.0 {
                -1.0
            } else {
                0.0
            }));
            net.6.push(if finite { effect.abs() } else { e.2.abs() });
        }
    }
    let degree: Vec<i64> = nodes
        .iter()
        .map(|(node, _, _)| {
            edges
                .iter()
                .filter(|e| format!("tf::{}", e.1) == *node || format!("target::{}", e.0) == *node)
                .count() as i64
        })
        .collect();

    // curve similarity: time normalised to [0, 1]
    let x: Vec<f64> = if n > 1 {
        times
            .iter()
            .map(|t| (t - times[0]) / (times[n - 1] - times[0]))
            .collect()
    } else {
        times.iter().map(|t| t - times[0]).collect()
    };
    let fr: Vec<f64> = targets
        .iter()
        .map(|t| {
            if t.observed.iter().chain(&t.estimated).all(|v| v.is_finite()) {
                let curve = |y: &[f64]| x.iter().zip(y).map(|(a, b)| (*a, *b)).collect::<Vec<_>>();
                frechet(&curve(&t.observed), &curve(&t.estimated))
            } else {
                f64::NAN
            }
        })
        .collect();
    let rank: Vec<Option<i64>> = fr
        .iter()
        .map(|v| {
            (!v.is_nan()).then(|| 1 + fr.iter().filter(|w| !w.is_nan() && *w < v).count() as i64)
        })
        .collect();
    let rank_key: Vec<f64> = rank
        .iter()
        .map(|r| r.map_or(f64::NAN, |r| r as f64))
        .collect();
    let valid: Vec<bool> = fr.iter().map(|v| !v.is_nan()).collect();
    let curves = Table::new()
        .col("mrna", Col::str(targets.iter().map(|t| t.mrna.clone())))
        .col("valid", Col::bool(valid.clone()))
        .col("has_missing_values", Col::bool(valid.iter().map(|v| !v)))
        .col("frechet", fcol(fr.clone()))
        .col("frechet_rank", Col::I64(rank));

    let site_ids = Col::Str(comps.iter().map(|c| c.site_id.clone()).collect());
    let mut edge_table = Table::new()
        .col("mrna", Col::str(edges.iter().map(|e| e.0.clone())))
        .col("tf", Col::str(edges.iter().map(|e| e.1.clone())))
        .col("alpha", Col::f64(edges.iter().map(|e| e.2)))
        .col("complete", Col::bool(edges.iter().map(|e| e.3)));
    for (k, name) in [
        "signed_auc",
        "absolute_auc",
        "activating_auc",
        "suppressing_auc",
    ]
    .iter()
    .enumerate()
    {
        edge_table = edge_table.col(name, fcol(edges.iter().map(|e| e.4[k])));
    }
    for (w, (label, _)) in win.iter().enumerate() {
        edge_table = edge_table
            .col(
                &format!("absolute_auc_{label}"),
                fcol(edges.iter().map(|e| e.5[w].0)),
            )
            .col(
                &format!("signed_auc_{label}"),
                fcol(edges.iter().map(|e| e.5[w].1)),
            );
    }
    let mut dom_table = Table::new()
        .col("mrna", Col::str(dom.0))
        .col("complete", Col::bool(dom.1))
        .col("n_regulators", Col::i64(dom.2))
        .col("reconstruction_max_error", fcol(dom.3));
    for (w, label) in ["overall", "early", "middle", "late"].iter().enumerate() {
        dom_table = dom_table
            .col(&format!("dominant_{label}"), Col::Str(dom_w[w].0.clone()))
            .col(&format!("dominant_{label}_share"), fcol(dom_w[w].1.clone()));
    }
    let mut load_table = Table::new()
        .col("tf", Col::str(load.0))
        .col("n_targets", Col::i64(load.1))
        .col("n_complete_edges", Col::i64(load.2))
        .col("complete", Col::bool(load.3))
        .col("total_load_auc_abs", fcol(load.4))
        .col("known_load_auc_abs", fcol(load.5))
        .col("activating_auc", fcol(load.6))
        .col("suppressing_auc", fcol(load.7))
        .col("frac_beta_at_bound", fcol(load.8));
    for (w, (label, _)) in win.iter().enumerate() {
        load_table = load_table.col(&format!("absolute_auc_{label}"), fcol(load_w[w].clone()));
    }
    let tables = vec![
        (
            "regulatory_effect_summary",
            Table::new()
                .col("tf", Col::str(eff.0))
                .col("complete", Col::bool(eff.1))
                .col("n_phosphosites", Col::i64(eff.2))
                .col("n_missing_signals", Col::i64(eff.3))
                .col("protein_signed_auc", fcol(eff.4))
                .col("phosphosite_signed_auc", fcol(eff.5))
                .col("effective_signed_auc", fcol(eff.6))
                .col("effective_absolute_auc", fcol(eff.7))
                .col("effective_peak_abs", fcol(eff.8)),
        ),
        (
            "protein_phosphosite_components",
            Table::new()
                .col(
                    "tf",
                    Col::str(comp_rows.iter().map(|r| comps[r.0].tf.clone())),
                )
                .col(
                    "psite",
                    Col::Str(comp_rows.iter().map(|r| psite(&comps[r.0].psite)).collect()),
                )
                .col(
                    "component",
                    Col::str(comp_rows.iter().map(|r| {
                        if comps[r.0].psite.is_empty() {
                            "protein"
                        } else {
                            "phosphosite"
                        }
                    })),
                )
                .col("beta", Col::f64(comp_rows.iter().map(|r| comps[r.0].beta)))
                .col("has_signal", Col::bool(comp_rows.iter().map(|r| r.1)))
                .col("required_missing", Col::bool(comp_rows.iter().map(|r| r.2)))
                .col(
                    "source",
                    Col::str(comp_rows.iter().map(|r| {
                        if comps[r.0].series.is_empty() {
                            "unavailable".to_string()
                        } else {
                            comps[r.0].source.clone()
                        }
                    })),
                )
                .col("signed_auc", fcol(comp_rows.iter().map(|r| r.3)))
                .col("absolute_auc", fcol(comp_rows.iter().map(|r| r.4)))
                .col("site_id", site_ids.clone()),
        ),
        ("target_dominant_regulators", dom_table),
        ("regulatory_load", reorder(load_table, &load_order)),
        (
            "knockout_effects",
            Table::new()
                .col("mrna", Col::str(kos.iter().map(|k| k.0.clone())))
                .col("tf", Col::str(kos.iter().map(|k| k.1.clone())))
                .col("complete", Col::bool(kos.iter().map(|k| k.2)))
                .col("renormalize_alpha", Col::bool(kos.iter().map(|_| false)))
                .col("analysis", Col::str(kos.iter().map(|_| KNOCKOUT)))
                .col("baseline_auc", fcol(kos.iter().map(|k| k.3[0])))
                .col("knockout_auc", fcol(kos.iter().map(|k| k.3[1])))
                .col("delta_auc", fcol(kos.iter().map(|k| k.3[2])))
                .col("delta_peak", fcol(kos.iter().map(|k| k.3[3])))
                .col("peak_effect", fcol(kos.iter().map(|k| k.3[4]))),
        ),
        ("edge_contributions", edge_table),
        (
            "beta_bound_pressure",
            Table::new()
                .col("tf", Col::str(comps.iter().map(|c| c.tf.clone())))
                .col(
                    "psite",
                    Col::Str(comps.iter().map(|c| psite(&c.psite)).collect()),
                )
                .col("beta", Col::f64(comps.iter().map(|c| c.beta)))
                .col("at_bound", Col::bool(at_bound.clone()))
                .col(
                    "outside_bounds",
                    Col::bool(
                        comps
                            .iter()
                            .map(|c| c.beta < lower - BOUND_TOL || c.beta > upper + BOUND_TOL),
                    ),
                )
                .col("site_id", site_ids),
        ),
        (
            "alpha_summary",
            Table::new()
                .col("mrna", Col::str(asum.0))
                .col("n_regulators", Col::i64(asum.1))
                .col("alpha_sum", Col::f64(asum.2))
                .col("n_zero_alpha", Col::i64(asum.3))
                .col("alpha_max", fcol(asum.4)),
        ),
        (
            "fit_quality",
            Table::new()
                .col("mrna", Col::str(fit.0))
                .col("complete_fit_curve", Col::bool(fit.1))
                .col("mse", fcol(fit.2))
                .col("rmse", fcol(fit.3))
                .col("mae", fcol(fit.4))
                .col("observed_auc", fcol(fit.5))
                .col("estimated_auc", fcol(fit.6)),
        ),
        (
            "network_edges",
            Table::new()
                .col("tf", Col::str(net.0))
                .col("mrna", Col::str(net.1))
                .col("alpha", Col::f64(net.2))
                .col("signed_auc", Col::F64(net.3))
                .col("delta_auc", Col::F64(net.4))
                .col("sign", Col::F64(net.5))
                .col("weight", Col::f64(net.6)),
        ),
        (
            "network_nodes",
            Table::new()
                .col("node", Col::str(nodes.iter().map(|x| x.0.clone())))
                .col("kind", Col::str(nodes.iter().map(|x| x.1)))
                .col("label", Col::str(nodes.iter().map(|x| x.2.clone())))
                .col("degree", Col::i64(degree)),
        ),
        (
            "curve_similarity",
            reorder(curves, &order(&rank_key, false)),
        ),
    ];
    (tables, warnings)
}
