//! KinOpt's post-fit analyses (`kinopt.analysis`, task 7a) on small invented runs whose values are checked by hand.
//! Values against KinOpt itself on whole runs: `gates/analysis_kinopt.py`.
use ptmweight_core::analysis::kinopt::{analysis_tables, frechet_distance, Run};
use ptmweight_core::out::table::{Col, Table};

fn s(v: &[&str]) -> Col {
    Col::Str(
        v.iter()
            .map(|x| (!x.is_empty()).then(|| x.to_string()))
            .collect(),
    )
}

/// A sheet of id columns and one column per time.
fn curves(ids: (&str, &str), rows: &[(&str, &str, Vec<f64>)], times: &[f64]) -> Table {
    let mut t = Table::new()
        .col(ids.0, s(&rows.iter().map(|r| r.0).collect::<Vec<_>>()))
        .col(ids.1, s(&rows.iter().map(|r| r.1).collect::<Vec<_>>()));
    for (i, tt) in times.iter().enumerate() {
        t = t.col(
            &format!("{tt}"),
            Col::F64(
                rows.iter()
                    .map(|r| Some(r.2[i]).filter(|v| !v.is_nan()))
                    .collect(),
            ),
        );
    }
    t
}

struct Case {
    alpha: Table,
    beta: Table,
    observed: Table,
    estimated: Table,
    series: Vec<Option<Vec<f64>>>,
    times: Vec<f64>,
    bounds: (f64, f64),
}

impl Case {
    fn tables(&self) -> Vec<(&'static str, Table)> {
        analysis_tables(&Run {
            alpha: &self.alpha,
            beta: &self.beta,
            observed: &self.observed,
            estimated: &self.estimated,
            series: &self.series,
            times: &self.times,
            bounds: self.bounds,
            control_protein: None,
        })
        .unwrap()
    }
}

fn get<'a>(t: &'a [(&str, Table)], name: &str) -> &'a Table {
    &t.iter().find(|(n, _)| *n == name).unwrap().1
}
fn f(t: &Table, c: &str) -> Vec<Option<f64>> {
    match t.get(c) {
        Some(Col::F64(v)) => v.clone(),
        x => panic!("{c}: {x:?}"),
    }
}
fn txt(t: &Table, c: &str) -> Vec<Option<String>> {
    match t.get(c) {
        Some(Col::Str(v)) => v.clone(),
        x => panic!("{c}: {x:?}"),
    }
}
fn int(t: &Table, c: &str) -> Vec<Option<i64>> {
    match t.get(c) {
        Some(Col::I64(v)) => v.clone(),
        x => panic!("{c}: {x:?}"),
    }
}
fn b(t: &Table, c: &str) -> Vec<Option<bool>> {
    match t.get(c) {
        Some(Col::Bool(v)) => v.clone(),
        x => panic!("{c}: {x:?}"),
    }
}
fn close(a: Option<f64>, want: f64) {
    let a = a.unwrap();
    assert!(
        (a - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{a} vs {want}"
    );
}

/// Times 0, 10, 30 (normalized: 0, 1/3, 1). K1 = 0.5 protein + 0.5 S_5 = (1, 1.5, 2.5); K2 = (1, 0.5, 0.25);
/// K3 has no series; K5 = K2. Targets: T1 S_1 (K1 0.75, K2 0.25), T2 Y_2 (K2), T3 S_3 (K3 0.5, K2 0.5),
/// T4 S_4 (K2 0.5, K5 0.5).
fn small() -> Case {
    let times = vec![0.0, 10.0, 30.0];
    let alpha = Table::new()
        .col("Gene", s(&["T1", "T1", "T2", "T3", "T3", "T4", "T4"]))
        .col(
            "Psite",
            s(&["S_1", "S_1", "Y_2", "S_3", "S_3", "S_4", "S_4"]),
        )
        .col("Kinase", s(&["K1", "K2", "K2", "K3", "K2", "K2", "K5"]))
        .col("Alpha", Col::f64([0.75, 0.25, 1.0, 0.5, 0.5, 0.5, 0.5]));
    let beta = Table::new()
        .col("Kinase", s(&["K1", "K1", "K2", "K3", "K5"]))
        .col("Psite", s(&["", "S_5", "", "", ""]))
        .col("Beta", Col::f64([0.5, 0.5, 1.0, 1.0, 1.0]));
    let series = vec![
        Some(vec![1.0, 2.0, 4.0]),
        Some(vec![1.0, 1.0, 1.0]),
        Some(vec![1.0, 0.5, 0.25]),
        None,
        Some(vec![1.0, 0.5, 0.25]),
    ];
    let obs = [
        ("T1", "S_1", vec![1.0, 1.0, 2.0]),
        ("T2", "Y_2", vec![1.0, 0.5, 0.25]),
        ("T3", "S_3", vec![1.0, f64::NAN, 1.0]),
        ("T4", "S_4", vec![2.0, 1.5, 1.25]),
    ];
    let est = [
        ("T1", "S_1", vec![1.0, 1.0, 2.0]),
        ("T2", "Y_2", vec![1.0, 0.5, 0.25]),
        ("T3", "S_3", vec![1.0, 0.5, 0.25]),
        ("T4", "S_4", vec![1.0, 0.5, 0.25]),
    ];
    Case {
        alpha,
        beta,
        observed: curves(("GeneID", "Psite"), &obs, &times),
        estimated: curves(("Gene", "Psite"), &est, &times),
        series,
        times,
        bounds: (0.5, 1.5),
    }
}

#[test]
fn every_table_in_order() {
    let t = small().tables();
    let names: Vec<&str> = t.iter().map(|(n, _)| *n).collect();
    assert_eq!(
        names,
        [
            "kinase_activity",
            "kinase_activity_summary",
            "kinase_site_detail",
            "contributions",
            "knockouts",
            "knockout_matrix",
            "target_dominance",
            "target_fragility",
            "observed_vs_reconstructed",
            "edge_load",
            "kinase_load",
            "bound_pressure",
            "network_edges",
            "network_nodes",
            "control_dag",
            "curve_similarity",
        ]
    );
    assert_eq!(get(&t, "control_dag").rows(), 0, "no control protein");
}

#[test]
fn activity_and_auc_over_normalized_time() {
    let t = small().tables();
    let ka = get(&t, "kinase_activity");
    let act = f(ka, "activity");
    assert_eq!(&act[..3], &[Some(1.0), Some(1.5), Some(2.5)]);
    assert_eq!(&act[6..9], &[None, None, None], "K3 has no series");
    let s = get(&t, "kinase_activity_summary");
    // sorted by AUC(|a|): K1 1.75, then K2 = K5 0.5 (ties in Beta order), then K3 (NaN)
    assert_eq!(
        txt(s, "kinase"),
        ["K1", "K2", "K5", "K3"].map(|x| Some(x.to_string()))
    );
    // AUC over t / (30 + 1e-12): (1/3)(1 + 1.5)/2 + (2/3)(1.5 + 2.5)/2
    close(f(s, "latent_auc_abs")[0], 1.75);
    close(f(s, "latent_peak_abs")[0], 2.5);
    // importance |β| AUC(|X|): protein row 0.5 · 2.5 = 1.25 beats S_5 0.5 · 1 = 0.5
    assert_eq!(txt(s, "top_kinase_site")[0], None);
    close(f(s, "top_kinase_site_share")[0], 1.25 / 1.75);
    assert_eq!(int(s, "n_sites_missing")[3], Some(1));
    let d = get(&t, "kinase_site_detail");
    assert_eq!(txt(d, "psite")[..2], [None, Some("S_5".to_string())]);
    close(f(d, "importance")[0], 1.25);
    assert_eq!(b(d, "has_timeseries")[3], Some(false));
    assert_eq!(f(d, "importance")[3], None);
}

#[test]
fn knockout_renormalizes_the_other_kinases() {
    let t = small().tables();
    let ko = get(&t, "knockouts");
    let (p, k) = (txt(ko, "protein"), txt(ko, "kinase"));
    let row = |pp: &str, kk: &str| {
        (0..p.len())
            .find(|&i| p[i].as_deref() == Some(pp) && k[i].as_deref() == Some(kk))
            .unwrap()
    };
    // T1: 0.75 a1 + 0.25 a2 = (1, 1.25, 1.9375), AUC 1.4375; without K1 the rest renormalizes to a2 (AUC 0.5),
    // without K2 to a1 (AUC 1.75)
    let (i1, i2) = (row("T1", "K1"), row("T1", "K2"));
    close(f(ko, "baseline_auc_abs")[i1], 1.4375);
    close(f(ko, "delta_auc_abs")[i1], 0.9375);
    close(f(ko, "delta_auc_abs")[i2], -0.3125);
    close(f(ko, "delta_auc")[i2], 0.3125);
    assert_eq!(f(ko, "ko_rank_site")[i1], Some(1.0));
    assert_eq!(f(ko, "ko_rank_site")[i2], Some(2.0));
    assert!(i1 < i2, "sorted by rank within the site");
    // T2's only kinase: nothing left to renormalize, the curve is 0
    let j = row("T2", "K2");
    assert_eq!(f(ko, "knockout_auc_abs")[j], Some(0.0));
    close(f(ko, "delta_auc_abs")[j], 0.5);
    // T3: K3 has no activity and weighs 0; knocking it out renormalizes K2 to 1
    close(f(ko, "baseline_auc_abs")[row("T3", "K3")], 0.25);
    close(f(ko, "knockout_auc_abs")[row("T3", "K3")], 0.5);
}

#[test]
fn ranks_with_ties_and_nan() {
    let t = small().tables();
    let el = get(&t, "edge_load");
    // T3: K3 has no activity (NaN load, NaN rank); T4: K2 and K5 carry the same load and share rank 1
    assert_eq!(f(el, "edge_load_auc_abs")[3], None);
    assert_eq!(f(el, "rank_in_target")[3], None);
    assert_eq!(f(el, "rank_in_target")[4], Some(1.0));
    assert_eq!(f(el, "rank_in_target")[5..7], [Some(1.0), Some(1.0)]);
    close(f(el, "edge_load_auc_abs")[5], 0.25);
    // curve_similarity: T1, T2 identical curves (0), T3 has a NaN, T4 is off by 1 at every time
    let cs = get(&t, "curve_similarity");
    assert_eq!(f(cs, "frechet"), [Some(0.0), Some(0.0), None, Some(1.0)]);
    assert_eq!(
        b(cs, "has_nan"),
        [Some(false), Some(false), Some(true), Some(false)]
    );
    assert_eq!(
        int(cs, "frechet_rank"),
        [Some(1), Some(1), Some(4), Some(3)]
    );
    // quantiles of (0, 0, 1): q50 0, q90 0.8, q99 0.98
    assert_eq!(
        txt(cs, "frechet_bucket"),
        [
            Some("best_half".to_string()),
            Some("best_half".to_string()),
            None,
            Some("worst_1pct".to_string())
        ]
    );
}

#[test]
fn bound_pressure_at_the_bounds() {
    let mut c = small();
    // bounds (0.5, 1.5): K1's two β = 0.5 are at the lower bound; one within 1e-9 of the upper bound counts too
    c.beta
        .set("Beta", Col::f64([0.5, 0.5, 1.0, 1.5 - 5e-10, 1.0]));
    let t = c.tables();
    let bp = get(&t, "bound_pressure");
    assert_eq!(
        txt(bp, "kinase"),
        ["K1", "K2", "K3", "K5"].map(|x| Some(x.to_string()))
    );
    assert_eq!(
        int(bp, "n_beta_at_lower"),
        [Some(2), Some(0), Some(0), Some(0)]
    );
    assert_eq!(
        int(bp, "n_beta_at_upper"),
        [Some(0), Some(0), Some(1), Some(0)]
    );
    assert_eq!(
        f(bp, "frac_beta_at_bound"),
        [Some(1.0), Some(0.0), Some(1.0), Some(0.0)]
    );
    let d = get(&t, "kinase_site_detail");
    assert_eq!(b(d, "beta_at_bound")[0], Some(true));
}

#[test]
fn dominance_per_time_window() {
    // 9 times: early = 0..4, late = 5..9, mid = 4; K1 dominates early, K2 late, they are equal at the mid point
    let times: Vec<f64> = (0..9).map(|i| i as f64).collect();
    let k1 = vec![4.0, 4.0, 4.0, 4.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let k2 = vec![0.0, 0.0, 0.0, 0.0, 1.0, 4.0, 4.0, 4.0, 4.0];
    let row = |y: Vec<f64>| vec![("T", "S_1", y)];
    let c = Case {
        alpha: Table::new()
            .col("Gene", s(&["T", "T"]))
            .col("Psite", s(&["S_1", "S_1"]))
            .col("Kinase", s(&["K1", "K2"]))
            .col("Alpha", Col::f64([0.5, 0.5])),
        beta: Table::new()
            .col("Kinase", s(&["K1", "K2"]))
            .col("Psite", s(&["", ""]))
            .col("Beta", Col::f64([1.0, 1.0])),
        observed: curves(("GeneID", "Psite"), &row(vec![2.0; 9]), &times),
        estimated: curves(("Gene", "Psite"), &row(vec![2.0; 9]), &times),
        series: vec![Some(k1), Some(k2)],
        times,
        bounds: (-4.0, 4.0),
    };
    let t = c.tables();
    let d = get(&t, "target_dominance");
    assert_eq!(
        txt(d, "window"),
        ["overall", "early", "mid", "late"].map(|x| Some(x.to_string()))
    );
    // overall a tie (8.5 each): the first kinase; early K1 with all of the share, mid a tie, late K2
    assert_eq!(
        txt(d, "dominant_kinase"),
        ["K1", "K1", "K1", "K2"].map(|x| Some(x.to_string()))
    );
    let share = f(d, "share");
    close(share[0], 0.5);
    close(share[1], 1.0);
    close(share[2], 0.5);
    close(share[3], 1.0);
}

#[test]
fn frechet_of_known_curves() {
    let p = [(0.0, 0.0), (1.0, 0.0)];
    let q = [(0.0, 1.0), (1.0, 1.0)];
    assert_eq!(frechet_distance(&p, &q), 1.0);
    // the peak of p is √2 from both ends of q
    let p = [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)];
    let q = [(0.0, 0.0), (2.0, 0.0)];
    assert_eq!(frechet_distance(&p, &q), 2f64.sqrt());
    assert_eq!(frechet_distance(&p, &p), 0.0);
    assert!(frechet_distance(&[(0.0, f64::NAN)], &q).is_nan());
}
