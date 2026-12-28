//! TFOpt post-fit analyses (`tfopt.fitanalysis.regulatory.analyze`, `curves`, `networks`) on hand-checked cases.
use ptmweight_core::analysis::tfopt::{analyze, frechet, Component, Target};
use ptmweight_core::config::Transform;
use ptmweight_core::out::table::{Col, Table};

fn col<'a>(t: &'a [(&'static str, Table)], name: &str, c: &str) -> &'a Col {
    t.iter()
        .find(|(n, _)| *n == name)
        .unwrap()
        .1
        .get(c)
        .unwrap()
}
fn f(c: &Col) -> Vec<Option<f64>> {
    match c {
        Col::F64(v) => v.clone(),
        _ => panic!("not f64"),
    }
}
fn s(c: &Col) -> Vec<Option<String>> {
    match c {
        Col::Str(v) => v.clone(),
        _ => panic!("not str"),
    }
}

/// Two TFs on four times (0, 1, 2, 4); A drives g1 alone, A and B share g2.
fn case() -> (Vec<f64>, Vec<Component>, Vec<Target>) {
    let times = vec![0.0, 1.0, 2.0, 4.0];
    let comp = |tf: &str, p: &str, beta: f64, v: [f64; 4]| Component {
        tf: tf.into(),
        psite: p.into(),
        beta,
        series: v.to_vec(),
        source: if p.is_empty() {
            "input1 protein"
        } else {
            "input1 phosphosite"
        }
        .into(),
        site_id: None,
    };
    let comps = vec![
        comp("A", "", 2.0, [1.0, 1.0, 1.0, 1.0]),
        comp("A", "S_1", -1.0, [0.0, 1.0, 2.0, 2.0]),
        comp("B", "", 1.0, [1.0, 2.0, 1.0, 0.0]),
    ];
    // activity A = [2, 1, 0, 0]; B = [1, 2, 1, 0]
    let targets = vec![
        Target {
            mrna: "g1".into(),
            observed: vec![2.0, 1.0, 0.0, 1.0],
            estimated: vec![2.0, 1.0, 0.0, 0.0],
            baseline: 0.0,
            edges: vec![("A".into(), 1.0)],
        },
        Target {
            mrna: "g2".into(),
            observed: vec![1.5, 1.5, 0.5, f64::NAN],
            estimated: vec![1.5, 1.5, 0.5, 0.0],
            baseline: 0.0,
            edges: vec![("A".into(), 0.5), ("B".into(), 0.5)],
        },
    ];
    (times, comps, targets)
}

#[test]
fn activities_contributions_and_knockouts() {
    let (times, comps, targets) = case();
    let (t, warnings) = analyze(&times, Transform::Clip, -4.0, 4.0, 3, 3, &comps, &targets);
    assert!(warnings.is_empty(), "{warnings:?}");
    // effective AUC of A = trapz([2,1,0,0], [0,1,2,4]) = 1.5 + 0.5 + 0 = 2
    assert_eq!(
        f(col(&t, "regulatory_effect_summary", "effective_signed_auc")),
        [Some(2.0), Some(4.0)]
    );
    // phosphosite part of A: -[0,1,2,2] → -(0.5 + 1.5 + 4) = -6; protein part 2·4 = 8
    assert_eq!(
        f(col(
            &t,
            "regulatory_effect_summary",
            "phosphosite_signed_auc"
        ))[0],
        Some(-6.0)
    );
    assert_eq!(
        f(col(&t, "regulatory_effect_summary", "protein_signed_auc"))[0],
        Some(8.0)
    );
    // the protein row's psite is null; the site row keeps it
    assert_eq!(
        s(col(&t, "protein_phosphosite_components", "psite")),
        [None, Some("S_1".into()), None]
    );
    // g2: removing A leaves 0.5·B = [0.5, 1, 0.5, 0]: delta = trapz(0.5·A) = 1
    assert_eq!(
        f(col(&t, "knockout_effects", "delta_auc")),
        [Some(2.0), Some(1.0), Some(2.0)]
    );
    // dominance: early window (3 points) of g2: |0.5A| → 0.75 + 0.25 = 1, |0.5B| → 0.75 + 0.75 = 1.5
    assert_eq!(
        s(col(&t, "target_dominant_regulators", "dominant_early"))[1],
        Some("B".into())
    );
    assert_eq!(
        f(col(
            &t,
            "target_dominant_regulators",
            "dominant_early_share"
        ))[1],
        Some(1.5 / 2.5)
    );
    // 4 times, 3 early, 3 late: middle is empty → no dominant; late is one point (t = 4)
    assert_eq!(
        s(col(&t, "target_dominant_regulators", "dominant_middle")),
        [None, None]
    );
    assert_eq!(
        f(col(&t, "edge_contributions", "absolute_auc_late")),
        [Some(0.0); 3]
    );
    assert_eq!(
        f(col(&t, "edge_contributions", "absolute_auc_middle")),
        [None; 3]
    );
    // load is sorted by total |AUC|, largest first: A (2 + 1) before B (1.5)
    assert_eq!(
        s(col(&t, "regulatory_load", "tf")),
        [Some("A".into()), Some("B".into())]
    );
    // the NaN in g2's observed series makes its fit curve incomplete
    assert_eq!(f(col(&t, "fit_quality", "mse")), [Some(0.25), None]);
    // network: edges grouped by TF in first appearance, nodes in insertion order with degree
    assert_eq!(
        s(col(&t, "network_edges", "tf")),
        [Some("A".into()), Some("A".into()), Some("B".into())]
    );
    assert_eq!(
        s(col(&t, "network_nodes", "node")),
        [
            Some("tf::A".into()),
            Some("target::g1".into()),
            Some("target::g2".into()),
            Some("tf::B".into())
        ]
    );
    match col(&t, "network_nodes", "degree") {
        Col::I64(v) => assert_eq!(v, &[Some(2), Some(1), Some(2), Some(1)]),
        _ => panic!(),
    }
}

#[test]
fn beta_at_bounds_and_reconstruction_warning() {
    let (times, comps, mut targets) = case();
    // bounds [-1, 2 + 1e-7]: A's β (2 and -1) are at them within 1e-6, B's (1) is not
    let (t, _) = analyze(
        &times,
        Transform::Clip,
        -1.0,
        2.0 + 1e-7,
        3,
        3,
        &comps,
        &targets,
    );
    match col(&t, "beta_bound_pressure", "at_bound") {
        Col::Bool(v) => assert_eq!(v, &[Some(true), Some(true), Some(false)]),
        _ => panic!(),
    }
    targets[0].estimated[0] = 9.0;
    let (_, warnings) = analyze(&times, Transform::Clip, -4.0, 4.0, 3, 3, &comps, &targets);
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].starts_with("g1: reconstructed prediction differs from Estimated"));
}

#[test]
fn frechet_and_curve_ranks() {
    // two points each, offset by 3 in y: the leash is 3
    assert_eq!(
        frechet(&[(0.0, 0.0), (1.0, 0.0)], &[(0.0, 3.0), (1.0, 3.0)]),
        3.0
    );
    let (times, comps, targets) = case();
    let (t, _) = analyze(&times, Transform::Clip, -4.0, 4.0, 3, 3, &comps, &targets);
    // g1 differs only at the last point (by 1): Fréchet 1; g2 has a NaN: not valid, rank null, sorted last
    assert_eq!(
        s(col(&t, "curve_similarity", "mrna")),
        [Some("g1".into()), Some("g2".into())]
    );
    assert_eq!(f(col(&t, "curve_similarity", "frechet")), [Some(1.0), None]);
    match col(&t, "curve_similarity", "frechet_rank") {
        Col::I64(v) => assert_eq!(v, &[Some(1), None]),
        _ => panic!(),
    }
}
