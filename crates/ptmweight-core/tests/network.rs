//! Network exports (spec §5): SBML core, TabularQual CSVs, SBGN-AF, on an invented layer.
use ptmweight_core::config::Transform;
use ptmweight_core::out::network::{
    sbgn, sbml, sid_map, tabular_qual, Comp, Edge, Network, Reg, Target,
};

fn fixture(transform: Transform, smooth: bool) -> Network {
    let times = vec![0.0, 5.0, 10.0];
    let ts = |v: [f64; 3]| smooth.then(|| v.to_vec());
    Network {
        name: "fixture".into(),
        times,
        transform,
        regulators: vec![
            Reg {
                name: "K1".into(),
                comps: vec![
                    Comp {
                        name: "K1".into(),
                        series: vec![1.0, 1.5, 2.0],
                        beta: 1.4,
                        beta_t: ts([1.3, 1.4, 1.5]),
                    },
                    Comp {
                        name: "K1-S-5".into(),
                        series: vec![1.0, 0.5, 0.25],
                        beta: -0.4,
                        beta_t: ts([-0.3, -0.4, -0.5]),
                    },
                ],
            },
            Reg {
                name: "K2".into(),
                comps: vec![Comp {
                    name: "K2".into(),
                    series: vec![1.0, 2.0, 3.0],
                    beta: 1.0,
                    beta_t: None,
                }],
            },
            Reg {
                name: "K&3".into(),
                comps: vec![Comp {
                    name: "K&3".into(),
                    series: vec![1.0, 1.0, 1.0],
                    beta: 1.0,
                    beta_t: None,
                }],
            },
        ],
        targets: vec![Target {
            name: "T1-S-9".into(),
            b: None,
            edges: vec![
                Edge {
                    reg: 0,
                    alpha: 0.7,
                    alpha_t: ts([0.6, 0.7, 0.8]),
                    sign: Some(1),
                },
                Edge {
                    reg: 1,
                    alpha: 0.3,
                    alpha_t: ts([0.4, 0.3, 0.2]),
                    sign: Some(-1),
                },
                Edge {
                    reg: 2,
                    alpha: 0.0,
                    alpha_t: None,
                    sign: None,
                },
            ],
        }],
    }
}

#[test]
fn ids_follow_sid_and_report_changes() {
    let raw = ["P12345-S-15-phospho", "TP53", "9abc", "a b", "a_b"];
    let (ids, warnings) = sid_map("X", &raw);
    assert_eq!(
        ids,
        [
            "X_P12345_S_15_phospho",
            "X_TP53",
            "X_9abc",
            "X_a_b",
            "X_a_b_2"
        ]
    );
    let re = |s: &str| {
        let mut c = s.chars();
        c.next()
            .is_some_and(|f| f == '_' || f.is_ascii_alphabetic())
            && c.all(|x| x == '_' || x.is_ascii_alphanumeric())
    };
    assert!(ids.iter().all(|i| re(i)));
    // "a b" and "P12345-S-15-phospho" and "9abc" change their characters; "a_b" collides after "a b" (sorted order)
    assert_eq!(warnings.len(), 3, "{warnings:?}");
    assert!(warnings.iter().all(|w| w.code == "export_id_changed"));
}

#[test]
fn sbml_states_the_model() {
    let doc = sbml(&fixture(Transform::None, false)).0;
    assert!(doc.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<sbml xmlns=\"http://www.sbml.org/sbml/level3/version1/core\" level=\"3\" version=\"1\">"));
    for p in [
        "<parameter id=\"alpha_T1_S_9__K1\" name=\"T1-S-9 K1\" value=\"0.7\" constant=\"true\">",
        "<parameter id=\"alpha_T1_S_9__K_3\" name=\"T1-S-9 K&amp;3\" value=\"0\" constant=\"true\"/>",
        "<parameter id=\"beta_K1__K1_S_5\" name=\"K1 K1-S-5\" value=\"-0.4\" constant=\"true\"",
        "<parameter id=\"X_K1_S_5\" name=\"K1-S-5\" value=\"1\" constant=\"false\">",
        "<ptm:series xmlns:ptm=\"https://github.com/bibymaths/ptmweight/sbml/1\"><ptm:t time=\"0\" value=\"1\"/><ptm:t time=\"5\" value=\"0.5\"/>",
        "<ptm:edge xmlns:ptm=\"https://github.com/bibymaths/ptmweight/sbml/1\" network_sign=\"-1\"/>",
        "<assignmentRule variable=\"A_K1\">",
        "<assignmentRule variable=\"z_T1_S_9\">",
        "<assignmentRule variable=\"y_T1_S_9\">",
    ] {
        assert!(doc.contains(p), "missing {p}\n{doc}");
    }
    assert!(
        !doc.contains("beta_K2"),
        "a single component has β = 1: A = X"
    );
    let clip = sbml(&fixture(Transform::Clip, false)).0;
    assert!(clip.contains("<piecewise>"));
    let soft = sbml(&fixture(Transform::Softplus, false)).0;
    assert!(soft.contains("<ln/>") && soft.contains("<exp/>"));
}

#[test]
fn sbml_carries_smooth_weights() {
    let doc = sbml(&fixture(Transform::None, true)).0;
    assert!(doc.contains("<ptm:edge xmlns:ptm=\"https://github.com/bibymaths/ptmweight/sbml/1\" network_sign=\"1\"><ptm:t time=\"0\" value=\"0.6\"/>"), "{doc}");
    assert!(doc.contains("<ptm:weight xmlns:ptm=\"https://github.com/bibymaths/ptmweight/sbml/1\"><ptm:t time=\"0\" value=\"-0.3\"/>"), "{doc}");
    assert!(
        doc.contains("<ptm:t time=\"10\" value=\"-0.5\"/></ptm:weight>"),
        "{doc}"
    );
}

#[test]
fn tabular_qual_has_the_signed_graph() {
    let t = tabular_qual(&fixture(Transform::None, false));
    assert_eq!(
        t.species.lines().next().unwrap(),
        "Species_ID,Name,Compartment,Type,Constant,InitialLevel,MaxLevel"
    );
    assert_eq!(
        t.transitions.lines().next().unwrap(),
        "Transitions_ID,Name,Target,Level,Rule"
    );
    assert_eq!(t.interactions.lines().next().unwrap(), "Target,Source,Sign");
    let inter: Vec<&str> = t.interactions.lines().skip(1).collect();
    assert_eq!(
        inter,
        [
            "A_K1,X_K1,positive",
            "A_K1,X_K1_S_5,negative",
            "A_K2,X_K2,positive",
            "A_K_3,X_K_3,positive",
            "y_T1_S_9,A_K1,positive",
            "y_T1_S_9,A_K2,positive",
        ],
        "α = 0 edge left out"
    );
    assert!(t.transitions.contains(",y_T1_S_9,1,FALSE"));
    assert!(t.species.contains("X_K_3,\"K&3\"") || t.species.contains("X_K_3,K&3"));
}

#[test]
fn sbgn_af_map() {
    let doc = sbgn(&fixture(Transform::None, false));
    assert!(doc.contains("<sbgn xmlns=\"http://sbgn.org/libsbgn/0.3\">"));
    assert!(doc.contains(
        "version=\"http://identifiers.org/combine.specifications/sbgn.af.level-1.version-1.2\""
    ));
    assert!(doc.contains("class=\"negative influence\" source=\"X_K1_S_5\" target=\"A_K1\""));
    assert!(doc.contains("class=\"positive influence\" source=\"A_K1\" target=\"y_T1_S_9\""));
    assert!(!doc.contains("source=\"A_K_3\" target=\"y_T1_S_9\""));
    assert!(doc.contains("<label text=\"K&amp;3\"/>"));
    let glyphs = doc.matches("<glyph ").count();
    let bboxes = doc.matches("<bbox ").count();
    assert_eq!(glyphs, 8);
    assert_eq!(glyphs, bboxes);
}

#[test]
fn exports_are_deterministic_with_unique_ids() {
    let n = fixture(Transform::Softplus, true);
    assert_eq!(sbml(&n).0, sbml(&n).0);
    assert_eq!(sbgn(&n), sbgn(&n));
    let doc = sbml(&n).0;
    let mut ids: Vec<&str> = doc
        .split(" id=\"")
        .skip(1)
        .map(|s| s.split('"').next().unwrap())
        .collect();
    let n_ids = ids.len();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), n_ids, "duplicate SBML id");
}

#[test]
fn from_layer_matches_the_objective() {
    use ptmweight_core::objective::{LossKind, Objective, ObjectiveSettings};
    use ptmweight_core::problem::{Layer, LayerSpec};
    let spec = LayerSpec {
        times: vec![0.0, 1.0, 2.0, 4.0, 8.0],
        targets: vec!["t0".into(), "t1".into()],
        observed: vec![vec![1.0, 1.2, 0.9, 1.1, 1.0], vec![1.0, 0.8, 0.7, 0.9, 1.3]],
        regulators: vec!["r0".into(), "r1".into()],
        components: vec![
            vec![
                ("r0".into(), vec![1.0, 1.5, 2.0, 1.0, 0.5]),
                ("r0-s".into(), vec![1.0, 0.5, 0.2, 0.9, 1.1]),
            ],
            vec![("r1".into(), vec![1.0, 2.0, 3.0, 2.0, 1.0])],
        ],
        edges: vec![vec![0, 1], vec![1]],
        baseline_share: true,
    };
    // α (3 edges), b (2 targets), β of r0 (2)
    let theta = [0.5, 0.3, 0.6, 0.2, 0.4, 1.7, -0.7];
    for transform in [Transform::None, Transform::Clip, Transform::Softplus] {
        let settings = ObjectiveSettings {
            loss: LossKind::Kinopt(ptmweight_core::config::KinoptLoss::Base),
            transform,
            alpha_uniform: None,
            beta_uniform: None,
            derivative: None,
            alpha_prior: None,
        };
        let obj = Objective::new(Layer::new(spec.clone()).unwrap(), settings).unwrap();
        let mut ws = obj.workspace();
        let yhat = obj.prediction(&theta, &mut ws).to_vec();
        let n = Network::from_layer("x", obj.layer(), &theta, transform, None);
        assert_eq!(n.targets[0].b, Some(0.2));
        assert_eq!(n.regulators[0].comps[1].beta, -0.7);
        let tp = obj.layer().tp;
        for (k, t) in n.targets.iter().enumerate() {
            for i in 0..5 {
                let a = |j: usize| {
                    n.regulators[j]
                        .comps
                        .iter()
                        .map(|c| c.beta * c.series[i])
                        .sum::<f64>()
                };
                let z = t.b.unwrap() + t.edges.iter().map(|e| e.alpha * a(e.reg)).sum::<f64>();
                let y = match transform {
                    Transform::None => z,
                    Transform::Clip => z.max(0.0),
                    Transform::Softplus => (1.0 + z.exp()).ln(),
                };
                assert!(
                    (y - yhat[k * tp + i]).abs() <= 1e-12,
                    "{transform:?} target {k} time {i}"
                );
            }
        }
    }
}
