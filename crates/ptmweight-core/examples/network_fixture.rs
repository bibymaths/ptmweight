//! Gate A12: the exports of the invented smooth fixture (`network_fixture <dir>`), and ŷ from the network's own
//! weights at every time point (stdout, JSON), for the gate to compare with the SBML rules.
use std::path::Path;

use ptmweight_core::config::Transform;
use ptmweight_core::out::network::{sbgn, sbml, tabular_qual, Comp, Edge, Network, Reg, Target};

fn main() {
    let dir = std::env::args()
        .nth(1)
        .expect("usage: network_fixture <dir>");
    let dir = Path::new(&dir);
    let comp = |name: &str, series: [f64; 3], beta: f64, beta_t: Option<[f64; 3]>| Comp {
        name: name.into(),
        series: series.to_vec(),
        beta,
        beta_t: beta_t.map(|v| v.to_vec()),
    };
    let edge = |reg, alpha, alpha_t: [f64; 3], sign| Edge {
        reg,
        alpha,
        alpha_t: Some(alpha_t.to_vec()),
        sign,
    };
    let mut out = serde_json::Map::new();
    for transform in [Transform::None, Transform::Clip, Transform::Softplus] {
        let n = Network {
            name: "fixture smooth".into(),
            times: vec![0.0, 5.0, 10.0],
            transform,
            regulators: vec![
                Reg {
                    name: "K1".into(),
                    comps: vec![
                        comp("K1", [1.0, 1.5, 2.0], 1.4, Some([1.3, 1.4, 1.5])),
                        comp("K1 S_5", [1.0, 0.5, -2.5], -0.4, Some([-0.3, -0.4, -0.5])),
                    ],
                },
                Reg {
                    name: "K2".into(),
                    comps: vec![comp("K2", [1.0, -2.0, 3.0], 1.0, None)],
                },
            ],
            targets: vec![Target {
                name: "T1-S-9".into(),
                b: Some(0.1),
                edges: vec![
                    edge(0, 0.6, [0.5, 0.6, 0.7], Some(1)),
                    edge(1, 0.3, [0.4, 0.3, 0.2], Some(-1)),
                ],
            }],
        };
        let d = dir.join(format!("{transform:?}").to_lowercase());
        std::fs::create_dir_all(d.join("qual")).unwrap();
        std::fs::write(d.join("network.sbml"), sbml(&n).0).unwrap();
        std::fs::write(d.join("network.sbgn"), sbgn(&n)).unwrap();
        let q = tabular_qual(&n);
        for (f, t) in [
            ("Species", &q.species),
            ("Transitions", &q.transitions),
            ("Interactions", &q.interactions),
        ] {
            std::fs::write(d.join("qual").join(format!("{f}.csv")), t).unwrap();
        }
        // ŷ with the static weights, as the SBML rules state them
        let yhat: Vec<Vec<f64>> = n
            .targets
            .iter()
            .map(|t| {
                (0..3)
                    .map(|i| {
                        let a = |j: usize| {
                            n.regulators[j]
                                .comps
                                .iter()
                                .map(|c| c.beta * c.series[i])
                                .sum::<f64>()
                        };
                        let z = t.b.unwrap_or(0.0)
                            + t.edges.iter().map(|e| e.alpha * a(e.reg)).sum::<f64>();
                        match transform {
                            Transform::None => z,
                            Transform::Clip => z.max(0.0),
                            Transform::Softplus => (1.0 + z.exp()).ln(),
                        }
                    })
                    .collect()
            })
            .collect();
        out.insert(
            format!("{transform:?}").to_lowercase(),
            serde_json::json!(yhat),
        );
    }
    println!("{}", serde_json::Value::Object(out));
}
