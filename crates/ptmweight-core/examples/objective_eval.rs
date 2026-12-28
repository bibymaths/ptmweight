//! Gates A1 and A3: `objective_eval <kinopt|tfopt> <study folder> [<settings as TOML>]`.
//!
//! Reads `{"points": [[θ…], …], "solve": bool}` on stdin (θ in ptmweight's layout); prints the layer's layout, F at
//! each point, and with `solve` the static fit (every start, the selected one and its prediction).
use std::io::Read;
use std::path::Path;

use ptmweight_core::config::{KinoptConfig, TfoptConfig, Transform};
use ptmweight_core::inputs::{kinopt, tfopt};
use ptmweight_core::out::network::{sbgn, sbml, tabular_qual, Network};
use ptmweight_core::presets::{kinopt_fit, tfopt_fit, StaticFit};
use ptmweight_core::solve::solve_static;
use serde_json::{json, Value};

fn fail(msg: impl std::fmt::Display) -> ! {
    println!("{}", json!({"error": msg.to_string()}));
    std::process::exit(0)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (preset, folder) = (args[0].as_str(), Path::new(&args[1]));
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let req: Value = serde_json::from_str(&input).unwrap();
    let mut table: toml::Table = match preset {
        "kinopt" => kinopt::study_settings(folder)
            .unwrap_or_else(|e| fail(e))
            .unwrap_or_default(),
        _ => toml::Table::new(),
    };
    if let Some(s) = args.get(2) {
        table.extend(s.parse::<toml::Table>().expect("settings"));
    }
    // the network sign of every layer edge, by (target, regulator)
    let (fit, transform, signs): (StaticFit, Transform, Vec<i64>) = match preset {
        "kinopt" => {
            let (cfg, _) = KinoptConfig::from_toml_table(&table).unwrap_or_else(|e| fail(e));
            let i = kinopt::read_study(folder, None, &cfg).unwrap_or_else(|e| fail(e));
            let fit =
                kinopt_fit(&cfg, i.layer, i.alpha_prior.as_deref()).unwrap_or_else(|e| fail(e));
            let n = fit.objective.layer().edge_reg.len();
            (fit, cfg.prediction_transform, vec![1; n])
        }
        "tfopt" => {
            let (cfg, _) = TfoptConfig::from_toml_table(&table).unwrap_or_else(|e| fail(e));
            let condition = table.get("condition").and_then(|v| v.as_str());
            let i = tfopt::read_study(folder, condition, &cfg).unwrap_or_else(|e| fail(e.0));
            let sign: std::collections::HashMap<(String, String), i64> = i
                .edges
                .iter()
                .map(|e| ((e.mrna.clone(), e.tf.clone()), e.network_sign))
                .collect();
            let fit = tfopt_fit(&cfg, i.layer).unwrap_or_else(|e| fail(e));
            let l = fit.objective.layer();
            let signs = (0..l.n_targets())
                .flat_map(|k| (l.edge_ptr[k]..l.edge_ptr[k + 1]).map(move |e| (k, e)))
                .map(|(k, e)| sign[&(l.targets[k].clone(), l.regulators[l.edge_reg[e]].clone())])
                .collect();
            (fit, cfg.prediction_transform, signs)
        }
        _ => fail("preset must be kinopt or tfopt"),
    };
    let obj = &fit.objective;
    let l = obj.layer();
    let mut ws = obj.workspace();
    let f: Vec<f64> = req["points"]
        .as_array()
        .map(|p| {
            p.iter()
                .map(|th| {
                    let th: Vec<f64> = serde_json::from_value(th.clone()).unwrap();
                    obj.value(&th, &mut ws)
                })
                .collect()
        })
        .unwrap_or_default();
    let layout = json!({
        "targets": l.targets, "regulators": l.regulators,
        "edges": (0..l.n_targets()).map(|k| l.edge_reg[l.edge_ptr[k]..l.edge_ptr[k + 1]].to_vec()).collect::<Vec<_>>(),
        "components": (0..l.regulators.len()).map(|j| l.comp_ptr[j + 1] - l.comp_ptr[j]).collect::<Vec<_>>(),
        "baseline_share": l.baseline_share, "n_params": l.n_params(), "t": l.t,
    });
    let mut out = json!({"layout": layout, "F": f, "kernel": obj.kernel().as_str()});
    if req["solve"].as_bool().unwrap_or(false) {
        let sol = solve_static(obj, &fit.geometry, fit.starts.clone(), &fit.rule);
        let best = sol.selected();
        let yhat = obj.prediction(&best.x, &mut ws);
        let pred: Vec<Vec<f64>> = (0..l.n_targets())
            .map(|k| yhat[k * l.tp..k * l.tp + l.t].to_vec())
            .collect();
        let row = |o: &ptmweight_core::solve::StartOutcome| {
            json!({
            "start_id": o.start_id, "fun": o.fun, "success": o.success, "accepted": o.accepted,
            "max_residual": o.max_residual, "kkt_passed": o.kkt.passed, "kkt_stationarity": o.kkt.stationarity,
            "message": o.message, "nit": o.nit})
        };
        if let Some(dir) = req["export"].as_str() {
            let net = Network::from_layer(preset, l, &best.x, transform, Some(&signs));
            let dir = Path::new(dir);
            std::fs::create_dir_all(dir.join("qual")).unwrap();
            let (doc, warnings) = sbml(&net);
            std::fs::write(dir.join("network.sbml"), doc).unwrap();
            std::fs::write(dir.join("network.sbgn"), sbgn(&net)).unwrap();
            let q = tabular_qual(&net);
            for (f, t) in [
                ("Species", &q.species),
                ("Transitions", &q.transitions),
                ("Interactions", &q.interactions),
            ] {
                std::fs::write(dir.join("qual").join(format!("{f}.csv")), t).unwrap();
            }
            out["export_warnings"] = json!(warnings.iter().map(|w| &w.message).collect::<Vec<_>>());
        }
        out["solve"] = json!({
            "starts": sol.outcomes.iter().map(row).collect::<Vec<_>>(),
            "polish": sol.polish.as_ref().map(row),
            "selected": row(best), "x": best.x, "prediction": pred,
            "warning": sol.warning.as_ref().map(|w| w.message.clone()),
        });
    }
    println!("{}", serde_json::to_string(&out).unwrap());
}
