//! Gates A1 and A3: `objective_eval <kinopt|tfopt> <study folder> [<settings as TOML>]`.
//!
//! Reads `{"points": [[θ…], …], "solve": bool}` on stdin (θ in ptmweight's layout); prints the layer's layout, F at
//! each point, and with `solve` the static fit (every start, the selected one and its prediction).
use std::io::Read;
use std::path::Path;

use ptmweight_core::config::{KinoptConfig, TfoptConfig};
use ptmweight_core::inputs::{kinopt, tfopt};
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
    let fit: StaticFit = match preset {
        "kinopt" => {
            let (cfg, _) = KinoptConfig::from_toml_table(&table).unwrap_or_else(|e| fail(e));
            let i = kinopt::read_study(folder, None, &cfg).unwrap_or_else(|e| fail(e));
            kinopt_fit(&cfg, i.layer, i.alpha_prior.as_deref()).unwrap_or_else(|e| fail(e))
        }
        "tfopt" => {
            let (cfg, _) = TfoptConfig::from_toml_table(&table).unwrap_or_else(|e| fail(e));
            let condition = table.get("condition").and_then(|v| v.as_str());
            let i = tfopt::read_study(folder, condition, &cfg).unwrap_or_else(|e| fail(e.0));
            tfopt_fit(&cfg, i.layer).unwrap_or_else(|e| fail(e))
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
        out["solve"] = json!({
            "starts": sol.outcomes.iter().map(row).collect::<Vec<_>>(),
            "polish": sol.polish.as_ref().map(row),
            "selected": row(best), "x": best.x, "prediction": pred,
            "warning": sol.warning.as_ref().map(|w| w.message.clone()),
        });
    }
    println!("{}", serde_json::to_string(&out).unwrap());
}
