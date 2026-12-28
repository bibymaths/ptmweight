//! Gate harness (A0, tfopt): `dump_tfopt_inputs <study folder> [<[tfopt] settings as TOML>]` reads the study as
//! TFOpt 0.4.0 does and prints the layer as JSON (times, targets and observed rows, edges, components per TF with
//! their aligned series, entities, unresolved rows, warnings, penalty scale, record). Driven by `gates/a0_tfopt.py`.
use std::path::Path;

use ptmweight_core::config::TfoptConfig;
use ptmweight_core::inputs::tfopt::read_study;
use serde_json::json;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(folder) = args.first() else {
        eprintln!("usage: dump_tfopt_inputs <study folder> [<[tfopt] settings as TOML>]");
        std::process::exit(2);
    };
    let table: toml::Table = args
        .get(1)
        .map(|s| s.parse().expect("settings"))
        .unwrap_or_default();
    let (cfg, _) = TfoptConfig::from_toml_table(&table).expect("config");
    let condition = table.get("condition").and_then(|v| v.as_str());
    let x = match read_study(Path::new(folder), condition, &cfg) {
        Ok(x) => x,
        Err(e) => {
            println!("{}", json!({"error": e.0}));
            return;
        }
    };
    let l = &x.layer;
    let out = json!({
        "times": l.times,
        "targets": l.targets,
        "observed": l.observed,
        "edges": x.edges.iter().map(|e| json!([e.mrna, e.tf, e.network_sign])).collect::<Vec<_>>(),
        "targets_info": x.targets.iter().map(|t| json!({"mrna": t.mrna, "target_gene": t.target_gene,
            "conditional": t.conditional})).collect::<Vec<_>>(),
        "tfs": x.tfs.iter().zip(&l.components).map(|(t, comps)| json!({
            "tf": t.tf, "tf_gene": t.tf_gene, "psites": t.psites, "sources": t.sources, "site_ids": t.site_ids,
            "status": t.status, "series": comps.iter().map(|(_, s)| s).collect::<Vec<_>>()})).collect::<Vec<_>>(),
        "edges_by_index": l.edges,
        "entities": x.entities.iter().map(|e| json!([e.table, e.input, e.id, e.gene])).collect::<Vec<_>>(),
        "unresolved": x.unresolved.iter().map(|u| json!([u.table, u.input, u.status, u.reason])).collect::<Vec<_>>(),
        "excluded_edges": x.excluded_edges,
        "penalty_scale": x.penalty_scale,
        "warnings": x.warnings.iter().map(|w| json!([w.code, w.message])).collect::<Vec<_>>(),
        "record": x.record,
    });
    println!("{}", serde_json::to_string(&out).unwrap());
}
