//! Gate A0 (kinopt): print the inputs ptmweight reads as JSON.
//!
//! `dump_kinopt_inputs <study folder> [--condition C]` reads a study (settings from its kinopt.toml, if any);
//! `dump_kinopt_inputs --files <config.toml>` reads the separate files of its `[kinopt]` table, relative to
//! `[paths] data_dir` (default `data`) as KinOpt's `load_config` does.
use std::path::{Path, PathBuf};

use ptmweight_core::config::KinoptConfig;
use ptmweight_core::inputs::kinopt::{read_files, read_study, study_settings, KinoptInputs};
use serde_json::{json, Value};

fn num(x: f64) -> Value {
    // NaN has no JSON number; the gate reads null as NaN
    if x.is_finite() {
        json!(x)
    } else {
        Value::Null
    }
}

fn dump(i: &KinoptInputs) -> Value {
    let l = &i.layer;
    json!({
        "times": l.times,
        "targets": l.targets,
        "sites": i.sites.iter().map(|s| json!({"GeneID": s.gene_id, "Psite": s.psite, "Site ID": s.site_id,
            "Gene Symbol": s.gene_symbol, "Conditional": s.conditional})).collect::<Vec<_>>(),
        "observed": l.observed,
        "edges": l.edges.iter().zip(&i.sites).flat_map(|(ks, s)| ks.iter().map(move |k| (s.clone(), *k)))
            .map(|(s, k)| json!([s.gene_id, s.psite, l.regulators[k]])).collect::<Vec<_>>(),
        "kinases": i.kinases.iter().map(|k| json!({"Kinase": k.id, "Psite": k.components, "Status": k.status.as_str(),
            "Kinase Symbol": k.symbol})).collect::<Vec<_>>(),
        "components": l.components.iter().map(|c| c.iter().map(|(_, v)| v.clone()).collect::<Vec<_>>())
            .collect::<Vec<_>>(),
        "dropped_edges": i.dropped_edges.iter().map(|d| json!({"Kinase": d.edge.kinase, "Gene": d.edge.protein,
            "Psite": d.edge.psite, "Kinase Has Data": d.edge.kinase_has_data, "Site Fitted": d.edge.site_fitted,
            "Remaining Kinases": d.edge.remaining_kinases, "Site ID": d.site_id, "Gene Symbol": d.gene_symbol,
            "Kinase Symbol": d.kinase_symbol})).collect::<Vec<_>>(),
        "excluded_edges": i.excluded_edges.iter().map(|e| json!({"source_id": e.source_id, "target_id": e.target_id,
            "sign": e.sign, "source_db": e.source_db, "reason": e.reason})).collect::<Vec<_>>(),
        "alpha_prior": i.alpha_prior.as_ref().map(|m| m.iter().map(|x| num(*x)).collect::<Vec<_>>()),
        "control_protein": i.control_protein,
        "baseline_share": l.baseline_share,
        "warnings": i.warnings.iter().map(|w| json!({"code": w.code, "message": w.message})).collect::<Vec<_>>(),
        "record": i.record,
    })
}

fn fail(msg: impl std::fmt::Display) -> ! {
    println!("{}", json!({"error": msg.to_string()}));
    std::process::exit(0)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
    };
    let out = if let Some(cfg_path) = flag("--files") {
        let path = PathBuf::from(&cfg_path);
        let raw: toml::Table = std::fs::read_to_string(&path).unwrap().parse().unwrap();
        let mut kin = raw
            .get("kinopt")
            .and_then(|v| v.as_table())
            .cloned()
            .unwrap_or_default();
        if let Some(toml::Value::Table(modes)) = kin.remove("modes") {
            if let Some(toml::Value::Table(local)) = modes.get("local") {
                kin.extend(local.clone());
            }
        }
        let data_dir = raw
            .get("paths")
            .and_then(|p| p.get("data_dir"))
            .and_then(|d| d.as_str())
            .unwrap_or("data")
            .to_string();
        let base = path.parent().unwrap_or(Path::new(".")).join(data_dir);
        let (cfg, _) = KinoptConfig::from_toml_table(&kin).unwrap_or_else(|e| fail(e));
        read_files(&cfg, &base)
    } else {
        let folder = PathBuf::from(&args[0]);
        let table = study_settings(&folder)
            .unwrap_or_else(|e| fail(e))
            .unwrap_or_default();
        let (cfg, _) = KinoptConfig::from_toml_table(&table).unwrap_or_else(|e| fail(e));
        read_study(&folder, flag("--condition").as_deref(), &cfg)
    };
    match out {
        Ok(i) => println!("{}", dump(&i)),
        Err(e) => fail(e),
    }
}
