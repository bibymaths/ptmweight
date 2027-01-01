//! The invented example projects of `kinopt example` (KinOpt 0.14.0 `kinopt/examples/__init__.py`) and
//! `tfopt example` (TFOpt 0.4.0 `tfopt/examples/__init__.py`): the same genes, accessions, times, networks and
//! settings, and the same values. Their values come from `np.random.default_rng(7).uniform(0.5, 2.0)`, so NumPy's
//! `SeedSequence` and `PCG64` are reproduced here (NumPy 2.x `bit_generator.pyx`, `pcg64.h`); gate A13 compares
//! the files with Python's.
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::inputs::kinopt::{site_id, text::py_json_dumps_indent};
use crate::out::table::{workbook, Col, Table, TableSpec};

// ------------------------------------------------------------------------------------------- NumPy's generator

const INIT_A: u32 = 0x43b0d7e5;
const MULT_A: u32 = 0x931e8875;
const INIT_B: u32 = 0x8b51f9dd;
const MULT_B: u32 = 0x58f38ded;
const MIX_MULT_L: u32 = 0xca01f9dd;
const MIX_MULT_R: u32 = 0x4973f715;
const XSHIFT: u32 = 16;
const POOL_SIZE: usize = 4;

/// NumPy's `SeedSequence(entropy)` for an entropy below 2³², without a spawn key.
pub struct SeedSequence {
    pool: [u32; POOL_SIZE],
}

fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut v = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hash_const);
    v ^ (v >> XSHIFT)
}

fn mix(x: u32, y: u32) -> u32 {
    let r = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^ (r >> XSHIFT)
}

impl SeedSequence {
    /// The sequence of `entropy`.
    pub fn new(entropy: u32) -> SeedSequence {
        let entropy = [entropy];
        let mut pool = [0u32; POOL_SIZE];
        let mut h = INIT_A;
        for (i, slot) in pool.iter_mut().enumerate() {
            *slot = hashmix(entropy.get(i).copied().unwrap_or(0), &mut h);
        }
        for src in 0..POOL_SIZE {
            for dst in 0..POOL_SIZE {
                if src != dst {
                    pool[dst] = mix(pool[dst], hashmix(pool[src], &mut h));
                }
            }
        }
        SeedSequence { pool }
    }

    /// `generate_state(n, np.uint64)`.
    pub fn generate_u64(&self, n: usize) -> Vec<u64> {
        let mut h = INIT_B;
        let words: Vec<u32> = (0..2 * n)
            .map(|i| {
                let mut v = self.pool[i % POOL_SIZE] ^ h;
                h = h.wrapping_mul(MULT_B);
                v = v.wrapping_mul(h);
                v ^ (v >> XSHIFT)
            })
            .collect();
        words
            .chunks(2)
            .map(|w| w[0] as u64 | (w[1] as u64) << 32)
            .collect()
    }
}

const PCG_MULT: u128 = 0x2360ed051fc65da44385df649fccf645;

/// NumPy's `PCG64` (XSL-RR 128/64).
pub struct Pcg64 {
    state: u128,
    inc: u128,
}

impl Pcg64 {
    /// `np.random.default_rng(seed)`.
    pub fn default_rng(seed: u32) -> Pcg64 {
        let v = SeedSequence::new(seed).generate_u64(4);
        let s = (v[0] as u128) << 64 | v[1] as u128;
        let i = (v[2] as u128) << 64 | v[3] as u128;
        let mut g = Pcg64 {
            state: 0,
            inc: (i << 1) | 1,
        };
        g.step();
        g.state = g.state.wrapping_add(s);
        g.step();
        g
    }
    /// The 128-bit state.
    pub fn state(&self) -> u128 {
        self.state
    }
    /// The 128-bit increment.
    pub fn inc(&self) -> u128 {
        self.inc
    }
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }
    /// The next 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        ((s >> 64) as u64 ^ s as u64).rotate_right((s >> 122) as u32)
    }
    /// `random()`: 53 bits in [0, 1).
    pub fn next_double(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
    /// `uniform(low, high)`: `low + (high − low) · random()`.
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        let range = high - low;
        low + range * self.next_double()
    }
    fn uniforms(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.uniform(0.5, 2.0)).collect()
    }
}

// ------------------------------------------------------------------------------------------------- shared

fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn write(path: &Path, bytes: impl AsRef<[u8]>) -> Result<(), String> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn parquet(t: &Table) -> Result<Vec<u8>, String> {
    t.parquet(&TableSpec {
        core: false,
        columns: Vec::new(),
    })
}

fn opt(s: Option<&str>) -> Option<String> {
    s.map(str::to_string)
}

// ------------------------------------------------------------------------------------------------- KinOpt

const KINOPT_CONFIG: &str = "# KinOpt example project (written by `kinopt example`). Every setting not given here has its default.
[paths]
data_dir    = \"data\"
results_dir = \"results\"

[kinopt]
input1   = \"input1.csv\"
network  = \"network\"
ids      = \"ids.csv\"
out_file = \"kinopt_results.xlsx\"
# input1's columns are named by their time; the unit and the kind of values are declared
time_unit  = \"min\"
value_type = \"linear_fc\"
n_starts = 4
jitter_scale = 0.10
start_seed = 20260115
prediction_transform = \"none\"

[kinopt.modes.local]
method = \"scipy-slsqp\"
loss_type = \"weighted\"
lower_bound = -4
upper_bound = 4
";

const K_ACCESSIONS: [(&str, &str); 7] = [
    ("ZK", "Z9ZZK4"),
    ("AK", "Z9ZZK5"),
    ("MK", "Z9ZZK6"),
    ("PP", "Z9ZZP2"),
    ("SUB1", "Z9ZZS1"),
    ("SUB2", "Z9ZZS2"),
    ("SUB3", "Z9ZZS3"),
];
const K_SERIES_ROWS: [(&str, Option<&str>); 9] = [
    ("ZK", None),
    ("ZK", Some("S_1")),
    ("ZK", Some("T_2")),
    ("AK", None),
    ("MK", None),
    ("MK", Some("Y_5")),
    ("SUB1", Some("S_10")),
    ("SUB2", Some("S_20")),
    ("SUB3", Some("T_30")),
];
const K_SITES: [(&str, &str, &str); 4] = [
    ("SUB1", "S_10", "ZK,AK"),
    ("SUB2", "S_20", "MK"),
    ("SUB3", "T_30", "AK,MK,ZK"),
    ("ZK", "S_1", "MK"),
];
const K_PHOSPHATASE_SITES: [(&str, &str); 1] = [("SUB1", "S_10")];
const K_TIMES: [&str; 8] = ["0", "1", "2.5", "5", "10", "20", "45", "90"];
const SEED: u32 = 7;

fn k_acc(gene: &str) -> &'static str {
    K_ACCESSIONS.iter().find(|(g, _)| *g == gene).unwrap().1
}

fn k_id(gene: &str, psite: Option<&str>) -> String {
    site_id(k_acc(gene), psite).unwrap_or_else(|| k_acc(gene).to_string())
}

fn k_name(gene: &str, psite: Option<&str>) -> String {
    match psite {
        None => gene.to_string(),
        Some(p) => format!("{gene}_{}", p.replace('_', "")),
    }
}

/// `write_network(folder, sites, phosphatase_sites)`: the invented ptmweave-network/1 folder (Parquet).
fn kinopt_network(folder: &Path) -> Result<(), String> {
    let mut pairs: Vec<(&str, &str, &str, i64)> = Vec::new();
    for (g, p, ks) in K_SITES {
        for k in ks.split(',') {
            pairs.push((k.trim(), g, p, 1));
        }
    }
    for (g, p) in K_PHOSPHATASE_SITES {
        pairs.push(("PP", g, p, -1));
    }
    // dict.fromkeys([(g, None) for e in pairs for g in e[:2]] + [e[1:3] for e in pairs])
    let mut entities: Vec<(&str, Option<&str>)> = Vec::new();
    let mut add = |e: (&'static str, Option<&'static str>)| {
        if !entities.contains(&e) {
            entities.push(e);
        }
    };
    for e in &pairs {
        add((e.0, None));
        add((e.1, None));
    }
    for e in &pairs {
        add((e.1, Some(e.2)));
    }
    let mut sorted = entities.clone();
    sorted.sort_by_key(|e| (e.1.is_some(), k_id(e.0, e.1)));
    fn split(p: Option<&str>) -> Option<(&str, &str)> {
        p.map(|p| p.split_once('_').unwrap())
    }
    let nodes = Table::new()
        .col("id", Col::str(sorted.iter().map(|e| k_id(e.0, e.1))))
        .col(
            "kind",
            Col::str(
                sorted
                    .iter()
                    .map(|e| if e.1.is_some() { "site" } else { "protein" }),
            ),
        )
        .col("uniprot", Col::str(sorted.iter().map(|e| k_acc(e.0))))
        .col("gene", Col::str(sorted.iter().map(|e| e.0)))
        .col(
            "residue",
            Col::Str(
                sorted
                    .iter()
                    .map(|e| opt(split(e.1).map(|s| s.0)))
                    .collect(),
            ),
        )
        .col(
            "position",
            Col::I64(
                sorted
                    .iter()
                    .map(|e| split(e.1).map(|s| s.1.parse::<i64>().unwrap()))
                    .collect(),
            ),
        )
        .col(
            "ptm",
            Col::Str(
                sorted
                    .iter()
                    .map(|e| e.1.map(|_| "phospho".to_string()))
                    .collect(),
            ),
        )
        .col("in_input", Col::bool(sorted.iter().map(|e| e.0 != "PP")));
    let n = pairs.len();
    let edges = Table::new()
        .col("source_id", Col::str(pairs.iter().map(|e| k_id(e.0, None))))
        .col(
            "target_id",
            Col::str(pairs.iter().map(|e| k_id(e.1, Some(e.2)))),
        )
        .col("edge_type", Col::str(vec!["enzyme->site"; n]))
        .col("sign", Col::i64(pairs.iter().map(|e| e.3)))
        .col("score", Col::f64((0..n).map(|i| (1 + i % 3) as f64)))
        .col("evidence_class", Col::str(vec!["curated"; n]))
        .col("source_db", Col::str(vec!["example"; n]))
        .col("db_version", Col::str(vec!["1"; n]))
        .col("reference", Col::Str(vec![None; n]))
        .col("licence", Col::str(vec!["CC0-1.0"; n]));
    write(&folder.join("nodes.parquet"), parquet(&nodes)?)?;
    write(&folder.join("edges.parquet"), parquet(&edges)?)?;
    let listing: Vec<String> = entities.iter().map(|e| k_id(e.0, e.1)).collect();
    let manifest = json!({
        "format": "ptmweave-network/1", "ptmweave_version": "none (invented by kinopt.examples)",
        "created": "2026-01-01T00:00:00+00:00",
        "input": {"file": null, "sha256": sha256_hex(listing.join("\n").as_bytes()), "rows": entities.len()},
        "sources": {"example": {
            "title": "invented example rows", "status": "on", "version": "1", "licence": "CC0-1.0", "licence_url": "",
            "non_commercial": false, "redistribution": "yes", "files": [], "score_kind": "count",
            "score_range": [0, null]}},
        "filters": {}, "unmapped": [],
        "licences": {"licences": ["CC0-1.0"], "non_commercial": false, "no_redistribution": false,
                     "notes": ["Invented example network."]},
        "counts": {"nodes": sorted.len(), "edges": n}});
    write(
        &folder.join("manifest.json"),
        py_json_dumps_indent(&manifest, 1),
    )
}

/// `kinopt example <folder>`: `config.toml`, `data/input1.csv`, `data/ids.csv` and `data/network/`; nothing is
/// overwritten. Returns the config.toml.
pub fn write_kinopt_example(folder: &Path, n_starts: i64) -> Result<PathBuf, String> {
    let names = [
        "config.toml",
        "data/input1.csv",
        "data/ids.csv",
        "data/network",
    ];
    let existing: Vec<&str> = names
        .into_iter()
        .filter(|n| folder.join(n).exists())
        .collect();
    if !existing.is_empty() {
        return Err(format!(
            "{} already contains {}",
            folder.display(),
            existing.join(", ")
        ));
    }
    let data = folder.join("data");
    let mut g = Pcg64::default_rng(SEED);
    let mut input1 = Table::new().col(
        "series",
        Col::str(K_SERIES_ROWS.iter().map(|(gn, p)| k_name(gn, *p))),
    );
    let values: Vec<Vec<f64>> = K_SERIES_ROWS
        .iter()
        .map(|_| g.uniforms(K_TIMES.len()))
        .collect();
    for (j, t) in K_TIMES.iter().enumerate() {
        input1.set(t, Col::f64(values.iter().map(|v| v[j])));
    }
    let rows = &K_SERIES_ROWS;
    let part = |p: Option<&str>, i: usize| {
        p.map_or(String::new(), |p| p.split('_').nth(i).unwrap().into())
    };
    let ids = Table::new()
        .col(
            "series",
            Col::str(rows.iter().map(|(gn, p)| k_name(gn, *p))),
        )
        .col("input_row", Col::i64(1..=rows.len() as i64))
        .col(
            "input",
            Col::str(rows.iter().map(|(gn, p)| k_name(gn, *p).replace('_', " "))),
        )
        .col("id", Col::str(rows.iter().map(|(gn, p)| k_id(gn, *p))))
        .col("accession", Col::str(rows.iter().map(|(gn, _)| k_acc(gn))))
        .col("gene", Col::str(rows.iter().map(|(gn, _)| *gn)))
        .col("residue", Col::str(rows.iter().map(|(_, p)| part(*p, 0))))
        .col("position", Col::str(rows.iter().map(|(_, p)| part(*p, 1))))
        .col(
            "ptm",
            Col::str(
                rows.iter()
                    .map(|(_, p)| if p.is_some() { "phospho" } else { "" }),
            ),
        )
        .col("status", Col::str(vec!["ok"; rows.len()]))
        .col("reason", Col::str(vec![""; rows.len()]));
    write(&data.join("input1.csv"), input1.csv())?;
    write(&data.join("ids.csv"), ids.csv())?;
    kinopt_network(&data.join("network"))?;
    let config = folder.join("config.toml");
    write(
        &config,
        KINOPT_CONFIG.replace("\nn_starts = 4\n", &format!("\nn_starts = {n_starts}\n")),
    )?;
    Ok(config)
}

// -------------------------------------------------------------------------------------------------- TFOpt

const TFOPT_STUDY_SETTINGS: &str = "# TFOpt's settings for this study (written by `tfopt example`); every one not given here has its default.
[tfopt]
loss_type = 0
n_starts = {n_starts}
n_jobs = 1
";

const TFOPT_CONFIG: &str = "# TFOpt example project (written by `tfopt example`). Every setting not given here has its default.
[paths]
data_dir    = \"data\"
results_dir = \"results\"

[tfopt]
input1   = \"input1.csv\"
input3   = \"input3.csv\"
network  = \"network\"
out_file = \"tfopt_results.xlsx\"
time_unit  = \"min\"
value_type = \"linear_fc\"
tf_protein_source = \"protein_then_mrna\"
ms_alignment = \"by_time\"
start_seed = 0
prediction_transform = \"clip\"
lower_bound = -4.0
upper_bound = 4.0
loss_type = 0

[tfopt.modes.local]
method = \"scipy-slsqp\"
n_starts = {n_starts}
jitter_scale = 0.10
seed = 123
maxiter = 20000
tol = 1e-10
n_jobs = 1
";

const MS_TIMES: [f64; 14] = [
    0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 180.0, 240.0, 360.0,
];
const RNA_TIMES: [f64; 9] = [5.0, 15.0, 30.0, 60.0, 90.0, 120.0, 180.0, 240.0, 360.0];
const T_ACCESSIONS: [(&str, &str); 8] = [
    ("TFA", "Z9ZZT1"),
    ("TFB", "Z9ZZT2"),
    ("TFC", "Z9ZZT3"),
    ("TFD", "Z9ZZT4"),
    ("G1", "Z9ZZG1"),
    ("G2", "Z9ZZG2"),
    ("G3", "Z9ZZG3"),
    ("G4", "Z9ZZG4"),
];
const T_INPUT1_ROWS: [(&str, Option<&str>); 6] = [
    ("TFA", None),
    ("TFA", Some("S_10")),
    ("TFA", Some("T_20")),
    ("TFB", None),
    ("TFC", Some("S_5")),
    ("TFC", Some("Y_7")),
];
const T_EDGES: [(&str, &str); 8] = [
    ("TFA", "G1"),
    ("TFA", "G2"),
    ("TFB", "G2"),
    ("TFB", "G3"),
    ("TFC", "G3"),
    ("TFA", "G4"),
    ("TFB", "G4"),
    ("TFD", "G4"),
];

fn t_acc(gene: &str) -> &'static str {
    T_ACCESSIONS.iter().find(|(g, _)| *g == gene).unwrap().1
}

fn fmt_time(t: f64) -> String {
    crate::inputs::tfopt::timecols::format_time(t)
}

/// `align_to_rna(values, ms, rna)` (by time): shared times copied, the others by SciPy's PCHIP.
fn align(v: &[f64]) -> Result<Vec<f64>, String> {
    let p = crate::pchip::Pchip::new(&MS_TIMES, v)?;
    Ok(RNA_TIMES
        .iter()
        .map(|t| match MS_TIMES.iter().position(|m| m == t) {
            Some(k) => v[k],
            None => p.eval(*t),
        })
        .collect())
}

fn axpy(acc: Option<Vec<f64>>, a: f64, x: &[f64]) -> Vec<f64> {
    // Python's sum(): 0 + a·x, then + a·x for the next term
    let t: Vec<f64> = x.iter().map(|v| a * v).collect();
    match acc {
        None => t.iter().map(|v| 0.0 + v).collect(),
        Some(s) => s.iter().zip(&t).map(|(p, q)| p + q).collect(),
    }
}

struct TfTables {
    /// (gene, psite, values at the MS times)
    input1: Vec<(&'static str, Option<&'static str>, Vec<f64>)>,
    /// (gene, values at the RNA times): G1–G4, then TFC
    input3: Vec<(&'static str, Vec<f64>)>,
}

/// `example_tables()`: input1 uniform in [0.5, 2] at the MS times, the targets from the known α and β.
fn tfopt_tables() -> Result<TfTables, String> {
    let mut g = Pcg64::default_rng(SEED);
    let input1: Vec<_> = T_INPUT1_ROWS
        .iter()
        .map(|(gn, p)| (*gn, *p, g.uniforms(MS_TIMES.len())))
        .collect();
    let at = |gn: &str, p: Option<&str>| -> Result<Vec<f64>, String> {
        align(&input1.iter().find(|r| r.0 == gn && r.1 == p).unwrap().2)
    };
    let mrna_tfc = g.uniforms(RNA_TIMES.len());
    let base = [
        ("TFA", at("TFA", None)?),
        ("TFB", at("TFB", None)?),
        ("TFC", mrna_tfc.clone()),
    ];
    let sites = [
        (
            "TFA",
            vec![at("TFA", Some("S_10"))?, at("TFA", Some("T_20"))?],
        ),
        ("TFB", vec![]),
        (
            "TFC",
            vec![at("TFC", Some("S_5"))?, at("TFC", Some("Y_7"))?],
        ),
    ];
    let beta: [(&str, &[f64]); 3] = [
        ("TFA", &[0.6, 0.5, -0.1]),
        ("TFB", &[1.0]),
        ("TFC", &[0.7, 0.2, 0.1]),
    ];
    let mut activity: Vec<(&str, Vec<f64>)> = Vec::new();
    for (i, (tf, b)) in beta.iter().enumerate() {
        let lead: Vec<f64> = base[i].1.iter().map(|v| b[0] * v).collect();
        let mut s: Option<Vec<f64>> = None;
        for (bj, sj) in b[1..].iter().zip(&sites[i].1) {
            s = Some(axpy(s, *bj, sj));
        }
        // b0·base + sum(...): an empty sum is the integer 0
        let act = match s {
            None => lead.iter().map(|v| v + 0.0).collect(),
            Some(s) => lead.iter().zip(&s).map(|(p, q)| p + q).collect(),
        };
        activity.push((tf, act));
    }
    let act = |tf: &str| &activity.iter().find(|a| a.0 == tf).unwrap().1;
    let alpha: [(&str, &[(&str, f64)]); 4] = [
        ("G1", &[("TFA", 1.0)]),
        ("G2", &[("TFA", 0.3), ("TFB", 0.7)]),
        ("G3", &[("TFB", 0.4), ("TFC", 0.6)]),
        ("G4", &[("TFA", 0.5), ("TFB", 0.5)]),
    ];
    let mut input3: Vec<(&str, Vec<f64>)> = alpha
        .iter()
        .map(|(gn, al)| {
            let mut s: Option<Vec<f64>> = None;
            for (tf, a) in al.iter() {
                s = Some(axpy(s, *a, act(tf)));
            }
            // np.maximum(x, 0.0)
            let v = s
                .unwrap()
                .iter()
                .map(|x| if *x < 0.0 { 0.0 } else { *x })
                .collect();
            (*gn, v)
        })
        .collect();
    input3.push(("TFC", mrna_tfc));
    Ok(TfTables { input1, input3 })
}

fn input1_table(t: &TfTables) -> Table {
    let mut input1 = Table::new()
        .col("GeneID", Col::str(t.input1.iter().map(|r| t_acc(r.0))))
        .col("gene", Col::str(t.input1.iter().map(|r| r.0)))
        .col(
            "Psite",
            Col::Str(t.input1.iter().map(|r| opt(r.1)).collect()),
        );
    for (j, tm) in MS_TIMES.iter().enumerate() {
        input1.set(&fmt_time(*tm), Col::f64(t.input1.iter().map(|r| r.2[j])));
    }
    input1
}

fn input3_table(t: &TfTables, key: &str) -> Table {
    let mut input3 = Table::new()
        .col(key, Col::str(t.input3.iter().map(|r| t_acc(r.0))))
        .col("gene", Col::str(t.input3.iter().map(|r| r.0)));
    for (j, tm) in RNA_TIMES.iter().enumerate() {
        input3.set(&fmt_time(*tm), Col::f64(t.input3.iter().map(|r| r.1[j])));
    }
    input3
}

/// `convert_input4` of the example's edges, with `licence="BSD-3-Clause (invented example data)"` and
/// `redistributable=True`; `created` is the network's time (`datetime.now(timezone.utc).isoformat("seconds")`).
fn tfopt_network(folder: &Path, created: &str) -> Result<(), String> {
    let mut input4 = String::from("Source,Target\n");
    for (a, b) in T_EDGES {
        input4.push_str(&format!("{},{}\n", t_acc(a), t_acc(b)));
    }
    let pairs: Vec<(&str, &str)> = T_EDGES.iter().map(|(a, b)| (t_acc(a), t_acc(b))).collect();
    let mut ids: Vec<&str> = Vec::new();
    for (a, b) in &pairs {
        for x in [*a, *b] {
            if !ids.contains(&x) {
                ids.push(x);
            }
        }
    }
    let licence = "BSD-3-Clause (invented example data)";
    let (n, m) = (pairs.len(), ids.len());
    let edges = Table::new()
        .col("source_id", Col::str(pairs.iter().map(|p| p.0)))
        .col("target_id", Col::str(pairs.iter().map(|p| p.1)))
        .col("edge_type", Col::str(vec!["tf->gene"; n]))
        .col("sign", Col::i64(vec![0; n]))
        .col("score", Col::F64(vec![None; n]))
        .col("evidence_class", Col::str(vec!["curated"; n]))
        .col("source_db", Col::str(vec!["input4"; n]))
        .col("db_version", Col::Str(vec![None; n]))
        .col("reference", Col::Str(vec![None; n]))
        .col("licence", Col::str(vec![licence; n]));
    let nodes = Table::new()
        .col("id", Col::str(ids.iter().copied()))
        .col("kind", Col::str(vec!["protein"; m]))
        .col("uniprot", Col::str(ids.iter().copied()))
        .col("gene", Col::Str(vec![None; m]))
        .col("residue", Col::Str(vec![None; m]))
        .col("position", Col::I64(vec![None; m]))
        .col("ptm", Col::Str(vec![None; m]))
        .col("in_input", Col::bool(vec![true; m]));
    let manifest: Value = json!({
        "format": "ptmweave-network/1", "ptmweave_version": "none (written by tfopt convert-input4)",
        "created": created,
        "input": {"file": "input4.csv", "sha256": sha256_hex(input4.as_bytes()), "rows": T_EDGES.len()},
        "sources": {"input4": {"title": "legacy TFOpt input4 table", "status": "on", "version": null, "licence": licence,
                               "licence_url": "", "non_commercial": false, "redistribution": "yes",
                               "files": [], "citation": "", "score_kind": "none", "score_range": null}},
        "filters": {"sources": ["input4"]},
        "unmapped": [],
        "licences": {"licences": [licence], "non_commercial": false, "no_redistribution": false,
                     "notes": ["Converted from a legacy input4 table. Its evidence is not recorded (evidence_class says \
                                curated because format v1 needs a class)."]},
        "counts": {"nodes": m, "edges": n}});
    if folder.exists() {
        return Err(format!(
            "{} exists; choose a new network folder",
            folder.display()
        ));
    }
    write(&folder.join("nodes.parquet"), parquet(&nodes)?)?;
    write(&folder.join("edges.parquet"), parquet(&edges)?)?;
    write(
        &folder.join("manifest.json"),
        py_json_dumps_indent(&manifest, 1) + "\n",
    )
}

/// `tfopt example <folder>`: the study folder (`data.xlsx`, `network/`, `tfopt.toml`; returns the folder), or
/// with `separate_files` `config.toml` and `data/{input1.csv,input3.csv,network/}` (returns the config.toml).
/// Nothing is overwritten. `created` is the network manifest's time, `YYYY-MM-DDTHH:MM:SS+00:00`.
pub fn write_tfopt_example(
    folder: &Path,
    n_starts: i64,
    separate_files: bool,
    created: &str,
) -> Result<PathBuf, String> {
    let t = tfopt_tables()?;
    if separate_files {
        let config = folder.join("config.toml");
        if config.exists() {
            return Err(format!(
                "{} exists; choose an empty folder",
                config.display()
            ));
        }
        let data = folder.join("data");
        write(&data.join("input1.csv"), input1_table(&t).csv())?;
        write(&data.join("input3.csv"), input3_table(&t, "GeneID").csv())?;
        tfopt_network(&data.join("network"), created)?;
        write(
            &config,
            TFOPT_CONFIG.replace("{n_starts}", &n_starts.to_string()),
        )?;
        return Ok(config);
    }
    for name in ["data.xlsx", "tfopt.toml"] {
        if folder.join(name).exists() {
            return Err(format!(
                "{} exists; choose an empty folder",
                folder.join(name).display()
            ));
        }
    }
    let i1 = input1_table(&t);
    let keep = |rows: Vec<usize>, extra: bool| -> Table {
        let mut out = Table::new();
        for (name, c) in &i1.columns {
            let name = if name == "GeneID" {
                "protein"
            } else {
                name.as_str()
            };
            if name == "Psite" {
                if extra {
                    let ps: Vec<&str> = rows.iter().map(|&r| t.input1[r].1.unwrap()).collect();
                    out.set(
                        "residue",
                        Col::str(ps.iter().map(|p| p.split('_').next().unwrap())),
                    );
                    out.set(
                        "position",
                        Col::i64(
                            ps.iter()
                                .map(|p| p.split('_').nth(1).unwrap().parse::<i64>().unwrap()),
                        ),
                    );
                    out.set("ptm", Col::str(vec!["phospho"; rows.len()]));
                }
                continue;
            }
            let pick = match c {
                Col::Str(v) => Col::Str(rows.iter().map(|&r| v[r].clone()).collect()),
                Col::F64(v) => Col::F64(rows.iter().map(|&r| v[r]).collect()),
                other => other.clone(),
            };
            out.set(name, pick);
        }
        out
    };
    let protein_rows: Vec<usize> = (0..t.input1.len())
        .filter(|&r| t.input1[r].1.is_none())
        .collect();
    let site_rows: Vec<usize> = (0..t.input1.len())
        .filter(|&r| t.input1[r].1.is_some())
        .collect();
    // openpyxl (pandas' xlsx engine) writes a float with 16 significant digits (`%.16g`)
    let g16 = |mut tb: Table| -> Table {
        for (_, c) in tb.columns.iter_mut() {
            if let Col::F64(v) = c {
                for x in v.iter_mut().flatten() {
                    *x = format!("{x:.15e}").parse().unwrap();
                }
            }
        }
        tb
    };
    let protein = g16(keep(protein_rows, false));
    let phospho = g16(keep(site_rows, true));
    let mrna = g16(input3_table(&t, "protein"));
    let meta = Table::new()
        .col("sheet", Col::str(["mrna", "protein", "phospho"]))
        .col("time_unit", Col::str(vec!["min"; 3]))
        .col("value_type", Col::str(vec!["linear_fc"; 3]));
    let book = workbook(&[
        ("mrna", &mrna),
        ("protein", &protein),
        ("phospho", &phospho),
        ("meta", &meta),
    ])?;
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    write(&folder.join("data.xlsx"), book)?;
    tfopt_network(&folder.join("network"), created)?;
    write(
        &folder.join("tfopt.toml"),
        TFOPT_STUDY_SETTINGS.replace("{n_starts}", &n_starts.to_string()),
    )?;
    Ok(folder.to_path_buf())
}
