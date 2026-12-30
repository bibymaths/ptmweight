//! Task 9e: a smooth run through the run path writes contract 1.3 (the 1.2 tables plus edge_weights_t,
//! regulator_weights_t, pareto_front, edge_variation and the manifest's `smooth` block), the four workbook sheets and
//! α(t) in the SBML annotation; a static run still writes 1.2.
#![cfg(not(target_arch = "wasm32"))]
use std::io::Read;
use std::path::{Path, PathBuf};

use ptmweight_core::kernels::Kernel;
use ptmweight_core::out::check::check_bundle;
use ptmweight_core::out::WriteOptions;
use ptmweight_core::run::{fit_kinopt, fit_tfopt, kinopt_plan, tfopt_plan};
use serde_json::Value;

fn fixture(tool: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{tool}/smooth_files"))
}

fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let p = e.unwrap().path();
        let q = to.join(p.file_name().unwrap());
        if p.is_dir() {
            copy(&p, &q);
        } else {
            std::fs::copy(&p, &q).unwrap();
        }
    }
}

/// A temp folder with config.toml and data/ (a copy of the fixture).
fn setup(name: &str, tool: &str, settings: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "ptmweight-smooth-run-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("data")).unwrap();
    copy(&fixture(tool), &d.join("data"));
    std::fs::write(d.join("config.toml"), format!("[{tool}]\n{settings}")).unwrap();
    d
}

fn manifest(zip: &Path) -> (Value, Vec<String>) {
    let mut z = zip::ZipArchive::new(std::fs::File::open(zip).unwrap()).unwrap();
    let names: Vec<String> = (0..z.len())
        .map(|i| z.by_index(i).unwrap().name().unwrap().to_string())
        .collect();
    let m = names
        .iter()
        .find(|n| n.ends_with("/manifest.json"))
        .unwrap()
        .clone();
    let mut text = String::new();
    z.by_name(&m).unwrap().read_to_string(&mut text).unwrap();
    (serde_json::from_str(&text).unwrap(), names)
}

fn rows(m: &Value, table: &str) -> u64 {
    m["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["table"] == table)
        .unwrap_or_else(|| panic!("no table {table}"))["rows"]
        .as_u64()
        .unwrap()
}

const CREATED: &str = "2026-12-29T00:00:00Z";

#[test]
fn a_smooth_tfopt_run_writes_contract_1_3() {
    let d = setup(
        "tf",
        "tfopt",
        "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\nmethod = \"scipy-slsqp\"\ntime_unit = \"min\"\n\
         value_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\nweight_time_max_points = 10\n",
    );
    let plan = tfopt_plan(&d.join("config.toml"), None).unwrap();
    let r = fit_tfopt(&plan, Kernel::auto(), &[], None).unwrap();
    let sf = r.smooth.as_ref().expect("smooth result");
    let out = d.join("results");
    r.write(&out, &WriteOptions::at(CREATED)).unwrap();
    let zip = std::fs::read_dir(&out)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.to_string_lossy().ends_with(".tfopt.zip"))
        .unwrap();
    let chk = check_bundle(&zip);
    assert!(chk.ok, "{:?}", chk.errors);
    let (m, _) = manifest(&zip);
    assert_eq!(m["bundle_schema"], "1.3");
    let l = r.fit.objective.layer();
    let t = l.t as u64;
    let n_edges = rows(&m, "edge_weights");
    assert_eq!(rows(&m, "edge_weights_t"), n_edges * t);
    assert_eq!(
        rows(&m, "regulator_weights_t"),
        rows(&m, "regulator_weights") * t
    );
    assert_eq!(rows(&m, "pareto_front"), sf.front.points.len() as u64);
    assert_eq!(rows(&m, "edge_variation"), n_edges);
    let s = &m["smooth"];
    assert_eq!(s["select"], "cv");
    assert_eq!(s["selected"]["point"], sf.selection.index);
    assert_eq!(s["n_points"], sf.front.points.len());
    // the workbook's sheets, after the Python tool's
    let wb = std::fs::read(out.join(&r.cfg.out_file)).unwrap();
    let mut z = zip::ZipArchive::new(std::io::Cursor::new(wb)).unwrap();
    let mut x = String::new();
    z.by_name("xl/workbook.xml")
        .unwrap()
        .read_to_string(&mut x)
        .unwrap();
    let pos = |n: &str| {
        x.find(&format!("name=\"{n}\""))
            .unwrap_or_else(|| panic!("sheet {n}"))
    };
    assert!(pos("Metadata") < pos("Alpha(t)"));
    assert!(pos("Alpha(t)") < pos("Beta(t)") && pos("Beta(t)") < pos("Pareto Front"));
    assert!(pos("Pareto Front") < pos("Edge Variation"));
    // α(t) in the SBML annotation
    let sbml = std::fs::read_dir(&out)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().is_some_and(|e| e == "sbml"))
        .unwrap();
    let text = std::fs::read_to_string(sbml).unwrap();
    assert!(
        text.contains("<ptm:edge ") && text.contains("<ptm:t time="),
        "no α(t) annotation"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_smooth_kinopt_run_passes_the_checker_and_a_static_run_stays_1_2() {
    for (mode, want) in [("smooth", "1.3"), ("static", "1.2")] {
        let d = setup(
            &format!("k{mode}"),
            "kinopt",
            &format!(
                "time_unit = \"min\"\nvalue_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"{mode}\"\n\
                 weight_time_max_points = 10\n"
            ),
        );
        let plan = kinopt_plan(&d.join("config.toml"), None).unwrap();
        let r = fit_kinopt(&plan, Kernel::auto(), &[], None).unwrap();
        assert_eq!(r.smooth.is_some(), mode == "smooth");
        let out = d.join("results");
        r.write(&out, &WriteOptions::at(CREATED)).unwrap();
        let zip = std::fs::read_dir(&out)
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p.to_string_lossy().ends_with(".kinopt.zip"))
            .unwrap();
        let chk = check_bundle(&zip);
        assert!(chk.ok, "{mode}: {:?}", chk.errors);
        let (m, names) = manifest(&zip);
        assert_eq!(m["bundle_schema"], want);
        assert_eq!(m.get("smooth").is_some(), mode == "smooth");
        assert_eq!(
            names
                .iter()
                .any(|n| n.ends_with("tables/pareto_front.parquet")),
            mode == "smooth"
        );
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[test]
fn the_front_reports_its_points_and_ends_at_its_size() {
    use ptmweight_core::progress::{ProgressEvent, Stage};
    use std::sync::Mutex;
    let d = setup(
        "progress",
        "kinopt",
        "time_unit = \"min\"\nvalue_type = \"linear_fc\"\nn_starts = 4\nweight_time_mode = \"smooth\"\n\
         weight_time_max_points = 500\n",
    );
    let plan = kinopt_plan(&d.join("config.toml"), None).unwrap();
    let seen = Mutex::new(Vec::new());
    let cb = |e: ProgressEvent| seen.lock().unwrap().push(e);
    let r = fit_kinopt(&plan, Kernel::auto(), &[], Some(&cb)).unwrap();
    let n = r.smooth.as_ref().unwrap().front.points.len();
    assert!(
        n < 500,
        "the cap was reached: the end event cannot be told apart"
    );
    let seen = seen.into_inner().unwrap();
    let at = seen
        .iter()
        .position(|e| *e == ProgressEvent::Stage(Stage::Front))
        .expect("front stage");
    let pts: Vec<(usize, usize)> = seen[at..]
        .iter()
        .filter_map(|e| match *e {
            ProgressEvent::FrontPoint { done, total } => Some((done, total)),
            _ => None,
        })
        .collect();
    assert!(pts.len() >= 2, "{pts:?}");
    assert_eq!(*pts.last().unwrap(), (n, n));
    assert!(pts[..pts.len() - 1]
        .iter()
        .all(|&(d, t)| t == 500 && d <= t));
    assert!(pts.windows(2).all(|w| w[0].0 <= w[1].0 || w[1] == (n, n)));
    let _ = std::fs::remove_dir_all(&d);
}

/// R103: the smooth figures (edge trajectories, front in parameter space, observed vs estimated, each by PCA, t-SNE
/// and UMAP; one α(t) path per target with two or more edges) are written, the same twice. On this fixture α is
/// constant in time, so the trajectories and paths say "no variation"; the front and the estimates are drawn.
#[cfg(feature = "plots")]
#[test]
fn a_smooth_run_draws_its_embeddings_the_same_twice() {
    let mut names: Vec<Vec<(String, Vec<u8>)>> = Vec::new();
    for rep in 0..2 {
        let d = setup(
            &format!("plots{rep}"),
            "tfopt",
            "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\nmethod = \"scipy-slsqp\"\n\
             time_unit = \"min\"\nvalue_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n\
             weight_time_max_points = 10\n",
        );
        let plan = tfopt_plan(&d.join("config.toml"), None).unwrap();
        let r = fit_tfopt(&plan, Kernel::auto(), &[], None).unwrap();
        let out = d.join("results");
        r.write(&out, &WriteOptions::at(CREATED)).unwrap();
        let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(&out)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| {
                let n = p.file_name().unwrap().to_string_lossy();
                (n.starts_with("smooth_") || n.contains("_alpha_path_pca")) && n.ends_with(".svg")
            })
            .map(|p| {
                (
                    p.file_name().unwrap().to_string_lossy().to_string(),
                    std::fs::read(&p).unwrap(),
                )
            })
            .collect();
        files.sort();
        names.push(files);
        let _ = std::fs::remove_dir_all(&d);
    }
    let got: Vec<&str> = names[0].iter().map(|(n, _)| n.as_str()).collect();
    for kind in ["edge_trajectories", "front_theta", "obs_vs_est"] {
        for m in ["pca", "tsne", "umap"] {
            let n = format!("smooth_{kind}_{m}.svg");
            assert!(got.contains(&n.as_str()), "{n} missing: {got:?}");
        }
    }
    assert!(
        got.iter().any(|n| n.ends_with("_alpha_path_pca.svg")),
        "{got:?}"
    );
    for (n, bytes) in &names[0] {
        let svg = String::from_utf8_lossy(bytes);
        if n.ends_with("_alpha_path_pca.svg") || n.starts_with("smooth_edge_trajectories_") {
            // the fixture's fitted α is constant in time at every edge: these figures say so
            assert!(
                svg.contains("no variation"),
                "{n} does not say no variation"
            );
        } else {
            assert!(!svg.contains(">no data<"), "{n} is the no-data plot");
        }
    }
    assert_eq!(names[0], names[1], "the figures differ between two runs");
}

/// Until the front handles it (phase 2), a run with the L1 variation is refused at setup.
#[test]
fn a_run_with_the_l1_variation_is_refused() {
    let d = setup(
        "l1",
        "kinopt",
        "time_unit = \"min\"\nvalue_type = \"linear_fc\"\nweight_time_mode = \"smooth\"\n\
         weight_time_variation = \"l1\"\n",
    );
    let plan = kinopt_plan(&d.join("config.toml"), None).unwrap();
    let Err(e) = fit_kinopt(&plan, Kernel::auto(), &[], None) else {
        panic!("not refused");
    };
    assert!(e.to_string().contains("phase 2"), "{e}");
    std::fs::remove_dir_all(&d).unwrap();
}
