//! The in-memory job of the wasm front end (`job::Job`): each start run alone, the results combined in any order,
//! the files read and written in memory, gives the run of `run::run_kinopt` / `run_tfopt` on disk.
use std::io::Read;
use std::path::{Path, PathBuf};

use ptmweight_core::job::{decode_outcome, encode_outcome, Job, Tool};
use ptmweight_core::kernels::Kernel;
use ptmweight_core::out::WriteOptions;
use ptmweight_core::run;
use ptmweight_core::vfs::{self, MemFs};

const FIXED: &str = "2026-12-28T00:00:00Z";

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

const KINOPT: &str =
    "[kinopt]\ntime_unit = \"min\"\nvalue_type = \"linear_fc\"\nn_starts = 5\nplots = false\n";

fn tfopt_config() -> String {
    std::fs::read_to_string(fixtures().join("tfopt/example_files/config.toml"))
        .unwrap()
        .replace("n_starts = 4", "n_starts = 5")
}

/// Every file under `dir`, by its path relative to `dir` with `/`, in path order.
fn tree(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                let rel = p.strip_prefix(dir).unwrap();
                let rel: Vec<_> = rel
                    .iter()
                    .map(|c| c.to_string_lossy().to_string())
                    .collect();
                out.push((rel.join("/"), std::fs::read(&p).unwrap()));
            }
        }
    }
    out.sort();
    out
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ptmweight-job-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The bundle's tables (as text, without the measured `runtime_s`) and arrays, by path inside the run folder.
fn tables(zip: &[u8]) -> Vec<(String, Vec<u8>)> {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let mut z = zip::ZipArchive::new(std::io::Cursor::new(zip)).unwrap();
    let mut out = Vec::new();
    for i in 0..z.len() {
        let mut f = z.by_index(i).unwrap();
        let name = f.name().unwrap().to_string();
        let mut b = Vec::new();
        f.read_to_end(&mut b).unwrap();
        let rel = name.split_once('/').unwrap().1.to_string();
        if name.ends_with(".parquet") {
            let r = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(b)).unwrap();
            let keep: Vec<usize> = r
                .schema()
                .fields()
                .iter()
                .enumerate()
                .filter(|(_, f)| f.name() != "runtime_s")
                .map(|(i, _)| i)
                .collect();
            let mut text = String::new();
            for batch in r.build().unwrap() {
                text.push_str(&format!("{:?}", batch.unwrap().project(&keep).unwrap()));
            }
            out.push((rel, text.into_bytes()));
        } else if name.ends_with(".npy") {
            out.push((rel, b));
        }
    }
    out
}

/// The same run on disk (the CLI's path) and as a job with its starts run in reverse order, through the bytes.
fn same_as_disk(tool: Tool, files: Vec<(String, Vec<u8>)>, config: &str) {
    let d = tmp(match tool {
        Tool::Kinopt => "kinopt",
        Tool::Tfopt => "tfopt",
    });
    for (name, b) in &files {
        let p = d.join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b).unwrap();
    }
    std::fs::write(d.join("config.toml"), config).unwrap();
    let opts = WriteOptions::at(FIXED);
    let disk = match tool {
        Tool::Kinopt => run::run_kinopt(
            &run::kinopt_plan(&d.join("config.toml"), None).unwrap(),
            Kernel::auto(),
            &[],
            &opts,
        ),
        Tool::Tfopt => run::run_tfopt(
            &run::tfopt_plan(&d.join("config.toml"), None).unwrap(),
            Kernel::auto(),
            &[],
            &opts,
        ),
    }
    .unwrap();

    let job = Job::prepare(tool, files.clone(), Some(config), Kernel::auto(), None).unwrap();
    let again_job = Job::prepare(tool, files, Some(config), Kernel::auto(), None).unwrap();
    let n = job.n_starts();
    assert_eq!(n, 5);
    let wire: Vec<Vec<u8>> = (0..n)
        .rev()
        .map(|i| encode_outcome(&job.run_start(i).unwrap()))
        .collect();
    let outcomes: Vec<_> = wire.iter().map(|b| decode_outcome(b).unwrap()).collect();
    for (o, b) in outcomes.iter().zip(&wire) {
        assert_eq!(&encode_outcome(o), b, "the bytes of a start round-trip");
    }
    let done = job.finish(outcomes.clone(), &opts).unwrap();
    assert_eq!(
        done.outcome.best_objective.to_bits(),
        disk.best_objective.to_bits()
    );
    assert_eq!(done.outcome.selected_start, disk.selected_start);
    assert_eq!(done.outcome.accepted, disk.accepted);

    // the same files as on disk, by name; the bundle tables bit for bit
    let on_disk = tree(&d.join("results"));
    let names = |v: &[(String, Vec<u8>)]| v.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
    let in_memory: Vec<(String, Vec<u8>)> = done
        .files
        .iter()
        .filter_map(|(n, b)| {
            n.strip_prefix("results/")
                .map(|r| (r.to_string(), b.clone()))
        })
        .collect();
    assert_eq!(names(&in_memory), names(&on_disk));
    assert_eq!(
        done.files.len(),
        in_memory.len(),
        "nothing outside results/"
    );
    let zip_name = format!(
        "results.{}.zip",
        if tool == Tool::Kinopt {
            "kinopt"
        } else {
            "tfopt"
        }
    );
    let disk_zip = &on_disk.iter().find(|(n, _)| *n == zip_name).unwrap().1;
    let bundle = done.bundle.as_ref().unwrap();
    let t = tables(bundle);
    assert!(t.len() > 10);
    assert_eq!(t, tables(disk_zip));
    assert!(done.manifest.as_ref().unwrap().contains("\"producer\""));
    let out_file = if tool == Tool::Kinopt {
        "kinopt_results.xlsx"
    } else {
        "tfopt_results.xlsx"
    };
    assert_eq!(
        &done.workbook,
        &in_memory.iter().find(|(n, _)| n == out_file).unwrap().1
    );
    // the bundle passes the checker
    std::fs::write(d.join("memory.zip"), bundle).unwrap();
    let c = ptmweight_core::out::check::check_bundle(&d.join("memory.zip"));
    assert!(c.ok, "{:?}", c.errors);

    // the order the results arrive in changes nothing
    let mut shuffled = outcomes;
    shuffled.rotate_left(2);
    let again = again_job.finish(shuffled, &opts).unwrap();
    assert_eq!(again.files, done.files);
    std::fs::remove_dir_all(&d).unwrap();
}

fn read_tree(dir: &Path, prefix: &str) -> Vec<(String, Vec<u8>)> {
    tree(dir)
        .into_iter()
        .map(|(n, b)| (format!("{prefix}{n}"), b))
        .collect()
}

#[test]
fn kinopt_job_equals_the_disk_run() {
    let files = read_tree(&fixtures().join("kinopt/files"), "data/");
    same_as_disk(Tool::Kinopt, files, KINOPT);
}

#[test]
fn tfopt_job_equals_the_disk_run() {
    let files = read_tree(&fixtures().join("tfopt/example_files/data"), "data/");
    same_as_disk(Tool::Tfopt, files, &tfopt_config());
}

#[test]
fn job_inputs_are_checked() {
    let msg = |r: Result<Job, ptmweight_core::run::RunError>| match r {
        Err(e) => e.to_string(),
        Ok(_) => panic!("expected an error"),
    };
    let files = read_tree(&fixtures().join("kinopt/files"), "data/");
    let bad = vec![("../x.csv".to_string(), vec![])];
    assert!(msg(Job::prepare(
        Tool::Kinopt,
        bad,
        Some(KINOPT),
        Kernel::auto(),
        None
    ))
    .contains("relative path"));
    let mut twice = files.clone();
    twice.push(("config.toml".into(), vec![]));
    assert!(msg(Job::prepare(
        Tool::Kinopt,
        twice,
        Some(KINOPT),
        Kernel::auto(),
        None
    ))
    .contains("given twice"));
    // a missing input is the core's message, as on disk
    let fewer: Vec<_> = files
        .into_iter()
        .filter(|(n, _)| n != "data/input1.csv")
        .collect();
    assert!(!msg(Job::prepare(
        Tool::Kinopt,
        fewer,
        Some(KINOPT),
        Kernel::auto(),
        None
    ))
    .is_empty());
    let job = Job::prepare(
        Tool::Kinopt,
        read_tree(&fixtures().join("kinopt/files"), "data/"),
        Some(KINOPT),
        Kernel::auto(),
        None,
    )
    .unwrap();
    assert!(job.run_start(5).is_err());
    let one = vec![job.run_start(0).unwrap()];
    assert!(job
        .finish(one, &WriteOptions::at(FIXED))
        .err()
        .unwrap()
        .to_string()
        .contains("one result for each of the 5 starts"));
    assert!(decode_outcome(b"nonsense").is_err());
}

#[test]
fn memory_file_system_never_touches_the_disk() {
    let d = tmp("vfs");
    let disk_file = d.join("x.txt");
    std::fs::write(&disk_file, "disk").unwrap();
    let mut fs = MemFs::new();
    fs.insert("/m/a/b.txt", b"memory".to_vec());
    let ((), fs) = vfs::with_memory(fs, || {
        assert!(!vfs::is_file(&disk_file));
        assert!(vfs::read(&disk_file).is_err());
        assert!(
            vfs::is_dir(Path::new("/m/a"))
                && vfs::is_dir(Path::new("/m"))
                && !vfs::is_dir(Path::new("/m/a/b.txt"))
        );
        assert_eq!(vfs::read("/m/./a/../a/b.txt").unwrap(), b"memory");
        assert_eq!(vfs::read_dir("/m").unwrap(), vec![PathBuf::from("/m/a")]);
        assert_eq!(vfs::file_len("/m/a/b.txt").unwrap(), 6);
        vfs::create_dir_all("/m/c/d").unwrap();
        assert!(vfs::is_dir(Path::new("/m/c")));
        vfs::write(d.join("y.txt"), "memory").unwrap();
    });
    assert!(!d.join("y.txt").exists());
    assert_eq!(fs.get(d.join("y.txt")), Some(&b"memory"[..]));
    assert!(
        vfs::is_file(&disk_file),
        "the disk is back after with_memory"
    );
    std::fs::remove_dir_all(&d).unwrap();
}
