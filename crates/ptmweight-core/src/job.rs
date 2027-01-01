//! A static run in three steps over in-memory files (spec §9, the wasm front end): [`Job::prepare`] reads the
//! inputs from bytes and sets up the fit, [`Job::run_start`] fits one start (each worker of a pool runs some), and
//! [`Job::finish`] selects over every start's outcome as `solve_static` does and writes the results, returned as
//! bytes. The same files, settings and kernel give the same bits as `run::run_kinopt` / `run_tfopt` on disk: the
//! steps are those functions' own parts (`run::setup_*`, `solve::solve_start`, `run::KinoptSetup::select` in place
//! of `solve`, `run::KinoptRun::write`), and the files go through [`crate::vfs`].
//!
//! The files live under [`ROOT`]. A run's config is `ROOT/config.toml` (a config file, as `ptmweight <tool> run
//! config.toml`); without one, `ROOT` is the study folder (as `ptmweight <tool> run STUDY`).
use std::path::{Component, Path, PathBuf};

use crate::kernels::Kernel;
use crate::out::WriteOptions;
use crate::presets::StaticFit;
use crate::progress::Progress;
use crate::run::{self, KinoptSetup, Plan, RunError, RunOutcome, TfoptSetup};
use crate::solve::kkt::KktReport;
use crate::solve::{solve_start, StartOutcome};
use crate::vfs::{with_memory, MemFs};

/// The folder of the in-memory files.
pub const ROOT: &str = "/ptmweight";
/// The run's config inside `ROOT`.
pub const CONFIG: &str = "config.toml";

/// The two tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tool {
    /// KinOpt.
    Kinopt,
    /// TFOpt.
    Tfopt,
}

impl Tool {
    /// The tool from its name, `kinopt` or `tfopt`.
    pub fn parse(s: &str) -> Result<Tool, RunError> {
        match s {
            "kinopt" => Ok(Tool::Kinopt),
            "tfopt" => Ok(Tool::Tfopt),
            _ => Err(RunError::Input(format!(
                "tool must be kinopt or tfopt, got {s:?}"
            ))),
        }
    }
}

enum Setup {
    Kinopt(Box<KinoptSetup>),
    Tfopt(Box<TfoptSetup>),
}

impl Setup {
    fn fit(&self) -> &StaticFit {
        match self {
            Setup::Kinopt(s) => &s.fit,
            Setup::Tfopt(s) => &s.fit,
        }
    }
}

/// A prepared run: its files, plan and fit.
pub struct Job {
    plan: Plan,
    setup: Setup,
    fs: MemFs,
}

/// What a finished run wrote: every file (by its path relative to `ROOT`, in path order) and the run's outcome.
pub struct Finished {
    /// How the run ended.
    pub outcome: RunOutcome,
    /// Every file written, (path relative to `ROOT`, bytes), in path order.
    pub files: Vec<(String, Vec<u8>)>,
    /// `<run>.<tool>.zip` in the results folder (`bundle = true`).
    pub bundle: Option<Vec<u8>>,
    /// The workbook (`out_file`).
    pub workbook: Vec<u8>,
    /// The bundle's `manifest.json`.
    pub manifest: Option<String>,
}

/// A relative path without `..`, `.` or a root: where a file goes under `ROOT`.
fn checked(name: &str) -> Result<PathBuf, RunError> {
    let p = Path::new(name);
    let ok = !name.is_empty() && p.components().all(|c| matches!(c, Component::Normal(_)));
    if !ok {
        return Err(RunError::Input(format!(
            "file name {name:?}: give a relative path of plain folder and file names (no root, `.` or `..`)"
        )));
    }
    Ok(Path::new(ROOT).join(p))
}

fn relative(p: &Path) -> String {
    p.strip_prefix(ROOT)
        .unwrap_or(p)
        .components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

impl Job {
    /// Read the inputs (`files`: name relative to `ROOT` → bytes) and set up the fit. With `config`, it is the
    /// run's config.toml (and `files` must not hold a `config.toml` at the top); without, `files` are a study folder.
    pub fn prepare(
        tool: Tool,
        files: Vec<(String, Vec<u8>)>,
        config: Option<&str>,
        kernel: Kernel,
        progress: Option<Progress>,
    ) -> Result<Job, RunError> {
        let mut fs = MemFs::new();
        for (name, bytes) in files {
            let p = checked(&name)?;
            if config.is_some() && p == Path::new(ROOT).join(CONFIG) {
                return Err(RunError::Input(format!(
                    "{CONFIG} is given twice: as the config and as a file; give the run's config as the config only"
                )));
            }
            if fs.get(&p).is_some() {
                return Err(RunError::Input(format!("file {name:?} is given twice")));
            }
            fs.insert(p, bytes);
        }
        let path = match config {
            Some(text) => {
                let p = Path::new(ROOT).join(CONFIG);
                fs.insert(&p, text.as_bytes().to_vec());
                p
            }
            None => PathBuf::from(ROOT),
        };
        let (r, fs) = with_memory(fs, || {
            let plan = match tool {
                Tool::Kinopt => run::kinopt_plan(&path, None)?,
                Tool::Tfopt => run::tfopt_plan(&path, None)?,
            };
            let setup = match tool {
                Tool::Kinopt => {
                    Setup::Kinopt(Box::new(run::setup_kinopt(&plan, kernel, &[], progress)?))
                }
                Tool::Tfopt => {
                    Setup::Tfopt(Box::new(run::setup_tfopt(&plan, kernel, &[], progress)?))
                }
            };
            Ok::<_, RunError>((plan, setup))
        });
        let (plan, setup) = r?;
        Ok(Job { plan, setup, fs })
    }

    /// The number of starts of the fit.
    pub fn n_starts(&self) -> usize {
        self.setup.fit().starts.len()
    }

    /// Fit start `i` (`solve_start` with the start's x0, as `solve_static` runs it).
    pub fn run_start(&self, i: usize) -> Result<StartOutcome, RunError> {
        let fit = self.setup.fit();
        let x0 = fit.starts.get(i).ok_or_else(|| {
            RunError::Input(format!(
                "start {i} does not exist: the run has {} starts",
                fit.starts.len()
            ))
        })?;
        Ok(solve_start(&fit.objective, &fit.geometry, i, x0, &fit.rule))
    }

    /// Select over every start's outcome (in any order; each is checked against this job's start) as
    /// `solve_static` does, and write the results in memory. The job is used up.
    pub fn finish(
        self,
        mut outcomes: Vec<StartOutcome>,
        opts: &WriteOptions,
    ) -> Result<Finished, RunError> {
        let fit = self.setup.fit();
        let n = fit.starts.len();
        outcomes.sort_by_key(|o| o.start_id);
        let ids: Vec<usize> = outcomes.iter().map(|o| o.start_id).collect();
        if ids != (0..n).collect::<Vec<_>>() {
            return Err(RunError::Input(format!(
                "finish needs one result for each of the {n} starts, got starts {ids:?}"
            )));
        }
        for (o, x0) in outcomes.iter().zip(&fit.starts) {
            let same = o.x0.len() == x0.len()
                && o.x0.iter().zip(x0).all(|(a, b)| a.to_bits() == b.to_bits());
            if !same {
                return Err(RunError::Input(format!(
                    "the result of start {} is not from this run (its start point differs)",
                    o.start_id
                )));
            }
        }
        let Job {
            plan,
            setup,
            fs: inputs,
        } = self;
        let (r, fs) = with_memory(inputs.clone(), || {
            let dir = &plan.results_dir;
            match setup {
                Setup::Kinopt(s) => {
                    let r = s.select(outcomes, opts.progress);
                    r.write(dir, opts)?;
                    Ok((
                        run::outcome(&plan, &r.sol, r.cfg.bundle, "kinopt"),
                        r.cfg.out_file,
                    ))
                }
                Setup::Tfopt(s) => {
                    let r = s.select(outcomes, opts.progress);
                    r.write(dir, opts)?;
                    Ok((
                        run::outcome(&plan, &r.sol, r.cfg.bundle, "tfopt"),
                        r.cfg.out_file,
                    ))
                }
            }
        });
        let (outcome, out_file) = r?;
        let files: Vec<(String, Vec<u8>)> = fs
            .files()
            .filter(|(p, b)| inputs.get(p) != Some(*b))
            .map(|(p, b)| (relative(p), b.to_vec()))
            .collect();
        let get = |p: &Path| fs.get(p).map(<[u8]>::to_vec);
        let workbook = get(&plan.results_dir.join(&out_file))
            .ok_or_else(|| RunError::Failed("the run wrote no workbook".into()))?;
        let bundle = outcome.bundle.as_deref().and_then(get);
        let manifest = match &bundle {
            Some(z) => Some(zip_manifest(z).map_err(RunError::Failed)?),
            None => None,
        };
        Ok(Finished {
            outcome,
            files,
            bundle,
            workbook,
            manifest,
        })
    }
}

/// The `manifest.json` of a bundle zip (`<run>.<tool>/manifest.json`).
fn zip_manifest(z: &[u8]) -> Result<String, String> {
    use std::io::Read;
    let mut a = zip::ZipArchive::new(std::io::Cursor::new(z)).map_err(|e| e.to_string())?;
    let name = a
        .file_names()
        .filter_map(Result::ok)
        .map(|n| n.to_string())
        .find(|n| n.split('/').nth(1) == Some("manifest.json") && n.matches('/').count() == 1)
        .ok_or("the bundle has no manifest.json")?;
    let mut s = String::new();
    a.by_name(&name)
        .map_err(|e| e.to_string())?
        .read_to_string(&mut s)
        .map_err(|e| e.to_string())?;
    Ok(s)
}

/// The bytes of a start's outcome between a worker and `finish`: every field, floats as their 64-bit patterns, so
/// the outcome arrives bit for bit.
const MAGIC: &[u8; 8] = b"PTMWST01";

/// The bytes of a start's outcome (see `decode_outcome`).
pub fn encode_outcome(o: &StartOutcome) -> Vec<u8> {
    let mut b = MAGIC.to_vec();
    let u = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
    let f = |b: &mut Vec<u8>, v: f64| b.extend_from_slice(&v.to_bits().to_le_bytes());
    let fs = |b: &mut Vec<u8>, v: &[f64]| {
        b.extend_from_slice(&(v.len() as u64).to_le_bytes());
        for x in v {
            b.extend_from_slice(&x.to_bits().to_le_bytes());
        }
    };
    u(&mut b, o.start_id as u64);
    fs(&mut b, &o.x0);
    fs(&mut b, &o.x);
    f(&mut b, o.fun);
    let flags = [
        o.converged,
        o.success,
        o.feasible,
        o.accepted,
        o.kkt.passed,
        o.kkt.solver,
        o.multipliers.is_some(),
    ];
    b.extend(flags.iter().map(|&x| x as u8));
    u(&mut b, o.message.len() as u64);
    b.extend_from_slice(o.message.as_bytes());
    u(&mut b, o.nit);
    u(&mut b, o.nfev);
    f(&mut b, o.runtime_s);
    fs(&mut b, o.multipliers.as_deref().unwrap_or(&[]));
    f(&mut b, o.constr_violation);
    f(&mut b, o.max_residual);
    for v in [
        o.kkt.stationarity,
        o.kkt.primal,
        o.kkt.dual,
        o.kkt.complementary,
    ] {
        f(&mut b, v);
    }
    b
}

/// A start's outcome from the bytes of `encode_outcome`; refuses bytes that are not one.
pub fn decode_outcome(bytes: &[u8]) -> Result<StartOutcome, String> {
    struct R<'a>(&'a [u8]);
    impl R<'_> {
        fn take(&mut self, n: usize) -> Result<&[u8], String> {
            if self.0.len() < n {
                return Err("a start result is cut short".into());
            }
            let (h, t) = self.0.split_at(n);
            self.0 = t;
            Ok(h)
        }
        fn u(&mut self) -> Result<u64, String> {
            Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
        }
        fn f(&mut self) -> Result<f64, String> {
            Ok(f64::from_bits(self.u()?))
        }
        fn fs(&mut self) -> Result<Vec<f64>, String> {
            let n = self.u()? as usize;
            if self.0.len() / 8 < n {
                return Err("a start result is cut short".into());
            }
            (0..n).map(|_| self.f()).collect()
        }
    }
    let mut r = R(bytes);
    if r.take(8)? != MAGIC {
        return Err("not a start result of this ptmweight version".into());
    }
    let start_id = r.u()? as usize;
    let x0 = r.fs()?;
    let x = r.fs()?;
    let fun = r.f()?;
    let fl: Vec<bool> = r.take(7)?.iter().map(|&v| v != 0).collect();
    let len = r.u()? as usize;
    let message = String::from_utf8(r.take(len)?.to_vec()).map_err(|e| e.to_string())?;
    let nit = r.u()?;
    let nfev = r.u()?;
    let runtime_s = r.f()?;
    let m = r.fs()?;
    let constr_violation = r.f()?;
    let max_residual = r.f()?;
    let kkt = KktReport {
        stationarity: r.f()?,
        primal: r.f()?,
        dual: r.f()?,
        complementary: r.f()?,
        passed: fl[4],
        solver: fl[5],
    };
    if !r.0.is_empty() {
        return Err("a start result has trailing bytes".into());
    }
    Ok(StartOutcome {
        start_id,
        x0,
        x,
        fun,
        converged: fl[0],
        success: fl[1],
        message,
        nit,
        nfev,
        runtime_s,
        multipliers: fl[6].then_some(m),
        constr_violation,
        max_residual,
        feasible: fl[2],
        kkt,
        accepted: fl[3],
    })
}
