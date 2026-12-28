//! `ptmweight`: the static mode of KinOpt 0.14.0 and TFOpt 0.4.0 from the command line (spec §9).
//!
//! `ptmweight kinopt run <config.toml | study folder>`, `ptmweight tfopt run ...`, `ptmweight kinopt example <dir>`,
//! `ptmweight tfopt example <dir>`, `ptmweight check-bundle <zip | folder>`. Exit codes follow the Python tools:
//! 0 done; KinOpt 1 for a refused input, TFOpt 2 (1 when the selected fit did not succeed); `check-bundle` 1 for
//! an invalid bundle; 2 for a command line clap cannot read.
//!
//! The run's time (`created_utc` of run_config.json and the manifest) is the clock's, or `PTMWEIGHT_CREATED_UTC`
//! (`YYYY-MM-DDTHH:MM:SSZ`) when set, so tests and gates can fix it.
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use indicatif::{ProgressBar, ProgressStyle};
use ptmweight_core::kernels::Kernel;
use ptmweight_core::out::check::check_bundle;
use ptmweight_core::out::WriteOptions;
use ptmweight_core::progress::ProgressEvent;
use ptmweight_core::run::{self, Plan, RunError, RunOutcome};
use ptmweight_core::warning::{py_gp, Warning};
use toml::Value;

/// The environment variable that fixes the run's time.
const CREATED_ENV: &str = "PTMWEIGHT_CREATED_UTC";

#[derive(Parser)]
#[command(
    name = "ptmweight",
    version,
    about = "KinOpt and TFOpt in Rust: kinase and TF weights"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// KinOpt: kinase -> phosphosite weights.
    Kinopt {
        #[command(subcommand)]
        command: ToolCommand,
    },
    /// TFOpt: TF -> mRNA weights.
    Tfopt {
        #[command(subcommand)]
        command: ToolCommand,
    },
    /// Check a run bundle (zip or folder) against its contract (1.2) and its manifest's hashes.
    CheckBundle {
        /// The bundle: `<run>.kinopt.zip`, `<run>.tfopt.zip`, or an unpacked bundle folder.
        path: PathBuf,
    },
}

#[derive(Subcommand)]
enum ToolCommand {
    /// Fit the model: a config.toml (its [paths] and inputs) or a study folder.
    Run(RunArgs),
    /// Write the invented example project of the Python tool's `example` command.
    Example {
        folder: PathBuf,
        /// Multistart starts in the example's settings.
        #[arg(long, default_value_t = 4)]
        n_starts: i64,
        /// TFOpt: write the inputs as separate files (config.toml, two CSV files, a network) instead of a study.
        #[arg(long)]
        separate_files: bool,
    },
}

#[derive(Args)]
struct RunArgs {
    /// The tool's config.toml, or a study folder (results in `<study>/results_kinopt` / `results_tfopt`).
    path: PathBuf,
    /// The study's condition to fit, if it has several.
    #[arg(long)]
    condition: Option<String>,
    /// Threads of the multistart (overrides `n_jobs`; default: `n_jobs`, -1 = every core).
    #[arg(long)]
    threads: Option<usize>,
    /// The kernel of the objective: auto, scalar, avx2, neon or simd128 (all give the same bits).
    #[arg(long, default_value = "auto")]
    kernel: String,
    /// Skip the figures (overrides `plots`).
    #[arg(long)]
    no_plots: bool,
    /// Skip the run bundle (overrides `bundle`).
    #[arg(long)]
    no_bundle: bool,
    /// Also draw the figures as PNG.
    #[arg(long)]
    png: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Tool {
    Kinopt,
    Tfopt,
}

impl Tool {
    fn name(self) -> &'static str {
        match self {
            Tool::Kinopt => "kinopt",
            Tool::Tfopt => "tfopt",
        }
    }
    /// The exit code of a refused input (KinOpt's `InputError` → 1, TFOpt's `ValueError` / `InputError` → 2).
    fn input_code(self) -> u8 {
        match self {
            Tool::Kinopt => 1,
            Tool::Tfopt => 2,
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Command::Kinopt { command } => tool(Tool::Kinopt, command),
        Command::Tfopt { command } => tool(Tool::Tfopt, command),
        Command::CheckBundle { path } => check(&path),
    }
}

fn error(msg: impl std::fmt::Display, code: u8) -> ExitCode {
    eprintln!("error: {msg}");
    ExitCode::from(code)
}

/// `YYYY-MM-DDTHH:MM:SSZ`: `PTMWEIGHT_CREATED_UTC`, or now.
fn created_utc() -> Result<String, String> {
    if let Ok(v) = std::env::var(CREATED_ENV) {
        let ok = v.len() == 20
            && v.bytes().enumerate().all(|(i, b)| match i {
                4 | 7 => b == b'-',
                10 => b == b'T',
                13 | 16 => b == b':',
                19 => b == b'Z',
                _ => b.is_ascii_digit(),
            });
        if !ok {
            return Err(format!(
                "{CREATED_ENV} must be YYYY-MM-DDTHH:MM:SSZ, got {v:?}"
            ));
        }
        return Ok(v);
    }
    let t = time::OffsetDateTime::now_utc();
    Ok(format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        t.year(),
        u8::from(t.month()),
        t.day(),
        t.hour(),
        t.minute(),
        t.second()
    ))
}

fn tool(t: Tool, command: ToolCommand) -> ExitCode {
    match command {
        ToolCommand::Run(args) => run_command(t, &args),
        ToolCommand::Example {
            folder,
            n_starts,
            separate_files,
        } => example(t, &folder, n_starts, separate_files),
    }
}

fn example(t: Tool, folder: &Path, n_starts: i64, separate_files: bool) -> ExitCode {
    let created = match created_utc() {
        Ok(c) => c,
        Err(e) => return error(e, 1),
    };
    let done = match t {
        Tool::Kinopt if separate_files => {
            return error(
                "--separate-files is TFOpt's (the KinOpt example is separate files)",
                1,
            )
        }
        Tool::Kinopt => {
            ptmweight_core::examples::write_kinopt_example(folder, n_starts).map(|cfg| {
                format!(
                    "example project in {}: run it with `ptmweight kinopt run {}`",
                    folder.display(),
                    cfg.display()
                )
            })
        }
        Tool::Tfopt => {
            // Python's `isoformat(timespec="seconds")` of a UTC time
            let iso = format!("{}+00:00", &created[..19]);
            ptmweight_core::examples::write_tfopt_example(folder, n_starts, separate_files, &iso)
                .map(|p| {
                    if separate_files {
                        format!(
                            "example project in {}: run it with `ptmweight tfopt run {}`",
                            folder.display(),
                            p.display()
                        )
                    } else {
                        format!(
                            "example study in {}: run it with `ptmweight tfopt run {}`",
                            p.display(),
                            p.display()
                        )
                    }
                })
        }
    };
    match done {
        Ok(msg) => {
            println!("{msg}");
            ExitCode::SUCCESS
        }
        Err(e) => error(e, 1),
    }
}

/// The value of a setting as given, for the override records.
fn shown(v: Option<&Value>) -> String {
    v.map_or("(not set)".into(), |v| v.to_string())
}

/// Apply the run flags to the plan's settings; each change becomes a `cli_override` Warning (manifest).
fn overrides(plan: &mut Plan, args: &RunArgs) -> Vec<Warning> {
    let mut w = Vec::new();
    let mut set = |plan: &mut Plan, key: &str, v: Value, flag: String| {
        let before = shown(plan.settings.get(key));
        w.push(Warning::new(
            "cli_override",
            format!("{key} = {v} from {flag} (the settings gave {before})"),
        ));
        plan.settings.insert(key.into(), v);
    };
    if let Some(n) = args.threads {
        set(
            plan,
            "n_jobs",
            Value::Integer(n as i64),
            format!("--threads {n}"),
        );
    }
    if args.no_plots {
        set(plan, "plots", Value::Boolean(false), "--no-plots".into());
    }
    if args.no_bundle {
        set(plan, "bundle", Value::Boolean(false), "--no-bundle".into());
    }
    w
}

/// The thread count of `n_jobs` (joblib's meaning: -1 every core, -2 all but one, ...).
fn threads_of(n_jobs: i64) -> Result<usize, String> {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as i64;
    match n_jobs {
        0 => Err("n_jobs = 0 is not a number of workers; use a count, or -1 for every core".into()),
        n if n > 0 => Ok(n as usize),
        n => Ok((cores + 1 + n).max(1) as usize),
    }
}

fn run_command(t: Tool, args: &RunArgs) -> ExitCode {
    let code = t.input_code();
    let kernel = match Kernel::parse(&args.kernel) {
        Ok(k) => k,
        Err(e) => return error(e, code),
    };
    let created = match created_utc() {
        Ok(c) => c,
        Err(e) => return error(e, code),
    };
    let plan = match t {
        Tool::Kinopt => run::kinopt_plan(&args.path, args.condition.as_deref()),
        Tool::Tfopt => run::tfopt_plan(&args.path, args.condition.as_deref()),
    };
    let mut plan = match plan {
        Ok(p) => p,
        Err(e) => return error(e, code),
    };
    let extra = overrides(&mut plan, args);
    let plots_on = !matches!(plan.settings.get("plots"), Some(Value::Boolean(false)));
    if args.png && !plots_on {
        return error("--png draws the figures as PNG too, but the plots are off (plots = false or --no-plots)", code);
    }
    let n_jobs = match plan.settings.get("n_jobs") {
        None => -1,
        Some(Value::Integer(i)) => *i,
        Some(v) => return error(format!("n_jobs must be an integer, got {v}"), code),
    };
    let threads = match threads_of(n_jobs) {
        Ok(n) => n,
        Err(e) => return error(e, code),
    };
    if let Err(e) = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
    {
        return error(format!("cannot start {threads} threads: {e}"), 1);
    }
    let bar = ProgressBar::new_spinner();
    bar.set_style(
        ProgressStyle::with_template("{spinner} {msg} {pos}/{len} [{elapsed_precise}]")
            .unwrap_or_else(|_| ProgressStyle::default_spinner()),
    );
    let progress = |e: ProgressEvent| match e {
        ProgressEvent::Stage(s) => {
            bar.set_message(s.as_str());
            bar.tick();
        }
        ProgressEvent::Start { done, total } | ProgressEvent::FrontPoint { done, total } => {
            bar.set_length(total as u64);
            bar.set_position(done as u64);
        }
    };
    let opts = WriteOptions {
        created_utc: &created,
        png: args.png,
        progress: Some(&progress),
    };
    let result = match t {
        Tool::Kinopt => run::run_kinopt(&plan, kernel, &extra, &opts),
        Tool::Tfopt => run::run_tfopt(&plan, kernel, &extra, &opts),
    };
    bar.finish_and_clear();
    match result {
        Ok(o) => report(t, &o),
        Err(RunError::Input(e)) => error(e, code),
        Err(RunError::Failed(e)) => error(e, 1),
    }
}

fn report(t: Tool, o: &RunOutcome) -> ExitCode {
    let best = py_gp(o.best_objective, 10);
    match t {
        Tool::Kinopt => println!(
            "best objective {best} (start {}); results in {}",
            o.selected_start,
            o.results_dir.display()
        ),
        Tool::Tfopt => println!(
            "best objective {best} (start {}; {}); results in {}",
            o.selected_start,
            if o.accepted {
                "accepted"
            } else {
                "NOT accepted"
            },
            o.results_dir.display()
        ),
    }
    if let Some(b) = &o.bundle {
        println!("run bundle: {}", b.display());
    }
    if t == Tool::Tfopt && !o.success {
        return ExitCode::from(1);
    }
    let _ = t.name();
    ExitCode::SUCCESS
}

fn check(path: &Path) -> ExitCode {
    let r = check_bundle(path);
    for w in &r.warnings {
        println!("warning: {w}");
    }
    for e in &r.errors {
        println!("error: {e}");
    }
    println!(
        "{}: {} ({} errors)",
        path.display(),
        if r.ok { "ok" } else { "INVALID" },
        r.errors.len()
    );
    if r.ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
