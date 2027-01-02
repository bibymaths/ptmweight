//! `ptmweight`: the static mode of KinOpt 0.14.0 and TFOpt 0.4.0 from the command line (spec §9).
//!
//! `ptmweight kinopt run <config.toml | study folder>`, `ptmweight tfopt run ...`, `ptmweight kinopt example <dir>`,
//! `ptmweight tfopt example <dir>`, `ptmweight kinopt|tfopt validate <config.toml | study folder>`,
//! `ptmweight kinopt entities`, `ptmweight tfopt ids-input`, `ptmweight check-bundle <zip | folder>`. Exit codes follow the Python tools:
//! 0 done; KinOpt 1 for a refused input, TFOpt 2 (1 when the selected fit did not succeed); `check-bundle` 1 for
//! an invalid bundle; 2 for a command line clap cannot read.
//!
//! The run's time (`created_utc` of run_config.json and the manifest) is the clock's, or `PTMWEIGHT_CREATED_UTC`
//! (`YYYY-MM-DDTHH:MM:SSZ`) when set, so tests and gates can fix it (`run::created_utc`).
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use indicatif::{ProgressBar, ProgressStyle};
use ptmweight_core::inputs::{kinopt, tfopt};
use ptmweight_core::kernels::Kernel;
use ptmweight_core::out::check::check_bundle;
use ptmweight_core::out::table::{Col, Table};
use ptmweight_core::out::WriteOptions;
use ptmweight_core::progress::ProgressEvent;
use ptmweight_core::run::{self, Plan, RunError, RunOutcome};
use ptmweight_core::warning::{py_gp, Warning};
use toml::Value;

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
        command: KinoptCommand,
    },
    /// TFOpt: TF -> mRNA weights.
    Tfopt {
        #[command(subcommand)]
        command: TfoptCommand,
    },
    /// Check a run bundle (zip or folder) against its contract (1.2, or 1.3 for a smooth run) and its manifest's hashes.
    CheckBundle {
        /// The bundle: `<run>.kinopt.zip`, `<run>.tfopt.zip`, or an unpacked bundle folder.
        path: PathBuf,
    },
}

#[derive(Subcommand)]
enum KinoptCommand {
    #[command(flatten)]
    Common(ToolCommand),
    /// List the names of old input files for `ptmweave map --key entity` (KinOpt `entities`).
    Entities {
        /// input1 with GeneID and Psite columns.
        #[arg(long)]
        input1: Option<PathBuf>,
        /// Legacy input2 (GeneID, Psite, Kinase).
        #[arg(long)]
        input2: Option<PathBuf>,
        /// The table to write.
        #[arg(short, long, default_value = "entities.csv")]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum TfoptCommand {
    #[command(flatten)]
    Common(ToolCommand),
    /// Write the entity table for `ptmweave map` from a study folder or data files (TFOpt `ids-input`).
    IdsInput {
        /// Study folder: writes its ids_input.csv.
        study: Option<PathBuf>,
        #[arg(long)]
        input1: Option<PathBuf>,
        #[arg(long)]
        input3: Option<PathBuf>,
        /// A legacy edge table whose names need ids too.
        #[arg(long)]
        input4: Option<PathBuf>,
        /// Default: ids_input.csv, in the study folder if one is given.
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum ToolCommand {
    /// Fit the model: a config.toml (its [paths] and inputs) or a study folder.
    Run(RunArgs),
    /// Read and check the inputs as `run` does, without fitting (the Python tool's `validate`).
    Validate {
        /// The tool's config.toml, or a study folder.
        path: PathBuf,
        /// The study's condition to check, if it has several.
        #[arg(long)]
        condition: Option<String>,
    },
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
        Command::Kinopt { command } => match command {
            KinoptCommand::Common(c) => tool(Tool::Kinopt, c),
            KinoptCommand::Entities {
                input1,
                input2,
                out,
            } => entities(input1.as_deref(), input2.as_deref(), &out),
        },
        Command::Tfopt { command } => match command {
            TfoptCommand::Common(c) => tool(Tool::Tfopt, c),
            TfoptCommand::IdsInput {
                study,
                input1,
                input3,
                input4,
                out,
            } => {
                let files: Vec<&Path> = [&input1, &input3, &input4]
                    .into_iter()
                    .filter_map(|p| p.as_deref())
                    .collect();
                ids_input(study.as_deref(), &files, out)
            }
        },
        Command::CheckBundle { path } => check(&path),
    }
}

fn error(msg: impl std::fmt::Display, code: u8) -> ExitCode {
    eprintln!("error: {msg}");
    ExitCode::from(code)
}

/// `YYYY-MM-DDTHH:MM:SSZ`: `PTMWEIGHT_CREATED_UTC`, or now.
fn created_utc() -> Result<String, String> {
    let fixed = std::env::var(run::CREATED_ENV).ok();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    run::created_utc(fixed.as_deref(), now)
}

fn tool(t: Tool, command: ToolCommand) -> ExitCode {
    match command {
        ToolCommand::Run(args) => run_command(t, &args),
        ToolCommand::Validate { path, condition } => validate(t, &path, condition.as_deref()),
        ToolCommand::Example {
            folder,
            n_starts,
            separate_files,
        } => example(t, &folder, n_starts, separate_files),
    }
}

fn validate(t: Tool, path: &Path, condition: Option<&str>) -> ExitCode {
    let checks = match t {
        Tool::Kinopt => ptmweight_core::validate::validate_kinopt(path, condition),
        Tool::Tfopt => ptmweight_core::validate::validate_tfopt(path, condition),
    };
    let checks = match checks {
        Ok(c) => c,
        // a path that does not exist: a failed check for both tools (TFOpt's `validate` ends with exit 1 there)
        Err(RunError::Input(e)) if !path.exists() => return error(e, 1),
        Err(RunError::Input(e)) => return error(e, t.input_code()),
        Err(RunError::Failed(e)) => return error(e, 1),
    };
    for c in &checks {
        println!("{}", c.line());
    }
    if ptmweight_core::validate::passed(&checks) {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// `kinopt entities`.
fn entities(input1: Option<&Path>, input2: Option<&Path>, out: &Path) -> ExitCode {
    let e = match kinopt::entities(input1, input2) {
        Ok(e) => e,
        Err(e) => return error(e.0, 1),
    };
    if let Err(err) = std::fs::write(out, e.table.csv()) {
        return error(format!("{}: {err}", out.display()), 1);
    }
    for label in &e.left_out {
        println!("left out: {label} (not one residue and position)");
    }
    println!(
        "{} entities in {out}; next: ptmweave map {out} --key entity -o ids.csv",
        e.table.rows(),
        out = out.display()
    );
    ExitCode::SUCCESS
}

/// `tfopt ids-input`: of a study folder (the other files are then not read, as in TFOpt), or of the data files.
fn ids_input(study: Option<&Path>, files: &[&Path], out: Option<PathBuf>) -> ExitCode {
    if let Some(folder) = study {
        let found = tfopt::study::study_root(folder)
            .and_then(|root| Ok((root, tfopt::study::entities(folder)?)));
        let (root, rows) = match found {
            Ok(f) => f,
            Err(e) => return error(e, 2),
        };
        let mut table = Table::new();
        for (j, name) in tfopt::study::IDS_COLUMNS.iter().enumerate() {
            table.set(name, Col::str(rows.iter().map(|r| r[j].clone())));
        }
        let out = out.unwrap_or_else(|| root.join(tfopt::study::IDS_INPUT));
        if let Err(e) = std::fs::write(&out, table.csv()) {
            return error(format!("{}: {e}", out.display()), 1);
        }
        let ids = out
            .parent()
            .map_or_else(PathBuf::new, Path::to_path_buf)
            .join(tfopt::study::IDS);
        println!(
            "{} entities in {out}; next: ptmweave map {out} -o {}",
            rows.len(),
            ids.display(),
            out = out.display()
        );
        return ExitCode::SUCCESS;
    }
    if files.is_empty() {
        return error(
            "name a study folder, or at least one of --input1, --input3 and --input4",
            2,
        );
    }
    let out = out.unwrap_or_else(|| "ids_input.csv".into());
    let table = match tfopt::ids::ids_input(files) {
        Ok(t) => t,
        Err(e) => return error(e, 1),
    };
    if let Err(e) = std::fs::write(&out, table.csv()) {
        return error(format!("{}: {e}", out.display()), 1);
    }
    println!(
        "{} entities in {out}; next: ptmweave map {out} --key {} -o ids.csv",
        table.rows(),
        tfopt::ids::KEY,
        out = out.display()
    );
    ExitCode::SUCCESS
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

/// Apply the run flags to the plan's settings; each change becomes a `cli_override` Warning (manifest).
fn overrides(plan: &mut Plan, args: &RunArgs) -> Vec<Warning> {
    let mut w = Vec::new();
    if let Some(n) = args.threads {
        let by = format!("--threads {n}");
        w.push(run::set_override(
            plan,
            "cli_override",
            "n_jobs",
            Value::Integer(n as i64),
            &by,
        ));
    }
    if args.no_plots {
        w.push(run::set_override(
            plan,
            "cli_override",
            "plots",
            Value::Boolean(false),
            "--no-plots",
        ));
    }
    if args.no_bundle {
        w.push(run::set_override(
            plan,
            "cli_override",
            "bundle",
            Value::Boolean(false),
            "--no-bundle",
        ));
    }
    w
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
    if args.png && !run::plots_on(&plan) {
        return error("--png draws the figures as PNG too, but the plots are off (plots = false or --no-plots)", code);
    }
    let threads = match run::threads(&plan) {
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
