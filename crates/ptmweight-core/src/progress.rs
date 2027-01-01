//! The progress stream of a run (spec §9): one `ProgressEvent` type for the CLI (indicatif), the Python callbacks
//! and the wasm worker. Events only report; they never change a result.

/// One step of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgressEvent {
    /// A stage begins.
    Stage(Stage),
    /// `done` of `total` multistart starts have finished (in any order: starts run in parallel).
    Start {
        /// How many have finished.
        done: usize,
        /// How many there are.
        total: usize,
    },
    /// `done` of `total` points of the smooth mode's front have finished.
    FrontPoint {
        /// How many have finished.
        done: usize,
        /// How many there are.
        total: usize,
    },
}

/// The stages of a static run, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Reading and preparing the inputs.
    Inputs,
    /// Fitting the multistart's starts.
    Fit,
    /// Polishing the best start (TFOpt).
    Polish,
    /// The smooth mode's front and its chosen point (spec §6).
    Front,
    /// Writing the results (workbook, tables).
    Results,
    /// Drawing the plots.
    Plots,
    /// Writing the network exports.
    Exports,
    /// Writing the run bundle.
    Bundle,
}

impl Stage {
    /// The stage as the progress line shows it.
    pub fn as_str(self) -> &'static str {
        match self {
            Stage::Inputs => "reading the inputs",
            Stage::Fit => "fitting the starts",
            Stage::Polish => "polishing the best start",
            Stage::Front => "building the time-resolved front",
            Stage::Results => "writing the results",
            Stage::Plots => "drawing the plots",
            Stage::Exports => "writing the network exports",
            Stage::Bundle => "writing the run bundle",
        }
    }
}

/// The receiver of the events; `Sync` because starts finish on several threads.
pub type Progress<'a> = &'a (dyn Fn(ProgressEvent) + Sync);

/// Send `e` to `p`, if there is one.
pub fn emit(p: Option<Progress>, e: ProgressEvent) {
    if let Some(f) = p {
        f(e);
    }
}
