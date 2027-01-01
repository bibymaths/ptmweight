//! One layer of the model (spec §1) in the kernel layout of spec §7.
//!
//! Every series is a row of `tp` values (T padded with zeros to a multiple of `W`), one contiguous `Vec<f64>` per
//! matrix. Edges are CSR over targets, components CSR over regulators.
//!
//! Parameter layout (ours; reports use the Python tool's order): α of every edge in target order (θ index = edge
//! index); then, with `baseline_share`, one share b per target in target order; then β of every regulator with several components, in
//! regulator order. A regulator with one component has β = 1 and no free parameter.

/// SIMD width in f64 lanes; rows are padded to a multiple of it.
pub const W: usize = 4;

/// A layer as the input layer builds it, before the kernel layout.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerSpec {
    /// The used times, in minutes.
    pub times: Vec<f64>,
    /// The targets' names (sites or mRNAs).
    pub targets: Vec<String>,
    /// One series per target.
    pub observed: Vec<Vec<f64>>,
    /// The regulators' names (kinases or TFs).
    pub regulators: Vec<String>,
    /// Per regulator: its components (name, series), the base series first.
    pub components: Vec<Vec<(String, Vec<f64>)>>,
    /// Per target: its regulators, by index, in the order of the target's α.
    pub edges: Vec<Vec<usize>>,
    /// Fit a baseline share b per target.
    pub baseline_share: bool,
}

/// A layer in the kernel layout.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    /// The used times, in minutes.
    pub times: Vec<f64>,
    /// The number of times T.
    pub t: usize,
    /// T padded to a multiple of `W`.
    pub tp: usize,
    /// The targets' names.
    pub targets: Vec<String>,
    /// The regulators' names.
    pub regulators: Vec<String>,
    /// The components' names, in regulator order.
    pub component_names: Vec<String>,
    /// Observed, `n_targets × tp`.
    pub y: Vec<f64>,
    /// Components, `n_components × tp`, in regulator order.
    pub x: Vec<f64>,
    /// CSR over targets: the edges of target k are `edge_ptr[k]..edge_ptr[k + 1]`.
    pub edge_ptr: Vec<usize>,
    /// The regulator of each edge.
    pub edge_reg: Vec<usize>,
    /// CSR over regulators: the components of regulator j are `comp_ptr[j]..comp_ptr[j + 1]`.
    pub comp_ptr: Vec<usize>,
    /// Per regulator, the range of its β in θ (empty for a single component).
    pub beta_ptr: Vec<usize>,
    /// A baseline share b per target is fitted.
    pub baseline_share: bool,
}

fn pad(row: &[f64], tp: usize, out: &mut Vec<f64>) {
    out.extend_from_slice(row);
    out.resize(out.len() + tp - row.len(), 0.0);
}

fn check(what: &str, name: &str, row: &[f64], t: usize) -> Result<(), String> {
    if row.len() != t {
        return Err(format!(
            "{what} of {name} has {} values for {t} times",
            row.len()
        ));
    }
    match row.iter().position(|v| !v.is_finite()) {
        Some(i) => Err(format!("{what} of {name} is not finite at time {i}")),
        None => Ok(()),
    }
}

impl Layer {
    /// The kernel layout of a layer; refuses series of the wrong length or with non-finite values.
    pub fn new(s: LayerSpec) -> Result<Self, String> {
        let t = s.times.len();
        let tp = t.div_ceil(W) * W;
        let n_reg = s.regulators.len();
        let mut y = Vec::with_capacity(s.targets.len() * tp);
        for (name, row) in s.targets.iter().zip(&s.observed) {
            check("observed series", &format!("target {name}"), row, t)?;
            pad(row, tp, &mut y);
        }
        let (mut edge_ptr, mut edge_reg) = (vec![0], Vec::new());
        for (name, regs) in s.targets.iter().zip(&s.edges) {
            if regs.is_empty() {
                return Err(format!("target {name} has no regulator"));
            }
            if let Some(r) = regs.iter().find(|&&r| r >= n_reg) {
                return Err(format!("target {name} names regulator {r} of {n_reg}"));
            }
            edge_reg.extend_from_slice(regs);
            edge_ptr.push(edge_reg.len());
        }
        let n_alpha = edge_reg.len() + if s.baseline_share { s.targets.len() } else { 0 };
        let (mut x, mut comp_ptr, mut beta_ptr, mut component_names) =
            (Vec::new(), vec![0], vec![n_alpha], Vec::new());
        for (name, comps) in s.regulators.iter().zip(&s.components) {
            if comps.is_empty() {
                return Err(format!("regulator {name} has no series"));
            }
            for (cname, row) in comps {
                check("series", &format!("{name} component {cname}"), row, t)?;
                pad(row, tp, &mut x);
                component_names.push(cname.clone());
            }
            comp_ptr.push(component_names.len());
            let free = if comps.len() > 1 { comps.len() } else { 0 };
            beta_ptr.push(beta_ptr.last().unwrap() + free);
        }
        Ok(Layer {
            times: s.times,
            t,
            tp,
            targets: s.targets,
            regulators: s.regulators,
            component_names,
            y,
            x,
            edge_ptr,
            edge_reg,
            comp_ptr,
            beta_ptr,
            baseline_share: s.baseline_share,
        })
    }

    /// The layer without time index `m` (the cross-validation folds of the smooth mode, spec §6 Selection): every
    /// series loses its value at `m` and is padded again.
    pub fn without_time(&self, m: usize) -> Layer {
        assert!(m < self.t, "time index {m} of {}", self.t);
        let t = self.t - 1;
        let tp = t.div_ceil(W) * W;
        let drop = |rows: &[f64]| {
            let mut out = Vec::with_capacity(rows.len() / self.tp * tp);
            for row in rows.chunks(self.tp) {
                let kept: Vec<f64> = (0..self.t).filter(|&i| i != m).map(|i| row[i]).collect();
                pad(&kept, tp, &mut out);
            }
            out
        };
        let mut times = self.times.clone();
        times.remove(m);
        Layer {
            times,
            t,
            tp,
            targets: self.targets.clone(),
            regulators: self.regulators.clone(),
            component_names: self.component_names.clone(),
            y: drop(&self.y),
            x: drop(&self.x),
            edge_ptr: self.edge_ptr.clone(),
            edge_reg: self.edge_reg.clone(),
            comp_ptr: self.comp_ptr.clone(),
            beta_ptr: self.beta_ptr.clone(),
            baseline_share: self.baseline_share,
        }
    }

    /// Number of α (and b) parameters.
    pub fn n_alpha(&self) -> usize {
        self.beta_ptr[0]
    }

    /// The number of parameters of θ.
    pub fn n_params(&self) -> usize {
        *self.beta_ptr.last().unwrap()
    }

    /// The number of targets.
    pub fn n_targets(&self) -> usize {
        self.targets.len()
    }
}
