//! PyO3 bindings: `ptmweight.KinOpt` / `ptmweight.TFOpt` (docs/spec.md §9). Grown by docs/plan.md.
use pyo3::prelude::*;

#[pymodule]
fn _ptmweight(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
