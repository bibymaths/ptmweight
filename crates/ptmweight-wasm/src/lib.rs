//! wasm-bindgen bindings (docs/spec.md §9). Grown by docs/plan.md.
use wasm_bindgen::prelude::*;
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").into()
}
