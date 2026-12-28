//! Gate harness (A1, PCHIP): reads `[{"x": [...], "y": [...], "q": [...]}, ...]` on stdin and writes the values at
//! `q` as a JSON list of lists on stdout. Driven by `gates/a1_pchip.py`.
use std::io::Read;

use ptmweight_core::pchip::Pchip;
use serde_json::Value;

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let cases: Vec<Value> = serde_json::from_str(&s).unwrap();
    let out: Vec<Vec<f64>> = cases
        .iter()
        .map(|c| {
            let p = Pchip::new(&floats(&c["x"]), &floats(&c["y"])).unwrap();
            floats(&c["q"]).iter().map(|&q| p.eval(q)).collect()
        })
        .collect();
    println!("{}", serde_json::to_string(&out).unwrap());
}
