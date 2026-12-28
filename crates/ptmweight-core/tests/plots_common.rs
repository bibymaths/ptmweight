//! Golden SVG test of the plots both tools share; every format renders, and twice gives the same bytes.
#![cfg(feature = "plots")]
mod golden;
use ptmweight_core::plots::common::{multistart_fun_vs_rank_runtime, StartRow};
use ptmweight_core::plots::PlotFormat;

#[test]
fn multistart_fun_vs_rank_runtime_golden() {
    let rows: Vec<StartRow> = (0..20)
        .map(|k| StartRow {
            rank: 20 - k,
            fun: 1.0 + 0.1 * (20 - k) as f64,
            runtime_s: 0.05 * k as f64,
            success: k != 3,
            constr_violation: if k == 7 { 1e-3 } else { 0.0 },
        })
        .collect();
    let all = [PlotFormat::Png, PlotFormat::Svg, PlotFormat::Pdf];
    let set = multistart_fun_vs_rank_runtime("General/multistart_fun_vs_rank_runtime", &rows, &all)
        .unwrap();
    let names: Vec<&str> = set.files.iter().map(|f| f.0.as_str()).collect();
    assert_eq!(
        names,
        [
            "General/multistart_fun_vs_rank_runtime.pdf",
            "General/multistart_fun_vs_rank_runtime.svg",
            "General/multistart_fun_vs_rank_runtime.png"
        ]
    );
    assert!(set.files[0].1.starts_with(b"%PDF"));
    assert!(set.files[2].1.starts_with(b"\x89PNG"));
    let again =
        multistart_fun_vs_rank_runtime("General/multistart_fun_vs_rank_runtime", &rows, &all)
            .unwrap();
    for (a, b) in set.files.iter().zip(&again.files) {
        if a.1 != b.1 {
            let i = a.1.iter().zip(&b.1).position(|(x, y)| x != y).unwrap_or(0);
            let ctx = |v: &[u8]| {
                String::from_utf8_lossy(&v[i.saturating_sub(200)..(i + 600).min(v.len())])
                    .to_string()
            };
            panic!(
                "{} differs at byte {i}:\n{}\n---\n{}",
                a.0,
                ctx(&a.1),
                ctx(&b.1)
            );
        }
    }
    golden::check("multistart_fun_vs_rank_runtime", &set.files[1].1);
    // no finite objective: the "no data" plot
    let none = multistart_fun_vs_rank_runtime("m", &[], &[PlotFormat::Svg]).unwrap();
    assert!(String::from_utf8_lossy(&none.files[0].1).contains("no data"));
}
