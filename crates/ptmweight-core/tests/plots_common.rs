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

/// Objectives that agree to 10 digits (all starts at one optimum, as on Pinto2023) still get y tick labels: short
/// offsets from a base value named in the axis title (as matplotlib's offset notation), each distinct and naming
/// its value.
#[test]
fn near_equal_objectives_get_distinct_y_ticks() {
    let (lo, hi) = (1.229553678996152, 1.2295536790845643);
    let (offset, ticks) = ptmweight_core::plots::common::value_ticks(lo, hi);
    let offset = offset.expect("an offset for 10 agreeing digits");
    let base: f64 = offset.parse().unwrap();
    assert!(ticks.len() >= 3, "{ticks:?}");
    for w in ticks.windows(2) {
        assert!(w[0].0 < w[1].0 && w[0].1 != w[1].1, "{ticks:?}");
    }
    for (v, label) in &ticks {
        assert!(*v >= lo && *v <= hi, "{v} outside");
        assert!(label.len() <= 6, "{label} too long");
        let back = base + label.parse::<f64>().unwrap();
        assert!(
            (back - v).abs() <= 1e-3 * (hi - lo),
            "{offset} + {label} for {v}"
        );
    }
    // an ordinary range: no offset, short labels
    let (offset, t) = ptmweight_core::plots::common::value_ticks(0.5, 2.3);
    assert_eq!(offset, None);
    assert_eq!(
        t.iter().map(|x| x.1.as_str()).collect::<Vec<_>>(),
        ["0.5", "1", "1.5", "2"]
    );
}
