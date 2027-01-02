//! TFOpt's readout figures (spec §9): the plotted data of each figure on small invented tables, and a render smoke
//! test. The data are `tfopt.fitanalysis.figures.make_figures`' (TFOpt 0.4.0).
#![cfg(all(feature = "plots", not(target_arch = "wasm32")))]
use ptmweight_core::out::table::{Col, Table};
use ptmweight_core::plots::tfopt_readout::*;
use ptmweight_core::plots::PlotFormat;

const NAN: f64 = f64::NAN;

fn f(v: &[f64]) -> Col {
    Col::F64(v.iter().map(|x| (!x.is_nan()).then_some(*x)).collect())
}

fn s(v: &[&str]) -> Col {
    Col::str(v.iter().copied())
}

/// In the analysis' order (total load descending, missing last).
fn load() -> Table {
    Table::new()
        .col("tf", s(&["A", "B", "C", "D", "E"]))
        .col("n_targets", Col::i64([3, 2, 2, 1, 1]))
        .col("total_load_auc_abs", f(&[9.0, 4.0, 4.0, 1.0, NAN]))
        .col("activating_auc", f(&[6.0, 0.0, 4.0, 1.0, NAN]))
        .col("suppressing_auc", f(&[-3.0, -4.0, 0.0, 0.0, NAN]))
        .col("frac_beta_at_bound", f(&[0.5, NAN, 1.0, 0.0, 0.5]))
}

fn dominance(shares: &[f64]) -> Table {
    Table::new()
        .col("mrna", Col::str((0..shares.len()).map(|i| format!("g{i}"))))
        .col("dominant_overall_share", f(shares))
}

fn knockout() -> Table {
    Table::new()
        .col("mrna", s(&["G2", "G2", "G1", "G3", "G4"]))
        .col("tf", s(&["A", "B", "A", "C", "C"]))
        .col("delta_auc", f(&[5.0, -3.0, 0.0, 1.0, NAN]))
        .col("peak_effect", f(&[0.5, 2.0, 2.0, 0.1, NAN]))
}

fn edges() -> Table {
    Table::new()
        .col("mrna", s(&["G2", "G2", "G1", "G3", "G4"]))
        .col("tf", s(&["A", "B", "A", "C", "C"]))
        .col("alpha", f(&[0.4, 0.6, 1.0, 0.0, 1.0]))
        .col("signed_auc", f(&[2.0, -1.0, 3.0, 0.0, NAN]))
}

fn fit() -> Table {
    Table::new()
        .col("mrna", s(&["G1", "G2", "G3"]))
        .col("observed_auc", f(&[1.0, 5.0, NAN]))
        .col("estimated_auc", f(&[2.0, 4.0, 3.0]))
}

fn named(v: &[(&str, f64)]) -> Vec<(String, f64)> {
    v.iter().map(|(n, x)| (n.to_string(), *x)).collect()
}

#[test]
fn load_ranking_takes_the_largest_first_ties_in_table_order() {
    assert_eq!(
        ranked_load(&load(), 3),
        named(&[("A", 9.0), ("B", 4.0), ("C", 4.0)])
    );
    assert_eq!(ranked_load(&load(), 25).len(), 4); // E has no load
    assert!(ranked_load(&Table::new(), 25).is_empty());
}

#[test]
fn load_scatters_keep_complete_rows_and_label_the_top_n_by_load() {
    let p = load_scatter(&load(), "n_targets", 2);
    assert_eq!(
        p.iter()
            .map(|p| (p.name.as_str(), p.x, p.y))
            .collect::<Vec<_>>(),
        vec![
            ("A", 3.0, 9.0),
            ("B", 2.0, 4.0),
            ("C", 2.0, 4.0),
            ("D", 1.0, 1.0)
        ]
    );
    assert_eq!(
        p.iter().map(|p| p.label).collect::<Vec<_>>(),
        [true, true, false, false]
    );
    let p = load_scatter(&load(), "frac_beta_at_bound", 2);
    assert_eq!(
        p.iter()
            .map(|p| (p.name.as_str(), p.label))
            .collect::<Vec<_>>(),
        vec![("A", true), ("C", true), ("D", false)]
    );
}

#[test]
fn dominance_histogram_has_20_bins_on_0_to_1() {
    let h = dominance_histogram(&dominance(&[0.0, 0.04, 0.05, 0.5, 0.99, 1.0, NAN]));
    assert_eq!(h.counts.len(), 20);
    assert_eq!((h.edges.len(), h.edges[0], h.edges[20]), (21, 0.0, 1.0));
    let mut want = vec![0; 20];
    (want[0], want[1], want[10], want[19]) = (2, 1, 1, 2);
    assert_eq!(h.counts, want);
    assert_eq!(dominance_histogram(&dominance(&[])).counts, vec![0; 20]);
}

/// `np.histogram(v, 25)`: equal bins over [min, max], the last closed; one value: value ± 0.5; none: [0, 1].
#[test]
fn knockout_histogram_has_25_bins_over_the_data() {
    let h = knockout_histogram(&knockout());
    assert_eq!((h.counts.len(), h.edges[0], h.edges[25]), (25, -3.0, 5.0));
    assert_eq!(h.counts.iter().sum::<usize>(), 4);
    assert_eq!(
        (h.counts[0], h.counts[9], h.counts[12], h.counts[24]),
        (1, 1, 1, 1)
    );
    let one = Table::new().col("delta_auc", f(&[2.0, 2.0]));
    let h = knockout_histogram(&one);
    assert_eq!((h.edges[0], h.edges[25], h.counts[12]), (1.5, 2.5, 2));
    let h = knockout_histogram(&Table::new());
    assert_eq!(
        (h.edges[0], h.edges[25], h.counts.iter().sum::<usize>()),
        (0.0, 1.0, 0)
    );
}

/// `groupby('mRNA').peak_effect.max()` (keys sorted), then `nlargest`: ties go to the first name.
#[test]
fn target_sensitivity_is_the_largest_removal_effect_per_target() {
    assert_eq!(
        target_sensitivity(&knockout(), 25),
        named(&[("G1", 2.0), ("G2", 2.0), ("G3", 0.1)])
    );
    assert_eq!(target_sensitivity(&knockout(), 1), named(&[("G1", 2.0)]));
    assert!(target_sensitivity(&Table::new(), 25).is_empty());
}

/// `dropna(...).head(top_n)`: the table's order, which is total load descending.
#[test]
fn activating_suppressing_takes_the_head_of_the_table() {
    let got = activating_suppressing(&load(), 3);
    assert_eq!(
        got,
        vec![
            ("A".to_string(), 6.0, -3.0),
            ("B".to_string(), 0.0, -4.0),
            ("C".to_string(), 4.0, 0.0)
        ]
    );
    assert_eq!(activating_suppressing(&load(), 25).len(), 4);
    assert!(activating_suppressing(&Table::new(), 25).is_empty());
}

#[test]
fn fit_points_are_the_complete_pairs() {
    assert_eq!(
        fit_points(&fit()),
        vec![("G1".to_string(), 1.0, 2.0), ("G2".to_string(), 5.0, 4.0)]
    );
    assert!(fit_points(&Table::new()).is_empty());
}

fn signs(n: &Network) -> Vec<(&str, &str, Option<i8>, f64)> {
    let mut v: Vec<_> = n
        .edges
        .iter()
        .map(|e| {
            (
                n.tfs[e.tf].as_str(),
                n.targets[e.target].as_str(),
                e.sign,
                e.weight,
            )
        })
        .collect();
    v.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
    v
}

#[test]
fn contribution_network_signs_are_the_signed_auc() {
    let n = network(&edges(), &knockout(), Mode::Contribution);
    assert_eq!((n.tfs.len(), n.targets.len()), (3, 4));
    assert_eq!(
        signs(&n),
        vec![
            ("A", "G1", Some(1), 3.0),
            ("A", "G2", Some(1), 2.0),
            ("B", "G2", Some(-1), 1.0),
            ("C", "G3", Some(0), 0.0),
            ("C", "G4", None, 1.0), // no signal: |α|
        ]
    );
}

#[test]
fn knockout_network_signs_are_the_delta_auc() {
    let n = network(&edges(), &knockout(), Mode::Knockout);
    assert_eq!(
        signs(&n),
        vec![
            ("A", "G1", Some(0), 0.0),
            ("A", "G2", Some(1), 5.0),
            ("B", "G2", Some(-1), 3.0),
            ("C", "G3", Some(1), 1.0),
            ("C", "G4", None, 1.0),
        ]
    );
    let none = network(&Table::new(), &Table::new(), Mode::Knockout);
    assert!(none.tfs.is_empty() && none.edges.is_empty());
}

/// Each column is ordered by the mean place of its neighbours, which keeps a TF's targets together.
#[test]
fn network_columns_are_ordered_by_their_neighbours() {
    let t = Table::new()
        .col("mrna", s(&["t1", "t2", "t3"]))
        .col("tf", s(&["A", "B", "A"]))
        .col("alpha", f(&[1.0, 1.0, 1.0]))
        .col("signed_auc", f(&[1.0, 1.0, 1.0]));
    let n = network(&t, &Table::new(), Mode::Contribution);
    assert_eq!(n.tfs, ["A", "B"]);
    assert_eq!(n.targets, ["t1", "t3", "t2"]);
}

const NAMES: [&str; 10] = [
    "regulatory_load_rankings",
    "breadth_vs_load",
    "beta_bound_pressure",
    "dominance_distribution",
    "target_sensitivity",
    "knockout_distribution",
    "activating_suppressing",
    "observed_estimated_auc",
    "network_contribution",
    "network_knockout",
];

fn tables() -> Vec<(&'static str, Table)> {
    vec![
        ("regulatory_load", load()),
        ("target_dominant_regulators", dominance(&[0.2, 0.9])),
        ("knockout_effects", knockout()),
        ("edge_contributions", edges()),
        ("fit_quality", fit()),
    ]
}

#[test]
fn renders_ten_figures_as_valid_svg_and_png_deterministically() {
    let fmts = [PlotFormat::Svg, PlotFormat::Png];
    let empty: Vec<(&'static str, Table)> = tables()
        .into_iter()
        .map(|(n, _)| (n, Table::new()))
        .collect();
    for t in [tables(), empty] {
        let a = readout_plots(&t, 3, &fmts).unwrap();
        let want: Vec<String> = NAMES
            .iter()
            .flat_map(|n| [format!("tfopt_{n}.svg"), format!("tfopt_{n}.png")])
            .collect();
        assert_eq!(
            a.files.iter().map(|f| f.0.clone()).collect::<Vec<_>>(),
            want
        );
        for (path, bytes) in &a.files {
            if path.ends_with(".png") {
                assert!(bytes.starts_with(b"\x89PNG"), "{path}");
            } else {
                let svg = std::str::from_utf8(bytes).unwrap();
                resvg::usvg::Tree::from_str(svg, &Default::default())
                    .unwrap_or_else(|e| panic!("{path}: {e}"));
                assert!(!svg.contains("NaN") && !svg.contains("inf\""), "{path}");
            }
        }
        assert_eq!(a, readout_plots(&t, 3, &fmts).unwrap());
    }
}

/// Names from the data cannot break the XML; empty cases say why.
#[test]
fn names_are_escaped_and_empty_figures_say_so() {
    let mut t = tables();
    t[0].1.set("tf", s(&["<a&\"b>", "B", "C", "D", "E"]));
    let set = readout_plots(&t, 5, &[PlotFormat::Svg]).unwrap();
    let svg = String::from_utf8(set.files[0].1.clone()).unwrap();
    assert!(svg.contains("&lt;a&amp;&quot;b&gt;"));
    let empty: Vec<(&'static str, Table)> = tables()
        .into_iter()
        .map(|(n, _)| (n, Table::new()))
        .collect();
    let set = readout_plots(&empty, 5, &[PlotFormat::Svg]).unwrap();
    for (i, msg) in [(0, "No complete signals"), (8, "No TF–target edges")] {
        assert!(
            String::from_utf8(set.files[i].1.clone())
                .unwrap()
                .contains(msg),
            "{msg}"
        );
    }
}
