//! R103: the smooth figures from hand-made data: a target whose α varies in time gets its path, a flat one says
//! "no variation", and the embeddings do not depend on anything but the data and the seed.
#![cfg(feature = "plots")]

use ptmweight_core::plots::smooth::{embed, smooth_plots, Method, SmoothPlotData};
use ptmweight_core::plots::PlotFormat;

fn data() -> SmoothPlotData {
    let t = 8;
    let times: Vec<f64> = (0..t).map(|m| m as f64 * 10.0).collect();
    // target A: two edges trading weight over time; target B: two flat edges
    let up: Vec<f64> = (0..t)
        .map(|m| 0.2 + 0.6 * m as f64 / (t - 1) as f64)
        .collect();
    let down: Vec<f64> = up.iter().map(|v| 1.0 - v).collect();
    let alpha_t = vec![up, down, vec![0.3; t], vec![0.7; t]];
    let series = |k: f64| -> Vec<Vec<f64>> {
        (0..2)
            .map(|i| {
                (0..t)
                    .map(|m| k + i as f64 + (m as f64 * 0.7).sin())
                    .collect()
            })
            .collect()
    };
    let front_theta: Vec<Vec<f64>> = (0..12)
        .map(|p| {
            (0..6)
                .map(|j| ((p * (j + 1)) as f64 * 0.37).sin())
                .collect()
        })
        .collect();
    let mut front_log_lambda: Vec<f64> = (0..11).map(|p| 2.0 - p as f64 * 0.5).collect();
    front_log_lambda.insert(0, f64::NAN);
    SmoothPlotData {
        times,
        edge_target: vec![0, 0, 1, 1],
        edge_regulator: vec!["R1".into(), "R2".into(), "R1".into(), "R2".into()],
        alpha_t,
        alpha_static: vec![0.5, 0.5, 0.3, 0.7],
        target_label: vec!["A".into(), "B".into()],
        observed: series(0.0),
        static_est: series(0.1),
        smooth_est: series(0.05),
        front_theta,
        front_log_lambda,
        front_selected: 5,
        two_d: false,
        seed: 0,
        selected: Default::default(),
    }
}

#[test]
fn a_varying_path_is_drawn_and_a_flat_one_says_so() {
    let set = smooth_plots(&data(), &|n: &str| n.to_string(), &[PlotFormat::Svg]).unwrap();
    let get = |name: &str| {
        let (_, b) = set
            .files
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("{name} missing"));
        String::from_utf8_lossy(b).to_string()
    };
    assert!(!get("A_alpha_path_pca.svg").contains(">no data<"));
    assert!(get("B_alpha_path_pca.svg").contains("no variation"));
    for m in ["pca", "tsne", "umap"] {
        assert!(
            !get(&format!("smooth_front_theta_{m}.svg")).contains(">no data<"),
            "front {m}"
        );
    }
    // four edges: PCA draws them; t-SNE and UMAP need five rows
    assert!(!get("smooth_edge_trajectories_pca.svg").contains(">no data<"));
    assert!(get("smooth_edge_trajectories_tsne.svg").contains(">no data<"));
}

#[test]
fn embeddings_depend_only_on_data_and_seed() {
    let rows = data().front_theta;
    for m in [Method::Pca, Method::Tsne, Method::Umap] {
        let a = embed(m, &rows, 7).unwrap();
        let b = std::thread::spawn({
            let rows = rows.clone();
            move || embed(m, &rows, 7).unwrap()
        })
        .join()
        .unwrap();
        assert_eq!(a, b, "{m:?}");
    }
    // too few rows, or none varying, give no embedding
    assert!(embed(Method::Tsne, &rows[..3], 0).is_none());
    assert!(embed(Method::Pca, &vec![vec![1.0, 2.0]; 6], 0).is_none());
}
