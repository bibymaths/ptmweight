//! Task 1: the problem struct (spec §7 layout): padded rows of W = 4, CSR target → edges and regulator → components.
use ptmweight_core::problem::{Layer, LayerSpec, W};

fn spec() -> LayerSpec {
    // 2 targets, 2 regulators; regulator 0 has 2 components, regulator 1 has 1. T = 5 (not a multiple of 4).
    LayerSpec {
        times: vec![0.0, 1.0, 2.0, 4.0, 8.0],
        targets: vec!["s1".into(), "s2".into()],
        observed: vec![vec![1.0, 1.1, 1.2, 1.3, 1.4], vec![1.0, 0.9, 0.8, 0.7, 0.6]],
        regulators: vec!["K1".into(), "K2".into()],
        components: vec![
            vec![
                ("K1".into(), vec![1.0, 2.0, 3.0, 4.0, 5.0]),
                ("K1_S5".into(), vec![1.0, 1.0, 1.0, 1.0, 1.0]),
            ],
            vec![("K2".into(), vec![0.5, 0.5, 0.5, 0.5, 0.5])],
        ],
        edges: vec![vec![0, 1], vec![1]],
        baseline_share: false,
    }
}

#[test]
fn rows_are_padded_to_w_with_zeros() {
    let l = Layer::new(spec()).unwrap();
    assert_eq!(W, 4);
    assert_eq!((l.t, l.tp), (5, 8));
    assert_eq!(&l.y[..8], &[1.0, 1.1, 1.2, 1.3, 1.4, 0.0, 0.0, 0.0]);
    assert_eq!(l.x.len(), 3 * 8);
    assert_eq!(&l.x[16..24], &[0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0]);
}

#[test]
fn csr_and_parameter_layout() {
    let l = Layer::new(spec()).unwrap();
    assert_eq!(l.edge_ptr, vec![0, 2, 3]);
    assert_eq!(l.edge_reg, vec![0, 1, 1]);
    assert_eq!(l.comp_ptr, vec![0, 2, 3]);
    // α per edge, then β of the regulators with several components; K2's single β is fixed at 1.
    assert_eq!(l.n_alpha(), 3);
    assert_eq!(l.beta_ptr, vec![3, 5, 5]);
    assert_eq!(l.n_params(), 5);
}

#[test]
fn baseline_share_adds_one_share_per_target() {
    let mut s = spec();
    s.baseline_share = true;
    let l = Layer::new(s).unwrap();
    assert_eq!(l.n_alpha(), 5);
    assert_eq!(l.n_params(), 7);
}

#[test]
fn refuses_bad_input() {
    let mut s = spec();
    s.observed[1][2] = f64::NAN;
    assert_eq!(
        Layer::new(s).unwrap_err(),
        "observed series of target s2 is not finite at time 2"
    );
    let mut s = spec();
    s.edges[0].clear();
    assert_eq!(Layer::new(s).unwrap_err(), "target s1 has no regulator");
    let mut s = spec();
    s.components[1].clear();
    assert_eq!(Layer::new(s).unwrap_err(), "regulator K2 has no series");
    let mut s = spec();
    s.observed[0].pop();
    assert_eq!(
        Layer::new(s).unwrap_err(),
        "observed series of target s1 has 4 values for 5 times"
    );
    let mut s = spec();
    s.edges[1] = vec![2];
    assert_eq!(
        Layer::new(s).unwrap_err(),
        "target s2 names regulator 2 of 2"
    );
}
