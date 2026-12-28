//! PCHIP against SciPy 1.18.1 `PchipInterpolator` (values printed by SciPy on these invented points, bit for bit).
use ptmweight_core::pchip::Pchip;

#[test]
fn matches_scipy_with_extrapolation() {
    let p = Pchip::new(&[0.0, 1.0, 3.0, 4.0, 7.0], &[1.0, 2.0, 1.5, 1.5, 4.0]).unwrap();
    let q = [-1.0, 0.0, 0.5, 1.0, 2.2, 3.0, 3.5, 5.0, 7.0, 8.0];
    let want = [
        0.33333333333333304,
        1.0,
        1.6770833333333333,
        2.0,
        1.6760000000000002,
        1.5,
        1.5,
        1.8240740740740742,
        4.0,
        5.574074074074074,
    ];
    for (x, w) in q.iter().zip(want) {
        assert_eq!(p.eval(*x), w, "x = {x}");
    }
}

#[test]
fn three_points_and_two_points() {
    let p = Pchip::new(&[0.0, 1.0, 2.0], &[1.0, 3.0, 2.0]).unwrap();
    assert_eq!(
        [p.eval(0.25), p.eval(1.5), p.eval(2.0)],
        [1.8046875, 2.8125, 2.0]
    );
    let p = Pchip::new(&[0.0, 2.0], &[1.0, 3.0]).unwrap();
    assert_eq!([p.eval(0.5), p.eval(3.0)], [1.5, 4.0]);
}

#[test]
fn refuses_what_scipy_refuses() {
    assert!(Pchip::new(&[0.0], &[1.0]).is_err());
    assert!(Pchip::new(&[0.0, 0.0], &[1.0, 2.0]).is_err());
    assert!(Pchip::new(&[0.0, 1.0], &[1.0]).is_err());
}
