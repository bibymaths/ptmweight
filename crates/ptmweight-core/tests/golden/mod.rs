//! Golden files: `tests/golden/<name>.svg` must equal the SVG a plot writes, byte for byte. Set
//! `PTMWEIGHT_BLESS=1` to (re)write them after a deliberate change, then look at the new files before committing.
use std::path::PathBuf;

pub fn check(name: &str, svg: &[u8]) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/golden/{name}.svg"));
    if std::env::var_os("PTMWEIGHT_BLESS").is_some() {
        std::fs::write(&path, svg).unwrap();
        return;
    }
    let want = std::fs::read(&path)
        .unwrap_or_else(|_| panic!("{} missing: run with PTMWEIGHT_BLESS=1", path.display()));
    assert!(
        want == svg,
        "{name}: SVG differs from {} (PTMWEIGHT_BLESS=1 to update)",
        path.display()
    );
}
