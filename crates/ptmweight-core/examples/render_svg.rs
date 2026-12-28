//! `render_svg <in.svg> <out.png>`: render an SVG with the plots' embedded font (to look at golden files).
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let svg = std::fs::read_to_string(&a[1]).unwrap();
    let set =
        ptmweight_core::plots::finish("x", svg, &[ptmweight_core::plots::PlotFormat::Png]).unwrap();
    std::fs::write(&a[2], &set.files[0].1).unwrap();
}
