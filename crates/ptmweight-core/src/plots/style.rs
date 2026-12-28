//! The one colour-blind-safe style of every plot (alignwave's): Okabe–Ito categories, viridis scales, the
//! embedded font.

/// Okabe–Ito: black, orange, sky blue, bluish green, yellow, blue, vermilion, reddish purple.
pub const OKABE_ITO: [&str; 8] = [
    "#000000", "#e69f00", "#56b4e9", "#009e73", "#f0e442", "#0072b2", "#d55e00", "#cc79a7",
];

/// Fill or stroke for missing data and empty frames.
pub const MISSING: &str = "#d9d9d9";

/// Text and axis colour.
pub const INK: &str = "#222222";

/// Family name of the embedded font.
pub const FONT_FAMILY: &str = "Inter";

/// The CSS font stack written into SVG text: the embedded family first.
pub const FONT_STACK: &str = "Inter, sans-serif";
