// Preloaded (node --import) into the test and its workers (which inherit execArgv): the workbook's creation time,
// the one clock reading of a run (rust_xlsxwriter reads Date.now in wasm), is fixed, so whole runs compare byte for
// byte.
const FIXED = Date.UTC(2026, 11, 28, 0, 0, 0);
Date.now = () => FIXED;
