//! Network exports (spec §5): SBML L3V1 core with the model's algebra, TabularQual CSVs and SBGN-ML Activity Flow
//! with its signed graph. Plain string writers; signs from the fit (ruling R17).
use std::collections::BTreeMap;
use std::fmt::Write;

use crate::config::Transform;
use crate::problem::Layer;
use crate::warning::Warning;

const NS: &str = "https://github.com/bibymaths/ptmweight/sbml/1";
const MATHML: &str = "http://www.w3.org/1998/Math/MathML";

/// One series of a regulator with its weight β (1 for a single component); `beta_t` in smooth mode.
pub struct Comp {
    /// The series' name (the component's label).
    pub name: String,
    /// The series at the times.
    pub series: Vec<f64>,
    /// The fitted β.
    pub beta: f64,
    /// Smooth mode with `alpha_beta`: β(t) at the chosen point.
    pub beta_t: Option<Vec<f64>>,
}

/// A regulator (kinase or TF) with its components.
pub struct Reg {
    /// The regulator's name.
    pub name: String,
    /// Its series, each with its β.
    pub comps: Vec<Comp>,
}

/// An edge regulator → target with its weight α (as fitted: Σα + b = 1); `sign` is the network's, if any.
pub struct Edge {
    /// Index of the regulator in `Network::regulators`.
    pub reg: usize,
    /// The fitted α.
    pub alpha: f64,
    /// Smooth mode: α(t) at the chosen point.
    pub alpha_t: Option<Vec<f64>>,
    /// The network's sign of the edge, if it has one (recorded, never used by the fit).
    pub sign: Option<i64>,
}

/// A target (site or mRNA) with its edges.
pub struct Target {
    /// The target's name.
    pub name: String,
    /// The baseline share b (with `baseline_share`).
    pub b: Option<f64>,
    /// Its edges from the regulators.
    pub edges: Vec<Edge>,
}

/// The fitted two-layer network the exports write.
pub struct Network {
    /// The run's name (the model id).
    pub name: String,
    /// The times of the series.
    pub times: Vec<f64>,
    /// The output transform g.
    pub transform: Transform,
    /// The regulators.
    pub regulators: Vec<Reg>,
    /// The targets.
    pub targets: Vec<Target>,
}

/// SIds `<prefix>_<raw>` (other characters → `_`; a collision gets `_2`, `_3`, … in sorted order of `raw`), and a
/// warning for every id that is not `<prefix>_<raw>`.
pub fn sid_map(prefix: &str, raw: &[&str]) -> (Vec<String>, Vec<Warning>) {
    let mut order: Vec<usize> = (0..raw.len()).collect();
    order.sort_by(|&a, &b| raw[a].cmp(raw[b]).then(a.cmp(&b)));
    let (mut ids, mut seen, mut warnings) =
        (vec![String::new(); raw.len()], BTreeMap::new(), Vec::new());
    for i in order {
        let base: String = format!("{prefix}_{}", raw[i])
            .chars()
            .map(|c| {
                if c == '_' || c.is_ascii_alphanumeric() {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let n = seen.entry(base.clone()).or_insert(0usize);
        *n += 1;
        let id = if *n == 1 { base } else { format!("{base}_{n}") };
        if id != format!("{prefix}_{}", raw[i]) {
            warnings.push(Warning::new(
                "export_id_changed",
                format!("{:?} is written as {id} in the network exports", raw[i]),
            ));
        }
        ids[i] = id;
    }
    (ids, warnings)
}

/// Escape text for XML (`&`, `<`, `>`, `"`, `'`).
pub fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn num(v: f64) -> String {
    match v {
        v if v.is_nan() => "NaN".into(),
        v if v == f64::INFINITY => "INF".into(),
        v if v == f64::NEG_INFINITY => "-INF".into(),
        v => format!("{}", v + 0.0),
    }
}

/// Every id of the exports, and the warnings of the input names.
struct Ids {
    x: Vec<Vec<String>>,
    a: Vec<String>,
    y: Vec<String>,
    z: Vec<String>,
    alpha: Vec<Vec<String>>,
    beta: Vec<Vec<String>>,
    b: Vec<String>,
    warnings: Vec<Warning>,
}

fn nest<T>(flat: Vec<T>, lens: impl Iterator<Item = usize>) -> Vec<Vec<T>> {
    let mut it = flat.into_iter();
    lens.map(|k| it.by_ref().take(k).collect()).collect()
}

fn ids(n: &Network) -> Ids {
    let regs: Vec<&str> = n.regulators.iter().map(|r| r.name.as_str()).collect();
    let tgts: Vec<&str> = n.targets.iter().map(|t| t.name.as_str()).collect();
    let comps: Vec<&str> = n
        .regulators
        .iter()
        .flat_map(|r| &r.comps)
        .map(|c| c.name.as_str())
        .collect();
    let (x, mut warnings) = sid_map("X", &comps);
    let (a, w) = sid_map("A", &regs);
    let (y, w2) = sid_map("y", &tgts);
    warnings.extend(w.into_iter().chain(w2));
    let pairs: Vec<String> = n
        .targets
        .iter()
        .flat_map(|t| {
            t.edges
                .iter()
                .map(|e| format!("{}__{}", t.name, regs[e.reg]))
        })
        .collect();
    let alpha = sid_map(
        "alpha",
        &pairs.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
    )
    .0;
    let pairs: Vec<String> = n
        .regulators
        .iter()
        .flat_map(|r| r.comps.iter().map(|c| format!("{}__{}", r.name, c.name)))
        .collect();
    let beta = sid_map(
        "beta",
        &pairs.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
    )
    .0;
    let comp_lens = || n.regulators.iter().map(|r| r.comps.len());
    Ids {
        x: nest(x, comp_lens()),
        beta: nest(beta, comp_lens()),
        alpha: nest(alpha, n.targets.iter().map(|t| t.edges.len())),
        a,
        z: sid_map("z", &tgts).0,
        b: sid_map("b", &tgts).0,
        y,
        warnings,
    }
}

fn series(tag: &str, times: &[f64], v: Option<&[f64]>, attrs: &str) -> String {
    let mut s = format!("<ptm:{tag} xmlns:ptm=\"{NS}\"{attrs}");
    match v {
        None => s.push_str("/>"),
        Some(v) => {
            s.push('>');
            for (t, x) in times.iter().zip(v) {
                let _ = write!(s, "<ptm:t time=\"{}\" value=\"{}\"/>", num(*t), num(*x));
            }
            let _ = write!(s, "</ptm:{tag}>");
        }
    }
    s
}

fn param(
    out: &mut String,
    id: &str,
    name: &str,
    value: Option<f64>,
    constant: bool,
    note: Option<String>,
) {
    let v = value
        .map(|v| format!(" value=\"{}\"", num(v)))
        .unwrap_or_default();
    let _ = write!(
        out,
        "   <parameter id=\"{id}\" name=\"{}\"{v} constant=\"{constant}\"",
        esc(name)
    );
    match note {
        None => out.push_str("/>\n"),
        Some(a) => {
            let _ = writeln!(out, ">\n    <annotation>{a}</annotation>\n   </parameter>");
        }
    }
}

fn sum(terms: Vec<String>) -> String {
    if terms.len() == 1 {
        terms.into_iter().next().unwrap()
    } else {
        format!("<apply><plus/>{}</apply>", terms.concat())
    }
}

fn ci(id: &str) -> String {
    format!("<ci>{id}</ci>")
}

fn times(a: &str, b: &str) -> String {
    format!("<apply><times/>{}{}</apply>", ci(a), ci(b))
}

/// SBML L3V1 core: the model's algebra, with the warnings of changed ids.
pub fn sbml(n: &Network) -> (String, Vec<Warning>) {
    let id = ids(n);
    let mut o = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<sbml xmlns=\"http://www.sbml.org/sbml/level3/version1/core\" level=\"3\" version=\"1\">\n");
    let _ = writeln!(
        o,
        " <model id=\"{}\" name=\"{}\">",
        sid_map("m", &[&n.name]).0[0],
        esc(&n.name)
    );
    o.push_str("  <listOfCompartments>\n   <compartment id=\"cell\" constant=\"true\"/>\n  </listOfCompartments>\n  <listOfParameters>\n");
    let mut rules = String::new();
    for (j, r) in n.regulators.iter().enumerate() {
        let mut terms = Vec::new();
        for (s, c) in r.comps.iter().enumerate() {
            let x = &id.x[j][s];
            param(
                &mut o,
                x,
                &c.name,
                c.series.first().copied(),
                false,
                Some(series("series", &n.times, Some(&c.series), "")),
            );
            if r.comps.len() == 1 {
                terms.push(ci(x));
            } else {
                let note = c
                    .beta_t
                    .as_deref()
                    .map(|v| series("weight", &n.times, Some(v), ""));
                param(
                    &mut o,
                    &id.beta[j][s],
                    &format!("{} {}", r.name, c.name),
                    Some(c.beta),
                    true,
                    note,
                );
                terms.push(times(&id.beta[j][s], x));
            }
        }
        param(&mut o, &id.a[j], &r.name, None, false, None);
        let _ = writeln!(rules, "   <assignmentRule variable=\"{}\">\n    <math xmlns=\"{MATHML}\">{}</math>\n   </assignmentRule>", id.a[j], sum(terms));
    }
    for (k, t) in n.targets.iter().enumerate() {
        let mut terms = Vec::new();
        if let Some(b) = t.b {
            param(&mut o, &id.b[k], &t.name, Some(b), true, None);
            terms.push(ci(&id.b[k]));
        }
        for (e, edge) in t.edges.iter().enumerate() {
            let sign = edge
                .sign
                .map(|s| format!(" network_sign=\"{s}\""))
                .unwrap_or_default();
            let note = (edge.sign.is_some() || edge.alpha_t.is_some())
                .then(|| series("edge", &n.times, edge.alpha_t.as_deref(), &sign));
            let name = format!("{} {}", t.name, n.regulators[edge.reg].name);
            param(&mut o, &id.alpha[k][e], &name, Some(edge.alpha), true, note);
            terms.push(times(&id.alpha[k][e], &id.a[edge.reg]));
        }
        param(&mut o, &id.z[k], &t.name, None, false, None);
        param(&mut o, &id.y[k], &t.name, None, false, None);
        let z = ci(&id.z[k]);
        let g = match n.transform {
            Transform::None => z.clone(),
            Transform::Clip => format!("<piecewise><piece><cn>0</cn><apply><lt/>{z}<cn>0</cn></apply></piece><otherwise>{z}</otherwise></piecewise>"),
            Transform::Softplus => format!("<apply><ln/><apply><plus/><cn>1</cn><apply><exp/>{z}</apply></apply></apply>"),
        };
        for (v, m) in [(&id.z[k], sum(terms)), (&id.y[k], g)] {
            let _ = writeln!(rules, "   <assignmentRule variable=\"{v}\">\n    <math xmlns=\"{MATHML}\">{m}</math>\n   </assignmentRule>");
        }
    }
    let _ = write!(
        o,
        "  </listOfParameters>\n  <listOfRules>\n{rules}  </listOfRules>\n </model>\n</sbml>\n"
    );
    (o, id.warnings)
}

/// The graph's nodes in three rows (components, activities, targets) as (id, name).
fn nodes<'a>(n: &'a Network, id: &'a Ids) -> [Vec<(&'a str, &'a str)>; 3] {
    let comps = n.regulators.iter().enumerate().flat_map(|(j, r)| {
        r.comps
            .iter()
            .enumerate()
            .map(move |(s, c)| (id.x[j][s].as_str(), c.name.as_str()))
    });
    [
        comps.collect(),
        n.regulators
            .iter()
            .zip(&id.a)
            .map(|(r, a)| (a.as_str(), r.name.as_str()))
            .collect(),
        n.targets
            .iter()
            .zip(&id.y)
            .map(|(t, y)| (y.as_str(), t.name.as_str()))
            .collect(),
    ]
}

/// The two-layer signed graph (source, target, sign, weight): component → activity signed by β, activity → target
/// positive (α ≥ 0); α = 0 left out.
fn graph<'a>(n: &Network, id: &'a Ids) -> Vec<(&'a str, &'a str, &'static str, f64)> {
    let mut g = Vec::new();
    for (j, r) in n.regulators.iter().enumerate() {
        for (s, c) in r.comps.iter().enumerate() {
            let sign = match c.beta.partial_cmp(&0.0) {
                Some(std::cmp::Ordering::Greater) => "positive",
                Some(std::cmp::Ordering::Less) => "negative",
                _ => "unknown",
            };
            g.push((id.x[j][s].as_str(), id.a[j].as_str(), sign, c.beta));
        }
    }
    for (k, t) in n.targets.iter().enumerate() {
        for e in t.edges.iter().filter(|e| e.alpha != 0.0) {
            g.push((id.a[e.reg].as_str(), id.y[k].as_str(), "positive", e.alpha));
        }
    }
    g
}

fn csv(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.into()
    }
}

/// TabularQual's three tables (CSV text).
pub struct TabularQual {
    /// The Species table.
    pub species: String,
    /// The Transitions table.
    pub transitions: String,
    /// The Interactions table.
    pub interactions: String,
}

/// TabularQual's tables of a network: components → activity signed by β, activity → target positive; α = 0 edges left out.
pub fn tabular_qual(n: &Network) -> TabularQual {
    let id = ids(n);
    let mut species =
        String::from("Species_ID,Name,Compartment,Type,Constant,InitialLevel,MaxLevel\n");
    let mut transitions = String::from("Transitions_ID,Name,Target,Level,Rule\n");
    for (row, list) in nodes(n, &id).iter().enumerate() {
        for (sid, name) in list {
            let constant = if row == 0 { "TRUE" } else { "FALSE" };
            let _ = writeln!(species, "{sid},{},cell,,{constant},,1", csv(name));
            if row > 0 {
                let _ = writeln!(transitions, "tr_{sid},,{sid},1,FALSE");
            }
        }
    }
    let mut interactions = String::from("Target,Source,Sign\n");
    for (src, tgt, sign, _) in graph(n, &id) {
        let _ = writeln!(interactions, "{tgt},{src},{sign}");
    }
    TabularQual {
        species,
        transitions,
        interactions,
    }
}

/// SBGN-ML Activity Flow (libsbgn 0.3): the same graph on a fixed grid (components, activities, targets).
pub fn sbgn(n: &Network) -> String {
    let id = ids(n);
    let mut o = format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<sbgn xmlns=\"http://sbgn.org/libsbgn/0.3\">\n <map id=\"{}\" version=\"http://identifiers.org/combine.specifications/sbgn.af.level-1.version-1.2\">\n", sid_map("m", &[&n.name]).0[0]);
    let mut at = BTreeMap::new();
    for (row, list) in nodes(n, &id).iter().enumerate() {
        for (i, (sid, name)) in list.iter().enumerate() {
            let (x, y) = (100 * i, 120 * row);
            at.insert(*sid, (x + 40, y));
            let _ = writeln!(o, "  <glyph id=\"{sid}\" class=\"biological activity\"><label text=\"{}\"/><bbox x=\"{x}\" y=\"{y}\" w=\"80\" h=\"40\"/></glyph>", esc(name));
        }
    }
    for (i, (src, tgt, sign, w)) in graph(n, &id).into_iter().enumerate() {
        let ((sx, sy), (tx, ty)) = (at[src], at[tgt]);
        let _ = writeln!(o, "  <arc id=\"arc{i}\" class=\"{sign} influence\" source=\"{src}\" target=\"{tgt}\"><extension><ptm:weight xmlns:ptm=\"{NS}\" value=\"{}\"/></extension><start x=\"{sx}\" y=\"{}\"/><end x=\"{tx}\" y=\"{ty}\"/></arc>", num(w), sy + 40);
    }
    o.push_str(" </map>\n</sbgn>\n");
    o
}

impl Network {
    /// Smooth mode: α(t) of every edge and, with `weight_time_vary = "alpha_beta"`, β(t) of every fitted component,
    /// at the chosen point (the annotations of spec §5; the parameters stay the static solution's).
    pub fn with_smooth(mut self, l: &Layer, sf: &crate::smooth::fit::SmoothFit) -> Network {
        let so = &sf.so;
        let x = sf.theta();
        let series = |p: usize| (0..so.n_times()).map(|m| x[so.index_at(p, m)]).collect();
        let mut e = 0;
        for t in &mut self.targets {
            for edge in &mut t.edges {
                edge.alpha_t = Some(series(e));
                e += 1;
            }
        }
        if so.vary() == crate::smooth::objective::Vary::AlphaBeta {
            for (j, r) in self.regulators.iter_mut().enumerate() {
                let (c0, c1, b0) = (l.comp_ptr[j], l.comp_ptr[j + 1], l.beta_ptr[j]);
                if c1 - c0 > 1 {
                    for (q, c) in r.comps.iter_mut().enumerate() {
                        c.beta_t = Some(series(b0 + q));
                    }
                }
            }
        }
        self
    }

    /// The static network of a fit: θ in ptmweight's layout, `signs` the network sign per edge (edge order).
    pub fn from_layer(
        name: &str,
        l: &Layer,
        theta: &[f64],
        transform: Transform,
        signs: Option<&[i64]>,
    ) -> Network {
        let regulators = (0..l.regulators.len())
            .map(|j| {
                let (c0, c1, b0) = (l.comp_ptr[j], l.comp_ptr[j + 1], l.beta_ptr[j]);
                let comps = (c0..c1).map(|c| Comp {
                    // the base series is the regulator's own; a site is named with its regulator
                    name: if c == c0 {
                        l.regulators[j].clone()
                    } else {
                        format!("{} {}", l.regulators[j], l.component_names[c])
                    },
                    series: l.x[c * l.tp..c * l.tp + l.t].to_vec(),
                    beta: if c1 - c0 == 1 {
                        1.0
                    } else {
                        theta[b0 + c - c0]
                    },
                    beta_t: None,
                });
                Reg {
                    name: l.regulators[j].clone(),
                    comps: comps.collect(),
                }
            })
            .collect();
        let targets = (0..l.n_targets())
            .map(|k| Target {
                name: l.targets[k].clone(),
                b: l.baseline_share.then(|| theta[l.edge_reg.len() + k]),
                edges: (l.edge_ptr[k]..l.edge_ptr[k + 1])
                    .map(|e| Edge {
                        reg: l.edge_reg[e],
                        alpha: theta[e],
                        alpha_t: None,
                        sign: signs.map(|s| s[e]),
                    })
                    .collect(),
            })
            .collect();
        Network {
            name: name.into(),
            times: l.times.clone(),
            transform,
            regulators,
            targets,
        }
    }
}

/// The exports of a run into `dir`: `<run>.sbml`, `<run>.sbgn` and `<run>.qual/{Species,Transitions,Interactions}.csv`.
/// Returns the id changes (Warnings for the manifest).
pub fn write_exports(
    dir: &std::path::Path,
    run: &str,
    n: &Network,
) -> Result<Vec<Warning>, String> {
    let e = |x: std::io::Error| x.to_string();
    let qual = dir.join(format!("{run}.qual"));
    crate::vfs::create_dir_all(&qual).map_err(e)?;
    let (doc, warnings) = sbml(n);
    crate::vfs::write(dir.join(format!("{run}.sbml")), doc).map_err(e)?;
    crate::vfs::write(dir.join(format!("{run}.sbgn")), sbgn(n)).map_err(e)?;
    let q = tabular_qual(n);
    for (f, t) in [
        ("Species", &q.species),
        ("Transitions", &q.transitions),
        ("Interactions", &q.interactions),
    ] {
        crate::vfs::write(qual.join(format!("{f}.csv")), t).map_err(e)?;
    }
    Ok(warnings)
}
