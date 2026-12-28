//! The declared kinase drive of a study (`[[inputs]] id = "kinase_drive"` of its mechanism file), as the series of a
//! kinase without data (`kinopt/inputs/drive.py`). Kinds `expr`, `table` and `pchip`; the values are divided by the
//! drive's value at the reference time.
use toml::{Table, Value};

use super::text::{fmt_g, py_str_repr, py_toml_repr};
use super::InputError;
use crate::pchip::Pchip;

pub const DRIVE: &str = "kinase_drive";
/// Kinds with values of their own.
pub const KINDS: [&str; 3] = ["expr", "table", "pchip"];

/// `find_drive`'s result: the declaration and the reference time of the data (minutes).
#[derive(Debug, Clone, PartialEq)]
pub struct Drive {
    pub decl: Table,
    pub reference_min: f64,
}

impl Drive {
    pub fn kind(&self) -> Option<&str> {
        self.decl.get("kind").and_then(Value::as_str)
    }

    /// The record of the declaration (`{**entry, "reference_min": …}`).
    pub fn to_json(&self) -> serde_json::Value {
        let mut m = match toml_to_json(&Value::Table(self.decl.clone())) {
            serde_json::Value::Object(m) => m,
            _ => unreachable!(),
        };
        m.insert(
            "reference_min".into(),
            serde_json::json!(self.reference_min),
        );
        serde_json::Value::Object(m)
    }
}

/// A TOML value as `tomllib` reads it, then `json.dumps` writes it.
pub fn toml_to_json(v: &Value) -> serde_json::Value {
    use serde_json::Value as J;
    match v {
        Value::String(s) => J::String(s.clone()),
        Value::Integer(i) => J::from(*i),
        Value::Float(x) => serde_json::Number::from_f64(*x).map_or(J::Null, J::Number),
        Value::Boolean(b) => J::Bool(*b),
        Value::Datetime(d) => J::String(d.to_string()),
        Value::Array(a) => J::Array(a.iter().map(toml_to_json).collect()),
        Value::Table(t) => J::Object(
            t.iter()
                .map(|(k, v)| (k.clone(), toml_to_json(v)))
                .collect(),
        ),
    }
}

/// `find_drive`.
pub fn find_drive(
    entries: Option<&Value>,
    reference_min: f64,
) -> Result<Option<Drive>, InputError> {
    let found: Vec<&Table> = match entries {
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(Value::as_table)
            .filter(|e| e.get("id").and_then(Value::as_str) == Some(DRIVE))
            .collect(),
        _ => Vec::new(),
    };
    if found.len() > 1 {
        return Err(InputError(format!(
            "study: the mechanism declares [[inputs]] {DRIVE} twice"
        )));
    }
    Ok(found.first().map(|e| Drive {
        decl: (*e).clone(),
        reference_min,
    }))
}

/// `covers`: whether the drive is declared for a kinase (`kinases`, else the keys of a `values` table, else all).
pub fn covers(drive: Option<&Drive>, kinase: &str) -> bool {
    let Some(d) = drive else { return false };
    if !d
        .kind()
        .is_some_and(|k| KINDS.contains(&k) || k == "kinopt_activity")
    {
        return false;
    }
    let listed = match d.decl.get("kinases") {
        Some(v) => Some(v),
        None => d.decl.get("values").filter(|v| v.is_table()),
    };
    match listed {
        None => true,
        Some(Value::Array(a)) => a.iter().any(|v| v.as_str() == Some(kinase)),
        Some(Value::Table(t)) => t.contains_key(kinase),
        Some(Value::String(s)) => s.contains(kinase),
        Some(_) => false,
    }
}

/// `drive_series`: `(values at the times, scaled to 1 at the reference time; the factor)`.
pub fn drive_series(
    drive: &Drive,
    kinase: &str,
    minutes: &[f64],
) -> Result<(Vec<f64>, f64), InputError> {
    let what = format!("study: [[inputs]] {DRIVE} for the kinase {kinase}, which has no data");
    let kind = drive.kind();
    if !kind.is_some_and(|k| KINDS.contains(&k)) {
        let shown = drive
            .decl
            .get("kind")
            .map_or("None".to_string(), py_toml_repr);
        return Err(InputError(format!(
            "{what}: kind {shown} is computed from measured series and KinOpt's own beta, so it cannot give this \
             kinase one. List the measured kinases in `kinases`, or declare a drive of kind {}",
            KINDS.join(", ")
        )));
    }
    let mut times = minutes.to_vec();
    times.push(drive.reference_min);
    let values = if kind == Some("expr") {
        expression(drive, &times, &what)?
    } else {
        knots(drive, kinase, &times, &what)?
    };
    let at_reference = *values.last().unwrap();
    // Python's min() of the list: the first value below every other
    let mut lowest = values[0];
    for &v in &values[1..] {
        if v < lowest {
            lowest = v;
        }
    }
    if lowest < 0.0 {
        return Err(InputError(format!(
            "{what}: it has negative values; KinOpt fits fold changes"
        )));
    }
    if at_reference.is_nan() || at_reference <= 0.0 {
        return Err(InputError(format!(
            "{what}: it is 0 at the reference time ({} min), so it cannot be scaled to 1 there as the data are",
            fmt_g(drive.reference_min)
        )));
    }
    let factor = 1.0 / at_reference;
    let scaled: Vec<f64> = values[..values.len() - 1]
        .iter()
        .map(|v| v / at_reference)
        .collect();
    if !scaled.iter().chain([&factor]).all(|v| v.is_finite()) {
        return Err(InputError(format!(
            "{what}: it is too small at the reference time ({} min) to be scaled to 1 there",
            fmt_g(drive.reference_min)
        )));
    }
    Ok((scaled, factor))
}

fn numbers(v: Option<&Value>, what: &str) -> Result<Vec<f64>, InputError> {
    let bad = || InputError(format!("{what} must be a list of finite numbers"));
    let Some(Value::Array(a)) = v else {
        return Err(bad());
    };
    a.iter()
        .map(|x| match x {
            Value::Integer(i) => Ok(*i as f64),
            Value::Float(f) if f.is_finite() => Ok(*f),
            _ => Err(bad()),
        })
        .collect()
}

/// NumPy's `np.interp` (linear between the knots; the end values outside).
pub fn np_interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x.is_nan() {
        return x;
    }
    if x < xp[0] {
        return fp[0];
    }
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    if x == xp[n - 1] {
        return fp[n - 1];
    }
    let j = xp.partition_point(|v| *v <= x) - 1;
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let mut r = slope * (x - xp[j]) + fp[j];
    if r.is_nan() {
        r = slope * (x - xp[j + 1]) + fp[j + 1];
        if r.is_nan() && fp[j] == fp[j + 1] {
            r = fp[j];
        }
    }
    r
}

fn knots(drive: &Drive, kinase: &str, times: &[f64], what: &str) -> Result<Vec<f64>, InputError> {
    let k = numbers(drive.decl.get("knots"), &format!("{what}: knots"))?;
    if k.len() < 2 || k.windows(2).any(|w| w[1] - w[0] <= 0.0) {
        return Err(InputError(format!(
            "{what}: knots must be at least two increasing times"
        )));
    }
    let mut values = drive.decl.get("values");
    if let Some(Value::Table(t)) = values {
        let Some(v) = t.get(kinase) else {
            return Err(InputError(format!(
                "{what}: the values table has no entry for it"
            )));
        };
        values = Some(v);
    }
    let v = numbers(values, &format!("{what}: values"))?;
    if v.len() != k.len() {
        return Err(InputError(format!(
            "{what}: {} values for {} knots",
            v.len(),
            k.len()
        )));
    }
    let extrapolate = drive.decl.get("extrapolate");
    let hold = extrapolate.is_none_or(|e| e.as_str() == Some("hold"));
    let latest = times.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !hold && latest > k[k.len() - 1] {
        return Err(InputError(format!(
            "{what}: extrapolate = {} depends on PhosKinTime's settings and a time ({} min) is after the last knot \
             ({} min); add a knot there",
            py_toml_repr(extrapolate.unwrap()),
            fmt_g(latest),
            fmt_g(k[k.len() - 1])
        )));
    }
    let clipped: Vec<f64> = times
        .iter()
        .map(|t| t.max(k[0]).min(k[k.len() - 1]))
        .collect();
    if drive.kind() == Some("table") {
        Ok(clipped.iter().map(|t| np_interp(*t, &k, &v)).collect())
    } else {
        let p = Pchip::new(&k, &v).map_err(|e| InputError(format!("{what}: {e}")))?;
        Ok(clipped.iter().map(|t| p.eval(*t)).collect())
    }
}

// ------------------------------------------------------------------------------------------- expressions

/// A node of the expression's syntax tree (the subset of Python that the parser reads).
#[derive(Debug, Clone, PartialEq)]
enum Node {
    /// A number literal, its text, and whether it is an int.
    Num(f64, String, bool),
    /// A literal that is not an int or float (complex), refused.
    OtherConst(String),
    Name(String),
    Unary(char, Box<Node>),
    Bin(&'static str, Box<Node>, Box<Node>),
    Compare(Vec<&'static str>, Vec<Node>),
    Call(String, Vec<Node>, bool),
    /// Any other construct (`not`, `and`, attribute, subscript, …), refused with its text.
    Other(String),
}

fn prec(op: &str) -> u8 {
    match op {
        "+" | "-" => 1,
        "*" | "/" | "//" | "%" | "@" => 2,
        "**" => 4,
        _ => 0,
    }
}

/// `ast.unparse` of a node (enough for the messages).
fn unparse(n: &Node) -> String {
    fn go(n: &Node, outer: u8) -> String {
        match n {
            Node::Num(_, s, _) | Node::OtherConst(s) | Node::Name(s) | Node::Other(s) => s.clone(),
            Node::Unary(op, x) => {
                let s = format!("{op}{}", go(x, 3));
                if outer > 3 {
                    format!("({s})")
                } else {
                    s
                }
            }
            Node::Bin(op, a, b) => {
                let p = prec(op);
                let (lp, rp) = if *op == "**" { (p + 1, p) } else { (p, p + 1) };
                let s = format!("{} {op} {}", go(a, lp), go(b, rp));
                if outer > p {
                    format!("({s})")
                } else {
                    s
                }
            }
            Node::Compare(ops, xs) => {
                let mut s = go(&xs[0], 1);
                for (op, x) in ops.iter().zip(&xs[1..]) {
                    s.push_str(&format!(" {op} {}", go(x, 1)));
                }
                if outer > 0 {
                    format!("({s})")
                } else {
                    s
                }
            }
            Node::Call(f, args, _) => {
                format!(
                    "{f}({})",
                    args.iter().map(|a| go(a, 0)).collect::<Vec<_>>().join(", ")
                )
            }
        }
    }
    go(n, 0)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

type PResult = Result<Node, String>;

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t') {
            self.i += 1;
        }
    }
    fn peek(&mut self, tok: &str) -> bool {
        self.ws();
        self.s[self.i..].starts_with(tok.as_bytes())
    }
    fn eat(&mut self, tok: &str) -> bool {
        if self.peek(tok) {
            self.i += tok.len();
            true
        } else {
            false
        }
    }
    fn ident_at(&mut self) -> Option<String> {
        self.ws();
        let st = self.i;
        let mut j = st;
        while j < self.s.len() && (self.s[j].is_ascii_alphanumeric() || self.s[j] == b'_') {
            j += 1;
        }
        (j > st && !self.s[st].is_ascii_digit())
            .then(|| String::from_utf8_lossy(&self.s[st..j]).into_owned())
    }
    fn keyword(&mut self, kw: &str) -> bool {
        let save = self.i;
        if self.ident_at().as_deref() == Some(kw) {
            self.i += kw.len();
            true
        } else {
            self.i = save;
            false
        }
    }

    fn expr(&mut self) -> PResult {
        let a = self.not_expr()?;
        for kw in ["and", "or", "if"] {
            if self.keyword(kw) {
                let b = self.expr()?;
                return Ok(Node::Other(format!("{} {kw} {}", unparse(&a), unparse(&b))));
            }
        }
        Ok(a)
    }
    fn not_expr(&mut self) -> PResult {
        if self.keyword("not") {
            let a = self.not_expr()?;
            return Ok(Node::Other(format!("not {}", unparse(&a))));
        }
        self.comparison()
    }
    fn comparison(&mut self) -> PResult {
        let first = self.arith()?;
        let (mut ops, mut xs) = (Vec::new(), vec![first]);
        loop {
            let op = ["<=", ">=", "==", "!=", "<", ">"]
                .into_iter()
                .find(|op| self.peek(op));
            let Some(op) = op else { break };
            self.eat(op);
            ops.push(op);
            xs.push(self.arith()?);
        }
        Ok(if ops.is_empty() {
            xs.pop().unwrap()
        } else {
            Node::Compare(ops, xs)
        })
    }
    fn arith(&mut self) -> PResult {
        let mut a = self.term()?;
        loop {
            let op = if self.peek("+") {
                "+"
            } else if self.peek("-") {
                "-"
            } else {
                break;
            };
            self.eat(op);
            let b = self.term()?;
            a = Node::Bin(op, Box::new(a), Box::new(b));
        }
        Ok(a)
    }
    fn term(&mut self) -> PResult {
        let mut a = self.factor()?;
        loop {
            let op = if self.peek("**") {
                break;
            } else if self.peek("//") {
                "//"
            } else if self.peek("*") {
                "*"
            } else if self.peek("/") {
                "/"
            } else if self.peek("%") {
                "%"
            } else if self.peek("@") {
                "@"
            } else {
                break;
            };
            self.eat(op);
            let b = self.factor()?;
            a = Node::Bin(op, Box::new(a), Box::new(b));
        }
        Ok(a)
    }
    fn factor(&mut self) -> PResult {
        for op in ['-', '+', '~'] {
            if self.peek(&op.to_string()) && !(op == '-' && self.peek("->")) {
                self.i += 1;
                let x = self.factor()?;
                return Ok(Node::Unary(op, Box::new(x)));
            }
        }
        self.power()
    }
    fn power(&mut self) -> PResult {
        let a = self.primary()?;
        if self.eat("**") {
            let b = self.factor()?;
            return Ok(Node::Bin("**", Box::new(a), Box::new(b)));
        }
        Ok(a)
    }
    fn primary(&mut self) -> PResult {
        let mut a = self.atom()?;
        loop {
            if self.eat("(") {
                let (mut args, mut keywords) = (Vec::new(), false);
                if !self.eat(")") {
                    loop {
                        let save = self.i;
                        if let Some(name) = self.ident_at() {
                            self.i += name.len();
                            if self.peek("=") && !self.peek("==") {
                                self.eat("=");
                                keywords = true;
                                let v = self.expr()?;
                                args.push(Node::Other(format!("{name}={}", unparse(&v))));
                            } else {
                                self.i = save;
                                args.push(self.expr()?);
                            }
                        } else {
                            args.push(self.expr()?);
                        }
                        if self.eat(")") {
                            break;
                        }
                        if !self.eat(",") {
                            return Err("'(' was never closed".into());
                        }
                        if self.eat(")") {
                            break;
                        }
                    }
                }
                a = match a {
                    Node::Name(f) => Node::Call(f, args, keywords),
                    other => Node::Other(format!(
                        "{}({})",
                        unparse(&other),
                        args.iter().map(unparse).collect::<Vec<_>>().join(", ")
                    )),
                };
            } else if self.eat(".") {
                let Some(name) = self.ident_at() else {
                    return Err("invalid syntax".into());
                };
                self.i += name.len();
                a = Node::Other(format!("{}.{name}", unparse(&a)));
            } else if self.eat("[") {
                let idx = self.expr()?;
                if !self.eat("]") {
                    return Err("'[' was never closed".into());
                }
                a = Node::Other(format!("{}[{}]", unparse(&a), unparse(&idx)));
            } else {
                return Ok(a);
            }
        }
    }
    fn atom(&mut self) -> PResult {
        self.ws();
        if self.eat("(") {
            let e = self.expr()?;
            if !self.eat(")") {
                return Err("'(' was never closed".into());
            }
            return Ok(e);
        }
        if self.i >= self.s.len() {
            return Err("invalid syntax".into());
        }
        let c = self.s[self.i];
        if c.is_ascii_digit()
            || (c == b'.' && self.s.get(self.i + 1).is_some_and(u8::is_ascii_digit))
        {
            return self.number();
        }
        if let Some(name) = self.ident_at() {
            self.i += name.len();
            return Ok(match name.as_str() {
                "True" | "False" | "None" => Node::OtherConst(name),
                _ => Node::Name(name),
            });
        }
        Err("invalid syntax".into())
    }
    fn number(&mut self) -> PResult {
        let st = self.i;
        let s = self.s;
        let mut j = st;
        if s[j] == b'0'
            && s.get(j + 1)
                .is_some_and(|b| matches!(b, b'x' | b'X' | b'o' | b'O' | b'b' | b'B'))
        {
            let radix = match s[j + 1] {
                b'x' | b'X' => 16,
                b'o' | b'O' => 8,
                _ => 2,
            };
            j += 2;
            while j < s.len() && (s[j].is_ascii_alphanumeric() || s[j] == b'_') {
                j += 1;
            }
            self.i = j;
            let text = String::from_utf8_lossy(&s[st..j]).into_owned();
            let digits: String = text[2..].chars().filter(|c| *c != '_').collect();
            let v =
                i128::from_str_radix(&digits, radix).map_err(|_| "invalid syntax".to_string())?;
            return Ok(Node::Num(v as f64, v.to_string(), true));
        }
        while j < s.len() && (s[j].is_ascii_digit() || s[j] == b'_') {
            j += 1;
        }
        let mut is_float = false;
        if j < s.len() && s[j] == b'.' {
            is_float = true;
            j += 1;
            while j < s.len() && (s[j].is_ascii_digit() || s[j] == b'_') {
                j += 1;
            }
        }
        if j < s.len() && matches!(s[j], b'e' | b'E') {
            let mut k = j + 1;
            if k < s.len() && matches!(s[k], b'+' | b'-') {
                k += 1;
            }
            if k < s.len() && s[k].is_ascii_digit() {
                is_float = true;
                j = k;
                while j < s.len() && (s[j].is_ascii_digit() || s[j] == b'_') {
                    j += 1;
                }
            }
        }
        let text = String::from_utf8_lossy(&s[st..j]).into_owned();
        self.i = j;
        if j < s.len() && matches!(s[j], b'j' | b'J') {
            self.i += 1;
            return Ok(Node::OtherConst(format!("{text}j")));
        }
        if j < s.len() && (s[j].is_ascii_alphabetic() || s[j] == b'_') {
            return Err("invalid decimal literal".into());
        }
        let clean: String = text.chars().filter(|c| *c != '_').collect();
        if is_float {
            let v: f64 = clean.parse().map_err(|_| "invalid syntax".to_string())?;
            Ok(Node::Num(v, crate::config::py_float(v), false))
        } else {
            if clean.len() > 1 && clean.starts_with('0') && clean.bytes().any(|b| b != b'0') {
                return Err("leading zeros in decimal integer literals are not permitted".into());
            }
            let v: f64 = clean.parse().map_err(|_| "invalid syntax".to_string())?;
            let digits = clean.trim_start_matches('0');
            Ok(Node::Num(
                v,
                if digits.is_empty() {
                    "0".into()
                } else {
                    digits.into()
                },
                true,
            ))
        }
    }
}

fn parse(text: &str) -> PResult {
    let mut p = Parser {
        s: text.as_bytes(),
        i: 0,
    };
    let n = p.expr()?;
    p.ws();
    if p.i != p.s.len() {
        return Err("invalid syntax".into());
    }
    Ok(n)
}

const FUNCTIONS: [(&str, usize, Option<usize>); 7] = [
    ("abs", 1, Some(1)),
    ("exp", 1, Some(1)),
    ("log", 1, Some(1)),
    ("sqrt", 1, Some(1)),
    ("min", 2, None),
    ("max", 2, None),
    ("clip", 3, Some(3)),
];

/// `_check`: refuse everything that is not in the expression language of PhosKinTime's mechanism files.
fn check(n: &Node, what: &str) -> Result<(), InputError> {
    let refuse = |n: &Node| {
        InputError(format!(
            "{what}: {} is not allowed in an expression",
            py_str_repr(&unparse(n))
        ))
    };
    let parts: Vec<&Node> = match n {
        Node::Num(..) => return Ok(()),
        Node::Name(id) => {
            if id != "t" {
                return Err(InputError(format!(
                    "{what} may only read t, not {}",
                    py_str_repr(id)
                )));
            }
            return Ok(());
        }
        Node::Unary(op, x) if *op == '-' || *op == '+' => return check(x, what),
        Node::Bin(op, a, b) if ["+", "-", "*", "/", "**"].contains(op) => vec![a, b],
        Node::Compare(ops, xs) if ops.len() == 1 => xs.iter().collect(),
        Node::Call(f, args, false) if f == "if_else" || FUNCTIONS.iter().any(|(g, ..)| g == f) => {
            let (low, high) = if f == "if_else" {
                (3, Some(3))
            } else {
                let (_, l, h) = FUNCTIONS.iter().find(|(g, ..)| g == f).unwrap();
                (*l, *h)
            };
            if args.len() < low || high.is_some_and(|h| args.len() > h) {
                return Err(InputError(format!(
                    "{what}: {f}() has {} arguments",
                    args.len()
                )));
            }
            args.iter().collect()
        }
        other => return Err(refuse(other)),
    };
    for p in parts {
        check(p, what)?;
    }
    Ok(())
}

/// Python's `min()` / `max()` of floats: the first value that no later value beats.
fn py_min(v: &[f64]) -> f64 {
    let mut m = v[0];
    for &x in &v[1..] {
        if x < m {
            m = x;
        }
    }
    m
}

fn py_max(v: &[f64]) -> f64 {
    let mut m = v[0];
    for &x in &v[1..] {
        if x > m {
            m = x;
        }
    }
    m
}

/// Python's float `**`.
fn py_pow(a: f64, b: f64) -> Result<f64, String> {
    if b == 0.0 {
        return Ok(1.0);
    }
    if a == 0.0 && b < 0.0 {
        return Err("0.0 cannot be raised to a negative power".into());
    }
    if a < 0.0 && a.is_finite() && b.is_finite() && b.fract() != 0.0 {
        return Err("a negative number to a fractional power is complex".into());
    }
    let r = a.powf(b);
    if r.is_infinite() && a.is_finite() && b.is_finite() {
        return Err("(34, 'Numerical result out of range')".into());
    }
    Ok(r)
}

fn evaluate(n: &Node, t: f64) -> Result<f64, String> {
    Ok(match n {
        Node::Num(v, _, is_int) => {
            if *is_int && v.is_infinite() {
                return Err("int too large to convert to float".into());
            }
            *v
        }
        Node::Name(_) => t,
        Node::Unary(op, x) => {
            let v = evaluate(x, t)?;
            if *op == '-' {
                -v
            } else {
                v
            }
        }
        Node::Bin(op, a, b) => {
            let (x, y) = (evaluate(a, t)?, evaluate(b, t)?);
            match *op {
                "+" => x + y,
                "-" => x - y,
                "*" => x * y,
                "/" => {
                    if y == 0.0 {
                        return Err("float division by zero".into());
                    }
                    x / y
                }
                _ => py_pow(x, y)?,
            }
        }
        Node::Compare(ops, xs) => {
            let (x, y) = (evaluate(&xs[0], t)?, evaluate(&xs[1], t)?);
            let r = match ops[0] {
                "<" => x < y,
                "<=" => x <= y,
                ">" => x > y,
                ">=" => x >= y,
                "==" => x == y,
                _ => x != y,
            };
            f64::from(u8::from(r))
        }
        Node::Call(f, args, _) if f == "if_else" => {
            let c = evaluate(&args[0], t)?;
            evaluate(if c != 0.0 { &args[1] } else { &args[2] }, t)?
        }
        Node::Call(f, args, _) => {
            let v = args
                .iter()
                .map(|a| evaluate(a, t))
                .collect::<Result<Vec<_>, _>>()?;
            match f.as_str() {
                "abs" => v[0].abs(),
                "exp" => {
                    let r = v[0].exp();
                    if r.is_infinite() && v[0].is_finite() {
                        return Err("math range error".into());
                    }
                    r
                }
                "log" => {
                    if v[0] <= 0.0 {
                        return Err("math domain error".into());
                    }
                    v[0].ln()
                }
                "sqrt" => {
                    if v[0] < 0.0 {
                        return Err("math domain error".into());
                    }
                    v[0].sqrt()
                }
                "min" => py_min(&v),
                "max" => py_max(&v),
                _ => py_min(&[py_max(&[v[0], v[1]]), v[2]]),
            }
        }
        _ => unreachable!("refused by check"),
    })
}

fn expression(drive: &Drive, times: &[f64], what: &str) -> Result<Vec<f64>, InputError> {
    let text = match drive.decl.get("value") {
        Some(Value::String(s)) if !s.trim().is_empty() => s,
        _ => {
            return Err(InputError(format!(
                "{what}: kind 'expr' needs value = \"<expression in t>\""
            )))
        }
    };
    let source = text.trim().replace('^', "**");
    let tree = parse(&source)
        .map_err(|e| InputError(format!("{what}: {}: syntax error ({e})", py_str_repr(text))))?;
    check(&tree, &format!("{what}: {}", py_str_repr(text)))?;
    times
        .iter()
        .map(|&t| {
            let v = evaluate(&tree, t).map_err(|e| {
                InputError(format!(
                    "{what}: {} fails at t = {}: {e}",
                    py_str_repr(text),
                    fmt_g(t)
                ))
            })?;
            if !v.is_finite() {
                return Err(InputError(format!(
                    "{what}: {} is not finite at t = {}",
                    py_str_repr(text),
                    fmt_g(t)
                )));
            }
            Ok(v)
        })
        .collect()
}
