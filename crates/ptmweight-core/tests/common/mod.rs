//! Test helpers: invented layers and an independent dense objective that follows the Python formulas
//! (kinopt/local/objfn/{minfn,penalties}.py, tfopt/local/objfn/{minfn,penalties}.py) term by term, generic over
//! num-dual numbers. JAX's conventions at the kinks (spec §3): clip′(0) = 0.5, abs′(0) = 1.
#![allow(dead_code)]
use num_dual::DualNum;
use ptmweight_core::config::{KinoptLoss, TfoptLoss, Transform};
use ptmweight_core::objective::{LossKind, ObjectiveSettings};
use ptmweight_core::problem::LayerSpec;

/// SplitMix64, for invented data only.
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
    pub fn int(&mut self, n: usize) -> usize {
        ((self.next() * n as f64) as usize).min(n - 1)
    }
}

/// An invented layer: n_t targets, n_r regulators (some with sites), T times.
pub fn layer(seed: u64, n_t: usize, n_r: usize, t: usize, baseline_share: bool) -> LayerSpec {
    let mut r = Rng(seed);
    let times: Vec<f64> = (0..t).map(|i| (i * i) as f64 * 3.0 + i as f64).collect();
    let series = |r: &mut Rng| (0..t).map(|_| r.range(0.2, 3.0)).collect::<Vec<_>>();
    let components = (0..n_r)
        .map(|j| {
            let n = if j % 3 == 0 { 1 } else { 1 + r.int(3) };
            (0..n)
                .map(|s| (format!("R{j}_{s}"), series(&mut r)))
                .collect()
        })
        .collect();
    let edges = (0..n_t)
        .map(|_| {
            let n = 1 + r.int(n_r.min(3));
            let mut e: Vec<usize> = Vec::new();
            while e.len() < n {
                let j = r.int(n_r);
                if !e.contains(&j) {
                    e.push(j);
                }
            }
            e
        })
        .collect();
    LayerSpec {
        times,
        targets: (0..n_t).map(|k| format!("T{k}")).collect(),
        observed: (0..n_t).map(|_| series(&mut r)).collect(),
        regulators: (0..n_r).map(|j| format!("R{j}")).collect(),
        components,
        edges,
        baseline_share,
    }
}

/// A feasible θ in our layout: α (and b) on the simplex per target, β summing to 1 per regulator.
pub fn feasible_theta(s: &LayerSpec, seed: u64) -> Vec<f64> {
    let mut r = Rng(seed);
    let mut th = Vec::new();
    let mut alpha = Vec::new();
    let mut bs = Vec::new();
    for e in &s.edges {
        let n = e.len() + s.baseline_share as usize;
        let w: Vec<f64> = (0..n).map(|_| r.range(0.05, 1.0)).collect();
        let tot: f64 = w.iter().sum();
        alpha.extend(w[..e.len()].iter().map(|v| v / tot));
        if s.baseline_share {
            bs.push(w[e.len()] / tot);
        }
    }
    th.extend(alpha);
    th.extend(bs);
    for c in &s.components {
        if c.len() > 1 {
            let mut v: Vec<f64> = (0..c.len()).map(|_| r.range(-1.5, 1.5)).collect();
            let sum: f64 = v.iter().sum();
            let last = v.len() - 1;
            v[last] += 1.0 - sum;
            th.extend(v);
        }
    }
    th
}

fn var<T: DualNum<Primitive = f64> + Copy>(v: &[T]) -> T {
    let n = v.len() as f64;
    let m = v.iter().fold(T::from(0.0), |a, &x| a + x) / n;
    v.iter().fold(T::from(0.0), |a, &x| a + (x - m) * (x - m)) / n
}

fn g<T: DualNum<Primitive = f64> + Copy>(z: T, tr: Transform) -> T {
    match tr {
        Transform::None => z,
        Transform::Clip => {
            if z.re() > 0.0 {
                z
            } else if z.re() < 0.0 {
                z * 0.0
            } else {
                z * 0.5 // value 0, derivative 0.5 (JAX)
            }
        }
        // logaddexp(0, z) = max(z, 0) + log1p(exp(-|z|)), derivative σ(z)
        Transform::Softplus => {
            if z.re() >= 0.0 {
                z + (-z).exp().ln_1p()
            } else {
                z.exp().ln_1p()
            }
        }
    }
}

fn abs<T: DualNum<Primitive = f64> + Copy>(x: T) -> T {
    if x.re() >= 0.0 {
        x
    } else {
        -x
    }
}

/// The objective of the Python tool at θ (our layout), dense, term by term.
pub fn reference<T: DualNum<Primitive = f64> + Copy>(
    s: &LayerSpec,
    set: &ObjectiveSettings,
    th: &[T],
) -> T {
    let zero = T::from(0.0);
    let (nt, t) = (s.targets.len(), s.times.len());
    let n_edges: usize = s.edges.iter().map(|e| e.len()).sum();
    // β per regulator (fixed 1 for a single component)
    let mut pos = n_edges + if s.baseline_share { nt } else { 0 };
    let beta: Vec<Vec<T>> = s
        .components
        .iter()
        .map(|c| {
            if c.len() == 1 {
                vec![T::from(1.0)]
            } else {
                let v = th[pos..pos + c.len()].to_vec();
                pos += c.len();
                v
            }
        })
        .collect();
    let act: Vec<Vec<T>> = s
        .components
        .iter()
        .zip(&beta)
        .map(|(c, b)| {
            (0..t)
                .map(|i| c.iter().zip(b).fold(zero, |a, ((_, x), &bb)| a + bb * x[i]))
                .collect()
        })
        .collect();
    let mut e = 0;
    let mut yhat = vec![vec![zero; t]; nt];
    for k in 0..nt {
        for i in 0..t {
            let mut z = if s.baseline_share {
                th[n_edges + k]
            } else {
                zero
            };
            for (q, &j) in s.edges[k].iter().enumerate() {
                z += th[e + q] * act[j][i];
            }
            yhat[k][i] = g(z, set.transform);
        }
        e += s.edges[k].len();
    }
    let d: Vec<Vec<T>> = (0..nt)
        .map(|k| {
            (0..t)
                .map(|i| yhat[k][i] * -1.0 + s.observed[k][i])
                .collect()
        })
        .collect();
    let obs_var_time = s.observed.iter().map(|r| var(r)).sum::<f64>() / nt as f64;
    let sum_all = |f: &dyn Fn(T) -> T| d.iter().flatten().fold(zero, |a, &x| a + f(x));
    let (mut total, scale) = match set.loss {
        LossKind::Kinopt(l) => {
            let n = nt as f64;
            let f = match l {
                KinoptLoss::Base => sum_all(&|x| x * x) / n,
                KinoptLoss::Weighted => {
                    let var_t: Vec<f64> = (0..t)
                        .map(|i| var(&s.observed.iter().map(|r| r[i]).collect::<Vec<_>>()))
                        .collect();
                    let w: Vec<f64> = var_t.iter().map(|v| 1.0 / (v + 1e-8)).collect();
                    let denom: f64 = w.iter().zip(&var_t).map(|(a, b)| a * b).sum::<f64>() * n;
                    let mut acc = zero;
                    for row in &d {
                        for i in 0..t {
                            acc += row[i] * row[i] * w[i];
                        }
                    }
                    acc / denom
                }
                KinoptLoss::Softl1 => sum_all(&|x| ((x * x * 0.5 + 1.0).sqrt() - 1.0) * 2.0) / n,
                KinoptLoss::Cauchy => sum_all(&|x| (x * x * 0.5 + 1.0).ln()) / n,
                KinoptLoss::Arctan => sum_all(&|x| (x * x).atan()) / n,
            };
            (
                f,
                if l == KinoptLoss::Weighted {
                    1.0
                } else {
                    obs_var_time
                },
            )
        }
        LossKind::Tfopt(l) => {
            let m = (nt * t) as f64;
            let f = match l {
                TfoptLoss::Mae => sum_all(&|x| abs(x)),
                TfoptLoss::SoftL1 => sum_all(&|x| ((x * x + 1.0).sqrt() - 1.0) * 2.0),
                TfoptLoss::Cauchy => sum_all(&|x| (x * x).ln_1p()),
                TfoptLoss::Arctan => sum_all(&|x| (x * x).atan()),
                _ => sum_all(&|x| x * x),
            } / m;
            let all_beta: Vec<T> = beta
                .iter()
                .flatten()
                .copied()
                .chain(s.baseline_share.then(|| T::from(1.0)))
                .collect();
            let (l1, l2) = (1e-6, 1e-6);
            let reg = match l {
                TfoptLoss::ElasticNet => {
                    all_beta.iter().fold(zero, |a, &b| a + abs(b)) * l1
                        + all_beta.iter().fold(zero, |a, &b| a + b * b) * l2
                }
                TfoptLoss::Tikhonov => all_beta.iter().fold(zero, |a, &b| a + b * b) * l1,
                _ => zero,
            };
            (f + reg * obs_var_time, obs_var_time)
        }
    };
    if let Some((strength, mean)) = &set.alpha_prior {
        let mut acc = zero;
        for (q, m) in mean.iter().enumerate() {
            if m.is_finite() {
                acc += (th[q] - *m) * (th[q] - *m);
            }
        }
        total += acc * *strength / nt as f64;
    }
    if let Some(lam) = set.alpha_uniform {
        let mut acc = zero;
        let mut e = 0;
        for edges in &s.edges {
            for q in 0..edges.len() {
                let free = set
                    .alpha_prior
                    .as_ref()
                    .is_none_or(|(_, m)| !m[e + q].is_finite());
                if free {
                    let dv = th[e + q] - 1.0 / edges.len() as f64;
                    acc += dv * dv;
                }
            }
            e += edges.len();
        }
        total += acc * lam * scale / nt as f64;
    }
    if let Some(lam) = set.beta_uniform {
        let multi: Vec<&Vec<T>> = beta.iter().filter(|b| b.len() > 1).collect();
        let mut acc = zero;
        for b in &multi {
            for &v in b.iter() {
                let dv = v - 1.0 / b.len() as f64;
                acc += dv * dv;
            }
        }
        total += acc * lam * scale / (multi.len().max(1)) as f64;
    }
    if let Some(lam) = set.derivative {
        let (t0, t1) = (s.times[0], s.times[t - 1]);
        let tau: Vec<f64> = s.times.iter().map(|x| (x - t0) / (t1 - t0)).collect();
        let dtau: Vec<f64> = tau.windows(2).map(|w| w[1] - w[0]).collect();
        let obs: Vec<Vec<f64>> = s
            .observed
            .iter()
            .map(|r| (0..t - 1).map(|i| (r[i + 1] - r[i]) / dtau[i]).collect())
            .collect();
        let v = obs.iter().map(|r| var(r)).sum::<f64>() / nt as f64;
        let mut acc = zero;
        for k in 0..nt {
            for i in 0..t - 1 {
                let ps = (yhat[k][i + 1] - yhat[k][i]) / dtau[i];
                let dd = ps * -1.0 + obs[k][i];
                acc += dd * dd;
            }
        }
        total += acc / ((nt * (t - 1)) as f64) * lam * scale / v;
    }
    total
}
