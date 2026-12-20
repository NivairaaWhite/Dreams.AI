//! AdamW with global-norm clipping, a cosine schedule, and exact save/restore of its state.

use crate::npz::Npy;
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::collections::HashMap;

/// Linear warm-up for `warmup` steps, then cosine decay from `peak` to `peak * min_ratio` as `frac` (0..1) of the run elapses.
pub fn cosine_lr(peak: f64, min_ratio: f64, warmup: usize, step: usize, frac: f64) -> f64 {
    if warmup > 0 && step < warmup {
        return peak * (step as f64 + 1.0) / warmup as f64;
    }
    let f = frac.clamp(0.0, 1.0);
    peak * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + (std::f64::consts::PI * f).cos()))
}

#[derive(Clone, Debug)]
pub struct StepInfo {
    pub grad_norm: f64,
    /// false when a non-finite gradient made the optimiser skip the step (one bad batch can never poison the weights)
    pub applied: bool,
}

pub struct AdamW {
    pub b1: f64,
    pub b2: f64,
    pub eps: f64,
    pub wd: f64,
    pub t: u64,
    shapes: Vec<Vec<usize>>,
    decay: Vec<bool>,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl AdamW {
    /// Weight decay applies to matrices only (arrays with at least two dimensions), never to norm gains.
    pub fn new(shapes: &[Vec<usize>], b1: f64, b2: f64, eps: f64, weight_decay: f64) -> AdamW {
        let zeros: Vec<Vec<f32>> = shapes
            .iter()
            .map(|s| vec![0f32; s.iter().product()])
            .collect();
        AdamW {
            b1,
            b2,
            eps,
            wd: weight_decay,
            t: 0,
            shapes: shapes.to_vec(),
            decay: shapes.iter().map(|s| s.len() >= 2).collect(),
            m: zeros.clone(),
            v: zeros,
        }
    }

    pub fn norm(grads: &[Vec<f32>]) -> f64 {
        grads
            .iter()
            .map(|g| g.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
            .sum::<f64>()
            .sqrt()
    }

    /// One update in place. A non-finite gradient skips the step entirely.
    pub fn step(
        &mut self,
        params: &mut [Vec<f32>],
        grads: &[Vec<f32>],
        lr: f64,
        clip: Option<f64>,
    ) -> StepInfo {
        let gn = AdamW::norm(grads);
        if !gn.is_finite() {
            return StepInfo {
                grad_norm: gn,
                applied: false,
            };
        }
        let mut scale = 1f32;
        if let Some(c) = clip {
            if c > 0.0 && gn > c {
                scale = (c / (gn + 1e-12)) as f32;
            }
        }
        self.t += 1;
        let bc1 = (1.0 - self.b1.powi(self.t as i32)) as f32;
        let bc2 = (1.0 - self.b2.powi(self.t as i32)) as f32;
        let (b1, b2, eps, wd, lr) = (
            self.b1 as f32,
            self.b2 as f32,
            self.eps as f32,
            self.wd as f32,
            lr as f32,
        );
        params
            .par_iter_mut()
            .zip(grads.par_iter())
            .zip(self.m.par_iter_mut())
            .zip(self.v.par_iter_mut())
            .zip(self.decay.par_iter())
            .for_each(|((((p, g), m), v), &decay)| {
                for i in 0..p.len() {
                    let gi = if scale != 1.0 { g[i] * scale } else { g[i] };
                    m[i] = m[i] * b1 + (1.0 - b1) * gi;
                    v[i] = v[i] * b2 + (1.0 - b2) * (gi * gi);
                    let mut upd = (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
                    if decay && wd != 0.0 {
                        upd += wd * p[i];
                    }
                    p[i] -= lr * upd;
                }
            });
        StepInfo {
            grad_norm: gn,
            applied: true,
        }
    }

    // ---- state ----------------------------------------------------------------------------------------------
    pub fn state_arrays(&self, names: &[String], prefix: &str) -> Vec<(String, Npy)> {
        let mut out = Vec::with_capacity(names.len() * 2 + 1);
        for (i, n) in names.iter().enumerate() {
            out.push((
                format!("{prefix}.m.{n}"),
                Npy::f32(self.shapes[i].clone(), self.m[i].clone()),
            ));
        }
        for (i, n) in names.iter().enumerate() {
            out.push((
                format!("{prefix}.v.{n}"),
                Npy::f32(self.shapes[i].clone(), self.v[i].clone()),
            ));
        }
        out.push((
            format!("{prefix}.t"),
            Npy::i64(vec![1], vec![self.t as i64]),
        ));
        out
    }

    /// Restore from arrays written by [`state_arrays`]. Returns Ok(false) (and changes nothing) if anything is missing or mis-sized.
    pub fn load_state(
        &mut self,
        names: &[String],
        arrays: &HashMap<String, Npy>,
        prefix: &str,
    ) -> Result<bool> {
        if names.len() != self.m.len() {
            bail!(
                "optimizer state does not match the model ({} vs {} parameters)",
                names.len(),
                self.m.len()
            );
        }
        let mut m = Vec::new();
        let mut v = Vec::new();
        for (i, n) in names.iter().enumerate() {
            match (
                arrays.get(&format!("{prefix}.m.{n}")),
                arrays.get(&format!("{prefix}.v.{n}")),
            ) {
                (Some(a), Some(b)) if a.len() == self.m[i].len() && b.len() == self.v[i].len() => {
                    m.push(a.to_f32());
                    v.push(b.to_f32());
                }
                _ => return Ok(false),
            }
        }
        let Some(t) = arrays.get(&format!("{prefix}.t")) else {
            return Ok(false);
        };
        let Some(&t0) = t.to_i64().first() else {
            return Ok(false);
        };
        self.m = m;
        self.v = v;
        self.t = t0.max(0) as u64;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_endpoints() {
        assert!((cosine_lr(1.0, 0.1, 10, 0, 0.0) - 0.1).abs() < 1e-12);
        assert!((cosine_lr(1.0, 0.1, 10, 9, 0.0) - 1.0).abs() < 1e-12);
        assert!((cosine_lr(1.0, 0.1, 0, 0, 0.0) - 1.0).abs() < 1e-12);
        assert!((cosine_lr(1.0, 0.1, 0, 5, 1.0) - 0.1).abs() < 1e-12);
        assert!((cosine_lr(1.0, 0.1, 0, 5, 7.0) - 0.1).abs() < 1e-12);
    }

    #[test]
    fn non_finite_gradient_skips_the_step() {
        let mut opt = AdamW::new(&[vec![2, 2]], 0.9, 0.95, 1e-8, 0.1);
        let mut p = vec![vec![1f32; 4]];
        let info = opt.step(&mut p, &[vec![f32::NAN, 0.0, 0.0, 0.0]], 0.1, None);
        assert!(!info.applied);
        assert_eq!(p[0], vec![1f32; 4]);
        assert_eq!(opt.t, 0);
    }

    #[test]
    fn state_round_trips() {
        let names = vec!["w".to_string(), "b".to_string()];
        let shapes = vec![vec![2, 2], vec![2]];
        let mut a = AdamW::new(&shapes, 0.9, 0.95, 1e-8, 0.1);
        let mut p = vec![vec![0.5f32; 4], vec![0.1f32; 2]];
        a.step(&mut p, &[vec![0.1; 4], vec![0.2; 2]], 0.01, Some(1.0));
        let map: HashMap<String, Npy> = a.state_arrays(&names, "opt").into_iter().collect();
        let mut b = AdamW::new(&shapes, 0.9, 0.95, 1e-8, 0.1);
        assert!(b.load_state(&names, &map, "opt").unwrap());
        assert_eq!(b.t, 1);
        assert_eq!(b.m, a.m);
        assert_eq!(b.v, a.v);
    }
}
