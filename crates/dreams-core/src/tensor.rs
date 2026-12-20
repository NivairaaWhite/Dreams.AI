//! f32 kernels. Row-major everywhere. The matmuls are rayon-parallel above a work threshold and written so the inner loops
//! auto-vectorise (axpy form for `A·B`, 8-lane dot products for `A·Bᵀ`).

use rayon::prelude::*;

const PAR_MIN_WORK: usize = 1 << 15;

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = [0f32; 8];
    let chunks = n / 8;
    for c in 0..chunks {
        let o = c * 8;
        for l in 0..8 {
            acc[l] += a[o + l] * b[o + l];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for t in chunks * 8..n {
        s += a[t] * b[t];
    }
    s
}

#[inline]
fn row_axpy(arow: &[f32], b: &[f32], crow: &mut [f32], n: usize) {
    for (kk, &av) in arow.iter().enumerate() {
        let brow = &b[kk * n..kk * n + n];
        for (x, y) in crow.iter_mut().zip(brow) {
            *x += av * *y;
        }
    }
}

/// Cache-tiled kernel: C_sub(m_len, n_len) += A(m_len, k_len) * B(k_len, n_len)
/// using MR=4, KC=64, NC=128 blocking for L1/L2 cache locality.
#[allow(clippy::too_many_arguments)]
#[inline]
fn matmul_tile(
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    m_len: usize,
    k_len: usize,
    n_len: usize,
) {
    const MR: usize = 4;
    const KC: usize = 64;
    const NC: usize = 128;
    for j0 in (0..n_len).step_by(NC) {
        let jb = (n_len - j0).min(NC);
        for k0 in (0..k_len).step_by(KC) {
            let kb = (k_len - k0).min(KC);
            let mut i = 0;
            while i + MR <= m_len {
                for kk in 0..kb {
                    let k_idx = k0 + kk;
                    let a0 = a[i * lda + k_idx];
                    let a1 = a[(i + 1) * lda + k_idx];
                    let a2 = a[(i + 2) * lda + k_idx];
                    let a3 = a[(i + 3) * lda + k_idx];
                    let brow = &b[k_idx * ldb + j0..k_idx * ldb + j0 + jb];
                    let c0 = &mut c[i * ldc + j0..i * ldc + j0 + jb];
                    for (cc, &bb) in c0.iter_mut().zip(brow) {
                        *cc += a0 * bb;
                    }
                    let c1 = &mut c[(i + 1) * ldc + j0..(i + 1) * ldc + j0 + jb];
                    for (cc, &bb) in c1.iter_mut().zip(brow) {
                        *cc += a1 * bb;
                    }
                    let c2 = &mut c[(i + 2) * ldc + j0..(i + 2) * ldc + j0 + jb];
                    for (cc, &bb) in c2.iter_mut().zip(brow) {
                        *cc += a2 * bb;
                    }
                    let c3 = &mut c[(i + 3) * ldc + j0..(i + 3) * ldc + j0 + jb];
                    for (cc, &bb) in c3.iter_mut().zip(brow) {
                        *cc += a3 * bb;
                    }
                }
                i += MR;
            }
            while i < m_len {
                let crow = &mut c[i * ldc + j0..i * ldc + j0 + jb];
                for kk in 0..kb {
                    let k_idx = k0 + kk;
                    let av = a[i * lda + k_idx];
                    let brow = &b[k_idx * ldb + j0..k_idx * ldb + j0 + jb];
                    for (cc, &bb) in crow.iter_mut().zip(brow) {
                        *cc += av * bb;
                    }
                }
                i += 1;
            }
        }
    }
}

/// C(m,n) (+)= A(m,k) · B(k,n)
pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, acc: bool) {
    assert!(
        a.len() >= m * k && b.len() >= k * n && c.len() >= m * n,
        "matmul: bad sizes"
    );
    if m == 0 || n == 0 {
        return;
    }
    let c = &mut c[..m * n];
    if !acc {
        c.iter_mut().for_each(|x| *x = 0.0);
    }
    let work = m * k * n;
    if m == 1 {
        if work >= PAR_MIN_WORK {
            const CH: usize = 512;
            c.par_chunks_mut(CH).enumerate().for_each(|(ci, chunk)| {
                let j0 = ci * CH;
                for kk in 0..k {
                    let av = a[kk];
                    let brow = &b[kk * n + j0..kk * n + j0 + chunk.len()];
                    for (x, y) in chunk.iter_mut().zip(brow) {
                        *x += av * *y;
                    }
                }
            });
        } else {
            row_axpy(&a[..k], b, c, n);
        }
    } else if work >= PAR_MIN_WORK {
        const MC: usize = 16;
        c.par_chunks_mut(MC * n).enumerate().for_each(|(ti, cblk)| {
            let i0 = ti * MC;
            let mb = cblk.len() / n;
            matmul_tile(&a[i0 * k..], k, b, n, cblk, n, mb, k, n);
        });
    } else {
        matmul_tile(a, k, b, n, c, n, m, k, n);
    }
}

/// C(m,n) (+)= A(m,k) · B(n,k)ᵀ
pub fn matmul_nt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, acc: bool) {
    assert!(
        a.len() >= m * k && b.len() >= n * k && c.len() >= m * n,
        "matmul_nt: bad sizes"
    );
    if m == 0 || n == 0 {
        return;
    }
    let c = &mut c[..m * n];
    if !acc {
        c.iter_mut().for_each(|x| *x = 0.0);
    }
    let work = m * k * n;
    if m == 1 {
        let arow = &a[..k];
        if work >= PAR_MIN_WORK {
            const CH: usize = 256;
            c.par_chunks_mut(CH).enumerate().for_each(|(ci, chunk)| {
                let j0 = ci * CH;
                for (jj, x) in chunk.iter_mut().enumerate() {
                    let j = j0 + jj;
                    *x += dot(arow, &b[j * k..(j + 1) * k]);
                }
            });
        } else {
            for (j, x) in c.iter_mut().enumerate() {
                *x += dot(arow, &b[j * k..(j + 1) * k]);
            }
        }
    } else {
        const NC: usize = 64;
        const KC: usize = 64;
        let body = |i: usize, row: &mut [f32]| {
            let arow = &a[i * k..(i + 1) * k];
            for j0 in (0..n).step_by(NC) {
                let jb = (n - j0).min(NC);
                for k0 in (0..k).step_by(KC) {
                    let kb = (k - k0).min(KC);
                    let asub = &arow[k0..k0 + kb];
                    for jj in 0..jb {
                        let j = j0 + jj;
                        row[j] += dot(asub, &b[j * k + k0..j * k + k0 + kb]);
                    }
                }
            }
        };
        if work >= PAR_MIN_WORK {
            c.par_chunks_mut(n)
                .enumerate()
                .for_each(|(i, row)| body(i, row));
        } else {
            for (i, row) in c.chunks_mut(n).enumerate() {
                body(i, row);
            }
        }
    }
}

/// C(m,n) (+)= A(k,m)ᵀ · B(k,n)
pub fn matmul_tn(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, acc: bool) {
    assert!(
        a.len() >= k * m && b.len() >= k * n && c.len() >= m * n,
        "matmul_tn: bad sizes"
    );
    if m == 0 || n == 0 {
        return;
    }
    let c = &mut c[..m * n];
    if !acc {
        c.iter_mut().for_each(|x| *x = 0.0);
    }
    const KC: usize = 64;
    const NC: usize = 128;
    let body = |i: usize, row: &mut [f32]| {
        for j0 in (0..n).step_by(NC) {
            let jb = (n - j0).min(NC);
            for k0 in (0..k).step_by(KC) {
                let kb = (k - k0).min(KC);
                let crow = &mut row[j0..j0 + jb];
                for kk in 0..kb {
                    let r = k0 + kk;
                    let av = a[r * m + i];
                    let brow = &b[r * n + j0..r * n + j0 + jb];
                    for (x, y) in crow.iter_mut().zip(brow) {
                        *x += av * *y;
                    }
                }
            }
        }
    };
    if m * k * n >= PAR_MIN_WORK {
        c.par_chunks_mut(n)
            .enumerate()
            .for_each(|(i, row)| body(i, row));
    } else {
        for (i, row) in c.chunks_mut(n).enumerate() {
            body(i, row);
        }
    }
}

// ------------------------------------------------------------------------------------------------ RMSNorm

/// y = x * inv * g with inv = 1/sqrt(mean(x²)+eps) per row. Returns (y, xh = x*inv, inv per row).
pub fn rms_forward(
    x: &[f32],
    g: &[f32],
    rows: usize,
    d: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut y = vec![0f32; rows * d];
    let mut xh = vec![0f32; rows * d];
    let mut inv = vec![0f32; rows];
    y.par_chunks_mut(d)
        .zip(xh.par_chunks_mut(d))
        .zip(inv.par_iter_mut())
        .enumerate()
        .for_each(|(r, ((yr, xr), iv))| {
            let row = &x[r * d..(r + 1) * d];
            let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
            let i = 1.0 / (ms + eps).sqrt();
            *iv = i;
            for j in 0..d {
                let h = row[j] * i;
                xr[j] = h;
                yr[j] = h * g[j];
            }
        });
    (y, xh, inv)
}

/// Backward of [`rms_forward`]: returns (dx, dg).
pub fn rms_backward(
    dy: &[f32],
    g: &[f32],
    xh: &[f32],
    inv: &[f32],
    rows: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut dx = vec![0f32; rows * d];
    dx.par_chunks_mut(d).enumerate().for_each(|(r, dxr)| {
        let dyr = &dy[r * d..(r + 1) * d];
        let xhr = &xh[r * d..(r + 1) * d];
        let mut m = 0f32;
        for j in 0..d {
            m += dyr[j] * g[j] * xhr[j];
        }
        m /= d as f32;
        for j in 0..d {
            dxr[j] = inv[r] * (dyr[j] * g[j] - xhr[j] * m);
        }
    });
    let mut dg = vec![0f32; d];
    for r in 0..rows {
        let dyr = &dy[r * d..(r + 1) * d];
        let xhr = &xh[r * d..(r + 1) * d];
        for j in 0..d {
            dg[j] += dyr[j] * xhr[j];
        }
    }
    (dx, dg)
}

// ------------------------------------------------------------------------------------------------ SwiGLU pieces

#[inline]
pub fn sigmoid(a: f32) -> f32 {
    1.0 / (1.0 + (-a).exp())
}

// ------------------------------------------------------------------------------------------------ RoPE

#[derive(Clone, Debug)]
pub struct Rope {
    pub half: usize,
    pub len: usize,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RopeScale {
    None,
    Linear(f64),
    Ntk(f64),
}

impl RopeScale {
    pub fn from_config(kind: &str, factor: f64) -> Self {
        let f = factor.max(1.0);
        match kind.trim().to_ascii_lowercase().as_str() {
            "linear" if f > 1.0 => RopeScale::Linear(f),
            "ntk" if f > 1.0 => RopeScale::Ntk(f),
            _ => RopeScale::None,
        }
    }
}

impl Rope {
    /// Tables for positions 0..len and head width `hd` (even). Computed in f64, stored as f32.
    pub fn new(hd: usize, len: usize, theta: f64) -> Rope {
        Self::new_scaled(hd, len, theta, RopeScale::None)
    }

    /// Tables with optional Linear or NTK-aware RoPE context scaling.
    pub fn new_scaled(hd: usize, len: usize, theta: f64, scale: RopeScale) -> Rope {
        let half = hd / 2;
        let mut cos = vec![0f32; len * half];
        let mut sin = vec![0f32; len * half];
        let (eff_theta, pos_div) = match scale {
            RopeScale::None => (theta, 1.0),
            RopeScale::Linear(f) => (theta, f.max(1.0)),
            RopeScale::Ntk(f) => {
                let exp = if hd > 2 {
                    hd as f64 / (hd as f64 - 2.0)
                } else {
                    1.0
                };
                (theta * f.max(1.0).powf(exp), 1.0)
            }
        };
        for p in 0..len {
            let pf = p as f64 / pos_div;
            for i in 0..half {
                let inv = eff_theta.powf(-((2 * i) as f64) / hd as f64);
                let ang = pf * inv;
                cos[p * half + i] = ang.cos() as f32;
                sin[p * half + i] = ang.sin() as f32;
            }
        }
        Rope {
            half,
            len,
            cos,
            sin,
        }
    }

    /// Rotate `rows` vectors of width 2*half in place; row r uses position `pos[r]`. `back` applies the transpose (for gradients).
    pub fn apply(&self, x: &mut [f32], pos: &[usize], back: bool) {
        let hd = self.half * 2;
        for (r, &p) in pos.iter().enumerate() {
            let row = &mut x[r * hd..(r + 1) * hd];
            let c = &self.cos[p * self.half..(p + 1) * self.half];
            let s = &self.sin[p * self.half..(p + 1) * self.half];
            for i in 0..self.half {
                let (a, b) = (row[i], row[self.half + i]);
                if back {
                    row[i] = a * c[i] + b * s[i];
                    row[self.half + i] = b * c[i] - a * s[i];
                } else {
                    row[i] = a * c[i] - b * s[i];
                    row[self.half + i] = a * s[i] + b * c[i];
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ head layout

/// (B*T, H*hd) -> (B, H, T, hd)
pub fn to_heads(x: &[f32], b: usize, t: usize, h: usize, hd: usize) -> Vec<f32> {
    let d = h * hd;
    let mut out = vec![0f32; b * h * t * hd];
    out.par_chunks_mut(t * hd)
        .enumerate()
        .for_each(|(bh, blk)| {
            let (bi, hi) = (bh / h, bh % h);
            for tt in 0..t {
                let src = &x[(bi * t + tt) * d + hi * hd..(bi * t + tt) * d + (hi + 1) * hd];
                blk[tt * hd..(tt + 1) * hd].copy_from_slice(src);
            }
        });
    out
}

/// (B, H, T, hd) -> (B*T, H*hd)
pub fn from_heads(x: &[f32], b: usize, t: usize, h: usize, hd: usize) -> Vec<f32> {
    let d = h * hd;
    let mut out = vec![0f32; b * t * d];
    out.par_chunks_mut(t * d).enumerate().for_each(|(bi, blk)| {
        for hi in 0..h {
            for tt in 0..t {
                let src = &x[((bi * h + hi) * t + tt) * hd..((bi * h + hi) * t + tt + 1) * hd];
                blk[tt * d + hi * hd..tt * d + (hi + 1) * hd].copy_from_slice(src);
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                for t in 0..k {
                    c[i * n + j] += a[i * k + t] * b[t * n + j];
                }
            }
        }
        c
    }

    fn seq(n: usize, s: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 * 0.37 + s).sin()) * 0.5)
            .collect()
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-3 * (1.0 + y.abs()), "{x} vs {y}");
        }
    }

    #[test]
    fn three_matmuls_agree_with_the_naive_one() {
        for &(m, k, n) in &[
            (1usize, 5usize, 7usize),
            (3, 4, 5),
            (40, 33, 70),
            (1, 300, 900),
        ] {
            let a = seq(m * k, 0.1);
            let b = seq(k * n, 0.7);
            let want = naive(&a, &b, m, k, n);
            let mut c = vec![0f32; m * n];
            matmul(&a, &b, &mut c, m, k, n, false);
            close(&c, &want);
            // A·Bᵀ with B stored (n,k)
            let mut bt = vec![0f32; n * k];
            for t in 0..k {
                for j in 0..n {
                    bt[j * k + t] = b[t * n + j];
                }
            }
            let mut c2 = vec![0f32; m * n];
            matmul_nt(&a, &bt, &mut c2, m, k, n, false);
            close(&c2, &want);
            // Aᵀ·B with A stored (k,m)
            let mut at = vec![0f32; k * m];
            for i in 0..m {
                for t in 0..k {
                    at[t * m + i] = a[i * k + t];
                }
            }
            let mut c3 = vec![0f32; m * n];
            matmul_tn(&at, &b, &mut c3, m, k, n, false);
            close(&c3, &want);
            // accumulate
            matmul(&a, &b, &mut c, m, k, n, true);
            let doubled: Vec<f32> = want.iter().map(|x| 2.0 * x).collect();
            close(&c, &doubled);
        }
    }

    #[test]
    fn rope_back_inverts_rope() {
        let rope = Rope::new(8, 16, 10000.0);
        let orig = seq(3 * 8, 0.3);
        let mut x = orig.clone();
        let pos = [0usize, 5, 11];
        rope.apply(&mut x, &pos, false);
        assert!(x.iter().zip(&orig).any(|(a, b)| (a - b).abs() > 1e-4));
        rope.apply(&mut x, &pos, true);
        close(&x, &orig);
    }

    #[test]
    fn heads_round_trip() {
        let (b, t, h, hd) = (2, 3, 4, 2);
        let x = seq(b * t * h * hd, 0.0);
        let y = to_heads(&x, b, t, h, hd);
        assert_eq!(from_heads(&y, b, t, h, hd), x);
    }
}
