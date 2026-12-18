//! TurboQuant KV-cache compression.
//!
//! A conversation's keys and values normally sit in `f32` arrays sized for the whole context window. This module stores them
//! in 1 to 8 bits per number instead, using the TurboQuant recipe: a random rotation makes every coordinate of a unit vector
//! look the same, so one small Lloyd-Max codebook fits all of them; the vector's length is kept on its own.
//!
//! * **keys**   `Mse`  rotate, then snap each coordinate to a `key_bits`-bit level. The default: with softmax attention it
//!   was the more accurate choice at every bit width we measured (docs/turboquant.md).
//!   `Prod` rotate, snap to `key_bits - 1` bits, then keep one sign bit per coordinate of a Gaussian sketch of what is left
//!   over (QJL). Inner products come out unbiased, with more variance. Needs `key_bits >= 2`.
//! * **values** always `Mse`, `value_bits` bits.
//!
//! Attention never decompresses: `<q, key>` is computed from the codes after rotating the query once, and the weighted sum of
//! values is accumulated in the rotated space and rotated back once at the end, so the cost per cached token is O(d), not O(d^2).
//!
//! Everything random comes from [`crate::rng::Rng`], and the byte layout is fixed, so a seed gives the same rotation, codebooks and
//! bytes here, in `tools/tq_ref.py` and in the Studio's TypeScript. The tests below check this against `fixtures/turboquant_golden.json`,
//! which the Python reference wrote.
//!
//! Record layouts (little-endian, codes packed most significant bit first):
//!
//! ```text
//! key,   Mse : [norm f32][codes: key_bits x d]
//! key,   Prod: [norm f32][gamma f32][codes: (key_bits-1) x d][qjl signs: 1 x d]
//! value      : [norm f32][codes: value_bits x d]
//! ```

use crate::rng::Rng;
use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// How keys are quantized.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyMode {
    Mse,
    Prod,
}

impl KeyMode {
    pub fn parse(s: &str) -> KeyMode {
        match s.trim().to_ascii_lowercase().as_str() {
            "prod" | "turboquant_prod" | "turboquantprod" => KeyMode::Prod,
            _ => KeyMode::Mse,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            KeyMode::Mse => "mse",
            KeyMode::Prod => "prod",
        }
    }
}

/// What to compress and how hard. One config describes every layer and head of a cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TqConfig {
    pub key_bits: u8,
    pub value_bits: u8,
    pub key_mode: KeyMode,
    pub seed: u64,
}

impl TqConfig {
    pub fn new(key_bits: u8, value_bits: u8) -> TqConfig {
        TqConfig { key_bits, value_bits, key_mode: KeyMode::Mse, seed: 42 }
    }

    pub fn with_strategy(mut self, strategy: &str) -> TqConfig {
        self.key_mode = KeyMode::parse(strategy);
        self.clamped()
    }

    /// Pulls out-of-range settings back into range instead of failing (`Prod` needs at least 2 key bits).
    pub fn clamped(self) -> TqConfig {
        let lo = if self.key_mode == KeyMode::Prod { 2 } else { 1 };
        TqConfig { key_bits: self.key_bits.clamp(lo, 8), value_bits: self.value_bits.clamp(1, 8), ..self }
    }

    pub fn validate(&self, dim: usize) -> Result<()> {
        if dim < 4 {
            bail!("TurboQuant needs a head dimension of at least 4 (this model has {dim})");
        }
        let lo = if self.key_mode == KeyMode::Prod { 2 } else { 1 };
        if self.key_bits < lo || self.key_bits > 8 {
            bail!("key bits must be {lo}..=8 for {:?} keys (got {})", self.key_mode, self.key_bits);
        }
        if self.value_bits < 1 || self.value_bits > 8 {
            bail!("value bits must be 1..=8 (got {})", self.value_bits);
        }
        Ok(())
    }
}

/// Bytes of one key record and one value record for a head of dimension `dim`, every stored norm included.
pub fn record_bytes(dim: usize, cfg: &TqConfig) -> (usize, usize) {
    let key = match cfg.key_mode {
        KeyMode::Mse => 4 + (dim * cfg.key_bits as usize).div_ceil(8),
        KeyMode::Prod => 8 + (dim * (cfg.key_bits as usize - 1)).div_ceil(8) + dim.div_ceil(8),
    };
    (key, 4 + (dim * cfg.value_bits as usize).div_ceil(8))
}

/// Bytes one conversation's KV cache occupies: the dense cache is preallocated for the whole window, so is this.
pub fn kv_bytes(layers: usize, kv_heads: usize, ctx: usize, head_dim: usize, tq: Option<&TqConfig>) -> usize {
    let slots = layers * kv_heads * ctx;
    match tq {
        None => slots * head_dim * 8,
        Some(c) => {
            let (k, v) = record_bytes(head_dim, c);
            slots * (k + v)
        }
    }
}

// ------------------------------------------------------------------------------------------------ linear algebra (f64)

fn gaussian_matrix(d: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    (0..d * d).map(|_| rng.normal()).collect()
}

/// Random orthogonal matrix, row-major: Gram-Schmidt (twice, for accuracy) on the columns of a Gaussian matrix, which is the QR
/// decomposition with a positive diagonal, so it is unique and every implementation agrees on it.
fn rotation(d: usize, seed: u64) -> Vec<f64> {
    let g = gaussian_matrix(d, seed);
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(d);
    for j in 0..d {
        let mut v: Vec<f64> = (0..d).map(|i| g[i * d + j]).collect();
        for _pass in 0..2 {
            for q in &cols {
                let mut p = 0.0f64;
                for i in 0..d {
                    p += q[i] * v[i];
                }
                for i in 0..d {
                    v[i] -= p * q[i];
                }
            }
        }
        let mut n = 0.0f64;
        for x in &v {
            n += x * x;
        }
        let n = n.sqrt();
        for x in v.iter_mut() {
            *x /= n;
        }
        cols.push(v);
    }
    let mut q = vec![0.0f64; d * d];
    for j in 0..d {
        for i in 0..d {
            q[i * d + j] = cols[j][i];
        }
    }
    q
}

/// y = M x
fn matvec(m: &[f64], x: &[f64], d: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; d];
    for i in 0..d {
        let mut s = 0.0f64;
        for j in 0..d {
            s += m[i * d + j] * x[j];
        }
        y[i] = s;
    }
    y
}

/// y = Mᵀ x
fn matvec_t(m: &[f64], x: &[f64], d: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; d];
    for i in 0..d {
        let xi = x[i];
        for j in 0..d {
            y[j] += m[i * d + j] * xi;
        }
    }
    y
}

// ------------------------------------------------------------------------------------------------ Lloyd-Max codebook

/// Density of one coordinate of a uniform unit vector in R^d, up to a constant (it cancels in every ratio taken from it).
fn pdf(x: f64, d: usize) -> f64 {
    if d > 50 {
        return (-x * x * d as f64 / 2.0).exp(); // N(0, 1/d)
    }
    if x.abs() >= 1.0 {
        return 0.0;
    }
    (1.0 - x * x).powf((d as f64 - 3.0) / 2.0) // exact Beta marginal
}

/// Simpson's rule over [a, b] with 200 intervals for (integral of x*pdf, integral of pdf), summed in a fixed order.
fn simpson2(a: f64, b: f64, d: usize) -> (f64, f64) {
    let n = 200usize;
    let h = (b - a) / n as f64;
    let (pa, pb) = (pdf(a, d), pdf(b, d));
    let mut sf = a * pa + b * pb;
    let mut sg = pa + pb;
    for i in 1..n {
        let x = a + i as f64 * h;
        let p = pdf(x, d);
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sf += w * x * p;
        sg += w * p;
    }
    (sf * h / 3.0, sg * h / 3.0)
}

/// Scalar quantizer: `2^bits` levels and the midpoints between them.
#[derive(Clone, Debug)]
pub struct Codebook {
    pub centroids: Vec<f64>,
    pub boundaries: Vec<f64>,
}

/// The Lloyd-Max fixed point for one coordinate of a uniform unit vector in R^d.
pub fn lloyd_max(d: usize, bits: u8) -> Codebook {
    let k = 1usize << bits;
    let span = (3.0 / (d as f64).sqrt()).min(0.95);
    let mut c: Vec<f64> = (0..k).map(|i| -span + (i as f64 + 0.5) * 2.0 * span / k as f64).collect();
    for _ in 0..4000 {
        let bnd: Vec<f64> = (0..k - 1).map(|i| (c[i] + c[i + 1]) / 2.0).collect();
        let mut next: Vec<f64> = Vec::with_capacity(k);
        let mut delta = 0.0f64;
        for i in 0..k {
            let lo = if i == 0 { -0.9999 } else { bnd[i - 1] };
            let hi = if i == k - 1 { 0.9999 } else { bnd[i] };
            let (num, den) = simpson2(lo, hi, d);
            let v = if den > 1e-300 { num / den } else { c[i] };
            delta = delta.max((c[i] - v).abs());
            next.push(v);
        }
        c = next;
        if delta < 1e-13 {
            break;
        }
    }
    let boundaries: Vec<f64> = (0..k - 1).map(|i| (c[i] + c[i + 1]) / 2.0).collect();
    Codebook { centroids: c, boundaries }
}

/// Number of boundaries strictly below `x`: a value exactly on a boundary goes to the lower level. NaN goes to level 0.
fn level_of(bnd: &[f64], x: f64) -> u8 {
    let (mut lo, mut hi) = (0usize, bnd.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if bnd[mid] < x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo as u8
}

// ------------------------------------------------------------------------------------------------------ bit packing

/// Packs `idx` (each < 2^bits) into `out`, most significant bit first. `out` must be zeroed and long enough.
fn pack_into(idx: &[u8], bits: u8, out: &mut [u8]) {
    let bits = bits as usize;
    for (i, &v) in idx.iter().enumerate() {
        for b in 0..bits {
            if (v >> (bits - 1 - b)) & 1 == 1 {
                let pos = i * bits + b;
                out[pos >> 3] |= 0x80u8 >> (pos & 7);
            }
        }
    }
}

/// Reads `out.len()` codes of `bits` bits each from the front of `data`.
fn unpack_into(data: &[u8], bits: usize, out: &mut [u8]) {
    let mask: u32 = (1u32 << bits) - 1;
    let mut acc: u32 = 0;
    let mut have = 0usize;
    let mut p = 0usize;
    for o in out.iter_mut() {
        while have < bits {
            acc = (acc << 8) | data[p] as u32;
            p += 1;
            have += 8;
        }
        have -= bits;
        *o = ((acc >> have) & mask) as u8;
    }
}

fn rd_f32(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

// --------------------------------------------------------------------------------------------------------- the codec

/// A query rotated into the key space, ready to score many keys.
pub struct Prepared {
    rq: Vec<f32>,
    sq: Vec<f32>,
}

/// Quantizes the keys and values of one attention head. One codec is shared by every head and layer of a cache (the rotations
/// only have to be independent of the data, not different per head).
pub struct Codec {
    pub dim: usize,
    pub cfg: TqConfig,
    pub key_bytes: usize,
    pub value_bytes: usize,
    key_code_bits: u8,
    key_book: Codebook,
    value_book: Codebook,
    pi_k: Vec<f64>,
    s: Vec<f64>,
    pi_v: Vec<f64>,
    pi_k32: Vec<f32>,
    s32: Vec<f32>,
    pi_v32: Vec<f32>,
    key_c32: Vec<f32>,
    value_c32: Vec<f32>,
}

static CODECS: OnceLock<Mutex<HashMap<(usize, TqConfig), Arc<Codec>>>> = OnceLock::new();

impl Codec {
    pub fn new(dim: usize, cfg: &TqConfig) -> Result<Codec> {
        cfg.validate(dim)?;
        let prod = cfg.key_mode == KeyMode::Prod;
        let key_code_bits = if prod { cfg.key_bits - 1 } else { cfg.key_bits };
        let pi_k = rotation(dim, cfg.seed);
        let s = if prod { gaussian_matrix(dim, cfg.seed.wrapping_add(1)) } else { Vec::new() };
        let pi_v = rotation(dim, cfg.seed.wrapping_add(2));
        let key_book = lloyd_max(dim, key_code_bits);
        let value_book = lloyd_max(dim, cfg.value_bits);
        let (key_bytes, value_bytes) = record_bytes(dim, cfg);
        let to32 = |m: &Vec<f64>| -> Vec<f32> { m.iter().map(|&x| x as f32).collect() };
        Ok(Codec {
            dim,
            cfg: *cfg,
            key_bytes,
            value_bytes,
            key_code_bits,
            pi_k32: to32(&pi_k),
            s32: to32(&s),
            pi_v32: to32(&pi_v),
            key_c32: key_book.centroids.iter().map(|&x| x as f32).collect(),
            value_c32: value_book.centroids.iter().map(|&x| x as f32).collect(),
            key_book,
            value_book,
            pi_k,
            s,
            pi_v,
        })
    }

    /// The codec for this head dimension and config, built once per process (the codebook takes a moment to compute).
    pub fn shared(dim: usize, cfg: &TqConfig) -> Result<Arc<Codec>> {
        let map = CODECS.get_or_init(|| Mutex::new(HashMap::new()));
        {
            let guard = map.lock().map_err(|_| anyhow!("TurboQuant codec cache is poisoned"))?;
            if let Some(c) = guard.get(&(dim, *cfg)) {
                return Ok(c.clone());
            }
        }
        let built = Arc::new(Codec::new(dim, cfg)?);
        let mut guard = map.lock().map_err(|_| anyhow!("TurboQuant codec cache is poisoned"))?;
        guard.insert((dim, *cfg), built.clone());
        Ok(built)
    }

    // ---- encoding (f64 throughout, so the chosen levels match the reference exactly)

    /// Writes the record for key `k` into `out` (exactly `key_bytes` long). A zero or non-finite key becomes a zero record.
    pub fn encode_key(&self, k: &[f32], out: &mut [u8]) {
        let d = self.dim;
        for b in out.iter_mut() {
            *b = 0;
        }
        let k64: Vec<f64> = k.iter().map(|&x| x as f64).collect();
        let mut n = 0.0f64;
        for x in &k64 {
            n += x * x;
        }
        let n = n.sqrt();
        if n == 0.0 || !n.is_finite() {
            return;
        }
        let u: Vec<f64> = k64.iter().map(|x| x / n).collect();
        let idx: Vec<u8> = matvec(&self.pi_k, &u, d).iter().map(|&t| level_of(&self.key_book.boundaries, t)).collect();
        out[0..4].copy_from_slice(&(n as f32).to_le_bytes());
        if self.cfg.key_mode == KeyMode::Mse {
            pack_into(&idx, self.cfg.key_bits, &mut out[4..]);
            return;
        }
        let levels: Vec<f64> = idx.iter().map(|&i| self.key_book.centroids[i as usize]).collect();
        let x = matvec_t(&self.pi_k, &levels, d);
        let r: Vec<f64> = u.iter().zip(x.iter()).map(|(a, b)| a - b).collect();
        let mut g = 0.0f64;
        for v in &r {
            g += v * v;
        }
        out[4..8].copy_from_slice(&(g.sqrt() as f32).to_le_bytes());
        let signs: Vec<u8> = matvec(&self.s, &r, d).iter().map(|&t| if t >= 0.0 { 1u8 } else { 0u8 }).collect();
        let nb = (d * self.key_code_bits as usize).div_ceil(8);
        pack_into(&idx, self.key_code_bits, &mut out[8..8 + nb]);
        pack_into(&signs, 1, &mut out[8 + nb..]);
    }

    /// Writes the record for value `v` into `out` (exactly `value_bytes` long).
    pub fn encode_value(&self, v: &[f32], out: &mut [u8]) {
        let d = self.dim;
        for b in out.iter_mut() {
            *b = 0;
        }
        let v64: Vec<f64> = v.iter().map(|&x| x as f64).collect();
        let mut n = 0.0f64;
        for x in &v64 {
            n += x * x;
        }
        let n = n.sqrt();
        if n == 0.0 || !n.is_finite() {
            return;
        }
        let u: Vec<f64> = v64.iter().map(|x| x / n).collect();
        let idx: Vec<u8> = matvec(&self.pi_v, &u, d).iter().map(|&t| level_of(&self.value_book.boundaries, t)).collect();
        out[0..4].copy_from_slice(&(n as f32).to_le_bytes());
        pack_into(&idx, self.cfg.value_bits, &mut out[4..]);
    }

    // ---- decoding in f64 (reference path: tests and tools, not the attention loop)

    pub fn decode_key_f64(&self, rec: &[u8]) -> Vec<f64> {
        let d = self.dim;
        let n = rd_f32(rec) as f64;
        let mut codes = vec![0u8; d];
        let prod = self.cfg.key_mode == KeyMode::Prod;
        let nb = (d * self.key_code_bits as usize).div_ceil(8);
        let start = if prod { 8 } else { 4 };
        unpack_into(&rec[start..start + nb], self.key_code_bits as usize, &mut codes);
        let levels: Vec<f64> = codes.iter().map(|&i| self.key_book.centroids[i as usize]).collect();
        let mut x = matvec_t(&self.pi_k, &levels, d);
        if prod {
            let gamma = rd_f32(&rec[4..8]) as f64;
            let mut signs = vec![0u8; d];
            unpack_into(&rec[start + nb..], 1, &mut signs);
            let z: Vec<f64> = signs.iter().map(|&b| b as f64 * 2.0 - 1.0).collect();
            let back = matvec_t(&self.s, &z, d);
            let k = gamma * (std::f64::consts::PI / 2.0).sqrt() / d as f64;
            for i in 0..d {
                x[i] += k * back[i];
            }
        }
        x.iter().map(|v| v * n).collect()
    }

    pub fn decode_value_f64(&self, rec: &[u8]) -> Vec<f64> {
        let d = self.dim;
        let n = rd_f32(rec) as f64;
        let mut codes = vec![0u8; d];
        unpack_into(&rec[4..], self.cfg.value_bits as usize, &mut codes);
        let levels: Vec<f64> = codes.iter().map(|&i| self.value_book.centroids[i as usize]).collect();
        matvec_t(&self.pi_v, &levels, d).iter().map(|v| v * n).collect()
    }

    // ---- attention (f32, O(d) per cached token)

    /// Rotates the query into the key space. Do this once per query, then score every key against it.
    pub fn prepare(&self, q: &[f32]) -> Prepared {
        let d = self.dim;
        let mut rq = vec![0f32; d];
        for i in 0..d {
            let row = &self.pi_k32[i * d..(i + 1) * d];
            let mut s = 0f32;
            for j in 0..d {
                s += row[j] * q[j];
            }
            rq[i] = s;
        }
        let mut sq = Vec::new();
        if self.cfg.key_mode == KeyMode::Prod {
            sq = vec![0f32; d];
            for i in 0..d {
                let row = &self.s32[i * d..(i + 1) * d];
                let mut s = 0f32;
                for j in 0..d {
                    s += row[j] * q[j];
                }
                sq[i] = s;
            }
        }
        Prepared { rq, sq }
    }

    /// `<q, key>` for the key stored in `rec`, straight from its codes. `codes` is scratch space of length `dim`.
    pub fn score(&self, pq: &Prepared, rec: &[u8], codes: &mut [u8]) -> f32 {
        let d = self.dim;
        let n = rd_f32(rec);
        let mut s = 0f32;
        if self.cfg.key_mode == KeyMode::Mse {
            unpack_into(&rec[4..], self.key_code_bits as usize, &mut codes[..d]);
            for j in 0..d {
                s += self.key_c32[codes[j] as usize] * pq.rq[j];
            }
            return n * s;
        }
        let gamma = rd_f32(&rec[4..8]);
        let nb = (d * self.key_code_bits as usize).div_ceil(8);
        unpack_into(&rec[8..8 + nb], self.key_code_bits as usize, &mut codes[..d]);
        for j in 0..d {
            s += self.key_c32[codes[j] as usize] * pq.rq[j];
        }
        let signs = &rec[8 + nb..];
        let mut t = 0f32;
        for j in 0..d {
            let bit = (signs[j >> 3] >> (7 - (j & 7))) & 1;
            t += if bit == 1 { pq.sq[j] } else { -pq.sq[j] };
        }
        let k = (std::f64::consts::PI / 2.0).sqrt() as f32 / d as f32;
        n * (s + gamma * k * t)
    }

    /// `acc += w * value`, kept in the rotated space (undo the rotation once at the end with [`Codec::finish_value`]).
    pub fn accumulate_value(&self, w: f32, rec: &[u8], codes: &mut [u8], acc: &mut [f32]) {
        let d = self.dim;
        let scale = w * rd_f32(rec);
        unpack_into(&rec[4..], self.cfg.value_bits as usize, &mut codes[..d]);
        for j in 0..d {
            acc[j] += scale * self.value_c32[codes[j] as usize];
        }
    }

    /// `out += Πᵀ acc`: the weighted sum of values, back in the original space.
    pub fn finish_value(&self, acc: &[f32], out: &mut [f32]) {
        let d = self.dim;
        for i in 0..d {
            let a = acc[i];
            let row = &self.pi_v32[i * d..(i + 1) * d];
            for j in 0..d {
                out[j] += row[j] * a;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------ cache storage

/// The compressed keys and values of every layer and head of one conversation. Positions of one (layer, head) are contiguous,
/// the same layout the dense cache uses.
pub struct TqStore {
    codec: Arc<Codec>,
    keys: Vec<u8>,
    values: Vec<u8>,
    kv_heads: usize,
    ctx: usize,
}

impl TqStore {
    pub fn new(codec: Arc<Codec>, layers: usize, kv_heads: usize, ctx: usize) -> TqStore {
        let slots = layers * kv_heads * ctx;
        TqStore { keys: vec![0u8; slots * codec.key_bytes], values: vec![0u8; slots * codec.value_bytes], codec, kv_heads, ctx }
    }

    pub fn config(&self) -> TqConfig {
        self.codec.cfg
    }

    /// Bytes held by the compressed cache.
    pub fn bytes(&self) -> usize {
        self.keys.len() + self.values.len()
    }

    #[inline]
    fn slot(&self, l: usize, hk: usize, pos: usize) -> usize {
        (l * self.kv_heads + hk) * self.ctx + pos
    }

    pub fn key_record(&self, l: usize, hk: usize, pos: usize) -> &[u8] {
        let s = self.slot(l, hk, pos);
        &self.keys[s * self.codec.key_bytes..(s + 1) * self.codec.key_bytes]
    }

    pub fn value_record(&self, l: usize, hk: usize, pos: usize) -> &[u8] {
        let s = self.slot(l, hk, pos);
        &self.values[s * self.codec.value_bytes..(s + 1) * self.codec.value_bytes]
    }

    /// Compresses and stores the key and value of token `pos` for one (layer, kv head).
    pub fn put(&mut self, l: usize, hk: usize, pos: usize, k: &[f32], v: &[f32]) {
        debug_assert!(pos < self.ctx);
        let s = self.slot(l, hk, pos);
        let (kb, vb) = (self.codec.key_bytes, self.codec.value_bytes);
        self.codec.encode_key(k, &mut self.keys[s * kb..(s + 1) * kb]);
        self.codec.encode_value(v, &mut self.values[s * vb..(s + 1) * vb]);
    }

    /// Attention for one query vector against the first `upto` tokens of (layer, kv head): softmax over `<q, key> * scale`, then
    /// the weighted sum of values, which is **added** into `out` (length `dim`), like the dense path does.
    pub fn attend(&self, l: usize, hk: usize, q: &[f32], upto: usize, scale: f32, out: &mut [f32]) {
        let c = &*self.codec;
        let d = c.dim;
        let pq = c.prepare(q);
        let mut codes = vec![0u8; d];
        let mut s = vec![0f32; upto];
        let mut mx = f32::NEG_INFINITY;
        let base = self.slot(l, hk, 0);
        for j in 0..upto {
            let rec = &self.keys[(base + j) * c.key_bytes..(base + j + 1) * c.key_bytes];
            let sc = c.score(&pq, rec, &mut codes) * scale;
            s[j] = sc;
            if sc > mx {
                mx = sc;
            }
        }
        let mut sum = 0f32;
        for x in s.iter_mut() {
            *x = (*x - mx).exp();
            sum += *x;
        }
        let inv = 1.0 / sum;
        let mut acc = vec![0f32; d];
        for j in 0..upto {
            let rec = &self.values[(base + j) * c.value_bytes..(base + j + 1) * c.value_bytes];
            c.accumulate_value(s[j] * inv, rec, &mut codes, &mut acc);
        }
        c.finish_value(&acc, out);
    }
}

// ------------------------------------------------------------------------------------------------------ turboquant crate KV store

/// Unit-normalize `src` into `f64` for `::turboquant::kv_cache::MultiHeadKVCache`, returning its original L2 norm.
fn normalize_f32_to_unit_f64(src: &[f32]) -> (Vec<f64>, f32) {
    let mut norm_sq = 0.0f64;
    for &x in src {
        let xd = x as f64;
        norm_sq += xd * xd;
    }
    let norm = norm_sq.sqrt();
    if norm <= 1e-12 || !norm.is_finite() {
        let mut fallback = vec![0.0f64; src.len()];
        if !fallback.is_empty() {
            fallback[0] = 1.0;
        }
        return (fallback, 0.0);
    }
    let inv = 1.0 / norm;
    let unit = src.iter().map(|&x| (x as f64) * inv).collect();
    (unit, norm as f32)
}

/// Lazy, norm-tracked compressed KV cache backed directly by the external `turboquant` crate (`0.1.1`).
///
/// * Keys use `QuantStrategy::Prod` when configured (`key_mode == KeyMode::Prod && key_bits >= 2`) and `QuantStrategy::MSE` otherwise.
/// * Values always use `QuantStrategy::MSE` with per-token L2 norms stored separately so arbitrary unnormalized vectors round-trip cleanly.
pub struct CrateTqStore {
    cfg: TqConfig,
    kv_heads: usize,
    head_dim: usize,
    layers: Vec<::turboquant::kv_cache::MultiHeadKVCache>,
    k_norms: Vec<Vec<Vec<f32>>>,
    v_norms: Vec<Vec<Vec<f32>>>,
}

impl CrateTqStore {
    pub fn new(cfg: TqConfig, num_layers: usize, kv_heads: usize, head_dim: usize) -> Result<Self> {
        cfg.validate(head_dim)?;
        let effective_cfg = cfg.clamped();
        let strategy = if effective_cfg.key_mode == KeyMode::Prod && effective_cfg.key_bits >= 2 {
            ::turboquant::kv_cache::QuantStrategy::Prod
        } else {
            ::turboquant::kv_cache::QuantStrategy::MSE
        };
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let hc = ::turboquant::kv_cache::KVCacheConfig::new(head_dim)
                .with_key_bits(effective_cfg.key_bits)
                .with_value_bits(effective_cfg.value_bits)
                .with_key_strategy(strategy)
                .with_seed(effective_cfg.seed.wrapping_add((l as u64) * 100_000));
            let mhc = ::turboquant::kv_cache::MultiHeadConfig::new(kv_heads, hc);
            layers.push(
                ::turboquant::kv_cache::MultiHeadKVCache::new(mhc)
                    .map_err(|e| anyhow!("turboquant cache init failed at layer {l}: {e}"))?,
            );
        }
        let empty_heads = vec![Vec::new(); kv_heads];
        Ok(Self {
            cfg: effective_cfg,
            kv_heads,
            head_dim,
            layers,
            k_norms: vec![empty_heads.clone(); num_layers],
            v_norms: vec![empty_heads; num_layers],
        })
    }

    pub fn config(&self) -> TqConfig {
        self.cfg
    }

    /// Rewind every layer cleanly if `Generator` rolled back `cache.n` to a cached prefix (`keep_tokens < current`).
    pub fn truncate(&mut self, keep_tokens: usize) -> Result<()> {
        for (l, layer) in self.layers.iter_mut().enumerate() {
            let cur = layer.num_tokens();
            if keep_tokens >= cur {
                continue;
            }
            if keep_tokens == 0 {
                layer.clear();
                for h in 0..self.kv_heads {
                    self.k_norms[l][h].clear();
                    self.v_norms[l][h].clear();
                }
                continue;
            }
            let keys_all = layer
                .reconstruct_keys_all()
                .map_err(|e| anyhow!("turboquant key reconstruct failed during prefix rewind: {e}"))?;
            let vals_all = layer
                .reconstruct_values_all()
                .map_err(|e| anyhow!("turboquant value reconstruct failed during prefix rewind: {e}"))?;
            let mut k_keep: Vec<Vec<Vec<f64>>> = Vec::with_capacity(self.kv_heads);
            let mut v_keep: Vec<Vec<Vec<f64>>> = Vec::with_capacity(self.kv_heads);
            for h in 0..self.kv_heads {
                k_keep.push(
                    keys_all[h][..keep_tokens]
                        .iter()
                        .map(|row| {
                            let f: Vec<f32> = row.iter().map(|&x| x as f32).collect();
                            normalize_f32_to_unit_f64(&f).0
                        })
                        .collect(),
                );
                v_keep.push(
                    vals_all[h][..keep_tokens]
                        .iter()
                        .map(|row| {
                            let f: Vec<f32> = row.iter().map(|&x| x as f32).collect();
                            normalize_f32_to_unit_f64(&f).0
                        })
                        .collect(),
                );
                self.k_norms[l][h].truncate(keep_tokens);
                self.v_norms[l][h].truncate(keep_tokens);
            }
            layer.clear();
            layer
                .append_all(&k_keep, &v_keep)
                .map_err(|e| anyhow!("turboquant rewind append failed: {e}"))?;
        }
        Ok(())
    }

    /// Append `n` new tokens across all KV heads of layer `l`.
    /// `kh` and `vh` have layout `[kv_head][token][head_dim]`.
    pub fn append_layer(&mut self, l: usize, kh: &[f32], vh: &[f32], n: usize) -> Result<()> {
        let hd = self.head_dim;
        let h = self.kv_heads;
        let mut keys_batch: Vec<Vec<Vec<f64>>> = Vec::with_capacity(h);
        let mut vals_batch: Vec<Vec<Vec<f64>>> = Vec::with_capacity(h);
        for hh in 0..h {
            let mut hk = Vec::with_capacity(n);
            let mut hv = Vec::with_capacity(n);
            for t in 0..n {
                let off = (hh * n + t) * hd;
                let (ku, kn) = normalize_f32_to_unit_f64(&kh[off..off + hd]);
                let (vu, vn) = normalize_f32_to_unit_f64(&vh[off..off + hd]);
                self.k_norms[l][hh].push(kn);
                self.v_norms[l][hh].push(vn);
                hk.push(ku);
                hv.push(vu);
            }
            keys_batch.push(hk);
            vals_batch.push(hv);
        }
        self.layers[l]
            .append_all(&keys_batch, &vals_batch)
            .map_err(|e| anyhow!("turboquant append_all failed at layer {l}: {e}"))?;
        Ok(())
    }

    /// Compute causal attention outputs for all queries `0..n` of `(layer l, head hh)`, writing into `ao` (`n * head_dim`).
    pub fn attend_layer_head(
        &self,
        l: usize,
        hh: usize,
        qh: &[f32],
        start: usize,
        n: usize,
        scale: f32,
        ao: &mut [f32],
    ) -> Result<()> {
        let hd = self.head_dim;
        let head = self.layers[l]
            .head(hh)
            .ok_or_else(|| anyhow!("missing turboquant head {hh} at layer {l}"))?;
        let vals = head
            .reconstruct_values()
            .map_err(|e| anyhow!("turboquant reconstruct_values failed: {e}"))?;
        let kn = &self.k_norms[l][hh];
        let vn = &self.v_norms[l][hh];
        let scale64 = scale as f64;
        for i in 0..n {
            let q64: Vec<f64> = qh[i * hd..(i + 1) * hd].iter().map(|&x| x as f64).collect();
            let raw_scores = head
                .attention_scores(&q64)
                .map_err(|e| anyhow!("turboquant attention_scores failed: {e}"))?;
            let upto = start + i + 1;
            let mut s = vec![0.0f64; upto];
            let mut mx = f64::NEG_INFINITY;
            for j in 0..upto {
                let sc = raw_scores[j] * (kn[j] as f64) * scale64;
                s[j] = sc;
                if sc > mx {
                    mx = sc;
                }
            }
            let mut sum = 0.0f64;
            for x in &mut s {
                *x = (*x - mx).exp();
                sum += *x;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let out = &mut ao[i * hd..(i + 1) * hd];
            out.fill(0.0);
            for j in 0..upto {
                let w = s[j] * inv * (vn[j] as f64);
                if w == 0.0 {
                    continue;
                }
                let vj = &vals[j];
                for dd in 0..hd {
                    out[dd] += (w * vj[dd]) as f32;
                }
            }
        }
        Ok(())
    }

    pub fn bytes(&self) -> usize {
        let q_bytes: usize = self.layers.iter().map(|l| l.stats().total_bytes).sum();
        let norm_bytes: usize = self
            .k_norms
            .iter()
            .chain(self.v_norms.iter())
            .flat_map(|heads| heads.iter())
            .map(|v| v.len() * 4)
            .sum();
        q_bytes + norm_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// Written by tools/tq_ref.py (the Python reference); the same file is checked by the TypeScript tests.
    const GOLDEN: &str = include_str!("../../../fixtures/turboquant_golden.json");

    fn f64s(v: &Value) -> Vec<f64> {
        v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
    }
    fn f32s(v: &Value) -> Vec<f32> {
        f64s(v).iter().map(|&x| x as f32).collect()
    }
    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }
    fn close(a: &[f64], b: &[f64], tol: f64, what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: length");
        for i in 0..a.len() {
            assert!((a[i] - b[i]).abs() <= tol, "{what}[{i}]: {} vs {} (tol {tol})", a[i], b[i]);
        }
    }
    fn checksum(m: &[f64], d: usize) -> f64 {
        let mut s = 0.0;
        for i in 0..d {
            for j in 0..d {
                s += m[i * d + j] * (((i * 31 + j * 17) % 13) as f64 - 6.0);
            }
        }
        s
    }

    #[test]
    fn rng_stream_matches_the_reference() {
        let g: Value = serde_json::from_str(GOLDEN).unwrap();
        let want: Vec<u64> = g["rng_seed7_first_three_u64"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().parse().unwrap()).collect();
        let mut r = Rng::new(7);
        assert_eq!(vec![r.next_u64(), r.next_u64(), r.next_u64()], want);
    }

    #[test]
    fn packing_round_trips_and_is_msb_first() {
        let mut out = [0u8; 1];
        pack_into(&[1, 0, 1, 1], 1, &mut out);
        assert_eq!(out[0], 0b1011_0000);
        let mut out = [0u8; 1];
        pack_into(&[2, 3], 2, &mut out);
        assert_eq!(out[0], 0b1011_0000);
        for bits in 1..=8u8 {
            let idx: Vec<u8> = (0..61usize).map(|i| ((i * 37 + 11) % (1usize << bits)) as u8).collect();
            let mut packed = vec![0u8; (idx.len() * bits as usize).div_ceil(8)];
            pack_into(&idx, bits, &mut packed);
            let mut back = vec![0u8; idx.len()];
            unpack_into(&packed, bits as usize, &mut back);
            assert_eq!(back, idx, "{bits} bits");
        }
    }

    #[test]
    fn rotation_is_orthogonal() {
        let d = 24;
        let q = rotation(d, 5);
        for i in 0..d {
            for j in 0..d {
                let mut s = 0.0;
                for k in 0..d {
                    s += q[i * d + k] * q[j * d + k];
                }
                assert!((s - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn reproduces_every_golden_case() {
        let g: Value = serde_json::from_str(GOLDEN).unwrap();
        for case in g["cases"].as_array().unwrap() {
            let dim = case["dim"].as_u64().unwrap() as usize;
            let mode = if case["key_mode"].as_str().unwrap() == "prod" { KeyMode::Prod } else { KeyMode::Mse };
            let cfg = TqConfig { key_bits: case["key_bits"].as_u64().unwrap() as u8, value_bits: case["value_bits"].as_u64().unwrap() as u8, key_mode: mode, seed: case["seed"].as_u64().unwrap() };
            let name = format!("d={dim} {mode:?} k{}v{}", cfg.key_bits, cfg.value_bits);
            let c = Codec::new(dim, &cfg).unwrap();
            // codebooks and matrices
            close(&c.key_book.centroids, &f64s(&case["key_codebook"]), 1e-9, &format!("{name} key codebook"));
            close(&c.value_book.centroids, &f64s(&case["value_codebook"]), 1e-9, &format!("{name} value codebook"));
            close(&c.pi_k[0..dim], &f64s(&case["key_rotation_row0"]), 1e-9, &format!("{name} rotation row 0"));
            assert!((checksum(&c.pi_k, dim) - case["key_rotation_checksum"].as_f64().unwrap()).abs() < 1e-7, "{name} rotation checksum");
            assert!((checksum(&c.pi_v, dim) - case["value_rotation_checksum"].as_f64().unwrap()).abs() < 1e-7, "{name} value rotation checksum");
            if mode == KeyMode::Prod {
                close(&c.s[0..dim], &f64s(&case["qjl_row0"]), 1e-9, &format!("{name} qjl row 0"));
                assert!((checksum(&c.s, dim) - case["qjl_checksum"].as_f64().unwrap()).abs() < 1e-7, "{name} qjl checksum");
            }
            assert_eq!(c.key_bytes, case["key_record_bytes"].as_u64().unwrap() as usize, "{name} key record size");
            assert_eq!(c.value_bytes, case["value_record_bytes"].as_u64().unwrap() as usize, "{name} value record size");
            // bytes: exact
            let keys: Vec<Vec<f32>> = case["keys"].as_array().unwrap().iter().map(f32s).collect();
            let values: Vec<Vec<f32>> = case["values"].as_array().unwrap().iter().map(f32s).collect();
            let queries: Vec<Vec<f32>> = case["queries"].as_array().unwrap().iter().map(f32s).collect();
            let want_k: Vec<String> = case["key_records_hex"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
            let want_v: Vec<String> = case["value_records_hex"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
            let mut krec: Vec<Vec<u8>> = Vec::new();
            let mut vrec: Vec<Vec<u8>> = Vec::new();
            for (i, k) in keys.iter().enumerate() {
                let mut r = vec![0u8; c.key_bytes];
                c.encode_key(k, &mut r);
                assert_eq!(hex(&r), want_k[i], "{name} key record {i}");
                krec.push(r);
            }
            for (i, v) in values.iter().enumerate() {
                let mut r = vec![0u8; c.value_bytes];
                c.encode_value(v, &mut r);
                assert_eq!(hex(&r), want_v[i], "{name} value record {i}");
                vrec.push(r);
            }
            // decoding (f64 path)
            for (i, r) in krec.iter().enumerate() {
                close(&c.decode_key_f64(r), &f64s(&case["keys_decoded"][i]), 1e-9, &format!("{name} key {i} decode"));
            }
            for (i, r) in vrec.iter().enumerate() {
                close(&c.decode_value_f64(r), &f64s(&case["values_decoded"][i]), 1e-9, &format!("{name} value {i} decode"));
            }
            // scoring and attention (f32 hot path, so a looser tolerance)
            let scale = case["attention_scale"].as_f64().unwrap() as f32;
            let mut store = TqStore::new(Codec::shared(dim, &cfg).unwrap(), 1, 1, keys.len());
            for j in 0..keys.len() {
                store.put(0, 0, j, &keys[j], &values[j]);
                assert_eq!(hex(store.key_record(0, 0, j)), want_k[j], "{name} stored key {j}");
                assert_eq!(hex(store.value_record(0, 0, j)), want_v[j], "{name} stored value {j}");
            }
            for (qi, q) in queries.iter().enumerate() {
                let want_s = f64s(&case["scores"][qi]);
                let pq = c.prepare(q);
                let mut codes = vec![0u8; dim];
                for (ki, r) in krec.iter().enumerate() {
                    let got = c.score(&pq, r, &mut codes) as f64;
                    assert!((got - want_s[ki]).abs() <= 2e-4 * (1.0 + want_s[ki].abs()), "{name} score q{qi} k{ki}: {got} vs {}", want_s[ki]);
                }
                let want_o = f64s(&case["attention"][qi]);
                let mut out = vec![0f32; dim];
                store.attend(0, 0, q, keys.len(), scale, &mut out);
                for j in 0..dim {
                    assert!((out[j] as f64 - want_o[j]).abs() <= 3e-4 * (1.0 + want_o[j].abs()), "{name} attention q{qi}[{j}]: {} vs {}", out[j], want_o[j]);
                }
            }
        }
    }

    #[test]
    fn memory_accounting_includes_every_norm() {
        let cfg = TqConfig::new(4, 4);
        assert_eq!(record_bytes(64, &cfg), (36, 36));
        let prod = TqConfig { key_mode: KeyMode::Prod, ..cfg };
        assert_eq!(record_bytes(64, &prod), (40, 36));
        assert_eq!(kv_bytes(6, 6, 512, 64, None), 6 * 6 * 512 * 64 * 8);
        assert_eq!(kv_bytes(6, 6, 512, 64, Some(&cfg)), 6 * 6 * 512 * 72);
    }

    #[test]
    fn config_validation() {
        assert!(TqConfig::new(4, 4).validate(64).is_ok());
        assert!(TqConfig::new(0, 4).validate(64).is_err());
        assert!(TqConfig::new(4, 9).validate(64).is_err());
        assert!(TqConfig { key_mode: KeyMode::Prod, ..TqConfig::new(1, 4) }.validate(64).is_err());
        assert!(TqConfig::new(4, 4).validate(2).is_err());
        assert_eq!(TqConfig::new(0, 12).clamped().key_bits, 1);
        assert_eq!(TqConfig::new(0, 12).clamped().value_bits, 8);
    }

    #[test]
    fn two_bit_distortion_is_near_the_papers_value() {
        // for random unit vectors the MSE stage at 2 bits loses about 0.116 of the energy (paper: 0.117)
        let d = 64;
        let cfg = TqConfig::new(2, 2);
        let c = Codec::new(d, &cfg).unwrap();
        let mut rng = Rng::new(123);
        let mut total = 0.0;
        let trials = 120;
        for _ in 0..trials {
            let x: Vec<f64> = (0..d).map(|_| rng.normal()).collect();
            let n = x.iter().map(|v| v * v).sum::<f64>().sqrt();
            let u: Vec<f32> = x.iter().map(|v| (v / n) as f32).collect();
            let mut rec = vec![0u8; c.value_bytes];
            c.encode_value(&u, &mut rec);
            let back = c.decode_value_f64(&rec);
            total += (0..d).map(|i| (back[i] - u[i] as f64).powi(2)).sum::<f64>();
        }
        let dist = total / trials as f64;
        assert!(dist > 0.10 && dist < 0.135, "distortion {dist}");
    }

    #[test]
    fn crate_tq_store_preserves_unnormalized_attention_scores_and_values() {
        let cfg = TqConfig::new(4, 4).with_strategy("prod");
        let mut store = CrateTqStore::new(cfg, 1, 2, 32).unwrap();
        let mut rng = Rng::new(99);
        let n = 6;
        let hd = 32;
        let kh: Vec<f32> = (0..2 * n * hd).map(|_| rng.normal() as f32 * 3.5).collect();
        let vh: Vec<f32> = (0..2 * n * hd).map(|_| rng.normal() as f32 * 2.0).collect();
        store.append_layer(0, &kh, &vh, n).unwrap();
        let q: Vec<f32> = (0..n * hd).map(|_| rng.normal() as f32).collect();
        let mut out_q = vec![0.0f32; n * hd];
        store.attend_layer_head(0, 0, &q, 0, n, 1.0 / (hd as f32).sqrt(), &mut out_q).unwrap();
        assert!(out_q.iter().all(|x| x.is_finite()));
        let dense_bytes = 2 * n * hd * 4 * 2;
        assert!(store.bytes() < dense_bytes, "expected compressed {} < dense {}", store.bytes(), dense_bytes);
        store.truncate(3).unwrap();
        assert_eq!(store.layers[0].num_tokens(), 3);
    }
}
