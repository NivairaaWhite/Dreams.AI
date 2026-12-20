//! Reading and writing NumPy `.npz` files (an uncompressed zip of `.npy` arrays) with no dependencies.
//!
//! This is what makes the Rust and Python implementations interchangeable on disk: checkpoints written by `numpy.savez`
//! load here, and files written here load with `numpy.load`. Compressed archives (`savez_compressed`) are refused with a clear
//! message; zip64 sizes/offsets in the central directory are understood.

use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

#[derive(Clone, Debug, PartialEq)]
pub enum NpyData {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    U8(Vec<u8>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Npy {
    pub shape: Vec<usize>,
    pub data: NpyData,
}

impl Npy {
    pub fn f32(shape: Vec<usize>, v: Vec<f32>) -> Npy {
        Npy {
            shape,
            data: NpyData::F32(v),
        }
    }
    pub fn i64(shape: Vec<usize>, v: Vec<i64>) -> Npy {
        Npy {
            shape,
            data: NpyData::I64(v),
        }
    }
    pub fn u8(v: Vec<u8>) -> Npy {
        Npy {
            shape: vec![v.len()],
            data: NpyData::U8(v),
        }
    }
    pub fn len(&self) -> usize {
        match &self.data {
            NpyData::F32(v) => v.len(),
            NpyData::F64(v) => v.len(),
            NpyData::I64(v) => v.len(),
            NpyData::I32(v) => v.len(),
            NpyData::U8(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn to_f32(&self) -> Vec<f32> {
        match &self.data {
            NpyData::F32(v) => v.clone(),
            NpyData::F64(v) => v.iter().map(|&x| x as f32).collect(),
            NpyData::I64(v) => v.iter().map(|&x| x as f32).collect(),
            NpyData::I32(v) => v.iter().map(|&x| x as f32).collect(),
            NpyData::U8(v) => v.iter().map(|&x| x as f32).collect(),
        }
    }
    pub fn to_i64(&self) -> Vec<i64> {
        match &self.data {
            NpyData::F32(v) => v.iter().map(|&x| x as i64).collect(),
            NpyData::F64(v) => v.iter().map(|&x| x as i64).collect(),
            NpyData::I64(v) => v.clone(),
            NpyData::I32(v) => v.iter().map(|&x| x as i64).collect(),
            NpyData::U8(v) => v.iter().map(|&x| x as i64).collect(),
        }
    }
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match &self.data {
            NpyData::U8(v) => Some(v),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------- .npy

pub fn encode_npy(a: &Npy) -> Vec<u8> {
    let (descr, raw): (&str, Vec<u8>) = match &a.data {
        NpyData::F32(v) => ("<f4", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        NpyData::F64(v) => ("<f8", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        NpyData::I64(v) => ("<i8", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        NpyData::I32(v) => ("<i4", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        NpyData::U8(v) => ("|u1", v.clone()),
    };
    let shape = match a.shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", a.shape[0]),
        _ => format!(
            "({})",
            a.shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
        descr, shape
    );
    let unpadded = 10 + header.len() + 1;
    let pad = (64 - unpadded % 64) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + raw.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&raw);
    out
}

pub fn parse_npy(bytes: &[u8]) -> Result<Npy> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        bail!("not a .npy array");
    }
    let major = bytes[6];
    let (hlen, start) = match major {
        1 => (u16at(bytes, 8)? as usize, 10usize),
        2 | 3 => (u32at(bytes, 8)? as usize, 12usize),
        v => bail!("unsupported .npy version {v}"),
    };
    let hbytes = bytes
        .get(start..start + hlen)
        .ok_or_else(|| anyhow!("truncated .npy header"))?;
    let header = std::str::from_utf8(hbytes).context("npy header is not UTF-8")?;
    let descr =
        quoted_after(header, "'descr'").ok_or_else(|| anyhow!("npy header has no descr"))?;
    if header.replace(' ', "").contains("'fortran_order':True") {
        bail!("Fortran-ordered arrays are not supported (save them with np.ascontiguousarray)");
    }
    let shape = parse_shape(header)?;
    let count: usize = shape.iter().product();
    let body = &bytes[start + hlen..];
    let d = descr.trim_start_matches(['<', '=', '|']);
    if descr.starts_with('>') {
        bail!("big-endian arrays are not supported");
    }
    let (size, kind) = match d {
        "f4" => (4, 0),
        "f8" => (8, 1),
        "i8" => (8, 2),
        "i4" => (4, 3),
        "u1" | "b1" => (1, 4),
        other => bail!("unsupported dtype '{other}' (supported: f4 f8 i8 i4 u1)"),
    };
    let raw = body
        .get(..count * size)
        .ok_or_else(|| anyhow!("npy data is shorter than its shape says"))?;
    let data = match kind {
        0 => NpyData::F32(
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        1 => NpyData::F64(
            raw.chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect(),
        ),
        2 => NpyData::I64(
            raw.chunks_exact(8)
                .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect(),
        ),
        3 => NpyData::I32(
            raw.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        _ => NpyData::U8(raw.to_vec()),
    };
    Ok(Npy { shape, data })
}

fn quoted_after(header: &str, key: &str) -> Option<String> {
    let i = header.find(key)?;
    let rest = &header[i + key.len()..];
    let q1 = rest.find('\'')?;
    let rest2 = &rest[q1 + 1..];
    let q2 = rest2.find('\'')?;
    Some(rest2[..q2].to_string())
}

fn parse_shape(header: &str) -> Result<Vec<usize>> {
    let i = header
        .find("'shape'")
        .ok_or_else(|| anyhow!("npy header has no shape"))?;
    let rest = &header[i..];
    let open = rest.find('(').ok_or_else(|| anyhow!("bad shape"))?;
    let close = rest[open..].find(')').ok_or_else(|| anyhow!("bad shape"))? + open;
    let mut out = Vec::new();
    for part in rest[open + 1..close].split(',') {
        let p = part.trim();
        if !p.is_empty() {
            out.push(
                p.parse::<usize>()
                    .with_context(|| format!("bad shape entry '{p}'"))?,
            );
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------------- zip

fn crc32(data: &[u8]) -> u32 {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for i in 0..256u32 {
            let mut c = i;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            t[i as usize] = c;
        }
        t
    });
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = table[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

fn u16at(b: &[u8], o: usize) -> Result<u16> {
    let s = b.get(o..o + 2).ok_or_else(|| anyhow!("truncated zip"))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}
fn u32at(b: &[u8], o: usize) -> Result<u32> {
    let s = b.get(o..o + 4).ok_or_else(|| anyhow!("truncated zip"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn u64at(b: &[u8], o: usize) -> Result<u64> {
    let s = b.get(o..o + 8).ok_or_else(|| anyhow!("truncated zip"))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

/// Serialise arrays (in the order given) as an uncompressed zip, the layout `numpy.savez` produces.
pub fn encode_npz(arrays: &[(String, Npy)]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let mut central: Vec<u8> = Vec::new();
    for (name, arr) in arrays {
        let fname = format!("{name}.npy");
        let data = encode_npy(arr);
        let crc = crc32(&data);
        let offset = out.len() as u32;
        // local file header
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // method: stored
        out.extend_from_slice(&0u16.to_le_bytes()); // time
        out.extend_from_slice(&0x0021u16.to_le_bytes()); // date: 1980-01-01
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(fname.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra
        out.extend_from_slice(fname.as_bytes());
        out.extend_from_slice(&data);
        // central directory entry
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0x0021u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&(data.len() as u32).to_le_bytes());
        central.extend_from_slice(&(data.len() as u32).to_le_bytes());
        central.extend_from_slice(&(fname.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra
        central.extend_from_slice(&0u16.to_le_bytes()); // comment
        central.extend_from_slice(&0u16.to_le_bytes()); // disk
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(fname.as_bytes());
    }
    let cd_off = out.len() as u32;
    let cd_len = central.len() as u32;
    out.extend_from_slice(&central);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(arrays.len() as u16).to_le_bytes());
    out.extend_from_slice(&(arrays.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_len.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

pub fn decode_npz(buf: &[u8]) -> Result<Vec<(String, Npy)>> {
    if buf.len() < 22 {
        bail!("not a zip/npz file (too short)");
    }
    // end-of-central-directory record: scan backwards (a zip comment may follow it)
    let lowest = buf.len().saturating_sub(22 + 65535);
    let mut e = buf.len() - 22;
    let eocd = loop {
        if buf[e..e + 4] == [0x50, 0x4b, 0x05, 0x06] {
            break e;
        }
        if e == lowest {
            bail!("not a zip/npz file (no end-of-central-directory record)");
        }
        e -= 1;
    };
    let entries = u16at(buf, eocd + 10)? as usize;
    let cd_off = u32at(buf, eocd + 16)?;
    if entries == 0xFFFF || cd_off == 0xFFFF_FFFF {
        bail!("zip64 archives with more than 65535 entries are not supported");
    }
    let mut p = cd_off as usize;
    let mut out = Vec::with_capacity(entries);
    for _ in 0..entries {
        if u32at(buf, p)? != 0x0201_4b50 {
            bail!("corrupt zip central directory");
        }
        let method = u16at(buf, p + 10)?;
        let mut csize = u32at(buf, p + 20)? as u64;
        let mut usize_ = u32at(buf, p + 24)? as u64;
        let nlen = u16at(buf, p + 28)? as usize;
        let elen = u16at(buf, p + 30)? as usize;
        let clen = u16at(buf, p + 32)? as usize;
        let mut lho = u32at(buf, p + 42)? as u64;
        let name_bytes = buf
            .get(p + 46..p + 46 + nlen)
            .ok_or_else(|| anyhow!("truncated zip"))?;
        let name = String::from_utf8_lossy(name_bytes).into_owned();
        if csize == 0xFFFF_FFFF || usize_ == 0xFFFF_FFFF || lho == 0xFFFF_FFFF {
            // zip64 extra field (id 0x0001): the 64-bit values appear in this order, only for fields that overflowed
            let extra = buf
                .get(p + 46 + nlen..p + 46 + nlen + elen)
                .ok_or_else(|| anyhow!("truncated zip"))?;
            let mut q = 0usize;
            while q + 4 <= extra.len() {
                let id = u16at(extra, q)?;
                let sz = u16at(extra, q + 2)? as usize;
                if id == 0x0001 {
                    let mut o = q + 4;
                    if usize_ == 0xFFFF_FFFF {
                        usize_ = u64at(extra, o)?;
                        o += 8;
                    }
                    if csize == 0xFFFF_FFFF {
                        csize = u64at(extra, o)?;
                        o += 8;
                    }
                    if lho == 0xFFFF_FFFF {
                        lho = u64at(extra, o)?;
                    }
                    break;
                }
                q += 4 + sz;
            }
        }
        p += 46 + nlen + elen + clen;
        let Some(key) = name.strip_suffix(".npy") else {
            continue;
        };
        if method != 0 {
            bail!("'{name}' is compressed: re-save the archive with numpy.savez (not savez_compressed)");
        }
        let l = lho as usize;
        if u32at(buf, l)? != 0x0403_4b50 {
            bail!("corrupt zip local header for '{name}'");
        }
        let lname = u16at(buf, l + 26)? as usize;
        let lextra = u16at(buf, l + 28)? as usize;
        let start = l + 30 + lname + lextra;
        let data = buf
            .get(start..start + csize as usize)
            .ok_or_else(|| anyhow!("truncated data for '{name}'"))?;
        let _ = usize_;
        out.push((
            key.to_string(),
            parse_npy(data).with_context(|| format!("reading '{name}'"))?,
        ));
    }
    Ok(out)
}

pub fn save_npz(path: &Path, arrays: &[(String, Npy)]) -> Result<()> {
    crate::fsx::write_bytes(path, &encode_npz(arrays))
}

pub fn load_npz(path: &Path) -> Result<Vec<(String, Npy)>> {
    let buf = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    decode_npz(&buf).with_context(|| format!("loading {}", path.display()))
}

pub fn load_npz_map(path: &Path) -> Result<HashMap<String, Npy>> {
    Ok(load_npz(path)?.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_known_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn round_trip_all_dtypes_and_shapes() {
        let arrays = vec![
            (
                "p.w".to_string(),
                Npy::f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.5]),
            ),
            ("p.b".to_string(), Npy::f32(vec![3], vec![0.1, 0.2, 0.3])),
            ("opt.t".to_string(), Npy::i64(vec![1], vec![42])),
            ("__meta__".to_string(), Npy::u8(b"{\"a\":1}".to_vec())),
            (
                "scalar".to_string(),
                Npy {
                    shape: vec![],
                    data: NpyData::F64(vec![2.5]),
                },
            ),
        ];
        let back = decode_npz(&encode_npz(&arrays)).unwrap();
        assert_eq!(back, arrays);
    }

    #[test]
    fn header_is_aligned_to_64_bytes() {
        let b = encode_npy(&Npy::f32(vec![5, 7], vec![0.0; 35]));
        let hlen = u16::from_le_bytes([b[8], b[9]]) as usize;
        assert_eq!((10 + hlen) % 64, 0);
        assert_eq!(b[10 + hlen - 1], b'\n');
    }

    /// Reads a checkpoint written by the real numpy (the golden fixture generated from the Python implementation).
    #[test]
    fn reads_a_numpy_written_checkpoint() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/model_tiny.npz");
        let m = load_npz_map(&path).unwrap();
        assert!(m.contains_key("p.tok_emb"));
        assert_eq!(m["p.tok_emb"].shape, vec![40, 16]);
        let meta = m["__meta__"].as_bytes().unwrap();
        let v: serde_json::Value = serde_json::from_slice(meta).unwrap();
        assert_eq!(v["config"]["d_model"], 16);
    }
}
