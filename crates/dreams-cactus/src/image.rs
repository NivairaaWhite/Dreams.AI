//! Pure-Rust RGB image decoder (PPM P6, BMP 24/32-bit, PNG RGB/RGBA) for Cactus Mirage vision.

use anyhow::{bail, Context, Result};
use flate2::read::ZlibDecoder;
use std::io::Read;
use std::path::Path;

pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

pub fn load_rgb_image(path: &Path) -> Result<RgbImage> {
    let bytes = std::fs::read(path).with_context(|| format!("reading image {}", path.display()))?;
    decode_image(&bytes)
}

pub fn decode_image(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(bytes)
    } else if bytes.starts_with(b"BM") {
        decode_bmp(bytes)
    } else if bytes.starts_with(b"P6") {
        decode_ppm(bytes)
    } else {
        bail!("unsupported image format (supported natively: PNG, BMP, PPM P6)")
    }
}

fn decode_ppm(bytes: &[u8]) -> Result<RgbImage> {
    let mut i = 2usize;
    let mut nums = Vec::new();
    while nums.len() < 3 && i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i > start {
            nums.push(std::str::from_utf8(&bytes[start..i])?.parse::<usize>()?);
        }
    }
    if nums.len() < 3 || i >= bytes.len() {
        bail!("malformed PPM header");
    }
    let (w, h) = (nums[0], nums[1]);
    let data = &bytes[i + 1..];
    if data.len() < w * h * 3 {
        bail!("truncated PPM pixel data");
    }
    Ok(RgbImage {
        width: w,
        height: h,
        rgb: data[..w * h * 3].to_vec(),
    })
}

fn decode_bmp(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.len() < 54 {
        bail!("truncated BMP header");
    }
    let offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let w = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let h_raw = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    if w <= 0 || h_raw == 0 || (bpp != 24 && bpp != 32) {
        bail!("unsupported BMP geometry w={w} h={h_raw} bpp={bpp}");
    }
    let width = w as usize;
    let height = h_raw.unsigned_abs() as usize;
    let top_down = h_raw < 0;
    let row_bytes = (width * bpp as usize).div_ceil(32) * 4;
    if bytes.len() < offset + row_bytes * height {
        bail!("truncated BMP pixels");
    }
    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        let src_y = if top_down { y } else { height - 1 - y };
        let row = &bytes[offset + src_y * row_bytes..offset + (src_y + 1) * row_bytes];
        let step = (bpp / 8) as usize;
        for x in 0..width {
            let b = row[x * step];
            let g = row[x * step + 1];
            let r = row[x * step + 2];
            let dst = (y * width + x) * 3;
            rgb[dst] = r;
            rgb[dst + 1] = g;
            rgb[dst + 2] = b;
        }
    }
    Ok(RgbImage { width, height, rgb })
}

fn decode_png(bytes: &[u8]) -> Result<RgbImage> {
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut idat = Vec::new();
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start + len;
        if data_end + 4 > bytes.len() {
            break;
        }
        let chunk = &bytes[data_start..data_end];
        if ctype == b"IHDR" && chunk.len() >= 13 {
            width = u32::from_be_bytes(chunk[0..4].try_into().unwrap()) as usize;
            height = u32::from_be_bytes(chunk[4..8].try_into().unwrap()) as usize;
            bit_depth = chunk[8];
            color_type = chunk[9];
        } else if ctype == b"IDAT" {
            idat.extend_from_slice(chunk);
        } else if ctype == b"IEND" {
            break;
        }
        pos = data_end + 4;
    }
    if width == 0 || height == 0 || bit_depth != 8 || !matches!(color_type, 2 | 6 | 0) {
        bail!("unsupported PNG format ({width}x{height}, depth={bit_depth}, color={color_type})");
    }
    let ch = match color_type {
        0 => 1usize,
        2 => 3usize,
        6 => 4usize,
        _ => unreachable!(),
    };
    let mut z = ZlibDecoder::new(&idat[..]);
    let mut raw = Vec::new();
    z.read_to_end(&mut raw).context("decompressing PNG IDAT")?;
    let stride = width * ch;
    if raw.len() < (stride + 1) * height {
        bail!("truncated PNG scanlines");
    }
    let mut recon = vec![0u8; stride * height];
    for y in 0..height {
        let filter = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..y * (stride + 1) + 1 + stride];
        let row_off = y * stride;
        for x in 0..stride {
            let a = if x >= ch { recon[row_off + x - ch] } else { 0 };
            let b = if y > 0 {
                recon[row_off - stride + x]
            } else {
                0
            };
            let c = if y > 0 && x >= ch {
                recon[row_off - stride + x - ch]
            } else {
                0
            };
            let v = match filter {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((a as u16 + b as u16) / 2) as u8),
                4 => src[x].wrapping_add(paeth(a, b, c)),
                _ => bail!("unknown PNG filter {filter}"),
            };
            recon[row_off + x] = v;
        }
    }
    let mut rgb = vec![0u8; width * height * 3];
    for i in 0..width * height {
        match ch {
            1 => {
                let g = recon[i];
                rgb[i * 3] = g;
                rgb[i * 3 + 1] = g;
                rgb[i * 3 + 2] = g;
            }
            3 => {
                rgb[i * 3..i * 3 + 3].copy_from_slice(&recon[i * 3..i * 3 + 3]);
            }
            4 => {
                rgb[i * 3..i * 3 + 3].copy_from_slice(&recon[i * 4..i * 4 + 3]);
            }
            _ => unreachable!(),
        }
    }
    Ok(RgbImage { width, height, rgb })
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let p = a + b - c;
    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_ppm_p6() {
        let mut ppm = b"P6\n2 1\n255\n".to_vec();
        ppm.extend_from_slice(&[255, 0, 0, 0, 255, 0]);
        let img = decode_image(&ppm).unwrap();
        assert_eq!((img.width, img.height), (2, 1));
        assert_eq!(img.rgb, vec![255, 0, 0, 0, 255, 0]);
    }
}
