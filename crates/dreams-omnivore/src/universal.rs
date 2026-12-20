//! Universal Devourer: extracts trainable structured descriptions, metadata, geometry/media
//! statistics, carved strings, and compact byte fingerprints from 3D assets, photos, videos,
//! audio, documents, and any unknown or future file format.

use crate::sniff::{sha256_hex, shannon_entropy};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UniversalDigest {
    pub category: String,
    pub format: String,
    pub summary_text: String,
    pub metadata: Value,
}

fn ext_lower(label: &str) -> String {
    let clean = label.rsplit("::").next().unwrap_or(label);
    clean
        .rsplit('.')
        .next()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default()
}

/// Carve printable UTF-8 strings from arbitrary binary bytes.
pub fn carve_strings(bytes: &[u8], min_len: usize, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut total_chars = 0usize;
    let mut cur = Vec::new();
    for &b in bytes.iter().take(2 * 1024 * 1024) {
        if (0x20..=0x7e).contains(&b) || b == b'\t' {
            cur.push(b);
        } else {
            if cur.len() >= min_len {
                if let Ok(s) = std::str::from_utf8(&cur) {
                    let t = s.trim();
                    if t.len() >= min_len
                        && !t.chars().all(|c| c == t.chars().next().unwrap_or(' '))
                    {
                        total_chars += t.len();
                        out.push(t.to_string());
                        if total_chars >= max_chars {
                            return out;
                        }
                    }
                }
            }
            cur.clear();
        }
    }
    if cur.len() >= min_len && total_chars < max_chars {
        if let Ok(s) = std::str::from_utf8(&cur) {
            let t = s.trim();
            if t.len() >= min_len {
                out.push(t.to_string());
            }
        }
    }
    out
}

fn hex_slice(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn byte_profile(bytes: &[u8]) -> Value {
    if bytes.is_empty() {
        return json!({"bytes": 0, "entropy": 0.0});
    }
    let sample = &bytes[..bytes.len().min(512 * 1024)];
    let ascii = sample
        .iter()
        .filter(|b| b.is_ascii_graphic() || b.is_ascii_whitespace())
        .count();
    let zeros = sample.iter().filter(|&&b| b == 0).count();
    let mut sorted = sample[..sample.len().min(4096)].to_vec();
    sorted.sort_unstable();
    let q = |p: usize| sorted[(sorted.len() - 1) * p / 100];
    json!({
        "bytes": bytes.len(),
        "entropy": (shannon_entropy(sample) * 1000.0).round() / 1000.0,
        "ascii_ratio": ((ascii as f64 / sample.len() as f64) * 1000.0).round() / 1000.0,
        "zero_ratio": ((zeros as f64 / sample.len() as f64) * 1000.0).round() / 1000.0,
        "quartiles": [q(25), q(50), q(75)],
        "magic_hex": hex_slice(&bytes[..bytes.len().min(16)]),
    })
}

fn parse_glb(bytes: &[u8]) -> Option<Value> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return None;
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    let total_len = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    let chunk_len = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    let chunk_type = &bytes[16..20];
    let mut info = json!({"version": version, "declared_bytes": total_len});
    if chunk_type == b"JSON" && 20 + chunk_len <= bytes.len() {
        if let Ok(scene_json) = serde_json::from_slice::<Value>(&bytes[20..20 + chunk_len]) {
            info["scenes"] = json!(scene_json["scenes"].as_array().map_or(0, Vec::len));
            info["nodes"] = json!(scene_json["nodes"].as_array().map_or(0, Vec::len));
            info["meshes"] = json!(scene_json["meshes"].as_array().map_or(0, Vec::len));
            info["materials"] = json!(scene_json["materials"].as_array().map_or(0, Vec::len));
            info["animations"] = json!(scene_json["animations"].as_array().map_or(0, Vec::len));
            info["gltf_json"] = scene_json;
        }
    }
    Some(info)
}

fn parse_binary_stl(bytes: &[u8]) -> Option<Value> {
    if bytes.len() < 84 {
        return None;
    }
    let tri_count = u32::from_le_bytes(bytes[80..84].try_into().ok()?) as usize;
    if 84 + tri_count * 50 != bytes.len() {
        return None;
    }
    let header = String::from_utf8_lossy(&bytes[..80])
        .trim_end_matches('\0')
        .trim()
        .to_string();
    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];
    for t in 0..tri_count.min(200_000) {
        let base = 84 + t * 50;
        for v in 0..3 {
            let off = base + 12 + v * 12;
            for axis in 0..3 {
                let val =
                    f32::from_le_bytes(bytes[off + axis * 4..off + axis * 4 + 4].try_into().ok()?);
                if val.is_finite() {
                    min_v[axis] = min_v[axis].min(val);
                    max_v[axis] = max_v[axis].max(val);
                }
            }
        }
    }
    Some(json!({"header": header, "triangles": tri_count, "bbox_min": min_v, "bbox_max": max_v}))
}

fn parse_image_dims(bytes: &[u8], ext: &str) -> Option<Value> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") && bytes.len() >= 26 {
        let w = u32::from_be_bytes(bytes[16..20].try_into().ok()?);
        let h = u32::from_be_bytes(bytes[20..24].try_into().ok()?);
        return Some(
            json!({"format": "png", "width": w, "height": h, "bit_depth": bytes[24], "color_type": bytes[25]}),
        );
    }
    if (bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a")) && bytes.len() >= 10 {
        let w = u16::from_le_bytes([bytes[6], bytes[7]]);
        let h = u16::from_le_bytes([bytes[8], bytes[9]]);
        return Some(json!({"format": "gif", "width": w, "height": h}));
    }
    if bytes.starts_with(b"BM") && bytes.len() >= 30 {
        let w = i32::from_le_bytes(bytes[18..22].try_into().ok()?);
        let h = i32::from_le_bytes(bytes[22..26].try_into().ok()?).abs();
        let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
        return Some(json!({"format": "bmp", "width": w, "height": h, "bpp": bpp}));
    }
    if bytes.starts_with(b"\xff\xd8\xff") {
        let mut i = 2usize;
        while i + 9 < bytes.len() {
            if bytes[i] != 0xff {
                break;
            }
            let marker = bytes[i + 1];
            if marker == 0xd9 || marker == 0xda {
                break;
            }
            let len = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
            if matches!(marker, 0xc0..=0xc2) && i + 8 < bytes.len() {
                let h = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]);
                let w = u16::from_be_bytes([bytes[i + 7], bytes[i + 8]]);
                return Some(json!({"format": "jpeg", "width": w, "height": h}));
            }
            i += 2 + len.max(2);
        }
        return Some(json!({"format": "jpeg"}));
    }
    if bytes.len() > 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some(json!({"format": "webp"}));
    }
    if matches!(
        ext,
        "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "bmp"
            | "webp"
            | "tiff"
            | "tif"
            | "tga"
            | "heic"
            | "avif"
            | "ico"
            | "ppm"
    ) {
        return Some(json!({"format": ext}));
    }
    None
}

fn parse_media_container(bytes: &[u8], ext: &str) -> Option<Value> {
    if bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        let sr = u32::from_le_bytes(bytes[24..28].try_into().ok()?);
        let ch = u16::from_le_bytes([bytes[22], bytes[23]]);
        let bps = u16::from_le_bytes([bytes[34], bytes[35]]);
        return Some(
            json!({"container": "wav", "sample_rate": sr, "channels": ch, "bits_per_sample": bps}),
        );
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        let brand = String::from_utf8_lossy(&bytes[8..12]).to_string();
        let mut boxes = Vec::new();
        let mut pos = 0usize;
        while pos + 8 <= bytes.len() && boxes.len() < 32 {
            let sz = u32::from_be_bytes(bytes[pos..pos + 4].try_into().ok()?) as usize;
            let name = String::from_utf8_lossy(&bytes[pos + 4..pos + 8]).to_string();
            boxes.push(name);
            if sz < 8 {
                break;
            }
            pos = pos.saturating_add(sz);
        }
        return Some(json!({"container": "isobmff", "brand": brand, "boxes": boxes}));
    }
    if bytes.starts_with(b"fLaC") && bytes.len() >= 26 {
        return Some(json!({"container": "flac"}));
    }
    if bytes.starts_with(b"OggS") {
        return Some(json!({"container": "ogg"}));
    }
    if bytes.starts_with(b"ID3")
        || (bytes.len() >= 2 && bytes[0] == 0xff && (bytes[1] & 0xe0) == 0xe0 && ext == "mp3")
    {
        return Some(json!({"container": "mp3"}));
    }
    if bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        return Some(json!({"container": "ebml_mkv_webm"}));
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"AVI " {
        return Some(json!({"container": "avi"}));
    }
    None
}

/// Digest ANY file (3D, photo, video, audio, PDF, executable, unknown/future binary) into structured training text + metadata.
pub fn digest_universal(label: &str, bytes: &[u8]) -> UniversalDigest {
    let ext = ext_lower(label);
    let hash = sha256_hex(bytes);
    let profile = byte_profile(bytes);
    let strings = carve_strings(bytes, 4, 8192);

    // 1. 3D Assets
    if let Some(glb) = parse_glb(bytes) {
        let txt = format!(
            "[3D Asset glTF-Binary] source={label} sha256={hash}\nprofile={profile}\nglb={glb}"
        );
        return UniversalDigest {
            category: "3d".into(),
            format: "glb".into(),
            summary_text: txt,
            metadata: json!({"profile": profile, "glb": glb}),
        };
    }
    if let Some(stl) = parse_binary_stl(bytes) {
        let txt = format!(
            "[3D Asset Binary-STL] source={label} sha256={hash}\nprofile={profile}\nstl={stl}"
        );
        return UniversalDigest {
            category: "3d".into(),
            format: "stl".into(),
            summary_text: txt,
            metadata: json!({"profile": profile, "stl": stl}),
        };
    }
    if matches!(
        ext.as_str(),
        "fbx"
            | "blend"
            | "usdz"
            | "3ds"
            | "dae"
            | "ply"
            | "obj"
            | "stl"
            | "gltf"
            | "step"
            | "igs"
            | "iges"
            | "abc"
    ) || bytes.starts_with(b"Kaydara FBX")
        || bytes.starts_with(b"BLENDER")
    {
        let meta = json!({"ext": ext, "profile": profile, "carved_symbols": &strings[..strings.len().min(64)]});
        let txt = format!("[3D Asset {ext}] source={label} sha256={hash}\n{meta}");
        return UniversalDigest {
            category: "3d".into(),
            format: ext,
            summary_text: txt,
            metadata: meta,
        };
    }

    // 2. Photos / Images
    if let Some(img) = parse_image_dims(bytes, &ext) {
        let meta = json!({"image": img, "profile": profile, "carved_metadata": &strings[..strings.len().min(48)]});
        let txt = format!("[Image/Photo] source={label} sha256={hash}\n{meta}");
        return UniversalDigest {
            category: "image".into(),
            format: img["format"].as_str().unwrap_or(&ext).to_string(),
            summary_text: txt,
            metadata: meta,
        };
    }

    // 3. Video & Audio
    if let Some(media) = parse_media_container(bytes, &ext) {
        let is_video = matches!(
            ext.as_str(),
            "mp4" | "mov" | "mkv" | "webm" | "avi" | "m4v" | "3gp"
        ) || matches!(media["container"].as_str(), Some("ebml_mkv_webm" | "avi"));
        let cat = if is_video { "video" } else { "audio" };
        let meta = json!({"media": media, "ext": ext, "profile": profile, "carved_metadata": &strings[..strings.len().min(64)]});
        let txt = format!("[{cat} media] source={label} sha256={hash}\n{meta}");
        return UniversalDigest {
            category: cat.into(),
            format: media["container"].as_str().unwrap_or(&ext).to_string(),
            summary_text: txt,
            metadata: meta,
        };
    }
    if matches!(
        ext.as_str(),
        "mp4" | "mov" | "mkv" | "webm" | "avi" | "m4v" | "flv" | "wmv"
    ) {
        let meta = json!({"ext": ext, "profile": profile, "carved_metadata": &strings[..strings.len().min(64)]});
        let txt = format!("[video media] source={label} sha256={hash}\n{meta}");
        return UniversalDigest {
            category: "video".into(),
            format: ext,
            summary_text: txt,
            metadata: meta,
        };
    }
    if matches!(
        ext.as_str(),
        "wav" | "mp3" | "flac" | "ogg" | "opus" | "aac" | "m4a" | "wma"
    ) {
        let meta = json!({"ext": ext, "profile": profile, "carved_metadata": &strings[..strings.len().min(64)]});
        let txt = format!("[audio media] source={label} sha256={hash}\n{meta}");
        return UniversalDigest {
            category: "audio".into(),
            format: ext,
            summary_text: txt,
            metadata: meta,
        };
    }

    // 4. Documents (PDF, etc.)
    if bytes.starts_with(b"%PDF-") || ext == "pdf" {
        let ver = bytes
            .get(5..8)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();
        let meta = json!({"pdf_version": ver, "profile": profile, "carved_text": &strings[..strings.len().min(128)]});
        let txt = format!("[PDF Document] source={label} sha256={hash}\n{meta}");
        return UniversalDigest {
            category: "document".into(),
            format: "pdf".into(),
            summary_text: txt,
            metadata: meta,
        };
    }

    // 5. Universal Fallback for ANY unknown, proprietary, binary, or future format
    let head_hex = hex_slice(&bytes[..bytes.len().min(64)]);
    let mid_start = bytes.len() / 2;
    let mid_hex = hex_slice(&bytes[mid_start..(mid_start + 32).min(bytes.len())]);
    let tail_start = bytes.len().saturating_sub(32);
    let tail_hex = hex_slice(&bytes[tail_start..]);
    let fmt = if ext.is_empty() {
        "unknown_binary".to_string()
    } else {
        ext
    };
    let meta = json!({
        "format": fmt,
        "profile": profile,
        "head_hex": head_hex,
        "mid_hex": mid_hex,
        "tail_hex": tail_hex,
        "carved_strings": &strings[..strings.len().min(96)],
    });
    let txt = format!("[Universal Binary Digest] source={label} sha256={hash}\n{meta}");
    UniversalDigest {
        category: "universal".into(),
        format: fmt,
        summary_text: txt,
        metadata: meta,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn devours_3d_image_video_and_unknown_future_formats() {
        let mut stl = vec![b' '; 80];
        stl.extend_from_slice(&1u32.to_le_bytes());
        stl.extend_from_slice(&[0u8; 12]);
        for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 3.0]] {
            for f in v {
                stl.extend_from_slice(&f.to_le_bytes());
            }
        }
        stl.extend_from_slice(&0u16.to_le_bytes());
        let d_stl = digest_universal("mesh.stl", &stl);
        assert_eq!(d_stl.category, "3d");
        assert_eq!(d_stl.metadata["stl"]["triangles"], 1);

        let mut png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR".to_vec();
        png.extend_from_slice(&640u32.to_be_bytes());
        png.extend_from_slice(&480u32.to_be_bytes());
        png.extend_from_slice(&[8, 2, 0, 0, 0]);
        let d_img = digest_universal("photo.png", &png);
        assert_eq!(d_img.category, "image");
        assert_eq!(d_img.metadata["image"]["width"], 640);

        let future = b"\xfa\xce\xb0\x0cFUTURE_FMT_V99\x00\x01\x02mesh_shader_node\x00\xff";
        let d_fut = digest_universal("scene.futurefmt", future);
        assert_eq!(d_fut.category, "universal");
        assert!(d_fut.summary_text.contains("FUTURE_FMT_V99"));
    }
}
