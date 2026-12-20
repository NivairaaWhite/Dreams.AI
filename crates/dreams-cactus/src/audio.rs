//! Pure-Rust WAV parser and 16 kHz mono float32 resampler for Cactus Whistle audio.

use anyhow::{bail, Context, Result};
use std::path::Path;

pub const SAMPLE_RATE: usize = 16_000;

/// Decode a RIFF/WAV file (PCM 8/16/24/32-bit int or IEEE float32) to 16 kHz mono `f32` in `[-1.0, 1.0]`.
pub fn load_wav_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let data = std::fs::read(path).with_context(|| format!("reading audio {}", path.display()))?;
    parse_wav_16k_mono(&data)
}

pub fn parse_wav_16k_mono(data: &[u8]) -> Result<Vec<f32>> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        bail!("not a RIFF/WAVE file");
    }
    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut pcm: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(data.len());
        let chunk = &data[pos..end];
        if id == b"fmt " && chunk.len() >= 16 {
            audio_format = u16::from_le_bytes(chunk[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(chunk[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(chunk[14..16].try_into().unwrap());
        } else if id == b"data" {
            pcm = Some(chunk);
            break;
        }
        pos = pos + size + (size & 1);
    }

    let raw = pcm.ok_or_else(|| anyhow::anyhow!("WAV file missing data chunk"))?;
    if channels == 0 || sample_rate == 0 {
        bail!("WAV file missing valid fmt chunk");
    }
    let ch = channels as usize;
    let mono: Vec<f32> = match (audio_format, bits_per_sample) {
        (1, 8) => raw
            .chunks_exact(ch)
            .map(|fr| fr.iter().map(|&b| (b as f32 - 128.0) / 128.0).sum::<f32>() / ch as f32)
            .collect(),
        (1, 16) => raw
            .chunks_exact(ch * 2)
            .map(|fr| {
                fr.chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                    .sum::<f32>()
                    / ch as f32
            })
            .collect(),
        (1, 24) => raw
            .chunks_exact(ch * 3)
            .map(|fr| {
                fr.chunks_exact(3)
                    .map(|b| {
                        let v = ((b[0] as i32) | ((b[1] as i32) << 8) | ((b[2] as i8 as i32) << 16))
                            as f32;
                        v / 8_388_608.0
                    })
                    .sum::<f32>()
                    / ch as f32
            })
            .collect(),
        (1, 32) => raw
            .chunks_exact(ch * 4)
            .map(|fr| {
                fr.chunks_exact(4)
                    .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0)
                    .sum::<f32>()
                    / ch as f32
            })
            .collect(),
        (3, 32) => raw
            .chunks_exact(ch * 4)
            .map(|fr| {
                fr.chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]).clamp(-1.0, 1.0))
                    .sum::<f32>()
                    / ch as f32
            })
            .collect(),
        _ => bail!("unsupported WAV format={audio_format}, bits={bits_per_sample}"),
    };

    if sample_rate as usize == SAMPLE_RATE || mono.is_empty() {
        return Ok(mono);
    }
    let ratio = sample_rate as f64 / SAMPLE_RATE as f64;
    let out_len = ((mono.len() as f64) / ratio).round().max(1.0) as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = i as f64 * ratio;
        let idx = (src.floor() as usize).min(mono.len() - 1);
        let next = (idx + 1).min(mono.len() - 1);
        let frac = (src - idx as f64) as f32;
        resampled.push(mono[idx] * (1.0 - frac) + mono[next] * frac);
    }
    Ok(resampled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_resamples_wav() {
        let mut wav = Vec::new();
        let sr = 8000u32;
        let samples = vec![0i16, 16384, -16384, 0];
        let data_len = (samples.len() * 2) as u32;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        let out = parse_wav_16k_mono(&wav).unwrap();
        assert_eq!(out.len(), 8);
        assert!(out[2] > 0.2);
    }
}
