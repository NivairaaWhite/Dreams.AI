//! dreams-cactus: native Rust integration with Cactus (Whistle voice, Mirage vision, Needle text/tools).

pub mod audio;
pub mod fetch;
pub mod ffi;
pub mod image;

use anyhow::{bail, Result};
use ffi::{discover_library, discover_weights, CactusLib};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug)]
pub struct CactusStatus {
    pub library_path: Option<PathBuf>,
    pub needle_weights: Option<PathBuf>,
    pub whistle_weights: Option<PathBuf>,
    pub mirage_weights: Option<PathBuf>,
    pub cactus_repo: Option<PathBuf>,
}

pub fn default_search_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(p) = std::env::var_os("CACTUS_HOME") {
        roots.push(PathBuf::from(p));
    }
    roots.push(PathBuf::from("D:/Isolation/Dreams.AI/cactus"));
    roots.push(PathBuf::from("D:/Isolation/cactus"));
    roots.push(PathBuf::from("D:/Isolation/cactus-main"));
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..4 {
            if let Some(d) = cur {
                roots.push(d.join("cactus"));
                roots.push(d.join("cactus-main"));
                cur = d.parent().map(|p| p.to_path_buf());
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.clone());
        roots.push(cwd.join("cactus"));
        if let Some(parent) = cwd.parent() {
            roots.push(parent.join("cactus"));
            roots.push(parent.join("cactus-main"));
        }
    }
    roots
}

pub fn probe_status() -> CactusStatus {
    let roots = default_search_roots();
    let cactus_repo = roots.iter().find(|r| r.join("cactus").is_dir()).cloned();
    CactusStatus {
        library_path: discover_library(&roots),
        needle_weights: discover_weights("needle", &roots),
        whistle_weights: discover_weights("whistle", &roots),
        mirage_weights: discover_weights("mirage", &roots),
        cactus_repo,
    }
}

/// Thread-safe Rust bridge to the Cactus runtime (Whistle voice, Mirage vision, Needle tool-calling).
pub struct CactusRuntime {
    lib: Mutex<Option<Arc<CactusLib>>>,
    status: Mutex<CactusStatus>,
    lock: Mutex<()>,
}

impl CactusRuntime {
    pub fn open() -> Self {
        let status = probe_status();
        let lib = status
            .library_path
            .as_deref()
            .and_then(|p| CactusLib::open(p).ok())
            .map(Arc::new);
        CactusRuntime {
            lib: Mutex::new(lib),
            status: Mutex::new(status),
            lock: Mutex::new(()),
        }
    }

    pub fn status_json(&self) -> Value {
        let lib_loaded = self.lib.lock().map(|g| g.is_some()).unwrap_or(false);
        let st = self.status.lock().unwrap_or_else(|e| e.into_inner());
        json!({
            "native_loaded": lib_loaded,
            "library_path": st.library_path.as_ref().map(|p| p.display().to_string()),
            "needle_weights": st.needle_weights.as_ref().map(|p| p.display().to_string()),
            "whistle_weights": st.whistle_weights.as_ref().map(|p| p.display().to_string()),
            "mirage_weights": st.mirage_weights.as_ref().map(|p| p.display().to_string()),
            "cactus_repo": st.cactus_repo.as_ref().map(|p| p.display().to_string()),
        })
    }

    fn ensure_ready(&self, need_weight: Option<&str>) -> Result<(Arc<CactusLib>, Option<PathBuf>)> {
        let mut need_fetch = self.lib.lock().map(|g| g.is_none()).unwrap_or(true);
        if let Some(kind) = need_weight {
            let st = self.status.lock().unwrap_or_else(|e| e.into_inner());
            let has = match kind {
                "whistle" => st.whistle_weights.is_some(),
                "mirage" => st.mirage_weights.is_some(),
                _ => st.needle_weights.is_some(),
            };
            if !has {
                need_fetch = true;
            }
        }
        if need_fetch && std::env::var_os("CACTUS_NO_AUTO_FETCH").is_none() {
            let dest = std::env::var_os("CACTUS_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("cactus"));
            let _ = fetch::fetch_all(&dest);
            let fresh = probe_status();
            let fresh_lib = fresh
                .library_path
                .as_deref()
                .and_then(|p| CactusLib::open(p).ok())
                .map(Arc::new);
            *self.status.lock().unwrap_or_else(|e| e.into_inner()) = fresh;
            *self.lib.lock().unwrap_or_else(|e| e.into_inner()) = fresh_lib;
        }
        let lib = self
            .lib
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| anyhow::anyhow!("Cactus shared library ({}) not found; run `dreams cactus fetch` or set CACTUS_LIB_PATH", ffi::default_lib_filename()))?;
        let st = self.status.lock().unwrap_or_else(|e| e.into_inner());
        let w = need_weight.and_then(|k| match k {
            "whistle" => st.whistle_weights.clone(),
            "mirage" => st.mirage_weights.clone(),
            _ => st.needle_weights.clone(),
        });
        Ok((lib, w))
    }

    /// Speech-to-text transcription using Cactus Whistle from a WAV file path.
    pub fn transcribe_wav(
        &self,
        wav_path: &Path,
        weights: Option<&Path>,
        language: Option<&str>,
        keywords: Option<&str>,
        word_timestamps: bool,
    ) -> Result<Value> {
        let data = std::fs::read(wav_path)?;
        self.transcribe_wav_bytes(&data, weights, language, keywords, word_timestamps)
    }

    /// Speech-to-text transcription using Cactus Whistle from in-memory WAV bytes.
    pub fn transcribe_wav_bytes(
        &self,
        wav_bytes: &[u8],
        weights: Option<&Path>,
        language: Option<&str>,
        keywords: Option<&str>,
        word_timestamps: bool,
    ) -> Result<Value> {
        let _g = self
            .lock
            .lock()
            .map_err(|_| anyhow::anyhow!("cactus lock poisoned"))?;
        let (lib, auto_w) = self.ensure_ready(if weights.is_none() {
            Some("whistle")
        } else {
            None
        })?;
        let w = weights.map(|p| p.to_path_buf()).or(auto_w).ok_or_else(|| {
            anyhow::anyhow!(
                "Cactus Whistle weights (whistle.cact) not found; run `dreams cactus fetch`"
            )
        })?;
        lib.load_weights(&w)?;
        let samples = audio::parse_wav_16k_mono(wav_bytes)?;
        let raw = lib.transcribe(&samples, language, keywords, word_timestamps)?;
        Ok(serde_json::from_str(&raw).unwrap_or_else(|_| json!({ "text": raw })))
    }

    /// Image understanding / OCR / structured extraction using Cactus Mirage from a file path.
    pub fn describe_image(
        &self,
        image_path: &Path,
        weights: Option<&Path>,
        options: &Value,
        language: Option<&str>,
        keywords: Option<&str>,
    ) -> Result<Value> {
        let bytes = std::fs::read(image_path)?;
        self.describe_image_bytes(&bytes, weights, options, language, keywords)
    }

    /// Image understanding / OCR / structured extraction using Cactus Mirage from in-memory image bytes (PNG/BMP/PPM).
    pub fn describe_image_bytes(
        &self,
        image_bytes: &[u8],
        weights: Option<&Path>,
        options: &Value,
        language: Option<&str>,
        keywords: Option<&str>,
    ) -> Result<Value> {
        let _g = self
            .lock
            .lock()
            .map_err(|_| anyhow::anyhow!("cactus lock poisoned"))?;
        let (lib, auto_w) = self.ensure_ready(if weights.is_none() {
            Some("mirage")
        } else {
            None
        })?;
        let w = weights.map(|p| p.to_path_buf()).or(auto_w).ok_or_else(|| {
            anyhow::anyhow!(
                "Cactus Mirage weights (mirage.cact) not found; run `dreams cactus fetch`"
            )
        })?;
        lib.load_weights(&w)?;
        let img = image::decode_image(image_bytes)?;
        let opts_str = serde_json::to_string(options)?;
        let raw = lib.describe_rgb(
            &img.rgb, img.width, img.height, &opts_str, language, keywords,
        )?;
        Ok(serde_json::from_str(&raw).unwrap_or_else(
            |_| json!({ "description": raw, "width": img.width, "height": img.height }),
        ))
    }

    /// Tool calling / completion using Cactus Needle.
    /// If `tools_json` is empty or `"[]"`, supplies a default `reply` tool so Needle3 responds directly instead of returning an empty tool call.
    pub fn complete(
        &self,
        system: &str,
        tools_json: &str,
        prompt: &str,
        weights: Option<&Path>,
        max_new_tokens: usize,
    ) -> Result<Value> {
        let _g = self
            .lock
            .lock()
            .map_err(|_| anyhow::anyhow!("cactus lock poisoned"))?;
        let (lib, auto_w) = self.ensure_ready(if weights.is_none() {
            Some("needle")
        } else {
            None
        })?;
        let w = weights.map(|p| p.to_path_buf()).or(auto_w).ok_or_else(|| {
            anyhow::anyhow!(
                "Cactus Needle weights (needle3.cact) not found; run `dreams cactus fetch`"
            )
        })?;
        lib.load_weights(&w)?;
        let eff_tools = if tools_json.trim().is_empty() || tools_json.trim() == "[]" {
            r#"[{"name":"reply","description":"Reply directly to the user prompt with a clear, concise answer.","parameters":{"type":"object","properties":{"response":{"type":"string","description":"The direct answer to the user"}},"required":["response"]}}]"#
        } else {
            tools_json
        };
        let eff_sys = if system.trim().is_empty() && eff_tools != tools_json {
            "You are Dreams, a helpful concise AI assistant. Always call the `reply` tool with your direct answer in `response`."
        } else {
            system
        };
        lib.init(eff_sys, eff_tools, None)?;
        let raw = lib.complete(prompt, None, max_new_tokens, 1 << 16)?;
        let mut parsed: Value =
            serde_json::from_str(&raw).unwrap_or_else(|_| json!({ "response": raw }));
        if parsed["response"].is_null() {
            if let Some(calls) = parsed["function_calls"].as_array() {
                if let Some(reply_text) = calls
                    .iter()
                    .find(|c| c["name"].as_str() == Some("reply"))
                    .and_then(|c| {
                        c["arguments"]["response"]
                            .as_str()
                            .or_else(|| c["arguments"]["answer"].as_str())
                    })
                {
                    parsed["response"] = Value::String(reply_text.to_string());
                }
            }
        }
        Ok(parsed)
    }

    /// Text or audio embeddings using Cactus.
    pub fn embed(
        &self,
        text: Option<&str>,
        wav_path: Option<&Path>,
        weights: Option<&Path>,
    ) -> Result<Vec<f32>> {
        let _g = self
            .lock
            .lock()
            .map_err(|_| anyhow::anyhow!("cactus lock poisoned"))?;
        let kind = if wav_path.is_some() {
            "whistle"
        } else {
            "needle"
        };
        let (lib, auto_w) = self.ensure_ready(if weights.is_none() { Some(kind) } else { None })?;
        let w = weights.map(|p| p.to_path_buf()).or(auto_w).ok_or_else(|| {
            anyhow::anyhow!("Cactus weights not found for embedding; run `dreams cactus fetch`")
        })?;
        lib.load_weights(&w)?;
        let samples = match wav_path {
            Some(p) => Some(audio::load_wav_16k_mono(p)?),
            None => None,
        };
        if text.is_none() && samples.is_none() {
            bail!("embed requires text or audio");
        }
        lib.embed(text, samples.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_probes_without_crashing_even_when_weights_absent() {
        let rt = CactusRuntime::open();
        let st = rt.status_json();
        assert!(st.is_object());
    }
}
