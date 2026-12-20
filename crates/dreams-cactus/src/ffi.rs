//! Native C ABI bindings for the Cactus engine (`libcactus.dll` / `libcactus.so` / `libcactus.dylib`).

use anyhow::{anyhow, bail, Context, Result};
use libloading::{Library, Symbol};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_float, c_int};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub type CactusLoadFn = unsafe extern "C" fn(*const u8, u64) -> c_int;
pub type CactusModelsFn = unsafe extern "C" fn() -> c_int;
pub type CactusLastErrorFn = unsafe extern "C" fn() -> *const c_char;
pub type CactusInitFn = unsafe extern "C" fn(*const c_char, *const c_char, *const c_char) -> c_int;
pub type CactusRenderFn =
    unsafe extern "C" fn(*const c_char, *const c_char, *const c_char, *mut c_char, c_int) -> c_int;
pub type CactusCompleteFn =
    unsafe extern "C" fn(*const c_char, *const c_float, c_int, c_int, *mut c_char, c_int) -> c_int;
pub type CactusSetAudioFn =
    unsafe extern "C" fn(*const c_char, *const c_char, c_int) -> c_void_dummy;
pub type CactusSetThreadsFn = unsafe extern "C" fn(c_int);
pub type CactusResetFn = unsafe extern "C" fn();
pub type CactusEmbedFn =
    unsafe extern "C" fn(*const c_char, *const c_float, c_int, *mut c_float, c_int) -> c_int;
pub type CactusTranscribeFn = unsafe extern "C" fn(
    *const c_float,
    c_int,
    *const c_char,
    *const c_char,
    c_int,
    *mut c_char,
    c_int,
) -> c_int;
pub type CactusStreamProcessFn = unsafe extern "C" fn(
    *const c_float,
    c_int,
    *const c_char,
    *const c_char,
    *mut c_char,
    c_int,
) -> c_int;
pub type CactusStreamStopFn = unsafe extern "C" fn(*mut c_char, c_int) -> c_int;
pub type CactusDescribeFn = unsafe extern "C" fn(
    *const u8,
    c_int,
    c_int,
    *const c_char,
    *const c_char,
    *const c_char,
    *mut c_char,
    c_int,
) -> c_int;

#[allow(non_camel_case_types)]
pub type c_void_dummy = ();

pub fn default_lib_filename() -> &'static str {
    if cfg!(target_os = "windows") {
        "libcactus.dll"
    } else if cfg!(target_os = "macos") {
        "libcactus.dylib"
    } else {
        "libcactus.so"
    }
}

/// Search `CACTUS_LIB_PATH`, sibling `cactus-main`, executable dirs, and cache dirs for the Cactus shared library.
pub fn discover_library(extra_roots: &[PathBuf]) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("CACTUS_LIB_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let name = default_lib_filename();
    let mut cands: Vec<PathBuf> = Vec::new();
    for r in extra_roots {
        cands.push(r.join(name));
        cands.push(r.join("cactus").join(name));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..5 {
            if let Some(d) = cur {
                cands.push(d.join(name));
                cands.push(d.join("cactus-main").join(name));
                cands.push(d.join("cactus-main").join("cactus").join(name));
                cur = d.parent().map(|p| p.to_path_buf());
            }
        }
    }
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        let h = PathBuf::from(home);
        cands.push(h.join(".cache").join("cactus").join("engine").join(name));
        cands.push(h.join(".cactus").join(name));
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        cands.push(PathBuf::from(local).join("cactus").join(name));
    }
    cands.into_iter().find(|p| p.is_file())
}

pub fn discover_weights(kind: &str, extra_roots: &[PathBuf]) -> Option<PathBuf> {
    let env_key = match kind {
        "whistle" => "CACTUS_WHISTLE_WEIGHTS",
        "mirage" => "CACTUS_MIRAGE_WEIGHTS",
        _ => "CACTUS_NEEDLE_WEIGHTS",
    };
    if let Some(p) = std::env::var_os(env_key) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let fname = match kind {
        "whistle" => "whistle.cact",
        "mirage" => "mirage.cact",
        _ => "needle3.cact",
    };
    let mut cands: Vec<PathBuf> = Vec::new();
    for r in extra_roots {
        cands.push(r.join(fname));
        cands.push(r.join("weights").join(fname));
        cands.push(r.join("models").join(fname));
    }
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        let h = PathBuf::from(home);
        cands.push(h.join(".cache").join("cactus").join(fname));
        cands.push(h.join(".cache").join("cactus").join("weights").join(fname));
    }
    cands.into_iter().find(|p| p.is_file())
}

pub struct CactusLib {
    _lib: Library,
    load: CactusLoadFn,
    models: CactusModelsFn,
    last_error: CactusLastErrorFn,
    init: CactusInitFn,
    render: CactusRenderFn,
    complete: CactusCompleteFn,
    set_audio: CactusSetAudioFn,
    set_threads: CactusSetThreadsFn,
    reset: CactusResetFn,
    embed: CactusEmbedFn,
    transcribe: CactusTranscribeFn,
    stream_process: CactusStreamProcessFn,
    stream_stop: CactusStreamStopFn,
    describe: CactusDescribeFn,
    loaded_weights: Mutex<Option<PathBuf>>,
}

// Library symbols live as long as _lib is owned by CactusLib.
unsafe impl Send for CactusLib {}
unsafe impl Sync for CactusLib {}

impl CactusLib {
    pub fn open(path: &Path) -> Result<Self> {
        unsafe {
            let lib = Library::new(path)
                .with_context(|| format!("loading Cactus library from {}", path.display()))?;
            let load: Symbol<CactusLoadFn> = lib.get(b"cactus_load\0")?;
            let models: Symbol<CactusModelsFn> = lib.get(b"cactus_models\0")?;
            let last_error: Symbol<CactusLastErrorFn> = lib.get(b"cactus_last_error\0")?;
            let init: Symbol<CactusInitFn> = lib.get(b"cactus_init\0")?;
            let render: Symbol<CactusRenderFn> = lib.get(b"cactus_render\0")?;
            let complete: Symbol<CactusCompleteFn> = lib.get(b"cactus_complete\0")?;
            let set_audio: Symbol<CactusSetAudioFn> = lib.get(b"cactus_set_audio\0")?;
            let set_threads: Symbol<CactusSetThreadsFn> = lib.get(b"cactus_set_threads\0")?;
            let reset: Symbol<CactusResetFn> = lib.get(b"cactus_reset\0")?;
            let embed: Symbol<CactusEmbedFn> = lib.get(b"cactus_embed\0")?;
            let transcribe: Symbol<CactusTranscribeFn> = lib.get(b"cactus_transcribe\0")?;
            let stream_process: Symbol<CactusStreamProcessFn> =
                lib.get(b"cactus_stream_transcribe_process\0")?;
            let stream_stop: Symbol<CactusStreamStopFn> =
                lib.get(b"cactus_stream_transcribe_stop\0")?;
            let describe: Symbol<CactusDescribeFn> = lib.get(b"cactus_describe\0")?;
            let out = CactusLib {
                load: *load,
                models: *models,
                last_error: *last_error,
                init: *init,
                render: *render,
                complete: *complete,
                set_audio: *set_audio,
                set_threads: *set_threads,
                reset: *reset,
                embed: *embed,
                transcribe: *transcribe,
                stream_process: *stream_process,
                stream_stop: *stream_stop,
                describe: *describe,
                _lib: lib,
                loaded_weights: Mutex::new(None),
            };
            Ok(out)
        }
    }

    pub fn last_error_str(&self) -> String {
        unsafe {
            let ptr = (self.last_error)();
            if ptr.is_null() {
                "unknown cactus error".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        }
    }

    pub fn load_weights(&self, path: &Path) -> Result<()> {
        let mut guard = self
            .loaded_weights
            .lock()
            .map_err(|_| anyhow!("lock poisoned"))?;
        if guard.as_deref() == Some(path) {
            return Ok(());
        }
        let data =
            std::fs::read(path).with_context(|| format!("reading weights {}", path.display()))?;
        let rc = unsafe { (self.load)(data.as_ptr(), data.len() as u64) };
        if rc < 0 {
            *guard = None;
            bail!("cactus_load failed: {}", self.last_error_str());
        }
        *guard = Some(path.to_path_buf());
        Ok(())
    }

    pub fn models_mask(&self) -> i32 {
        unsafe { (self.models)() }
    }

    pub fn set_threads(&self, threads: i32) {
        unsafe { (self.set_threads)(threads) }
    }

    pub fn reset(&self) {
        unsafe { (self.reset)() }
    }

    pub fn init(
        &self,
        system: &str,
        tools_json: &str,
        tool_index_path: Option<&str>,
    ) -> Result<()> {
        let s = CString::new(system)?;
        let t = CString::new(tools_json)?;
        let idx = tool_index_path.map(CString::new).transpose()?;
        let rc = unsafe {
            (self.init)(
                s.as_ptr(),
                t.as_ptr(),
                idx.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
            )
        };
        if rc < 0 {
            bail!("cactus_init failed: {}", self.last_error_str());
        }
        Ok(())
    }

    pub fn set_audio_options(
        &self,
        language: Option<&str>,
        keywords: Option<&str>,
        word_timestamps: bool,
    ) -> Result<()> {
        let l = language.map(CString::new).transpose()?;
        let k = keywords.map(CString::new).transpose()?;
        unsafe {
            (self.set_audio)(
                l.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                k.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                if word_timestamps { 1 } else { 0 },
            );
        }
        Ok(())
    }

    pub fn complete(
        &self,
        prompt: &str,
        audio: Option<&[f32]>,
        max_new_tokens: usize,
        buf_size: usize,
    ) -> Result<String> {
        let p = CString::new(prompt)?;
        let mut buf = vec![0u8; buf_size.max(65536)];
        let (aptr, alen) = match audio {
            Some(a) => (a.as_ptr(), a.len() as c_int),
            None => (std::ptr::null(), 0),
        };
        let rc = unsafe {
            (self.complete)(
                p.as_ptr(),
                aptr,
                alen,
                max_new_tokens as c_int,
                buf.as_mut_ptr() as *mut c_char,
                buf.len() as c_int,
            )
        };
        if rc < 0 {
            bail!("cactus_complete failed: {}", self.last_error_str());
        }
        let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Ok(String::from_utf8_lossy(&buf[..nul]).into_owned())
    }

    pub fn transcribe(
        &self,
        samples: &[f32],
        language: Option<&str>,
        keywords: Option<&str>,
        word_timestamps: bool,
    ) -> Result<String> {
        let l = language.map(CString::new).transpose()?;
        let k = keywords.map(CString::new).transpose()?;
        let cap = ((samples.len() / 16_000).max(16)) * 4096;
        let mut buf = vec![0u8; cap];
        let rc = unsafe {
            (self.transcribe)(
                samples.as_ptr(),
                samples.len() as c_int,
                l.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                k.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                if word_timestamps { 1 } else { 0 },
                buf.as_mut_ptr() as *mut c_char,
                buf.len() as c_int,
            )
        };
        if rc < 0 {
            bail!("cactus_transcribe failed: {}", self.last_error_str());
        }
        let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Ok(String::from_utf8_lossy(&buf[..nul]).into_owned())
    }

    pub fn stream_transcribe_process(
        &self,
        samples: &[f32],
        language: Option<&str>,
        keywords: Option<&str>,
    ) -> Result<String> {
        let l = language.map(CString::new).transpose()?;
        let k = keywords.map(CString::new).transpose()?;
        let cap = ((samples.len() / 16_000).max(16)) * 4096;
        let mut buf = vec![0u8; cap];
        let rc = unsafe {
            (self.stream_process)(
                samples.as_ptr(),
                samples.len() as c_int,
                l.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                k.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                buf.as_mut_ptr() as *mut c_char,
                buf.len() as c_int,
            )
        };
        if rc < 0 {
            bail!(
                "cactus_stream_transcribe_process failed: {}",
                self.last_error_str()
            );
        }
        let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Ok(String::from_utf8_lossy(&buf[..nul]).into_owned())
    }

    pub fn stream_transcribe_stop(&self) -> Result<String> {
        let mut buf = vec![0u8; 1 << 18];
        let rc = unsafe { (self.stream_stop)(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int) };
        if rc < 0 {
            bail!(
                "cactus_stream_transcribe_stop failed: {}",
                self.last_error_str()
            );
        }
        let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Ok(String::from_utf8_lossy(&buf[..nul]).into_owned())
    }

    pub fn describe_rgb(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        options_json: &str,
        language: Option<&str>,
        keywords: Option<&str>,
    ) -> Result<String> {
        if rgb.len() != width * height * 3 {
            bail!(
                "RGB buffer length {} does not match {}x{}x3",
                rgb.len(),
                width,
                height
            );
        }
        let opts = CString::new(options_json)?;
        let l = language.map(CString::new).transpose()?;
        let k = keywords.map(CString::new).transpose()?;
        let mut buf = vec![0u8; 16 * 1024 * 1024];
        let rc = unsafe {
            (self.describe)(
                rgb.as_ptr(),
                width as c_int,
                height as c_int,
                opts.as_ptr(),
                l.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                k.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                buf.as_mut_ptr() as *mut c_char,
                buf.len() as c_int,
            )
        };
        if rc < 0 {
            bail!("cactus_describe failed: {}", self.last_error_str());
        }
        let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Ok(String::from_utf8_lossy(&buf[..nul]).into_owned())
    }

    pub fn embed(&self, text: Option<&str>, audio: Option<&[f32]>) -> Result<Vec<f32>> {
        let t = text.map(CString::new).transpose()?;
        let tptr = t.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
        let (aptr, alen) = match audio {
            Some(a) => (a.as_ptr(), a.len() as c_int),
            None => (std::ptr::null(), 0),
        };
        let n = unsafe { (self.embed)(tptr, aptr, alen, std::ptr::null_mut(), 0) };
        if n < 0 {
            bail!("cactus_embed failed: {}", self.last_error_str());
        }
        let mut out = vec![0f32; n as usize];
        let got = unsafe { (self.embed)(tptr, aptr, alen, out.as_mut_ptr(), n) };
        if got != n {
            bail!("cactus_embed size mismatch: {}", self.last_error_str());
        }
        Ok(out)
    }

    pub fn render(&self, system: &str, tools_json: &str, calls_json: &str) -> Result<String> {
        let s = CString::new(system)?;
        let t = CString::new(tools_json)?;
        let c = CString::new(calls_json)?;
        let mut cap = 65536usize;
        loop {
            let mut buf = vec![0u8; cap];
            let rc = unsafe {
                (self.render)(
                    s.as_ptr(),
                    t.as_ptr(),
                    c.as_ptr(),
                    buf.as_mut_ptr() as *mut c_char,
                    buf.len() as c_int,
                )
            };
            if rc >= 0 {
                let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                return Ok(String::from_utf8_lossy(&buf[..nul]).into_owned());
            }
            let err = self.last_error_str();
            if let Some(bytes) = err
                .split_whitespace()
                .find_map(|w| w.parse::<usize>().ok())
                .filter(|_| err.contains("bytes needed"))
            {
                cap = bytes + 64;
            } else {
                bail!("cactus_render failed: {err}");
            }
        }
    }
}
