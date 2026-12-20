//! Every disk write goes through here: UTF-8, atomic (temp file + rename), so a crash or Ctrl-C mid-save can never leave a
//! half-written checkpoint. On Windows the rename is retried briefly (an antivirus scan can hold the destination open).

use anyhow::{Context, Result};
use serde_json::Value;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_beside(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".into());
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = format!(".tmp_{}_{}_{}", std::process::id(), n, name);
    match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d.join(tmp),
        _ => PathBuf::from(tmp),
    }
}

pub fn write_bytes(path: &Path, data: &[u8]) -> Result<()> {
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
    }
    let tmp = tmp_beside(path);
    {
        let mut f =
            fs::File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        f.write_all(data)?;
        f.sync_all()?;
    }
    let tries = if cfg!(windows) { 8 } else { 1 };
    let mut last = None;
    for k in 0..tries {
        match fs::rename(&tmp, path) {
            Ok(()) => return Ok(()),
            Err(e) => {
                last = Some(e);
                if k + 1 < tries {
                    std::thread::sleep(Duration::from_millis(50 * (k as u64 + 1)));
                }
            }
        }
    }
    let _ = fs::remove_file(&tmp);
    let err = match last {
        Some(e) => anyhow::Error::from(e),
        None => anyhow::anyhow!("rename failed"),
    };
    Err(err.context(format!("replacing {}", path.display())))
}

pub fn write_text(path: &Path, text: &str) -> Result<()> {
    write_bytes(path, text.as_bytes())
}

pub fn read_text(path: &Path) -> Result<String> {
    let raw = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(String::from_utf8_lossy(&raw).into_owned())
}

pub fn write_json(path: &Path, v: &Value, pretty: bool) -> Result<()> {
    let s = if pretty {
        serde_json::to_string_pretty(v)?
    } else {
        serde_json::to_string(v)?
    };
    write_text(path, &s)
}

pub fn read_json(path: &Path) -> Result<Value> {
    let s = read_text(path)?;
    serde_json::from_str(&s).with_context(|| format!("parsing {}", path.display()))
}

/// Append one JSON line (used for logs and run records).
pub fn append_jsonl(path: &Path, v: &Value) -> Result<()> {
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            fs::create_dir_all(dir)?;
        }
    }
    let mut f = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let mut line = serde_json::to_string(v)?;
    line.push('\n');
    f.write_all(line.as_bytes())?;
    Ok(())
}
