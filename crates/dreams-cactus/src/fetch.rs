//! Pure-Rust cross-platform Cactus engine & weight bootstrapper (`dreams cactus fetch`).

use crate::ffi::default_lib_filename;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;
use std::process::Command;

const ENGINE_REV: &str = "7a7cdaecce37d83bea9060a1b8be81daba02c00c";

const WEIGHTS: [(&str, &str, &str); 3] = [
    (
        "whistle.cact",
        "https://huggingface.co/Cactus-Compute/whistle/resolve/88cb00eeb8928ddbcd410b491584f938ba030b07/whistle.cact",
        "b6e02f048568ac5d01a2042556c658061e699acbc0aa2a1439f52f3d461dffeb",
    ),
    (
        "mirage.cact",
        "https://huggingface.co/Cactus-Compute/mirage/resolve/76c1e9e53381aca8fc3843c636216c96ff220122/mirage.cact",
        "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237",
    ),
    (
        "needle3.cact",
        "https://huggingface.co/Cactus-Compute/needle3/resolve/d6c7d6a2e9655505e0f8e23339356dd1705900eb/needle3.cact",
        "c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38",
    ),
];

pub fn platform_wheel_tag() -> Result<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => Ok("win_amd64"),
        ("windows", "aarch64") => Ok("win_arm64"),
        ("macos", "aarch64") => Ok("macosx_11_0_arm64"),
        ("macos", "x86_64") => Ok("macosx_11_0_x86_64"),
        ("linux", "x86_64") => Ok("manylinux2014_x86_64"),
        ("linux", "aarch64") => Ok("manylinux2014_aarch64"),
        (os, arch) => bail!("no prebuilt Cactus runtime wheel for {os}/{arch}"),
    }
}

fn sha256_file(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path)?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Ok(format!("{:x}", h.finalize()))
}

fn curl_download(url: &str, dest: &Path) -> Result<()> {
    let tmp = dest.with_extension("part");
    let status = Command::new(if cfg!(windows) { "curl.exe" } else { "curl" })
        .args(["-fsSL", url, "-o"])
        .arg(&tmp)
        .status()
        .with_context(|| format!("running curl for {url}"))?;
    if !status.success() {
        let _ = std::fs::remove_file(&tmp);
        bail!("curl failed with {status} for {url}");
    }
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

/// Download missing Cactus shared library (for this OS/arch) and `.cact` weights into `dest_dir`.
pub fn fetch_all(dest_dir: &Path) -> Result<Value> {
    std::fs::create_dir_all(dest_dir)?;
    let lib_name = default_lib_filename();
    let lib_path = dest_dir.join(lib_name);
    let mut fetched = Vec::new();
    let mut skipped = Vec::new();

    if lib_path.is_file() {
        skipped.push(lib_name.to_string());
    } else {
        let tag = platform_wheel_tag()?;
        let whl_url = format!(
            "https://huggingface.co/Cactus-Compute/cactus/resolve/{ENGINE_REV}/releases/4.2.2/python/cactus_runtime-4.2.2-py3-none-{tag}.whl"
        );
        let whl_path = dest_dir.join("cactus_runtime.whl");
        curl_download(&whl_url, &whl_path)?;
        let file = std::fs::File::open(&whl_path)?;
        let mut archive = zip::ZipArchive::new(file)?;
        let mut extracted = false;
        for i in 0..archive.len() {
            let mut entry = archive.by_index(i)?;
            let name = entry.name().to_string();
            if name.ends_with(lib_name) {
                let mut buf = Vec::new();
                entry.read_to_end(&mut buf)?;
                std::fs::write(&lib_path, &buf)?;
                extracted = true;
                break;
            }
        }
        let _ = std::fs::remove_file(&whl_path);
        if !extracted {
            bail!("could not locate {lib_name} inside wheel {whl_url}");
        }
        fetched.push(lib_name.to_string());
    }

    for (fname, url, expected_sha) in WEIGHTS {
        let target = dest_dir.join(fname);
        if target.is_file() && sha256_file(&target).ok().as_deref() == Some(expected_sha) {
            skipped.push(fname.to_string());
            continue;
        }
        curl_download(url, &target)?;
        let got = sha256_file(&target)?;
        if got != expected_sha {
            bail!("{fname} SHA-256 mismatch: expected {expected_sha}, got {got}");
        }
        fetched.push(fname.to_string());
    }

    Ok(json!({
        "dest_dir": dest_dir.display().to_string(),
        "fetched": fetched,
        "already_present": skipped,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_platform_wheel_tag() {
        assert!(platform_wheel_tag().is_ok());
    }
}
