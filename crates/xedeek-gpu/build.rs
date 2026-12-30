//! Offline compile-time `EXPECTED_KERNEL_ABI_SHA256` generator for `xedeek-gpu`.
//!
//! Hashes `src/kernels/pod_abi.toml`, sorted `src/kernels/*.{cpp,hpp}`, and the canonical
//! `(id, file_name)` pairs declared in `define_kernel_units!` (`src/pack/unit.rs`) without
//! invoking `icpx` or touching the GPU.

#![forbid(unsafe_code)]

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

const ABI_DOMAIN_TAG: &[u8] = b"xedeek-kernel-abi-v1\0";

fn main() {
    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));
    let kernels_dir = manifest_dir.join("../../src/kernels");
    let unit_rs_path = manifest_dir.join("src/pack/unit.rs");
    let pod_abi_path = kernels_dir.join("pod_abi.toml");

    println!("cargo:rerun-if-changed=../../src/kernels");
    println!("cargo:rerun-if-changed=../../src/kernels/pod_abi.toml");
    println!("cargo:rerun-if-changed=src/pack/unit.rs");

    let mut hasher = Sha256::new();
    hasher.update(ABI_DOMAIN_TAG);

    hash_named_file(&mut hasher, "pod_abi.toml", &pod_abi_path);

    let mut kernel_files = collect_kernel_sources(&kernels_dir);
    kernel_files.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(
        !kernel_files.is_empty(),
        "no .cpp/.hpp kernel sources found in {}",
        kernels_dir.display()
    );
    for (name, path) in &kernel_files {
        println!("cargo:rerun-if-changed=../../src/kernels/{name}");
        hash_named_file(&mut hasher, name, path);
    }

    let unit_src = fs::read_to_string(&unit_rs_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", unit_rs_path.display()));
    let units = parse_kernel_units(&unit_src);
    assert!(
        !units.is_empty(),
        "failed to parse define_kernel_units! entries from {}",
        unit_rs_path.display()
    );
    hasher.update(b"kernel-units\0");
    let unit_count = u32::try_from(units.len()).expect("kernel unit count fits in u32");
    hasher.update(unit_count.to_le_bytes());
    for (idx, (id, file_name)) in units.iter().enumerate() {
        let expected_id = u32::try_from(idx).expect("unit index fits in u32");
        assert_eq!(
            *id, expected_id,
            "define_kernel_units! IDs must be contiguous 0..N (expected {expected_id}, got {id} for {file_name})"
        );
        hasher.update(id.to_le_bytes());
        hasher.update(file_name.as_bytes());
        hasher.update([0u8]);
    }

    let digest: [u8; 32] = hasher.finalize().into();
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(hex, "{b:02x}");
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let generated = format!(
        "/// Compile-time SHA-256 fingerprint of `src/kernels/pod_abi.toml`, sorted\n\
         /// `src/kernels/*.{{cpp,hpp}}`, and the canonical `KernelUnit` `(id, file_name)` manifest.\n\
         pub const EXPECTED_KERNEL_ABI_SHA256: [u8; 32] = {digest:?};\n\n\
         /// Lowercase hexadecimal representation of [`EXPECTED_KERNEL_ABI_SHA256`].\n\
         pub const EXPECTED_KERNEL_ABI_SHA256_HEX: &str = \"{hex}\";\n"
    );
    fs::write(out_dir.join("kernel_abi_sha256.rs"), generated)
        .expect("write $OUT_DIR/kernel_abi_sha256.rs");
}

fn hash_named_file(hasher: &mut Sha256, name: &str, path: &Path) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    hasher.update(name.as_bytes());
    hasher.update([0u8]);
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(&bytes);
}

fn collect_kernel_sources(kernels_dir: &Path) -> Vec<(String, PathBuf)> {
    let entries = fs::read_dir(kernels_dir)
        .unwrap_or_else(|e| panic!("failed to read directory {}: {e}", kernels_dir.display()));
    let mut out = Vec::new();
    for entry in entries {
        let entry = entry.expect("read dir entry");
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_kernel_src = matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("cpp" | "hpp")
        );
        if is_kernel_src {
            let name = entry
                .file_name()
                .into_string()
                .expect("kernel filename must be valid UTF-8");
            out.push((name, path));
        }
    }
    out
}

/// Parse canonical `(id, file_name)` entries from `define_kernel_units! { ... }`.
fn parse_kernel_units(source: &str) -> Vec<(u32, String)> {
    let marker = "define_kernel_units! {";
    let start = source
        .find(marker)
        .expect("define_kernel_units! invocation not found in src/pack/unit.rs")
        + marker.len();
    let rest = &source[start..];
    let end = rest
        .find("\n}")
        .expect("closing brace of define_kernel_units! not found");
    let block = &rest[..end];

    let mut units = Vec::new();
    for raw_line in block.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let Some((lhs, rhs)) = line.split_once("=>") else {
            panic!("unexpected non-mapping line in define_kernel_units!: `{line}`");
        };
        let Some((_, id_str)) = lhs.split_once('=') else {
            panic!("missing `= <id>` in define_kernel_units! line: `{line}`");
        };
        let id: u32 = id_str
            .trim()
            .parse()
            .unwrap_or_else(|e| panic!("invalid unit id `{id_str}`: {e}"));
        let rhs_clean = rhs.trim().trim_end_matches(',').trim();
        let file_name = rhs_clean
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or_else(|| panic!("expected quoted filename in `{line}`"));
        assert!(!file_name.is_empty(), "empty kernel unit filename");
        units.push((id, file_name.to_owned()));
    }
    units
}
