//! Offline CLI tool for packing (`XZBP` v2), embedding (`XZFB` v1 post-link ELF trailer),
//! inspecting, and verifying XeDeek GPU kernel bundles.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use xedeek_gpu::{
    embed_packs, has_embedded_trailer, inspect_trailer, verify_trailer, KernelPack,
    PackCompression, SpirvPack, ZebinPack, DEFAULT_DEVICE_ARCH, DEFAULT_PACK_FILENAME,
    EXPECTED_KERNEL_ABI_SHA256, EXPECTED_KERNEL_ABI_SHA256_HEX, SPIRV_DEVICE_ARCH,
};

enum Command {
    Pack {
        kernels_dir: PathBuf,
        out_path: PathBuf,
        arch: String,
        compression: PackCompression,
    },
    Embed {
        binary: PathBuf,
        out_path: PathBuf,
        packs: Vec<PathBuf>,
        replace: bool,
    },
    Inspect {
        path: PathBuf,
    },
    Verify {
        path: PathBuf,
    },
}

fn print_usage() {
    eprintln!(
        "Usage:\n\
         \x20 xedeek-pack-zebin [pack] --kernels-dir <dir> [--out <pack_path>] [--arch <arch>] [--no-compress]\n\
         \x20 xedeek-pack-zebin embed --binary <elf> [--out <elf>] --pack <pack_path>... [--replace]\n\
         \x20 xedeek-pack-zebin inspect <path>\n\
         \x20 xedeek-pack-zebin verify <path>\n\
         Defaults:\n  --out   kernels/{DEFAULT_PACK_FILENAME}\n  --arch  {DEFAULT_DEVICE_ARCH}"
    );
}

fn next_flag_val(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<String, Option<String>> {
    args.next()
        .ok_or_else(|| Some(format!("missing value for {flag}")))
}

fn parse_pack_args(args: impl Iterator<Item = String>) -> Result<Command, Option<String>> {
    let mut kernels_dir: Option<PathBuf> = None;
    let mut out_path = PathBuf::from("kernels").join(DEFAULT_PACK_FILENAME);
    let mut arch = DEFAULT_DEVICE_ARCH.to_owned();
    let mut compression = PackCompression::Zstd;
    let mut positional = Vec::new();

    let mut it = args;
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Err(None);
            }
            "--kernels-dir" | "-i" => {
                kernels_dir = Some(PathBuf::from(next_flag_val(&mut it, &arg)?));
            }
            "--out" | "-o" => out_path = PathBuf::from(next_flag_val(&mut it, &arg)?),
            "--arch" => arch = next_flag_val(&mut it, "--arch")?,
            "--no-compress" => compression = PackCompression::None,
            other if other.starts_with('-') => return Err(Some(format!("unknown flag `{other}`"))),
            other => positional.push(PathBuf::from(other)),
        }
    }
    if let Some(dir) = positional.first() {
        kernels_dir = Some(dir.clone());
    }
    if let Some(out) = positional.get(1) {
        out_path.clone_from(out);
    }
    if positional.len() > 2 {
        return Err(Some(
            "expected at most 2 positional arguments (<kernels_dir> <out_path>)".into(),
        ));
    }
    let kernels_dir = kernels_dir.ok_or_else(|| {
        Some("missing required --kernels-dir <dir> (or positional <kernels_dir>)".to_owned())
    })?;
    Ok(Command::Pack {
        kernels_dir,
        out_path,
        arch,
        compression,
    })
}

fn parse_embed_args(mut it: impl Iterator<Item = String>) -> Result<Command, Option<String>> {
    let mut binary: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut packs = Vec::new();
    let mut replace = false;

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Err(None);
            }
            "--binary" | "-b" => binary = Some(PathBuf::from(next_flag_val(&mut it, &arg)?)),
            "--out" | "-o" => out_path = Some(PathBuf::from(next_flag_val(&mut it, &arg)?)),
            "--pack" | "-p" => packs.push(PathBuf::from(next_flag_val(&mut it, &arg)?)),
            "--replace" => replace = true,
            other => return Err(Some(format!("unknown embed argument `{other}`"))),
        }
    }
    let binary = binary.ok_or_else(|| Some("embed requires --binary <elf>".to_owned()))?;
    if packs.is_empty() {
        return Err(Some("embed requires at least one --pack <path>".to_owned()));
    }
    let out_path = out_path.unwrap_or_else(|| binary.clone());
    Ok(Command::Embed {
        binary,
        out_path,
        packs,
        replace,
    })
}

fn parse_single_path_arg(
    cmd: &str,
    mut it: impl Iterator<Item = String>,
) -> Result<PathBuf, Option<String>> {
    let Some(arg) = it.next() else {
        return Err(Some(format!("{cmd} requires <path>")));
    };
    if matches!(arg.as_str(), "-h" | "--help") {
        print_usage();
        return Err(None);
    }
    if it.next().is_some() {
        return Err(Some(format!("{cmd} accepts a single <path> argument")));
    }
    Ok(PathBuf::from(arg))
}

fn parse_args() -> Result<Command, Option<String>> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let Some(first) = raw.first().map(String::as_str) else {
        print_usage();
        return Err(Some("missing arguments".into()));
    };
    match first {
        "-h" | "--help" => {
            print_usage();
            Err(None)
        }
        "pack" => parse_pack_args(raw.into_iter().skip(1)),
        "embed" => parse_embed_args(raw.into_iter().skip(1)),
        "inspect" => Ok(Command::Inspect {
            path: parse_single_path_arg("inspect", raw.into_iter().skip(1))?,
        }),
        "verify" => Ok(Command::Verify {
            path: parse_single_path_arg("verify", raw.into_iter().skip(1))?,
        }),
        _ => parse_pack_args(raw.into_iter()),
    }
}

#[expect(
    clippy::print_stdout,
    reason = "CLI binary prints packing and verification summaries to stdout"
)]
fn run_pack(
    kernels_dir: &std::path::Path,
    out_path: &std::path::Path,
    arch: &str,
    compression: PackCompression,
) -> ExitCode {
    let t0 = Instant::now();
    if arch == SPIRV_DEVICE_ARCH {
        let pack = match SpirvPack::from_kernels_dir(kernels_dir) {
            Ok(p) => p,
            Err(err) => {
                eprintln!(
                    "error: failed to extract SPIR-V bundles from `{}`: {err}",
                    kernels_dir.display()
                );
                return ExitCode::FAILURE;
            }
        };
        let written_bytes = match pack.write_to_file_with_compression(out_path, compression) {
            Ok(n) => n,
            Err(err) => {
                eprintln!("error: failed to write `{}`: {err}", out_path.display());
                return ExitCode::FAILURE;
            }
        };
        let verified = match SpirvPack::from_file(out_path) {
            Ok(p) => p,
            Err(err) => {
                eprintln!(
                    "error: SPIR-V pack verification failed for `{}`: {err}",
                    out_path.display()
                );
                return ExitCode::FAILURE;
            }
        };
        let sha_hex = xedeek_core::hex_encode(verified.payload_sha256());
        let abi_hex = xedeek_core::hex_encode(&verified.abi_sha256()[..8]);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "packed {} units ({} blobs: {} esimd + {} sycl, arch={}, kind=spirv-il, codec={}, raw={} B) -> {} ({} bytes / {:.2} MiB, abi={abi_hex}, sha256={sha_hex}) in {:.1} ms",
            verified.unit_count(),
            verified.total_blob_count(),
            verified.esimd_blob_count(),
            verified.sycl_blob_count(),
            verified.device_arch(),
            verified.compression().as_str(),
            verified.uncompressed_len(),
            out_path.display(),
            written_bytes,
            written_bytes as f64 / (1024.0 * 1024.0),
            elapsed_ms
        );
        return ExitCode::SUCCESS;
    }

    let pack = match ZebinPack::from_kernels_dir(kernels_dir, arch) {
        Ok(p) => p,
        Err(err) => {
            eprintln!(
                "error: failed to extract .zebin bundles from `{}`: {err}",
                kernels_dir.display()
            );
            return ExitCode::FAILURE;
        }
    };
    let written_bytes = match pack.write_to_file_with_compression(out_path, compression) {
        Ok(n) => n,
        Err(err) => {
            eprintln!("error: failed to write `{}`: {err}", out_path.display());
            return ExitCode::FAILURE;
        }
    };
    let verified = match ZebinPack::from_file(out_path) {
        Ok(p) => p,
        Err(err) => {
            eprintln!(
                "error: pack verification failed for `{}`: {err}",
                out_path.display()
            );
            return ExitCode::FAILURE;
        }
    };
    let sha_hex = xedeek_core::hex_encode(verified.payload_sha256());
    let abi_hex = xedeek_core::hex_encode(&verified.abi_sha256()[..8]);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "packed {} units ({} blobs, {} kernels, arch={}, codec={}, raw={} B) -> {} ({} bytes / {:.2} MiB, abi={abi_hex}, sha256={sha_hex}) in {:.1} ms",
        verified.unit_count(),
        verified.total_blob_count(),
        verified.total_kernel_count(),
        verified.device_arch(),
        verified.compression().as_str(),
        verified.uncompressed_len(),
        out_path.display(),
        written_bytes,
        written_bytes as f64 / (1024.0 * 1024.0),
        elapsed_ms
    );
    ExitCode::SUCCESS
}

#[expect(
    clippy::print_stdout,
    reason = "CLI binary prints embedding summary to stdout"
)]
fn run_embed(
    binary: &std::path::Path,
    out_path: &std::path::Path,
    packs: &[PathBuf],
    replace: bool,
) -> ExitCode {
    let t0 = Instant::now();
    let report = match embed_packs(binary, out_path, packs, replace) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("error: embed failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let arches: Vec<String> = report
        .entries
        .iter()
        .map(|e| format!("{}:{}", e.device_arch, e.slice_kind.as_str()))
        .collect();
    let abi_hex = xedeek_core::hex_encode(&report.abi_sha256[..8]);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "embedded {} slice(s) [{}] into {} (base_elf={} B -> total={} B / {:.2} MiB, abi={abi_hex}) in {:.1} ms",
        report.entries.len(),
        arches.join(", "),
        out_path.display(),
        report.base_elf_len,
        report.total_len,
        report.total_len as f64 / (1024.0 * 1024.0),
        elapsed_ms
    );
    ExitCode::SUCCESS
}

#[expect(
    clippy::print_stdout,
    reason = "CLI binary prints inspection output to stdout"
)]
fn run_inspect(path: &std::path::Path) -> ExitCode {
    match inspect_trailer(path) {
        Ok(Some(trailer)) => {
            let abi_hex = xedeek_core::hex_encode(&trailer.abi_sha256);
            let abi_status = if trailer.abi_sha256 == EXPECTED_KERNEL_ABI_SHA256 {
                "match"
            } else {
                "MISMATCH"
            };
            println!(
                "XZFB v{} path={} trailer_start={} toc_offset={} entries={} abi_sha256={} ({abi_status}, expected={})",
                trailer.version,
                path.display(),
                trailer.trailer_start,
                trailer.toc_offset,
                trailer.entries.len(),
                abi_hex,
                EXPECTED_KERNEL_ABI_SHA256_HEX
            );
            for entry in &trailer.entries {
                println!(
                    "  - arch={} kind={} offset={} len={} sha256={}",
                    entry.device_arch,
                    entry.slice_kind.as_str(),
                    entry.slice_offset,
                    entry.slice_len,
                    xedeek_core::hex_encode(&entry.slice_sha256)
                );
            }
            return ExitCode::SUCCESS;
        }
        Ok(None) => {}
        Err(err) => {
            eprintln!("error: corrupt XZFB trailer in `{}`: {err}", path.display());
            return ExitCode::FAILURE;
        }
    }

    match ZebinPack::inspect_file(path) {
        Ok(hdr) => {
            let abi_hex = xedeek_core::hex_encode(&hdr.abi_sha256);
            let abi_status = if hdr.abi_sha256 == EXPECTED_KERNEL_ABI_SHA256 {
                "match"
            } else {
                "MISMATCH"
            };
            println!(
                "XZBP v{} path={} arch={} units={} codec={} kind={} raw={} B wire={} B abi_sha256={} ({abi_status}) payload_sha256={}",
                hdr.version,
                path.display(),
                hdr.device_arch,
                hdr.unit_count,
                hdr.compression.as_str(),
                hdr.payload_kind.as_str(),
                hdr.uncompressed_len,
                hdr.wire_payload_len,
                abi_hex,
                xedeek_core::hex_encode(&hdr.payload_sha256)
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: failed to inspect `{}`: {err}", path.display());
            ExitCode::FAILURE
        }
    }
}

#[expect(
    clippy::print_stdout,
    reason = "CLI binary prints verification output to stdout"
)]
fn run_verify(path: &std::path::Path) -> ExitCode {
    if has_embedded_trailer(path) {
        return match verify_trailer(path) {
            Ok(trailer) => {
                println!(
                    "OK: XZFB v{} `{}` verified ({} slice(s), abi={})",
                    trailer.version,
                    path.display(),
                    trailer.entries.len(),
                    xedeek_core::hex_encode(&trailer.abi_sha256[..8])
                );
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("FAIL: `{}`: {err}", path.display());
                ExitCode::FAILURE
            }
        };
    }

    match KernelPack::from_file(path) {
        Ok(KernelPack::Aot(pack)) => {
            println!(
                "OK: XZBP v{} `{}` verified (arch={}, kind=aot-zebin, units={}, blobs={}, kernels={}, codec={}, abi={})",
                pack.version(),
                path.display(),
                pack.device_arch(),
                pack.unit_count(),
                pack.total_blob_count(),
                pack.total_kernel_count(),
                pack.compression().as_str(),
                xedeek_core::hex_encode(&pack.abi_sha256()[..8])
            );
            ExitCode::SUCCESS
        }
        Ok(KernelPack::Spirv(pack)) => {
            println!(
                "OK: XZBP v{} `{}` verified (arch={}, kind=spirv-il, units={}, blobs={} [{} esimd, {} sycl], codec={}, abi={})",
                pack.version(),
                path.display(),
                pack.device_arch(),
                pack.unit_count(),
                pack.total_blob_count(),
                pack.esimd_blob_count(),
                pack.sycl_blob_count(),
                pack.compression().as_str(),
                xedeek_core::hex_encode(&pack.abi_sha256()[..8])
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("FAIL: `{}`: {err}", path.display());
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    match parse_args() {
        Ok(Command::Pack {
            kernels_dir,
            out_path,
            arch,
            compression,
        }) => run_pack(&kernels_dir, &out_path, &arch, compression),
        Ok(Command::Embed {
            binary,
            out_path,
            packs,
            replace,
        }) => run_embed(&binary, &out_path, &packs, replace),
        Ok(Command::Inspect { path }) => run_inspect(&path),
        Ok(Command::Verify { path }) => run_verify(&path),
        Err(None) => ExitCode::SUCCESS,
        Err(Some(err)) => {
            eprintln!("error: {err}");
            print_usage();
            ExitCode::FAILURE
        }
    }
}
