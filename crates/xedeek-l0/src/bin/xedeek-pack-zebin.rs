//! CLI exporter building a standalone SHA-256 verified `.zebin_pack` (`XZBP` v1)
//! bundle from compiled CMake `.o` kernel objects.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use xedeek_l0::{ZebinPack, DEFAULT_DEVICE_ARCH, DEFAULT_PACK_FILENAME};

fn print_usage() {
    eprintln!(
        "Usage: xedeek-pack-zebin --kernels-dir <dir> [--out <pack_path>] [--arch <arch>]\n\
         Defaults:\n  --out   kernels/{DEFAULT_PACK_FILENAME}\n  --arch  {DEFAULT_DEVICE_ARCH}"
    );
}

fn parse_args() -> Result<(PathBuf, PathBuf, String), Option<String>> {
    let mut kernels_dir: Option<PathBuf> = None;
    let mut out_path = PathBuf::from("kernels").join(DEFAULT_PACK_FILENAME);
    let mut arch = DEFAULT_DEVICE_ARCH.to_owned();
    let mut positional = Vec::new();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Err(None);
            }
            "--kernels-dir" | "-i" => {
                let val = args
                    .next()
                    .ok_or_else(|| Some(format!("missing value for {arg}")))?;
                kernels_dir = Some(PathBuf::from(val));
            }
            "--out" | "-o" => {
                let val = args
                    .next()
                    .ok_or_else(|| Some(format!("missing value for {arg}")))?;
                out_path = PathBuf::from(val);
            }
            "--arch" => {
                arch = args
                    .next()
                    .ok_or_else(|| Some("missing value for --arch".to_owned()))?;
            }
            other if other.starts_with('-') => {
                return Err(Some(format!("unknown flag `{other}`")));
            }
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

    Ok((kernels_dir, out_path, arch))
}

#[expect(
    clippy::print_stdout,
    reason = "CLI binary prints packing summary to stdout"
)]
fn main() -> ExitCode {
    let (kernels_dir, out_path, arch) = match parse_args() {
        Ok(cfg) => cfg,
        Err(None) => return ExitCode::SUCCESS,
        Err(Some(err)) => {
            eprintln!("error: {err}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };

    let t0 = Instant::now();
    let pack = match ZebinPack::from_kernels_dir(&kernels_dir, &arch) {
        Ok(p) => p,
        Err(err) => {
            eprintln!(
                "error: failed to extract .zebin bundles from `{}`: {err}",
                kernels_dir.display()
            );
            return ExitCode::FAILURE;
        }
    };

    let written_bytes = match pack.write_to_file(&out_path) {
        Ok(n) => n,
        Err(err) => {
            eprintln!("error: failed to write `{}`: {err}", out_path.display());
            return ExitCode::FAILURE;
        }
    };

    let verified = match ZebinPack::from_file(&out_path) {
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
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "packed {} units ({} blobs, {} kernels, arch={}) -> {} ({} bytes / {:.2} MiB, sha256={}) in {:.1} ms",
        verified.unit_count(),
        verified.total_blob_count(),
        verified.total_kernel_count(),
        verified.device_arch(),
        out_path.display(),
        written_bytes,
        written_bytes as f64 / (1024.0 * 1024.0),
        sha_hex,
        elapsed_ms
    );
    ExitCode::SUCCESS
}
