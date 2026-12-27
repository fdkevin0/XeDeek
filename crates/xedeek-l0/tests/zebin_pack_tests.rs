//! Offline roundtrip/tamper/fat-binary unit tests and live A770 verification for `.zebin_pack`
//! (`XZBP` v2) and post-link `XZFB` ELF trailers.

mod common;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use half::f16;
use sha2::{Digest, Sha256};
use xedeek_l0::spirv_cache::derived_cache_path_in_dir;
use xedeek_l0::zebin_pack::{resolve_pack_path, resolve_pack_path_for_arch};
use xedeek_l0::{
    embed_packs, has_embedded_trailer, inspect_trailer, parse_ze_info_from_zebin,
    read_embedded_kernel_pack, read_embedded_pack, verify_trailer, DeviceArena,
    GpuBackendSelection, HotKernel, KernelCatalog, KernelLoadOrigin, KernelPack, KernelUnit,
    L0Context, L0Error, L0Runtime, PackCompression, PackPayloadKind, PinnedHostPool, SpirvBlob,
    SpirvBundle, SpirvPack, SpirvPackEntry, ZeExecutionEnv, ZeInfo, ZeKernelInfo, ZePayloadArg,
    ZebinBlob, ZebinBundle, ZebinPack, ZebinPackEntry, BMG_G21_DEVICE_ARCH, BMG_G21_PACK_FILENAME,
    DEFAULT_DEVICE_ARCH, DEFAULT_PACK_FILENAME, EXPECTED_KERNEL_ABI_SHA256,
    EXPECTED_KERNEL_ABI_SHA256_HEX, FAT_BINARY_FOOTER_LEN, FAT_BINARY_VERSION,
    MAX_UNCOMPRESSED_PAYLOAD_LEN, SPIRV_CAPABILITY_VECTOR_COMPUTE_INTEL, SPIRV_DEVICE_ARCH,
    SPIRV_MAGIC, SPIRV_OP_CAPABILITY, SPIRV_PACK_FILENAME, ZEBIN_PACK_HEADER_LEN, ZEBIN_PACK_MAGIC,
    ZEBIN_PACK_VERSION,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("xedeek_l0_{prefix}_{}_{id}", std::process::id()));
        std::fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct ArgSpec<'a>(
    &'a str,
    u32,
    u32,
    Option<u32>,
    u32,
    bool,
    Option<&'a str>,
    Option<&'a str>,
);

fn synthetic_elf_entry(
    unit: KernelUnit,
    tag: &[u8],
    name: &str,
    env: [u32; 4],
    args: &[ArgSpec<'_>],
) -> ZebinPackEntry {
    let mut bytes = b"\x7fELF\x02\x01\x01\x00".to_vec();
    bytes.extend_from_slice(tag);
    let payload_arguments = args
        .iter()
        .map(|a| ZePayloadArg {
            arg_type: a.0.into(),
            offset: a.1,
            size: a.2,
            arg_index: a.3,
            source_offset: a.4,
            is_ptr: a.5,
            addrspace: a.6.map(str::to_owned),
            access_type: a.7.map(str::to_owned),
            ..ZePayloadArg::default()
        })
        .collect();
    ZebinPackEntry {
        unit,
        bundle: ZebinBundle {
            blobs: vec![ZebinBlob {
                bytes,
                ze_info: ZeInfo {
                    version: "1.74".into(),
                    kernels: vec![ZeKernelInfo {
                        name: name.into(),
                        execution_env: ZeExecutionEnv {
                            barrier_count: env[0],
                            grf_count: env[1],
                            simd_size: env[2],
                            slm_size: env[3],
                            ..ZeExecutionEnv::default()
                        },
                        payload_arguments,
                        ..ZeKernelInfo::default()
                    }],
                },
            }],
        },
    }
}

fn synthetic_pack_for_arch(arch: &str, tag_suffix: &[u8]) -> ZebinPack {
    let mut dflash_tag = b"dflash-blob-".to_vec();
    dflash_tag.extend_from_slice(tag_suffix);
    let mut norms_tag = b"norms-blob-".to_vec();
    norms_tag.extend_from_slice(tag_suffix);
    // Pass unsorted units (Dflash2 before NormsRope) to verify canonical sorting.
    ZebinPack::new(
        arch,
        vec![
            synthetic_elf_entry(
                KernelUnit::Dflash2,
                &dflash_tag,
                "synthetic_dflash_kernel",
                [0, 256, 1, 0],
                &[ArgSpec(
                    "arg_bypointer",
                    8,
                    8,
                    Some(0),
                    0,
                    false,
                    Some("local"),
                    Some("readonly"),
                )],
            ),
            synthetic_elf_entry(
                KernelUnit::NormsRope,
                &norms_tag,
                "synthetic_esimd_kernel",
                [1, 128, 1, 2048],
                &[
                    ArgSpec("local_size", 0, 12, None, 0, false, None, None),
                    ArgSpec(
                        "arg_bypointer",
                        16,
                        8,
                        Some(0),
                        0,
                        true,
                        Some("global"),
                        Some("readwrite"),
                    ),
                    ArgSpec("arg_byvalue", 24, 8, Some(1), 8, true, None, None),
                ],
            ),
        ],
    )
    .expect("build synthetic pack")
}

fn synthetic_pack() -> ZebinPack {
    synthetic_pack_for_arch(DEFAULT_DEVICE_ARCH, b"acm")
}

fn synthetic_spirv_bytes(is_esimd: bool) -> Vec<u8> {
    let cap = if is_esimd {
        SPIRV_CAPABILITY_VECTOR_COMPUTE_INTEL
    } else {
        6 // Kernel
    };
    [
        SPIRV_MAGIC,
        0x0001_0500,
        0,
        8,
        0,
        (2u32 << 16) | u32::from(SPIRV_OP_CAPABILITY),
        cap,
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect()
}

fn synthetic_spirv_pack() -> SpirvPack {
    // Pass unsorted units (EmbedSample before NormsRope) to verify canonical sorting.
    SpirvPack::new(vec![
        SpirvPackEntry {
            unit: KernelUnit::EmbedSample,
            bundle: SpirvBundle {
                blobs: vec![
                    SpirvBlob {
                        bytes: synthetic_spirv_bytes(true),
                        is_esimd: true,
                    },
                    SpirvBlob {
                        bytes: synthetic_spirv_bytes(false),
                        is_esimd: false,
                    },
                ],
            },
        },
        SpirvPackEntry {
            unit: KernelUnit::NormsRope,
            bundle: SpirvBundle {
                blobs: vec![SpirvBlob {
                    bytes: synthetic_spirv_bytes(true),
                    is_esimd: true,
                }],
            },
        },
    ])
    .expect("build synthetic spirv pack")
}

fn write_synthetic_elf(path: &Path) -> Vec<u8> {
    let mut elf = vec![0u8; 256];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4..8].copy_from_slice(&[2, 1, 1, 0]);
    std::fs::write(path, &elf).expect("write synthetic ELF");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod synthetic ELF");
    }
    elf
}

fn mutate_and_reject_pack(valid: &[u8], mutate: impl FnOnce(&mut Vec<u8>)) -> L0Error {
    let mut buf = valid.to_vec();
    mutate(&mut buf);
    ZebinPack::from_bytes(&buf).unwrap_err()
}

fn copy_and_mutate_file(src: &Path, dst: &Path, mutate: impl FnOnce(&mut Vec<u8>)) {
    let mut bytes = std::fs::read(src).expect("read source file");
    mutate(&mut bytes);
    std::fs::write(dst, &bytes).expect("write mutated file");
}

#[cfg(unix)]
fn assert_executable_mode(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(path)
        .expect("metadata")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o755);
}

#[cfg(not(unix))]
fn assert_executable_mode(_path: &Path) {}

#[test]
fn roundtrip_xzbp_v2_uncompressed_and_zstd_preserves_units_and_abi() {
    assert_eq!(EXPECTED_KERNEL_ABI_SHA256_HEX.len(), 64);
    assert_eq!(
        xedeek_core::hex_encode(&EXPECTED_KERNEL_ABI_SHA256),
        EXPECTED_KERNEL_ABI_SHA256_HEX
    );

    let pack = synthetic_pack();
    let raw_bytes = pack.to_bytes().expect("serialize uncompressed");
    assert_eq!(raw_bytes, pack.to_bytes().expect("deterministic raw"));
    assert_eq!(&raw_bytes[0..4], &ZEBIN_PACK_MAGIC);

    let zstd_bytes = pack
        .to_bytes_with_compression(PackCompression::Zstd)
        .expect("serialize zstd");
    assert_eq!(
        zstd_bytes,
        pack.to_bytes_with_compression(PackCompression::Zstd)
            .expect("deterministic zstd")
    );

    let tmp = TempDirGuard::new("roundtrip_v2");
    let pack_path = tmp.0.join(DEFAULT_PACK_FILENAME);
    assert_eq!(
        pack.write_to_file_with_compression(&pack_path, PackCompression::Zstd)
            .expect("write zstd"),
        zstd_bytes.len()
    );

    let hdr = ZebinPack::inspect_file(&pack_path).expect("inspect_file");
    assert_eq!(hdr.version, ZEBIN_PACK_VERSION);
    assert_eq!(hdr.compression, PackCompression::Zstd);
    assert_eq!(hdr.payload_kind, PackPayloadKind::AotZebin);
    assert_eq!(hdr.abi_sha256, EXPECTED_KERNEL_ABI_SHA256);
    assert_eq!(
        hdr.wire_payload_len,
        zstd_bytes.len() - ZEBIN_PACK_HEADER_LEN
    );

    let decoded = ZebinPack::from_file(&pack_path).expect("from_file zstd");
    assert_eq!(decoded.version(), ZEBIN_PACK_VERSION);
    assert_eq!(decoded.device_arch(), DEFAULT_DEVICE_ARCH);
    assert_eq!(decoded.compression(), PackCompression::Zstd);
    assert_eq!(decoded.abi_sha256(), &EXPECTED_KERNEL_ABI_SHA256);
    assert_eq!(
        (
            decoded.total_blob_count(),
            decoded.total_kernel_count(),
            decoded.unit_count()
        ),
        (2, 2, 2)
    );

    let entries = decoded.into_entries();
    assert_eq!(
        (entries[0].unit, entries[1].unit),
        (KernelUnit::NormsRope, KernelUnit::Dflash2)
    );
    let norms_blob = &entries[0].bundle.blobs[0];
    assert_eq!(norms_blob.bytes, b"\x7fELF\x02\x01\x01\x00norms-blob-acm");
    let k0 = &norms_blob.ze_info.kernels[0];
    assert_eq!(k0.name, "synthetic_esimd_kernel");
    assert_eq!(
        (k0.execution_env.grf_count, k0.execution_env.slm_size),
        (128, 2048)
    );
    assert_eq!(k0.payload_arguments.len(), 3);
    assert_eq!(k0.payload_arguments[1].addrspace.as_deref(), Some("global"));
    assert!(k0.payload_arguments[2].is_ptr);
}

#[test]
fn xzbp_v2_rejects_abi_drift_payload_tamper_v1_and_zip_bomb() {
    let zstd_valid = synthetic_pack()
        .to_bytes_with_compression(PackCompression::Zstd)
        .expect("zstd serialize");

    // 1. ABI SHA-256 drift rejected by strict loader, readable via unverified_abi/inspect.
    let mut drifted = zstd_valid.clone();
    drifted[40] ^= 0x01;
    let abi_err = ZebinPack::from_bytes(&drifted).unwrap_err();
    assert!(
        abi_err.to_string().contains("ABI SHA-256"),
        "got: {abi_err}"
    );
    assert_eq!(
        ZebinPack::from_bytes_unverified_abi(&drifted)
            .expect("unverified_abi")
            .unit_count(),
        2
    );
    assert_ne!(
        ZebinPack::inspect_header(&drifted)
            .expect("inspect drifted")
            .abi_sha256,
        EXPECTED_KERNEL_ABI_SHA256
    );

    // 2. Payload SHA-256 tamper rejected BEFORE decompression.
    let e_tail = mutate_and_reject_pack(&zstd_valid, |b| {
        let last = b.len() - 1;
        b[last] ^= 0x01;
    });
    assert!(e_tail.to_string().contains("SHA-256"), "got: {e_tail}");
    let e_digest = mutate_and_reject_pack(&zstd_valid, |b| b[72] ^= 0x80);
    assert!(e_digest.to_string().contains("SHA-256"), "got: {e_digest}");

    // 3. v1 version, invalid magic, unknown payload_kind, reserved bytes, truncation rejected.
    let e_v1 = mutate_and_reject_pack(&zstd_valid, |b| {
        b[4..8].copy_from_slice(&1u32.to_le_bytes());
    });
    assert!(e_v1.to_string().contains("version 1"), "got: {e_v1}");
    let _ = mutate_and_reject_pack(&zstd_valid, |b| b[0] ^= 0x01);
    let _ = mutate_and_reject_pack(&zstd_valid, |b| b[29] = 99);
    let _ = mutate_and_reject_pack(&zstd_valid, |b| b[30] = 1);
    let _ = mutate_and_reject_pack(&zstd_valid, |b| b.truncate(b.len() - 3));
    let _ = mutate_and_reject_pack(&zstd_valid, |b| b.push(0xAA));

    // 4. Zip-bomb cap: header uncompressed_len > MAX_UNCOMPRESSED_PAYLOAD_LEN rejected.
    let too_big = (MAX_UNCOMPRESSED_PAYLOAD_LEN as u32) + 1;
    let e_cap = mutate_and_reject_pack(&zstd_valid, |b| {
        b[32..36].copy_from_slice(&too_big.to_le_bytes());
    });
    assert!(
        e_cap.to_string().contains("uncompressed_len"),
        "got: {e_cap}"
    );

    // 5. Decompression expansion mismatch: header claims smaller uncompressed_len than actual frame.
    let e_expand = mutate_and_reject_pack(&zstd_valid, |b| {
        b[32..36].copy_from_slice(&8u32.to_le_bytes());
    });
    assert!(
        e_expand
            .to_string()
            .contains("decompressed length mismatch"),
        "got: {e_expand}"
    );
}

#[test]
fn xzfb_multi_arch_embed_pread_and_idempotent_replace() {
    let tmp = TempDirGuard::new("xzfb_multi");
    let elf_path = tmp.0.join("xedeek");
    let base_elf = write_synthetic_elf(&elf_path);

    // Plain ELF without trailer returns None / false cleanly.
    assert!(!has_embedded_trailer(&elf_path));
    assert_eq!(inspect_trailer(&elf_path).expect("inspect plain"), None);
    assert!(read_embedded_pack(&elf_path, None)
        .expect("read plain")
        .is_none());

    let acm_path = tmp.0.join(DEFAULT_PACK_FILENAME);
    let bmg_path = tmp.0.join(BMG_G21_PACK_FILENAME);
    synthetic_pack_for_arch(DEFAULT_DEVICE_ARCH, b"acm")
        .write_to_file_with_compression(&acm_path, PackCompression::Zstd)
        .expect("write acm");
    synthetic_pack_for_arch(BMG_G21_DEVICE_ARCH, b"bmg")
        .write_to_file_with_compression(&bmg_path, PackCompression::Zstd)
        .expect("write bmg");

    // Embed out-of-order [bmg, acm] into fat binary -> TOC sorted [acm-g10, bmg-g21].
    let fat_path = tmp.0.join("xedeek-fat");
    let report = embed_packs(
        &elf_path,
        &fat_path,
        &[bmg_path.clone(), acm_path.clone()],
        false,
    )
    .expect("embed multi-arch");
    assert_eq!(report.base_elf_len, base_elf.len() as u64);
    assert_eq!(report.entries.len(), 2);
    assert_eq!(report.entries[0].device_arch, DEFAULT_DEVICE_ARCH);
    assert_eq!(report.entries[1].device_arch, BMG_G21_DEVICE_ARCH);
    assert_executable_mode(&fat_path);
    assert!(has_embedded_trailer(&fat_path));

    let verified = verify_trailer(&fat_path).expect("verify_trailer");
    assert_eq!(verified.version, FAT_BINARY_VERSION);
    assert_eq!(verified.entries, report.entries);

    // pread routes each arch to its exact slice and rejects unknown arch fail-closed.
    let acm = read_embedded_pack(&fat_path, Some(DEFAULT_DEVICE_ARCH))
        .expect("read acm")
        .expect("some acm");
    assert_eq!(acm.device_arch(), DEFAULT_DEVICE_ARCH);
    assert_eq!(
        acm.bundle_for(KernelUnit::NormsRope).expect("norms").blobs[0].bytes,
        b"\x7fELF\x02\x01\x01\x00norms-blob-acm"
    );
    let bmg = read_embedded_pack(&fat_path, Some(BMG_G21_DEVICE_ARCH))
        .expect("read bmg")
        .expect("some bmg");
    assert_eq!(bmg.device_arch(), BMG_G21_DEVICE_ARCH);
    assert_eq!(
        bmg.bundle_for(KernelUnit::NormsRope).expect("norms").blobs[0].bytes,
        b"\x7fELF\x02\x01\x01\x00norms-blob-bmg"
    );
    let missing_err = read_embedded_pack(&fat_path, Some("dg2-g11")).unwrap_err();
    assert!(
        missing_err.to_string().contains("no AOT slice"),
        "got: {missing_err}"
    );

    // --replace is byte-for-byte idempotent and preserves base_elf_len.
    let bytes_before = std::fs::read(&fat_path).expect("read before replace");
    let replaced = embed_packs(&fat_path, &fat_path, &[acm_path, bmg_path.clone()], true)
        .expect("idempotent replace");
    assert_eq!(replaced.base_elf_len, base_elf.len() as u64);
    assert_eq!(
        std::fs::read(&fat_path).expect("read after replace"),
        bytes_before
    );

    let raw_bmg = std::fs::read(&bmg_path).expect("read bmg");
    let expected_bmg_sha: [u8; 32] = Sha256::digest(&raw_bmg).into();
    assert_eq!(report.entries[1].slice_sha256, expected_bmg_sha);
}

#[test]
fn xzfb_rejects_tamper_abi_drift_truncation_double_embed_and_non_elf() {
    let tmp = TempDirGuard::new("xzfb_neg");
    let elf_path = tmp.0.join("xedeek");
    write_synthetic_elf(&elf_path);
    let acm_path = tmp.0.join(DEFAULT_PACK_FILENAME);
    synthetic_pack_for_arch(DEFAULT_DEVICE_ARCH, b"acm")
        .write_to_file_with_compression(&acm_path, PackCompression::Zstd)
        .expect("write acm");

    let fat_path = tmp.0.join("xedeek-fat");
    let report =
        embed_packs(&elf_path, &fat_path, std::slice::from_ref(&acm_path), false).expect("embed");

    // Double-embed rejected without --replace.
    let dup_err =
        embed_packs(&fat_path, &fat_path, std::slice::from_ref(&acm_path), false).unwrap_err();
    assert!(dup_err.to_string().contains("--replace"), "got: {dup_err}");

    // Tampered slice payload -> pread rejects with slice SHA-256 mismatch.
    let tampered_slice = tmp.0.join("xedeek-tampered-slice");
    let slice0_off = report.entries[0].slice_offset as usize + ZEBIN_PACK_HEADER_LEN;
    copy_and_mutate_file(&fat_path, &tampered_slice, |b| b[slice0_off] ^= 0xFF);
    let tamper_err = read_embedded_pack(&tampered_slice, Some(DEFAULT_DEVICE_ARCH)).unwrap_err();
    assert!(
        tamper_err.to_string().contains("SHA-256"),
        "got: {tamper_err}"
    );

    // ABI-mismatched footer -> read rejects, inspect still succeeds.
    let tampered_abi = tmp.0.join("xedeek-tampered-abi");
    copy_and_mutate_file(&fat_path, &tampered_abi, |b| {
        let footer_abi_off = b.len() - FAT_BINARY_FOOTER_LEN + 24;
        b[footer_abi_off] ^= 0x01;
    });
    let abi_err = read_embedded_pack(&tampered_abi, Some(DEFAULT_DEVICE_ARCH)).unwrap_err();
    assert!(
        abi_err.to_string().contains("ABI SHA-256"),
        "got: {abi_err}"
    );
    assert!(inspect_trailer(&tampered_abi)
        .expect("inspect mismatched abi")
        .is_some());

    // Truncated body preserving footer -> corrupt toc_offset rejected fail-closed.
    let truncated_mid = tmp.0.join("xedeek-truncated-mid");
    copy_and_mutate_file(&fat_path, &truncated_mid, |b| {
        b.drain(16..32);
    });
    let trunc_err = read_embedded_pack(&truncated_mid, Some(DEFAULT_DEVICE_ARCH)).unwrap_err();
    assert!(
        trunc_err.to_string().contains("toc_offset"),
        "got: {trunc_err}"
    );

    // Non-ELF binary rejected by embed_packs.
    let non_elf = tmp.0.join("not-an-elf");
    std::fs::write(&non_elf, b"NOT_ELF_DATA").expect("write non-elf");
    let elf_err = embed_packs(&non_elf, &non_elf, &[acm_path], false).unwrap_err();
    assert!(elf_err.to_string().contains("not an ELF"), "got: {elf_err}");
}

#[test]
fn resolve_pack_path_handles_file_dir_arch_sibling_and_fallback() {
    let tmp = TempDirGuard::new("resolve");
    assert!(resolve_pack_path(&tmp.0).is_none());
    let direct = tmp.0.join("custom.zebin_pack");
    assert_eq!(resolve_pack_path(&direct), Some(direct.clone()));
    let default_pack = tmp.0.join(DEFAULT_PACK_FILENAME);
    synthetic_pack()
        .write_to_file(&default_pack)
        .expect("write default pack");
    assert_eq!(resolve_pack_path(&tmp.0), Some(default_pack.clone()));
    let bmg_pack = tmp.0.join(BMG_G21_PACK_FILENAME);
    synthetic_pack_for_arch(BMG_G21_DEVICE_ARCH, b"bmg")
        .write_to_file(&bmg_pack)
        .expect("write bmg pack");
    assert_eq!(
        resolve_pack_path_for_arch(&tmp.0, Some(BMG_G21_DEVICE_ARCH)),
        Some(bmg_pack.clone())
    );
    assert_eq!(
        resolve_pack_path_for_arch(&default_pack, Some(BMG_G21_DEVICE_ARCH)),
        Some(bmg_pack)
    );
    assert_eq!(
        resolve_pack_path_for_arch(&default_pack, Some(DEFAULT_DEVICE_ARCH)),
        Some(default_pack)
    );
}

#[test]
fn xzbp_v2_spirv_roundtrip_and_negative_validation() {
    let pack = synthetic_spirv_pack();
    let zstd_bytes = pack
        .to_bytes_with_compression(PackCompression::Zstd)
        .expect("serialize spirv zstd");
    assert_eq!(
        zstd_bytes,
        pack.to_bytes_with_compression(PackCompression::Zstd)
            .expect("deterministic spirv zstd")
    );

    let tmp = TempDirGuard::new("spirv_rt");
    let path = tmp.0.join(SPIRV_PACK_FILENAME);
    assert_eq!(
        pack.write_to_file_with_compression(&path, PackCompression::Zstd)
            .expect("write spirv pack"),
        zstd_bytes.len()
    );

    let hdr = ZebinPack::inspect_file(&path).expect("inspect spirv header");
    assert_eq!(hdr.device_arch, SPIRV_DEVICE_ARCH);
    assert_eq!(hdr.payload_kind, PackPayloadKind::SpirvIl);
    assert_eq!(hdr.compression, PackCompression::Zstd);
    assert_eq!(hdr.abi_sha256, EXPECTED_KERNEL_ABI_SHA256);

    let decoded = SpirvPack::from_file(&path).expect("decode spirv pack");
    assert_eq!(decoded.unit_count(), 2);
    assert_eq!(decoded.total_blob_count(), 3);
    assert_eq!(decoded.esimd_blob_count(), 2);
    assert_eq!(decoded.sycl_blob_count(), 1);
    let entries = decoded.into_entries();
    assert_eq!(
        (entries[0].unit, entries[1].unit),
        (KernelUnit::NormsRope, KernelUnit::EmbedSample)
    );
    assert!(entries[0].bundle.blobs[0].is_esimd);
    assert!(!entries[1].bundle.blobs[1].is_esimd);

    let unified = KernelPack::from_file(&path).expect("KernelPack::from_file");
    assert_eq!(unified.payload_kind(), PackPayloadKind::SpirvIl);

    // Cross-kind rejection, ABI drift, and payload tamper fail closed.
    assert!(ZebinPack::from_bytes(&zstd_bytes).is_err());
    let aot_bytes = synthetic_pack().to_bytes().expect("aot bytes");
    assert!(SpirvPack::from_bytes(&aot_bytes).is_err());
    let mut drifted = zstd_bytes.clone();
    drifted[40] ^= 0x01;
    assert!(SpirvPack::from_bytes(&drifted).is_err());
    assert_eq!(
        SpirvPack::from_bytes_unverified_abi(&drifted)
            .expect("unverified spirv")
            .unit_count(),
        2
    );
    let mut tampered = zstd_bytes;
    let last = tampered.len() - 1;
    tampered[last] ^= 0x01;
    assert!(SpirvPack::from_bytes(&tampered).is_err());
}

#[test]
fn xzfb_multi_slice_aot_and_spirv_routing_and_fallback() {
    let tmp = TempDirGuard::new("xzfb_spirv_route");
    let elf_path = tmp.0.join("xedeek");
    write_synthetic_elf(&elf_path);

    let acm_path = tmp.0.join(DEFAULT_PACK_FILENAME);
    let bmg_path = tmp.0.join(BMG_G21_PACK_FILENAME);
    let spirv_path = tmp.0.join(SPIRV_PACK_FILENAME);
    synthetic_pack_for_arch(DEFAULT_DEVICE_ARCH, b"acm")
        .write_to_file_with_compression(&acm_path, PackCompression::Zstd)
        .expect("write acm");
    synthetic_pack_for_arch(BMG_G21_DEVICE_ARCH, b"bmg")
        .write_to_file_with_compression(&bmg_path, PackCompression::Zstd)
        .expect("write bmg");
    synthetic_spirv_pack()
        .write_to_file_with_compression(&spirv_path, PackCompression::Zstd)
        .expect("write spir64");

    // Embed all three slices out-of-order -> sorted (AotZebin:acm-g10, AotZebin:bmg-g21, SpirvIl:spir64).
    let fat_path = tmp.0.join("xedeek-all");
    let report = embed_packs(
        &elf_path,
        &fat_path,
        &[spirv_path.clone(), bmg_path, acm_path],
        false,
    )
    .expect("embed 3 slices");
    assert_eq!(report.entries.len(), 3);
    assert_eq!(
        (
            report.entries[0].device_arch.as_str(),
            report.entries[0].slice_kind
        ),
        (DEFAULT_DEVICE_ARCH, PackPayloadKind::AotZebin)
    );
    assert_eq!(
        (
            report.entries[1].device_arch.as_str(),
            report.entries[1].slice_kind
        ),
        (BMG_G21_DEVICE_ARCH, PackPayloadKind::AotZebin)
    );
    assert_eq!(
        (
            report.entries[2].device_arch.as_str(),
            report.entries[2].slice_kind
        ),
        (SPIRV_DEVICE_ARCH, PackPayloadKind::SpirvIl)
    );
    assert_eq!(
        verify_trailer(&fat_path)
            .expect("verify 3 slices")
            .entries
            .len(),
        3
    );

    // Matching AOT arch routes to AotZebin; unknown/future arch and None route to SpirvIl fallback.
    let acm = read_embedded_kernel_pack(&fat_path, Some(DEFAULT_DEVICE_ARCH))
        .expect("route acm")
        .expect("some acm");
    assert_eq!(
        (acm.payload_kind(), acm.device_arch()),
        (PackPayloadKind::AotZebin, DEFAULT_DEVICE_ARCH)
    );
    let bmg = read_embedded_kernel_pack(&fat_path, Some(BMG_G21_DEVICE_ARCH))
        .expect("route bmg")
        .expect("some bmg");
    assert_eq!(
        (bmg.payload_kind(), bmg.device_arch()),
        (PackPayloadKind::AotZebin, BMG_G21_DEVICE_ARCH)
    );
    let future = read_embedded_kernel_pack(&fat_path, Some("xe3-future"))
        .expect("route future")
        .expect("some future");
    assert_eq!(
        (future.payload_kind(), future.device_arch()),
        (PackPayloadKind::SpirvIl, SPIRV_DEVICE_ARCH)
    );
    let unknown = read_embedded_kernel_pack(&fat_path, None)
        .expect("route unknown")
        .expect("some unknown");
    assert_eq!(
        (unknown.payload_kind(), unknown.device_arch()),
        (PackPayloadKind::SpirvIl, SPIRV_DEVICE_ARCH)
    );

    // SPIR-V-only fat binary forces fallback even when GPU arch is known (acm-g10).
    let spirv_only = tmp.0.join("xedeek-spirv-only");
    embed_packs(&elf_path, &spirv_only, &[spirv_path], false).expect("embed spirv only");
    let forced = read_embedded_kernel_pack(&spirv_only, Some(DEFAULT_DEVICE_ARCH))
        .expect("route forced spirv")
        .expect("some forced spirv");
    assert_eq!(
        (forced.payload_kind(), forced.device_arch()),
        (PackPayloadKind::SpirvIl, SPIRV_DEVICE_ARCH)
    );
}

fn verify_live_residual_add_f16(ctx: &L0Context, rt: &mut L0Runtime, catalog: &KernelCatalog) {
    const N: usize = 1024;
    const BYTES: usize = N * 2;
    let a_vals: Vec<f16> = (0..N)
        .map(|i| f16::from_f32(((i % 17) as f32) * 0.25))
        .collect();
    let b_vals: Vec<f16> = (0..N)
        .map(|i| f16::from_f32(((i % 13) as f32) * 0.5))
        .collect();
    let to_le = |vs: &[f16]| -> Vec<u8> { vs.iter().flat_map(|v| v.to_le_bytes()).collect() };

    let mut arena = DeviceArena::for_device(ctx);
    let [a_al, b_al, c_al] = [0; 3].map(|_| arena.reserve(BYTES).unwrap());
    arena.materialize(ctx).unwrap();
    let mut pool = PinnedHostPool::with_default_alignment(ctx, 2, 4096).unwrap();
    pool.slot_mut(0)
        .unwrap()
        .write_bytes(&to_le(&a_vals))
        .unwrap();
    pool.slot_mut(1)
        .unwrap()
        .write_bytes(&to_le(&b_vals))
        .unwrap();
    {
        let (left, right) = pool.slots_mut().split_at_mut(1);
        let (slab, copy) = (arena.slab_mut(0).unwrap(), rt.copy().unwrap());
        copy.copy_h2d_at(slab, a_al.offset, &left[0], 0, BYTES, None, &[])
            .unwrap();
        copy.copy_h2d_at(slab, b_al.offset, &right[0], 0, BYTES, None, &[])
            .unwrap();
        copy.fill_zero_at(slab, c_al.offset, BYTES, None, &[])
            .unwrap();
        copy.synchronize().unwrap();
    }
    {
        let mut scope = arena.disjoint_scope();
        let a_ref = scope.ref_alloc::<u16>(a_al, 0, N).unwrap();
        let b_ref = scope.ref_alloc::<u16>(b_al, 0, N).unwrap();
        let c_mut = scope.mut_alloc::<u16>(c_al, 0, N).unwrap();
        xedeek_l0::MiscKernels::new(catalog)
            .residual_add_f16(
                rt.compute().unwrap(),
                a_ref,
                b_ref,
                c_mut,
                1,
                N as i32,
                None,
                &[],
            )
            .unwrap();
    }
    rt.compute().unwrap().synchronize().unwrap();
    {
        let (slab, out_host, copy) = (
            arena.slab(0).unwrap(),
            pool.slot_mut(0).unwrap(),
            rt.copy().unwrap(),
        );
        copy.copy_d2h_at(out_host, 0, slab, c_al.offset, BYTES, None, &[])
            .unwrap();
        copy.synchronize().unwrap();
    }
    let max_err = pool.slot(0).unwrap().as_bytes()[..BYTES]
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            (f16::from_le_bytes(c).to_f32()
                - f16::from_f32(a_vals[i].to_f32() + b_vals[i].to_f32()).to_f32())
            .abs()
        })
        .fold(0.0f32, f32::max);
    eprintln!("residual_add_f16 max_err={max_err}");
    assert_eq!(max_err, 0.0);
}

#[test]
#[ignore = "requires live Intel Arc A770 and a complete pack or compiled object directory"]
fn live_a770_load_from_pack_and_execute_esimd_zero_error() {
    let source = xedeek_l0::resolve_kernels_path();
    let pack = common::read_pack(&source);
    let ctx = L0Context::new().expect("L0Context::new");
    assert_eq!(
        ctx.device_info().expected_device_arch(),
        Some(pack.device_arch())
    );
    let mut rt = L0Runtime::new(ctx.clone());

    // ESIMD and SYCL blobs can share a name, so count distinct native symbols per unit.
    let names: HashSet<_> = pack
        .iter_bundles()
        .flat_map(|(unit, bundle)| {
            bundle
                .blobs
                .iter()
                .flat_map(|blob| parse_ze_info_from_zebin(&blob.bytes).unwrap().kernels)
                .map(move |k| (unit, k.name))
        })
        .collect();
    let units: HashSet<_> = names.iter().map(|(unit, _)| *unit).collect();
    assert_eq!(units, HashSet::from(KernelUnit::ALL));
    let check_catalog = |catalog: &KernelCatalog| {
        let loaded = catalog.total_kernel_count();
        let missing = names.iter().find(|(unit, name)| {
            catalog
                .find_kernel(*unit, |kernel| kernel.name() == name)
                .is_err()
        });
        assert_eq!(missing, None);
        assert_eq!(loaded, names.len());
        let simd = |key| catalog.hot_kernel(key).unwrap().execution_env().simd_size;
        let sparse_simd = [0, 1, 2].map(|gate_idx| {
            [0, 1, 2].map(|kv_idx| {
                [
                    HotKernel::Gqa256SparseDecode { gate_idx, kv_idx },
                    HotKernel::Gqa256UsmSparseDecode { gate_idx, kv_idx },
                ]
                .map(simd)
            })
        });
        assert_eq!(sparse_simd, [[[1; 2]; 3]; 3]);
        let w4 = [
            HotKernel::MoeW4a16GateUpSwigluGrouped {
                sk_idx: HotKernel::moe_gu_sk_idx(1).unwrap(),
                softcap: true,
            },
            HotKernel::MoeW4a16GateUpSwigluXmx { softcap: true },
        ];
        assert_eq!(w4.map(simd), [1; 2]);
    };

    let dir = TempDirGuard::new("catalog");
    let optional =
        KernelCatalog::load_units_from_dir(&rt, &dir.0, &[KernelUnit::NemoChonk]).unwrap();
    assert!(!optional.has_unit(KernelUnit::NemoChonk));
    assert!(matches!(
        KernelCatalog::load_from_dir(&rt, &dir.0),
        Err(L0Error::Io(_))
    ));

    let pack_path = dir.0.join(DEFAULT_PACK_FILENAME);
    pack.write_to_file(&pack_path).unwrap();
    check_catalog(&KernelCatalog::load_from_pack(&rt, &pack_path).unwrap());
    check_catalog(&KernelCatalog::load_from_dir(&rt, &dir.0).unwrap());
    let catalog = KernelCatalog::load_from_dir(&rt, &source).unwrap();
    check_catalog(&catalog);
    eprintln!(
        "{}: {} units, {} blobs, {} unique kernels",
        ctx.device_info().name,
        units.len(),
        pack.total_blob_count(),
        names.len()
    );

    verify_live_residual_add_f16(&ctx, &mut rt, &catalog);
    rt.enter_idle().unwrap();
}

#[test]
#[ignore = "requires live Intel Arc A770 and built kernels/xedeek_spir64.zebin_pack"]
fn live_a770_spirv_fallback_jit_and_derived_cache_roundtrip() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_spirv = manifest_dir.join("../../kernels").join(SPIRV_PACK_FILENAME);
    let env_spirv = std::env::var_os("XEDEEK_KERNELS_DIR")
        .map(PathBuf::from)
        .map(|p| {
            if p.is_file() {
                p
            } else {
                p.join(SPIRV_PACK_FILENAME)
            }
        });
    let spirv_pack_path = if workspace_spirv.is_file() {
        workspace_spirv
    } else if let Some(p) = env_spirv.filter(|p| p.is_file()) {
        p
    } else {
        panic!(
            "missing `{SPIRV_PACK_FILENAME}` (run `./scripts/build_zebin_pack.sh --arch spir64`)"
        );
    };

    let ctx = L0Context::new_with_backend(GpuBackendSelection::LevelZero)
        .expect("L0Context::new_with_backend(LevelZero)");
    let info = ctx.device_info();
    assert_ne!(info.driver_version, 0, "driver_version should be populated");
    let mut rt = L0Runtime::new(ctx.clone());

    // Embed ONLY the spir64 pack into a temp ELF (no acm-g10 AOT slice) to force SPIR-V fallback.
    let tmp = TempDirGuard::new("live_spirv_fb");
    let elf_path = tmp.0.join("xedeek");
    let fat_path = tmp.0.join("xedeek-spirv-fat");
    let cache_dir = tmp.0.join("derived-cache");
    write_synthetic_elf(&elf_path);
    embed_packs(&elf_path, &fat_path, &[spirv_pack_path], false).expect("embed spir64 into ELF");

    // Cold run: SPIR-V fallback -> ZE_MODULE_FORMAT_IL_SPIRV -> zeModuleGetNativeBinary ->
    // strict .ze_info validation -> atomic derived cache persistence across all 19 units.
    let t_cold = Instant::now();
    let cold = KernelCatalog::load_units_from_dir_with_cache_dir(
        &rt,
        &fat_path,
        &KernelUnit::ALL,
        &cache_dir,
    )
    .expect("cold SPIR-V fallback load");
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(cold.load_origin(), Some(KernelLoadOrigin::EmbeddedSpirvJit));
    assert_eq!(cold.spirv_jit_unit_count(), KernelUnit::ALL.len());
    assert_eq!(cold.spirv_cache_hit_unit_count(), 0);
    assert!(cold.total_kernel_count() > 0);
    verify_live_residual_add_f16(&ctx, &mut rt, &cold);

    let derived_file = derived_cache_path_in_dir(&cache_dir, info);
    let derived_pack = ZebinPack::from_file(&derived_file).expect("valid derived cache pack");
    assert_eq!(derived_pack.unit_count(), KernelUnit::ALL.len());
    let derived_bytes = std::fs::metadata(&derived_file).expect("cache stat").len();

    // Warm run: second load hits derived native disk cache (0 SPIR-V JIT invocations!).
    let t_warm = Instant::now();
    let warm = KernelCatalog::load_units_from_dir_with_cache_dir(
        &rt,
        &fat_path,
        &KernelUnit::ALL,
        &cache_dir,
    )
    .expect("warm derived cache load");
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(
        warm.load_origin(),
        Some(KernelLoadOrigin::EmbeddedSpirvCache)
    );
    assert_eq!(warm.spirv_jit_unit_count(), 0);
    assert_eq!(warm.spirv_cache_hit_unit_count(), KernelUnit::ALL.len());
    assert_eq!(warm.total_kernel_count(), cold.total_kernel_count());
    verify_live_residual_add_f16(&ctx, &mut rt, &warm);

    eprintln!(
        "{} (dev=0x{:04x}, drv=0x{:08x}): cold SPIR-V JIT 19/19={cold_ms:.1} ms, \
         warm derived cache 19/19={warm_ms:.1} ms, derived_cache={derived_bytes} B, kernels={}",
        info.name,
        info.device_id,
        info.driver_version,
        warm.total_kernel_count()
    );
    rt.enter_idle().unwrap();
}
