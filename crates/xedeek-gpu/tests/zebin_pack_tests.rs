//! Offline roundtrip/tamper/fat-binary unit tests and live A770 verification for `.zebin_pack`
//! (`XZBP` v2) and post-link `XZFB` ELF trailers.

mod common;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use half::f16;
use sha2::{Digest, Sha256};
use xedeek_gpu::{
    derived_cache_path_in_dir, embed_packs, has_embedded_trailer, inspect_trailer,
    parse_ze_info_from_zebin, read_embedded_kernel_pack, read_embedded_pack, resolve_pack_path,
    resolve_pack_path_for_arch, verify_trailer, DeviceArena, GpuBackendSelection, HotKernel,
    KernelCatalog, KernelLoadOrigin, KernelPack, KernelUnit, L0Context, L0Error, L0Runtime,
    PackCompression, PackPayloadKind, PinnedHostPool, SpirvBlob, SpirvBundle, SpirvPack,
    SpirvPackEntry, ZeExecutionEnv, ZeInfo, ZeKernelInfo, ZePayloadArg, ZebinBlob, ZebinBundle,
    ZebinPack, ZebinPackEntry, BMG_G21_DEVICE_ARCH, BMG_G21_PACK_FILENAME, DEFAULT_DEVICE_ARCH,
    DEFAULT_PACK_FILENAME, EXPECTED_KERNEL_ABI_SHA256, EXPECTED_KERNEL_ABI_SHA256_HEX,
    FAT_BINARY_FOOTER_LEN, FAT_BINARY_VERSION, MAX_UNCOMPRESSED_PAYLOAD_LEN,
    SPIRV_CAPABILITY_VECTOR_COMPUTE_INTEL, SPIRV_DEVICE_ARCH, SPIRV_MAGIC, SPIRV_OP_CAPABILITY,
    SPIRV_PACK_FILENAME, ZEBIN_PACK_HEADER_LEN, ZEBIN_PACK_MAGIC, ZEBIN_PACK_VERSION,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
struct TempDir(PathBuf);
impl TempDir {
    fn new() -> std::io::Result<Self> {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("xedeek_gpu_zp_{}_{id}", std::process::id()));
        std::fs::create_dir_all(&p)?;
        Ok(Self(p))
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDir {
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
                        payload_arguments: args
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
                            .collect(),
                        ..ZeKernelInfo::default()
                    }],
                },
            }],
        },
    }
}

fn synthetic_pack_for_arch(arch: &str, tag_suffix: &[u8]) -> ZebinPack {
    let dflash_tag = [b"dflash-blob-".as_slice(), tag_suffix].concat();
    let norms_tag = [b"norms-blob-".as_slice(), tag_suffix].concat();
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

fn synthetic_spirv_bytes(is_esimd: bool) -> Vec<u8> {
    let cap = if is_esimd {
        SPIRV_CAPABILITY_VECTOR_COMPUTE_INTEL
    } else {
        6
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
    elf[0..8].copy_from_slice(b"\x7fELF\x02\x01\x01\x00");
    std::fs::write(path, &elf).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    elf
}

fn mutate_and_reject(valid: &[u8], f: impl FnOnce(&mut Vec<u8>)) -> String {
    let mut buf = valid.to_vec();
    f(&mut buf);
    ZebinPack::from_bytes(&buf).unwrap_err().to_string()
}

fn copy_and_mutate(src: &Path, dst: &Path, f: impl FnOnce(&mut Vec<u8>)) {
    let mut b = std::fs::read(src).unwrap();
    f(&mut b);
    std::fs::write(dst, &b).unwrap();
}

fn check_xzbp_negative_validation(zstd: &[u8]) {
    let mut drifted = zstd.to_vec();
    drifted[40] ^= 0x01;
    assert!(ZebinPack::from_bytes(&drifted)
        .unwrap_err()
        .to_string()
        .contains("ABI SHA-256"));
    assert_eq!(
        ZebinPack::from_bytes_unverified_abi(&drifted)
            .unwrap()
            .unit_count(),
        2
    );
    assert!(mutate_and_reject(zstd, |b| {
        let i = b.len() - 1;
        b[i] ^= 1;
    })
    .contains("SHA-256"));
    assert!(mutate_and_reject(zstd, |b| b[72] ^= 0x80).contains("SHA-256"));
    assert!(
        mutate_and_reject(zstd, |b| b[4..8].copy_from_slice(&1u32.to_le_bytes()))
            .contains("version 1")
    );
    assert_ne!(mutate_and_reject(zstd, |b| b[0] ^= 1), "");
    assert_ne!(mutate_and_reject(zstd, |b| b[29] = 99), "");
    assert_ne!(mutate_and_reject(zstd, |b| b[30] = 1), "");
    assert_ne!(mutate_and_reject(zstd, |b| b.truncate(b.len() - 3)), "");
    assert_ne!(mutate_and_reject(zstd, |b| b.push(0xAA)), "");
    assert!(mutate_and_reject(zstd, |b| b[32..36]
        .copy_from_slice(&((MAX_UNCOMPRESSED_PAYLOAD_LEN as u32) + 1).to_le_bytes()))
    .contains("uncompressed_len"));
    assert!(
        mutate_and_reject(zstd, |b| b[32..36].copy_from_slice(&8u32.to_le_bytes()))
            .contains("decompressed length mismatch")
    );
}

#[test]
fn xzbp_v2_aot_and_spirv_roundtrip_and_negative_validation() {
    assert_eq!(
        xedeek_core::hex_encode(&EXPECTED_KERNEL_ABI_SHA256),
        EXPECTED_KERNEL_ABI_SHA256_HEX
    );
    let pack = synthetic_pack_for_arch(DEFAULT_DEVICE_ARCH, b"acm");
    let raw = pack.to_bytes().unwrap();
    let zstd = pack
        .to_bytes_with_compression(PackCompression::Zstd)
        .unwrap();
    assert_eq!(
        (
            &raw[..4],
            raw == pack.to_bytes().unwrap(),
            zstd == pack
                .to_bytes_with_compression(PackCompression::Zstd)
                .unwrap()
        ),
        (&ZEBIN_PACK_MAGIC[..], true, true)
    );

    let tmp = TempDir::new().unwrap();
    let pack_path = tmp.path().join(DEFAULT_PACK_FILENAME);
    assert_eq!(
        pack.write_to_file_with_compression(&pack_path, PackCompression::Zstd)
            .unwrap(),
        zstd.len()
    );
    let hdr = ZebinPack::inspect_file(&pack_path).unwrap();
    assert_eq!(
        (
            hdr.version,
            hdr.compression,
            hdr.payload_kind,
            hdr.abi_sha256,
            hdr.wire_payload_len
        ),
        (
            ZEBIN_PACK_VERSION,
            PackCompression::Zstd,
            PackPayloadKind::AotZebin,
            EXPECTED_KERNEL_ABI_SHA256,
            zstd.len() - ZEBIN_PACK_HEADER_LEN
        )
    );
    let dec = ZebinPack::from_file(&pack_path).unwrap();
    assert_eq!(
        (
            dec.device_arch(),
            dec.total_blob_count(),
            dec.total_kernel_count(),
            dec.unit_count()
        ),
        (DEFAULT_DEVICE_ARCH, 2, 2, 2)
    );
    let entries = dec.into_entries();
    assert_eq!(
        (entries[0].unit, entries[1].unit),
        (KernelUnit::NormsRope, KernelUnit::Dflash2)
    );
    assert_eq!(
        entries[0].bundle.blobs[0].bytes,
        b"\x7fELF\x02\x01\x01\x00norms-blob-acm"
    );
    let k0 = &entries[0].bundle.blobs[0].ze_info.kernels[0];
    assert_eq!(
        (
            k0.name.as_str(),
            k0.execution_env.grf_count,
            k0.execution_env.slm_size,
            k0.payload_arguments.len(),
            k0.payload_arguments[2].is_ptr
        ),
        ("synthetic_esimd_kernel", 128, 2048, 3, true)
    );

    check_xzbp_negative_validation(&zstd);
}

#[test]
fn xzbp_v2_spirv_roundtrip_and_abi_tamper_rejection() {
    let tmp = TempDir::new().unwrap();
    let raw = synthetic_pack_for_arch(DEFAULT_DEVICE_ARCH, b"acm")
        .to_bytes()
        .unwrap();
    let sp = synthetic_spirv_pack();
    let sp_zstd = sp.to_bytes_with_compression(PackCompression::Zstd).unwrap();
    let sp_path = tmp.path().join(SPIRV_PACK_FILENAME);
    assert_eq!(
        sp.write_to_file_with_compression(&sp_path, PackCompression::Zstd)
            .unwrap(),
        sp_zstd.len()
    );
    let sp_dec = SpirvPack::from_file(&sp_path).unwrap();
    assert_eq!(
        (
            sp_dec.unit_count(),
            sp_dec.total_blob_count(),
            sp_dec.esimd_blob_count(),
            sp_dec.sycl_blob_count()
        ),
        (2, 3, 2, 1)
    );
    assert_eq!(
        KernelPack::from_file(&sp_path).unwrap().payload_kind(),
        PackPayloadKind::SpirvIl
    );
    assert!(ZebinPack::from_bytes(&sp_zstd).is_err() && SpirvPack::from_bytes(&raw).is_err());
    let mut sp_drift = sp_zstd.clone();
    sp_drift[40] ^= 1;
    assert!(
        SpirvPack::from_bytes(&sp_drift).is_err()
            && SpirvPack::from_bytes_unverified_abi(&sp_drift)
                .unwrap()
                .unit_count()
                == 2
    );
    let mut sp_tamp = sp_zstd;
    let last = sp_tamp.len() - 1;
    sp_tamp[last] ^= 1;
    assert!(SpirvPack::from_bytes(&sp_tamp).is_err());
}

fn check_xzfb_tamper_and_rejections(tmp: &Path, fat: &Path, slice0_off: usize, acm_p: &Path) {
    let t_slice = tmp.join("t-slice");
    copy_and_mutate(fat, &t_slice, |b| {
        b[slice0_off + ZEBIN_PACK_HEADER_LEN] ^= 0xFF;
    });
    assert!(read_embedded_pack(&t_slice, Some(DEFAULT_DEVICE_ARCH))
        .unwrap_err()
        .to_string()
        .contains("SHA-256"));
    let t_abi = tmp.join("t-abi");
    copy_and_mutate(fat, &t_abi, |b| {
        let off = b.len() - FAT_BINARY_FOOTER_LEN + 24;
        b[off] ^= 1;
    });
    assert!(read_embedded_pack(&t_abi, Some(DEFAULT_DEVICE_ARCH))
        .unwrap_err()
        .to_string()
        .contains("ABI SHA-256"));
    assert!(inspect_trailer(&t_abi).unwrap().is_some());
    let t_trunc = tmp.join("t-trunc");
    copy_and_mutate(fat, &t_trunc, |b| {
        b.drain(16..32);
    });
    assert!(read_embedded_pack(&t_trunc, Some(DEFAULT_DEVICE_ARCH))
        .unwrap_err()
        .to_string()
        .contains("toc_offset"));
    let non_elf = tmp.join("non-elf");
    std::fs::write(&non_elf, b"NOT_ELF").unwrap();
    assert!(
        embed_packs(&non_elf, &non_elf, &[acm_p.to_path_buf()], false)
            .unwrap_err()
            .to_string()
            .contains("not an ELF")
    );
}

fn write_synthetic_arch_packs(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let (acm_p, bmg_p, sp_p) = (
        dir.join(DEFAULT_PACK_FILENAME),
        dir.join(BMG_G21_PACK_FILENAME),
        dir.join(SPIRV_PACK_FILENAME),
    );
    assert!(resolve_pack_path(dir).is_none());
    synthetic_pack_for_arch(DEFAULT_DEVICE_ARCH, b"acm")
        .write_to_file_with_compression(&acm_p, PackCompression::Zstd)
        .unwrap();
    synthetic_pack_for_arch(BMG_G21_DEVICE_ARCH, b"bmg")
        .write_to_file_with_compression(&bmg_p, PackCompression::Zstd)
        .unwrap();
    synthetic_spirv_pack()
        .write_to_file_with_compression(&sp_p, PackCompression::Zstd)
        .unwrap();
    assert_eq!(resolve_pack_path(dir), Some(acm_p.clone()));
    assert_eq!(
        resolve_pack_path_for_arch(dir, Some(BMG_G21_DEVICE_ARCH)),
        Some(bmg_p.clone())
    );
    assert_eq!(
        resolve_pack_path_for_arch(&acm_p, Some(BMG_G21_DEVICE_ARCH)),
        Some(bmg_p.clone())
    );
    (acm_p, bmg_p, sp_p)
}

#[test]
fn xzfb_multi_slice_embed_routing_replace_tamper_and_resolve() {
    let tmp = TempDir::new().unwrap();
    let elf_path = tmp.path().join("xedeek");
    let base_elf = write_synthetic_elf(&elf_path);
    assert!(!has_embedded_trailer(&elf_path) && inspect_trailer(&elf_path).unwrap().is_none());
    assert!(read_embedded_pack(&elf_path, None).unwrap().is_none());

    let (acm_p, bmg_p, sp_p) = write_synthetic_arch_packs(tmp.path());

    let fat = tmp.path().join("xedeek-fat");
    let rep = embed_packs(
        &elf_path,
        &fat,
        &[sp_p.clone(), bmg_p.clone(), acm_p.clone()],
        false,
    )
    .unwrap();
    assert_eq!(
        (
            rep.base_elf_len,
            rep.entries.len(),
            verify_trailer(&fat).unwrap().version
        ),
        (base_elf.len() as u64, 3, FAT_BINARY_VERSION)
    );
    assert_eq!(
        (
            rep.entries[0].device_arch.as_str(),
            rep.entries[1].device_arch.as_str(),
            rep.entries[2].device_arch.as_str(),
            rep.entries[2].slice_kind
        ),
        (
            DEFAULT_DEVICE_ARCH,
            BMG_G21_DEVICE_ARCH,
            SPIRV_DEVICE_ARCH,
            PackPayloadKind::SpirvIl
        ),
    );
    assert_eq!(
        rep.entries[1].slice_sha256,
        <[u8; 32]>::from(Sha256::digest(std::fs::read(&bmg_p).unwrap()))
    );
    assert!(has_embedded_trailer(&fat));

    let kind_for = |p, a| {
        read_embedded_kernel_pack(p, a)
            .unwrap()
            .unwrap()
            .payload_kind()
    };
    assert_eq!(
        (
            kind_for(&fat, Some(DEFAULT_DEVICE_ARCH)),
            kind_for(&fat, Some(BMG_G21_DEVICE_ARCH)),
            kind_for(&fat, Some("xe3-future")),
            kind_for(&fat, None)
        ),
        (
            PackPayloadKind::AotZebin,
            PackPayloadKind::AotZebin,
            PackPayloadKind::SpirvIl,
            PackPayloadKind::SpirvIl
        ),
    );
    assert!(read_embedded_pack(&fat, Some("dg2-g11"))
        .unwrap_err()
        .to_string()
        .contains("no AOT slice"));

    let before = std::fs::read(&fat).unwrap();
    embed_packs(&fat, &fat, &[acm_p.clone(), bmg_p, sp_p.clone()], true).unwrap();
    assert_eq!(std::fs::read(&fat).unwrap(), before);
    assert!(embed_packs(&fat, &fat, std::slice::from_ref(&acm_p), false)
        .unwrap_err()
        .to_string()
        .contains("--replace"));

    check_xzfb_tamper_and_rejections(
        tmp.path(),
        &fat,
        rep.entries[0].slice_offset as usize,
        &acm_p,
    );

    let sp_only = tmp.path().join("xedeek-sp-only");
    embed_packs(&elf_path, &sp_only, &[sp_p], false).unwrap();
    assert_eq!(
        kind_for(&sp_only, Some(DEFAULT_DEVICE_ARCH)),
        PackPayloadKind::SpirvIl
    );
}

fn verify_live_residual_add_f16(ctx: &L0Context, rt: &mut L0Runtime, catalog: &KernelCatalog) {
    const N: usize = 1024;
    const BYTES: usize = N * 2;
    let a: Vec<f16> = (0..N)
        .map(|i| f16::from_f32(((i % 17) as f32) * 0.25))
        .collect();
    let b: Vec<f16> = (0..N)
        .map(|i| f16::from_f32(((i % 13) as f32) * 0.5))
        .collect();
    let to_le = |vs: &[f16]| -> Vec<u8> { vs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let mut arena = DeviceArena::for_device(ctx);
    let [aa, ba, ca] = [0; 3].map(|_| arena.reserve(BYTES).unwrap());
    arena.materialize(ctx).unwrap();
    let mut pool = PinnedHostPool::with_default_alignment(ctx, 2, 4096).unwrap();
    pool.slot_mut(0).unwrap().write_bytes(&to_le(&a)).unwrap();
    pool.slot_mut(1).unwrap().write_bytes(&to_le(&b)).unwrap();
    {
        let (l, r) = pool.slots_mut().split_at_mut(1);
        let (slab, cp) = (arena.slab_mut(0).unwrap(), rt.copy().unwrap());
        cp.copy_h2d_at(slab, aa.offset, &l[0], 0, BYTES, None, &[])
            .unwrap();
        cp.copy_h2d_at(slab, ba.offset, &r[0], 0, BYTES, None, &[])
            .unwrap();
        cp.fill_zero_at(slab, ca.offset, BYTES, None, &[]).unwrap();
        cp.synchronize().unwrap();
    }
    {
        let mut sc = arena.disjoint_scope();
        xedeek_gpu::MiscKernels::new(catalog)
            .residual_add_f16(
                rt.compute().unwrap(),
                sc.ref_alloc::<u16>(aa, 0, N).unwrap(),
                sc.ref_alloc::<u16>(ba, 0, N).unwrap(),
                sc.mut_alloc::<u16>(ca, 0, N).unwrap(),
                1,
                N as i32,
                None,
                &[],
            )
            .unwrap();
    }
    rt.compute().unwrap().synchronize().unwrap();
    rt.copy()
        .unwrap()
        .copy_d2h_at(
            pool.slot_mut(0).unwrap(),
            0,
            arena.slab(0).unwrap(),
            ca.offset,
            BYTES,
            None,
            &[],
        )
        .unwrap();
    rt.copy().unwrap().synchronize().unwrap();
    let max_err = pool.slot(0).unwrap().as_bytes()[..BYTES]
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            (f16::from_le_bytes(c).to_f32() - f16::from_f32(a[i].to_f32() + b[i].to_f32()).to_f32())
                .abs()
        })
        .fold(0.0f32, f32::max);
    assert_eq!(max_err, 0.0);
}

#[test]
#[ignore = "requires live Intel Arc A770 and a complete pack or compiled object directory"]
fn live_a770_load_from_pack_and_execute_esimd_zero_error() {
    let source = xedeek_gpu::resolve_kernels_path();
    let pack = common::read_pack(&source);
    let ctx = L0Context::new().expect("L0Context::new");
    assert_eq!(
        ctx.device_info().expected_device_arch(),
        Some(pack.device_arch())
    );
    let mut rt = L0Runtime::new(ctx.clone());
    let names: HashSet<_> = pack
        .iter_bundles()
        .flat_map(|(u, b)| {
            b.blobs
                .iter()
                .flat_map(|bl| parse_ze_info_from_zebin(&bl.bytes).unwrap().kernels)
                .map(move |k| (u, k.name))
        })
        .collect();
    assert_eq!(
        names.iter().map(|(u, _)| *u).collect::<HashSet<_>>(),
        HashSet::from(KernelUnit::ALL)
    );
    let dir = TempDir::new().unwrap();
    assert!(
        !KernelCatalog::load_units_from_dir(&rt, dir.path(), &[KernelUnit::NemoChonk])
            .unwrap()
            .has_unit(KernelUnit::NemoChonk)
    );
    assert!(matches!(
        KernelCatalog::load_from_dir(&rt, dir.path()),
        Err(L0Error::Io(_))
    ));

    let pack_path = dir.path().join(DEFAULT_PACK_FILENAME);
    pack.write_to_file(&pack_path).unwrap();
    let catalog = KernelCatalog::load_from_pack(&rt, &pack_path).unwrap();
    assert_eq!(catalog.total_kernel_count(), names.len());
    let simd = |k| catalog.hot_kernel(k).unwrap().execution_env().simd_size;
    assert_eq!(
        simd(HotKernel::Gqa256SparseDecode {
            gate_idx: 0,
            kv_idx: 0
        }),
        1
    );
    assert_eq!(
        simd(HotKernel::MoeW4a16GateUpSwigluXmx { softcap: true }),
        1
    );
    verify_live_residual_add_f16(&ctx, &mut rt, &catalog);
    rt.enter_idle().unwrap();
}

#[test]
#[ignore = "requires live Intel Arc A770 and built kernels/xedeek_spir64.zebin_pack"]
fn live_a770_spirv_fallback_jit_and_derived_cache_roundtrip() {
    let ws_sp = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../kernels")
        .join(SPIRV_PACK_FILENAME);
    let env_sp = std::env::var_os("XEDEEK_KERNELS_DIR")
        .map(PathBuf::from)
        .map(|p| {
            if p.is_file() {
                p
            } else {
                p.join(SPIRV_PACK_FILENAME)
            }
        });
    let spirv_pack_path = if ws_sp.is_file() {
        ws_sp
    } else {
        env_sp.filter(|p| p.is_file()).expect("missing spir64 pack")
    };
    let ctx = L0Context::new_with_backend(GpuBackendSelection::LevelZero).unwrap();
    let info = ctx.device_info();
    assert_ne!(info.driver_version, 0);
    let mut rt = L0Runtime::new(ctx.clone());
    let tmp = TempDir::new().unwrap();
    let (elf, fat, cache) = (
        tmp.path().join("xedeek"),
        tmp.path().join("xedeek-sp"),
        tmp.path().join("cache"),
    );
    write_synthetic_elf(&elf);
    embed_packs(&elf, &fat, &[spirv_pack_path], false).unwrap();

    let cold =
        KernelCatalog::load_units_from_dir_with_cache_dir(&rt, &fat, &KernelUnit::ALL, &cache)
            .unwrap();
    assert_eq!(
        (
            cold.load_origin(),
            cold.spirv_jit_unit_count(),
            cold.spirv_cache_hit_unit_count()
        ),
        (
            Some(KernelLoadOrigin::EmbeddedSpirvJit),
            KernelUnit::ALL.len(),
            0
        )
    );
    verify_live_residual_add_f16(&ctx, &mut rt, &cold);
    assert_eq!(
        ZebinPack::from_file(derived_cache_path_in_dir(&cache, info))
            .unwrap()
            .unit_count(),
        KernelUnit::ALL.len()
    );

    let warm =
        KernelCatalog::load_units_from_dir_with_cache_dir(&rt, &fat, &KernelUnit::ALL, &cache)
            .unwrap();
    assert_eq!(
        (
            warm.load_origin(),
            warm.spirv_jit_unit_count(),
            warm.spirv_cache_hit_unit_count(),
            warm.total_kernel_count()
        ),
        (
            Some(KernelLoadOrigin::EmbeddedSpirvCache),
            0,
            KernelUnit::ALL.len(),
            cold.total_kernel_count()
        )
    );
    verify_live_residual_add_f16(&ctx, &mut rt, &warm);
    rt.enter_idle().unwrap();
}
