//! Offline roundtrip/tamper unit tests and live A770 verification for `.zebin_pack`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use half::f16;
use xedeek_l0::zebin_pack::resolve_pack_path;
use xedeek_l0::{
    DeviceArena, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostPool, ZeExecutionEnv,
    ZeInfo, ZeKernelInfo, ZePayloadArg, ZebinBlob, ZebinBundle, ZebinPack, ZebinPackEntry,
    DEFAULT_DEVICE_ARCH, DEFAULT_PACK_FILENAME, ZEBIN_PACK_MAGIC, ZEBIN_PACK_VERSION,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("xedeek_l0_{prefix}_{}_{id}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn synthetic_pack() -> ZebinPack {
    let info_a = ZeInfo {
        version: "1.74".into(),
        kernels: vec![ZeKernelInfo {
            name: "synthetic_esimd_kernel".into(),
            execution_env: ZeExecutionEnv {
                barrier_count: 1,
                grf_count: 128,
                simd_size: 1,
                slm_size: 2048,
            },
            payload_arguments: vec![
                ZePayloadArg {
                    arg_type: "local_size".into(),
                    offset: 0,
                    size: 12,
                    arg_index: None,
                    source_offset: 0,
                    is_ptr: false,
                    addrspace: None,
                    access_type: None,
                },
                ZePayloadArg {
                    arg_type: "arg_bypointer".into(),
                    offset: 16,
                    size: 8,
                    arg_index: Some(0),
                    source_offset: 0,
                    is_ptr: true,
                    addrspace: Some("global".into()),
                    access_type: Some("readwrite".into()),
                },
                ZePayloadArg {
                    arg_type: "arg_byvalue".into(),
                    offset: 24,
                    size: 8,
                    arg_index: Some(1),
                    source_offset: 8,
                    is_ptr: true,
                    addrspace: None,
                    access_type: None,
                },
            ],
        }],
    };
    let info_b = ZeInfo {
        version: "1.74".into(),
        kernels: vec![ZeKernelInfo {
            name: "synthetic_dflash_kernel".into(),
            execution_env: ZeExecutionEnv {
                barrier_count: 0,
                grf_count: 256,
                simd_size: 1,
                slm_size: 0,
            },
            payload_arguments: vec![ZePayloadArg {
                arg_type: "arg_bypointer".into(),
                offset: 8,
                size: 8,
                arg_index: Some(0),
                source_offset: 0,
                is_ptr: false,
                addrspace: Some("local".into()),
                access_type: Some("readonly".into()),
            }],
        }],
    };

    // Pass unsorted units (Dflash2 before NormsRope) to verify canonical sorting.
    let entries = vec![
        ZebinPackEntry {
            unit: KernelUnit::Dflash2,
            bundle: ZebinBundle {
                blobs: vec![ZebinBlob {
                    bytes: b"\x7fELF\x02\x01\x01\x00dflash-blob".to_vec(),
                    ze_info: info_b,
                }],
            },
        },
        ZebinPackEntry {
            unit: KernelUnit::NormsRope,
            bundle: ZebinBundle {
                blobs: vec![ZebinBlob {
                    bytes: b"\x7fELF\x02\x01\x01\x00norms-blob".to_vec(),
                    ze_info: info_a,
                }],
            },
        },
    ];
    ZebinPack::new(DEFAULT_DEVICE_ARCH, entries).expect("build synthetic pack")
}

#[test]
fn roundtrip_synthetic_pack_preserves_units_blobs_and_ze_info() {
    let pack = synthetic_pack();
    let bytes_1 = pack.to_bytes().expect("serialize 1");
    let bytes_2 = pack.to_bytes().expect("serialize 2");
    assert_eq!(bytes_1, bytes_2, "serialization must be deterministic");
    assert_eq!(&bytes_1[0..4], &ZEBIN_PACK_MAGIC);

    let tmp = TempDirGuard::new("roundtrip");
    let pack_path = tmp.path.join(DEFAULT_PACK_FILENAME);
    let written = pack.write_to_file(&pack_path).expect("write_to_file");
    assert_eq!(written, bytes_1.len());

    let decoded = ZebinPack::from_file(&pack_path).expect("from_file");
    assert_eq!(decoded.version(), ZEBIN_PACK_VERSION);
    assert_eq!(decoded.device_arch(), DEFAULT_DEVICE_ARCH);
    assert_eq!(decoded.payload_sha256(), pack.payload_sha256());
    assert_eq!(decoded.total_blob_count(), 2);
    assert_eq!(decoded.total_kernel_count(), 2);
    assert_eq!(decoded.unit_count(), 2);

    // Sorted by KernelUnit::id(): NormsRope (6) before Dflash2 (8)
    let entries = decoded.into_entries();
    assert_eq!(entries[0].unit, KernelUnit::NormsRope);
    assert_eq!(entries[1].unit, KernelUnit::Dflash2);

    let norms_blob = &entries[0].bundle.blobs[0];
    assert_eq!(norms_blob.bytes, b"\x7fELF\x02\x01\x01\x00norms-blob");
    assert_eq!(norms_blob.ze_info.version, "1.74");
    let k0 = &norms_blob.ze_info.kernels[0];
    assert_eq!(k0.name, "synthetic_esimd_kernel");
    assert_eq!(k0.execution_env.grf_count, 128);
    assert_eq!(k0.execution_env.slm_size, 2048);
    assert_eq!(k0.payload_arguments.len(), 3);
    assert_eq!(k0.payload_arguments[0].arg_index, None);
    assert_eq!(k0.payload_arguments[1].addrspace.as_deref(), Some("global"));
    assert_eq!(
        k0.payload_arguments[1].access_type.as_deref(),
        Some("readwrite")
    );
    assert!(k0.payload_arguments[2].is_ptr);
    assert_eq!(k0.payload_arguments[2].source_offset, 8);
}

#[test]
fn tamper_detection_rejects_corrupted_payload_header_and_truncation() {
    let valid = synthetic_pack().to_bytes().expect("to_bytes");

    let mut payload_tampered = valid.clone();
    let last = payload_tampered.len() - 1;
    payload_tampered[last] ^= 0x01;
    let err = ZebinPack::from_bytes(&payload_tampered).unwrap_err();
    assert!(
        err.to_string().contains("SHA-256"),
        "expected SHA-256 mismatch, got: {err}"
    );

    let mut digest_tampered = valid.clone();
    digest_tampered[32] ^= 0x80;
    let err = ZebinPack::from_bytes(&digest_tampered).unwrap_err();
    assert!(
        err.to_string().contains("SHA-256"),
        "expected SHA-256 mismatch, got: {err}"
    );

    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X' ^ 0x01;
    assert!(ZebinPack::from_bytes(&bad_magic).is_err());

    let mut bad_version = valid.clone();
    bad_version[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert!(ZebinPack::from_bytes(&bad_version).is_err());

    let truncated = &valid[..valid.len() - 3];
    assert!(ZebinPack::from_bytes(truncated).is_err());

    let mut trailing = valid.clone();
    trailing.push(0xAA);
    assert!(ZebinPack::from_bytes(&trailing).is_err());
}

#[test]
fn resolve_pack_path_handles_file_dir_and_fallback() {
    let tmp = TempDirGuard::new("resolve");
    assert!(resolve_pack_path(&tmp.path).is_none());

    let direct = tmp.path.join("custom.zebin_pack");
    assert_eq!(resolve_pack_path(&direct), Some(direct.clone()));

    let default_pack = tmp.path.join(DEFAULT_PACK_FILENAME);
    synthetic_pack()
        .write_to_file(&default_pack)
        .expect("write default pack");
    assert_eq!(resolve_pack_path(&tmp.path), Some(default_pack));
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

#[test]
#[ignore = "requires live Intel Arc A770 and kernels/xedeek_acm_g10.zebin_pack"]
fn live_a770_load_from_pack_and_execute_esimd_zero_error() {
    let root = workspace_root();
    let kernels_dir = root.join("kernels");
    let pack_path = xedeek_l0::resolve_kernels_path();
    let build_o_dir = root.join("build/CMakeFiles/xedeek_kernels.dir/src/kernels");

    let ctx = L0Context::new().expect("L0Context::new");
    let mut rt = L0Runtime::new(ctx.clone());

    let t_pack = Instant::now();
    let catalog = KernelCatalog::load_from_pack(&rt, &pack_path).expect("load_from_pack");
    let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;

    for unit in KernelUnit::ALL {
        assert!(catalog.has_unit(unit), "missing unit {unit:?} in pack");
    }
    let pack_count = catalog.total_kernel_count();
    assert_eq!(pack_count, 515, "expected 515 kernels across all 12 units");

    // Also verify load_from_dir picks up kernels/xedeek_acm_g10.zebin_pack with zero .o files.
    let dir_catalog = KernelCatalog::load_from_dir(&rt, &kernels_dir).expect("load_from_dir");
    assert_eq!(dir_catalog.total_kernel_count(), pack_count);

    // Measure .o extraction load time for comparison if build/ exists.
    if build_o_dir.is_dir() {
        let t_obj = Instant::now();
        let obj_catalog = KernelCatalog::load_from_dir(&rt, &build_o_dir).expect("load .o dir");
        let obj_ms = t_obj.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(obj_catalog.total_kernel_count(), pack_count);
        eprintln!(
            "load_from_pack: {pack_ms:.2} ms vs .o extraction: {obj_ms:.2} ms ({pack_count} kernels)"
        );
    } else {
        eprintln!("load_from_pack: {pack_ms:.2} ms ({pack_count} kernels)");
    }

    // Execute ESIMD residual_add_f16 on A770 and verify max_err == 0.0.
    const N: usize = 1024;
    const BYTES: usize = N * 2;
    let a_vals: Vec<f16> = (0..N)
        .map(|i| f16::from_f32(((i % 17) as f32) * 0.25))
        .collect();
    let b_vals: Vec<f16> = (0..N)
        .map(|i| f16::from_f32(((i % 13) as f32) * 0.5))
        .collect();

    let mut arena = DeviceArena::for_device(&ctx);
    let a_alloc = arena.reserve(BYTES).unwrap();
    let b_alloc = arena.reserve(BYTES).unwrap();
    let c_alloc = arena.reserve(BYTES).unwrap();
    arena.materialize(&ctx).unwrap();

    let mut pool = PinnedHostPool::with_default_alignment(&ctx, 2, 4096).unwrap();
    let mut a_bytes = Vec::with_capacity(BYTES);
    let mut b_bytes = Vec::with_capacity(BYTES);
    for v in &a_vals {
        a_bytes.extend_from_slice(&v.to_le_bytes());
    }
    for v in &b_vals {
        b_bytes.extend_from_slice(&v.to_le_bytes());
    }
    pool.slot_mut(0).unwrap().write_bytes(&a_bytes).unwrap();
    pool.slot_mut(1).unwrap().write_bytes(&b_bytes).unwrap();

    {
        let (left, right) = pool.slots_mut().split_at_mut(1);
        let slab = arena.slab_mut(0).unwrap();
        let copy = rt.copy().unwrap();
        copy.copy_h2d_at(slab, a_alloc.offset, &left[0], 0, BYTES, None, &[])
            .unwrap();
        copy.copy_h2d_at(slab, b_alloc.offset, &right[0], 0, BYTES, None, &[])
            .unwrap();
        copy.fill_zero_at(slab, c_alloc.offset, BYTES, None, &[])
            .unwrap();
        copy.synchronize().unwrap();
    }

    xedeek_l0::MiscKernels::new(&catalog)
        .residual_add_f16(
            rt.compute().unwrap(),
            arena.device_addr(a_alloc).unwrap(),
            arena.device_addr(b_alloc).unwrap(),
            arena.device_addr(c_alloc).unwrap(),
            1,
            N as i32,
            None,
            &[],
        )
        .unwrap();
    rt.compute().unwrap().synchronize().unwrap();

    {
        let slab = arena.slab(0).unwrap();
        let out_host = pool.slot_mut(0).unwrap();
        let copy = rt.copy().unwrap();
        copy.copy_d2h_at(out_host, 0, slab, c_alloc.offset, BYTES, None, &[])
            .unwrap();
        copy.synchronize().unwrap();
    }

    let out_bytes = &pool.slot(0).unwrap().as_bytes()[..BYTES];
    let mut max_err = 0.0f32;
    for (i, &chunk) in out_bytes.as_chunks::<2>().0.iter().enumerate() {
        let got = f16::from_le_bytes(chunk).to_f32();
        let exp = f16::from_f32(a_vals[i].to_f32() + b_vals[i].to_f32()).to_f32();
        max_err = max_err.max((got - exp).abs());
    }
    eprintln!("live_a770_load_from_pack_and_execute_esimd_zero_error: max_err={max_err}");
    assert_eq!(max_err, 0.0);
    rt.enter_idle().unwrap();
}
