//! Offline roundtrip/tamper unit tests and live A770 verification for `.zebin_pack`.

mod common;

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use half::f16;
use xedeek_l0::zebin_pack::resolve_pack_path;
use xedeek_l0::{
    parse_ze_info_from_zebin, DeviceArena, HotKernel, KernelCatalog, KernelUnit, L0Context,
    L0Error, L0Runtime, PinnedHostPool, ZeExecutionEnv, ZeInfo, ZeKernelInfo, ZePayloadArg,
    ZebinBlob, ZebinBundle, ZebinPack, ZebinPackEntry, DEFAULT_DEVICE_ARCH, DEFAULT_PACK_FILENAME,
    ZEBIN_PACK_MAGIC, ZEBIN_PACK_VERSION,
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
                        },
                        payload_arguments,
                    }],
                },
            }],
        },
    }
}

fn synthetic_pack() -> ZebinPack {
    // Pass unsorted units (Dflash2 before NormsRope) to verify canonical sorting.
    ZebinPack::new(
        DEFAULT_DEVICE_ARCH,
        vec![
            synthetic_elf_entry(
                KernelUnit::Dflash2,
                b"dflash-blob",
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
                b"norms-blob",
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

#[test]
fn roundtrip_synthetic_pack_preserves_units_blobs_and_ze_info() {
    let pack = synthetic_pack();
    let bytes_1 = pack.to_bytes().expect("serialize 1");
    assert_eq!(
        bytes_1,
        pack.to_bytes().expect("serialize 2"),
        "deterministic"
    );
    assert_eq!(&bytes_1[0..4], &ZEBIN_PACK_MAGIC);

    let tmp = TempDirGuard::new("roundtrip");
    let pack_path = tmp.0.join(DEFAULT_PACK_FILENAME);
    assert_eq!(
        pack.write_to_file(&pack_path).expect("write_to_file"),
        bytes_1.len()
    );

    let decoded = ZebinPack::from_file(&pack_path).expect("from_file");
    assert_eq!(decoded.version(), ZEBIN_PACK_VERSION);
    assert_eq!(decoded.device_arch(), DEFAULT_DEVICE_ARCH);
    assert_eq!(decoded.payload_sha256(), pack.payload_sha256());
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
    assert_eq!(norms_blob.bytes, b"\x7fELF\x02\x01\x01\x00norms-blob");
    assert_eq!(norms_blob.ze_info.version, "1.74");
    let k0 = &norms_blob.ze_info.kernels[0];
    assert_eq!(k0.name, "synthetic_esimd_kernel");
    assert_eq!(
        (k0.execution_env.grf_count, k0.execution_env.slm_size),
        (128, 2048)
    );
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
    let check = |mutate: fn(&mut Vec<u8>)| {
        let mut buf = valid.clone();
        mutate(&mut buf);
        ZebinPack::from_bytes(&buf).unwrap_err()
    };
    let e1 = check(|b| {
        let last = b.len() - 1;
        b[last] ^= 0x01;
    });
    assert!(e1.to_string().contains("SHA-256"), "got: {e1}");
    let e2 = check(|b| b[32] ^= 0x80);
    assert!(e2.to_string().contains("SHA-256"), "got: {e2}");
    let _ = check(|b| b[0] = b'X' ^ 0x01);
    let _ = check(|b| b[4..8].copy_from_slice(&2u32.to_le_bytes()));
    let _ = check(|b| b.truncate(b.len() - 3));
    let _ = check(|b| b.push(0xAA));
}

#[test]
fn resolve_pack_path_handles_file_dir_and_fallback() {
    let tmp = TempDirGuard::new("resolve");
    assert!(resolve_pack_path(&tmp.0).is_none());
    let direct = tmp.0.join("custom.zebin_pack");
    assert_eq!(resolve_pack_path(&direct), Some(direct.clone()));
    let default_pack = tmp.0.join(DEFAULT_PACK_FILENAME);
    synthetic_pack()
        .write_to_file(&default_pack)
        .expect("write default pack");
    assert_eq!(resolve_pack_path(&tmp.0), Some(default_pack));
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
            [
                HotKernel::Gqa256SparseDecode { gate_idx },
                HotKernel::Gqa256UsmSparseDecode { gate_idx },
            ]
            .map(simd)
        });
        assert_eq!(sparse_simd, [[1; 2]; 3]);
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

    const N: usize = 1024;
    const BYTES: usize = N * 2;
    let a_vals: Vec<f16> = (0..N)
        .map(|i| f16::from_f32(((i % 17) as f32) * 0.25))
        .collect();
    let b_vals: Vec<f16> = (0..N)
        .map(|i| f16::from_f32(((i % 13) as f32) * 0.5))
        .collect();
    let to_le = |vs: &[f16]| -> Vec<u8> { vs.iter().flat_map(|v| v.to_le_bytes()).collect() };

    let mut arena = DeviceArena::for_device(&ctx);
    let [a_al, b_al, c_al] = [0; 3].map(|_| arena.reserve(BYTES).unwrap());
    arena.materialize(&ctx).unwrap();
    let mut pool = PinnedHostPool::with_default_alignment(&ctx, 2, 4096).unwrap();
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
        xedeek_l0::MiscKernels::new(&catalog)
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
    rt.enter_idle().unwrap();
}
