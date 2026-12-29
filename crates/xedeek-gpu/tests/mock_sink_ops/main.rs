//! Offline integration tests for [`RecordingComputeSink`] and all `xedeek-gpu` op facades.
//!
//! Validates every public op in `xedeek-gpu/src/ops/` through `RecordingComputeSink::strict()`,
//! enforcing real `.ze_info` argument schemas whenever a `.zebin_pack` is present on disk and
//! falling back to `KernelCatalog::mock_all()` when absent (e.g. `XEDEEK_KERNELS_DIR=/tmp`).

use std::sync::OnceLock;

use xedeek_gpu::{
    resolve_kernels_path, resolve_pack_path, KernelCatalog, L0Error, L0Result, PagedKvBufs,
    RecordingComputeSink, SyntheticDeviceRegion, ZePayloadArg, ZebinPack,
};

/// Build or update a `Default` POD struct concisely.
macro_rules! pod {
    ($ty:ident; $($f:ident => $v:expr),* $(,)?) => {{
        let mut p = $ty::default();
        $(p.$f = $v;)*
        p
    }};
    (with $base:expr; $($f:ident => $v:expr),* $(,)?) => {{
        let mut p = $base;
        $(p.$f = $v;)*
        p
    }};
}

/// Construct a non-`Default` `*Args` struct concisely.
macro_rules! args {
    ($ty:ident; $($f:ident => $v:expr),* $(,)?) => {
        $ty { $($f: $v,)* }
    };
}

/// Assert that an op call succeeds and records at least one launch on `fx.sink`.
macro_rules! dispatched {
    ($fx:expr, $call:expr) => {{
        xedeek_gpu::ComputeSink::append_barrier(&mut $fx.sink).unwrap();
        let before = $fx.sink.launch_count();
        $call.unwrap_or_else(|e| panic!("{} failed: {e}", stringify!($call)));
        assert!(
            $fx.sink.launch_count() > before,
            "{} dispatched no kernel",
            stringify!($call)
        );
    }};
}

/// Assert that every listed call fails with `L0Error::InvalidArgument` without recording launches.
macro_rules! reject_all {
    ($sink:expr, $before:expr; $($label:literal => $call:expr),* $(,)?) => {{
        let cases: &[(&str, L0Result<()>)] = &[$(($label, $call)),*];
        super::assert_all_rejected(&$sink, $before, cases);
    }};
}

mod boundaries;
mod ops_attn_seq;
mod ops_dense_moe;

const BUF_SZ: u64 = 64 * 1024 * 1024;
const SMALL_SZ: u64 = 65_536;

/// Load real `.zebin_pack` (caching the parsed pack once) with strict `.ze_info` schema
/// enforcement when present on disk, or `KernelCatalog::mock_all()` fallback otherwise.
pub(crate) fn load_catalog() -> (KernelCatalog, bool) {
    static PACK: OnceLock<Option<ZebinPack>> = OnceLock::new();
    let pack = PACK.get_or_init(|| {
        resolve_pack_path(&resolve_kernels_path())
            .filter(|path| path.is_file())
            .map(|path| ZebinPack::from_file(&path).expect("load real .zebin_pack"))
    });
    match pack {
        Some(pack) => (
            KernelCatalog::from_zebin_pack_offline(pack)
                .expect("build offline catalog from .zebin_pack"),
            true,
        ),
        None => (KernelCatalog::mock_all(), false),
    }
}

pub(crate) struct Fixture {
    pub(crate) sink: RecordingComputeSink,
    pub(crate) b: [u64; 14],
    pub(crate) kv: PagedKvBufs,
    pub(crate) kv_host: PagedKvBufs,
    pub(crate) grp: [u64; 5],
}

impl Fixture {
    pub(crate) fn new(require_schema: bool) -> Self {
        let mut sink = RecordingComputeSink::strict()
            .with_require_schema(require_schema)
            .with_hazard_check(true);
        let b = core::array::from_fn(|i| sink.alloc_aligned(format!("b{i}"), BUF_SZ, 64).unwrap());
        let kv = alloc_paged_kv(&mut sink, "kv");
        let kv_host = alloc_paged_kv(&mut sink, "kv_host");
        let grp =
            core::array::from_fn(|i| sink.alloc_aligned(format!("g{i}"), SMALL_SZ, 64).unwrap());
        Self {
            sink,
            b,
            kv,
            kv_host,
            grp,
        }
    }

    pub(crate) fn region(&self, idx: usize) -> SyntheticDeviceRegion {
        SyntheticDeviceRegion::new(self.b[idx], BUF_SZ as usize).unwrap()
    }

    pub(crate) fn run_noop(
        &mut self,
        label: &str,
        f: impl FnOnce(&mut RecordingComputeSink) -> L0Result<()>,
    ) {
        let before = self.sink.launch_count();
        f(&mut self.sink).unwrap_or_else(|e| panic!("{label} failed: {e}"));
        assert_eq!(self.sink.launch_count(), before, "{label} must be a no-op");
    }
}

pub(crate) fn alloc_paged_kv(sink: &mut RecordingComputeSink, tag: &str) -> PagedKvBufs {
    PagedKvBufs {
        k_pages: sink
            .alloc_aligned(format!("{tag}_kp"), SMALL_SZ, 64)
            .unwrap(),
        k_scales: sink.alloc_aligned(format!("{tag}_ks"), 4_096, 64).unwrap(),
        v_pages: sink
            .alloc_aligned(format!("{tag}_vp"), SMALL_SZ, 64)
            .unwrap(),
        v_scales: sink.alloc_aligned(format!("{tag}_vs"), 4_096, 64).unwrap(),
        page_table: sink.alloc_aligned(format!("{tag}_pt"), 4_096, 64).unwrap(),
    }
}

pub(crate) fn assert_rejects_with_substr(label: &str, res: L0Result<()>, needle: &str) {
    let msg = res.expect_err(label).to_string();
    assert!(
        msg.contains(needle),
        "{label}: expected error containing {needle:?}, got {msg:?}"
    );
}

pub(crate) fn assert_all_rejected(
    sink: &RecordingComputeSink,
    before: usize,
    cases: &[(&str, L0Result<()>)],
) {
    for (label, res) in cases {
        assert!(
            matches!(res, Err(L0Error::InvalidArgument(_))),
            "{label}: expected Err(InvalidArgument), got {res:?}"
        );
    }
    assert_eq!(
        sink.launch_count(),
        before,
        "rejected calls must not record launches"
    );
}

pub(crate) fn payload_arg(
    arg_type: &str,
    arg_index: Option<u32>,
    size: u32,
    addrspace: Option<&str>,
) -> ZePayloadArg {
    ZePayloadArg {
        arg_type: arg_type.into(),
        offset: 0,
        size,
        arg_index,
        source_offset: 0,
        is_ptr: false,
        addrspace: addrspace.map(str::to_owned),
        access_type: None,
        ..ZePayloadArg::default()
    }
}
