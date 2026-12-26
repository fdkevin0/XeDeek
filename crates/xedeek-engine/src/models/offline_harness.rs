//! Shared offline [`RecordingComputeSink`] harness for model-family forward dispatch tests.

use xedeek_core::{ModelConfig, ModelFamily};
use xedeek_l0::{
    resolve_kernels_path, resolve_pack_path, ComputeSink, DeviceArena, KernelCatalog,
    RecordingComputeSink, DEFAULT_ARENA_ALIGNMENT, DEFAULT_MAX_SLAB_BYTES,
};

use crate::arena_upload::{ArenaLayout, ArenaPlanner, MaterializedArena};
use crate::causal_target::{DevSlice, ExpertByteLens, ExpertQuant};
use crate::gdn::GdnLayerWeights;
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::moe::{
    dispatch_resident_moe_step, HotExpertBiases, HotExpertSlices, MoeExecConfig, MoeExecMode,
    MoeMetaTarget, ResidentMoeBufs, RoutedStep, DEV_HOT_META_SIZE_BYTES, SIZEOF_PREFILL_MOE_META,
};
use crate::EngineError;

pub(crate) const BAD_SLICE: DevSlice = DevSlice::from_raw_test_addr(0xDEAD_BEEF_0000);

/// Builds a synthetic [`ModelConfig`] from `[layers, hidden, inter, heads, kv_heads, hd, ctx]`.
pub(crate) fn base_cfg(family: ModelFamily, d: [u32; 7]) -> ModelConfig {
    ModelConfig {
        family,
        num_hidden_layers: d[0],
        hidden_size: d[1],
        intermediate_size: d[2],
        num_attention_heads: d[3],
        num_key_value_heads: d[4],
        head_dim: d[5],
        vocab_size: 1024,
        active_lm_head_vocab: 1024,
        max_position_embeddings: d[6],
        ..ModelConfig::default()
    }
}

/// Single-pass synthetic bump allocator backed by one materialized [`DeviceArena`] slab.
pub(crate) struct Bump {
    pub(crate) arena: DeviceArena,
    slab: DevSlice,
    cur: usize,
    cap: usize,
}

impl Bump {
    pub(crate) fn sl(&mut self, bytes: usize) -> DevSlice {
        let off = self.cur.next_multiple_of(DEFAULT_ARENA_ALIGNMENT);
        self.cur = off + bytes.max(1);
        assert!(self.cur <= self.cap);
        self.slab.offset_bytes(off)
    }
    pub(crate) fn s(&mut self) -> DevSlice {
        self.sl(4 << 20)
    }
    pub(crate) fn opt(&mut self, c: bool) -> DevSlice {
        if c {
            self.s()
        } else {
            DevSlice::null()
        }
    }
    pub(crate) fn lin(&mut self, q: WeightQuant, o: usize, i: usize) -> LinearWeight {
        LinearWeight {
            quant: q,
            w: self.sl(q.qweight_bytes(o, i)),
            s: self.sl(q.scale_bytes(o, i)),
            global_scale: 1.0,
            out_features: o as i32,
            in_features: i as i32,
        }
    }
    pub(crate) fn pair(
        &mut self,
        q: WeightQuant,
        a: usize,
        b: usize,
        k: usize,
    ) -> (LinearWeight, LinearWeight) {
        let (wa, sa) = (q.qweight_bytes(a, k), q.scale_bytes(a, k));
        let mut x = self.lin(q, a + b, k);
        x.out_features = a as i32;
        let y = LinearWeight {
            w: x.w.offset_bytes(wa),
            s: x.s.offset_bytes(sa),
            out_features: b as i32,
            ..x
        };
        (x, y)
    }
    pub(crate) fn exp(
        &mut self,
        q: (ExpertQuant, ExpertQuant),
        d: [usize; 3],
        gs: bool,
    ) -> HotExpertSlices {
        let l = ExpertByteLens::compute(q.0, q.1, d[1], d[2]);
        HotExpertSlices {
            gu_qw: self.sl(d[0] * l.gu_qw),
            gu_sc: self.sl(d[0] * l.gu_sc),
            gu_gs: self.opt(gs),
            dn_qw: self.sl(d[0] * l.dn_qw),
            dn_sc: self.sl(d[0] * l.dn_sc),
            dn_gs: self.opt(gs),
        }
    }
    pub(crate) fn gdn(
        &mut self,
        gdn_idx: usize,
        cfg: &ModelConfig,
        fused: bool,
    ) -> GdnLayerWeights {
        let q = WeightQuant::W4A16G128;
        let (h, gq, gv) = (
            cfg.hidden_size as usize,
            cfg.gdn_qkv_dim() as usize,
            cfg.gdn_v_dim() as usize,
        );
        let (qkv, z) = if fused {
            self.pair(q, gq, gv, h)
        } else {
            (self.lin(q, gq, h), self.lin(q, gv, h))
        };
        GdnLayerWeights {
            gdn_idx,
            qkv,
            z: Some(z),
            a_w: self.s(),
            b_w: self.s(),
            conv_w: self.s(),
            a_log: self.s(),
            dt_bias: self.s(),
            norm_w: self.s(),
            out: self.lin(q, h, gv),
        }
    }
}

/// Shared resident MoE dispatch buffers for MLA-MoE and PagedCausal offline backends.
pub(crate) struct MoeState {
    pub(crate) cfg: MoeExecConfig,
    st: u64,
    bm: Option<u64>,
    pm: u64,
}

impl MoeState {
    pub(crate) fn new(
        env: &mut SyntheticModelHarness,
        cfg: &ModelConfig,
        n: usize,
        batch: bool,
    ) -> Self {
        let ne = cfg.moe.num_experts as usize;
        let q = (ExpertQuant::W4A16G128, ExpertQuant::W4A16G128);
        let mut c = MoeExecConfig::from_model_cfg(cfg, ne, q, 16, false);
        c.num_moe_layers = n.max(1);
        if batch {
            c.mode = MoeExecMode::Standard {
                use_dynamic_keff: true,
                enable_verify_batch: true,
            };
        }
        Self {
            cfg: c,
            st: env.alloc("st", (n * ne * 2) as u64),
            bm: batch.then(|| env.alloc("bm", DEV_HOT_META_SIZE_BYTES as u64)),
            pm: env.alloc("pm", SIZEOF_PREFILL_MOE_META as u64),
        }
    }
    pub(crate) fn dispatch<S: ComputeSink + ?Sized>(
        &self,
        cat: &KernelCatalog,
        sink: &mut S,
        step: &RoutedStep<'_>,
    ) -> Result<(), EngineError> {
        let bufs = ResidentMoeBufs {
            d_slot_row: self.st + (step.moe_idx * self.cfg.num_experts * 2) as u64,
            d_batch_meta: self.bm,
            prefill_target: MoeMetaTarget::flat_prefill(self.pm),
            biases: HotExpertBiases::default(),
        };
        let ok = dispatch_resident_moe_step(cat, sink, &self.cfg, step, bufs)?;
        ok.then_some(())
            .ok_or_else(|| EngineError::Runtime("MoE host fallback".into()))
    }
}

/// Shared offline test harness owning the `.zebin_pack` (or mock) catalog and strict sink.
pub(crate) struct SyntheticModelHarness {
    pub(crate) catalog: KernelCatalog,
    pub(crate) sink: RecordingComputeSink,
    pub(crate) has_real_pack: bool,
}

impl SyntheticModelHarness {
    pub(crate) fn open() -> Self {
        if let Some(p) = resolve_pack_path(&resolve_kernels_path()).filter(|p| p.is_file()) {
            let pack = xedeek_l0::ZebinPack::from_file(&p).expect("load .zebin_pack");
            let catalog = KernelCatalog::from_zebin_pack_offline(&pack).expect("catalog");
            Self {
                catalog,
                sink: RecordingComputeSink::strict().with_require_schema(true),
                has_real_pack: true,
            }
        } else {
            Self {
                catalog: KernelCatalog::mock_all(),
                sink: RecordingComputeSink::strict(),
                has_real_pack: false,
            }
        }
    }
    pub(crate) fn alloc(&mut self, l: &str, b: u64) -> u64 {
        self.sink.alloc(l, b.max(64)).unwrap()
    }
    pub(crate) fn alloc2(&mut self, l: &str, b: u64) -> [u64; 2] {
        [self.alloc(l, b), self.alloc(l, b)]
    }
    pub(crate) fn rope(&mut self, ctx: usize, rot: usize, eb: usize) -> (u64, u64) {
        let [a, b] = self.alloc2("rope", (ctx * (rot / 2) * eb) as u64);
        (a, b)
    }
    pub(crate) fn bump(&mut self, l: &str, cap: usize) -> Bump {
        let mut arena = DeviceArena::new();
        let alloc = arena.reserve(cap).unwrap();
        let base = self.alloc(l, arena.total_reserved_bytes() as u64);
        arena.materialize_synthetic(base).unwrap();
        let slab = DevSlice::from_alloc(&arena, alloc).unwrap();
        Bump {
            arena,
            slab,
            cur: 0,
            cap,
        }
    }
    pub(crate) fn weights(&mut self) -> Bump {
        self.bump("w", DEFAULT_MAX_SLAB_BYTES)
    }
    pub(crate) fn mat(&mut self, l: &str, p: ArenaPlanner) -> MaterializedArena {
        let base = self.alloc(l, p.total_reserved_bytes() as u64);
        p.materialize_synthetic(base).unwrap()
    }
    pub(crate) fn layout<L: ArenaLayout>(&mut self, l: &str, spec: L::Spec) -> (DeviceArena, L) {
        let mut p = ArenaPlanner::default_arena();
        let plan = L::plan(&mut p, spec).unwrap();
        let m = self.mat(l, p);
        let s = m.resolve_layout::<L>(plan).unwrap();
        (m.into_arena(), s)
    }
    pub(crate) fn layout_vec<L: ArenaLayout>(
        &mut self,
        l: &str,
        specs: impl IntoIterator<Item = L::Spec>,
    ) -> (DeviceArena, Vec<L>) {
        let mut p = ArenaPlanner::default_arena();
        let plans: Vec<_> = specs
            .into_iter()
            .map(|s| p.reserve_layout::<L>(s).unwrap())
            .collect();
        let m = self.mat(l, p);
        let s = m.resolve_vec::<L>(plans).unwrap();
        (m.into_arena(), s)
    }
    pub(crate) fn assert_pack(&self) {
        let on_disk = resolve_pack_path(&resolve_kernels_path()).is_some_and(|p| p.is_file());
        assert_eq!(self.has_real_pack, on_disk);
    }
    pub(crate) fn assert_branches(&self, start: usize, exp: &str, no: &str) {
        let ls = &self.sink.launches()[start..];
        assert!(exp.is_empty() || !ls.is_empty(), "expected launches");
        for p in exp.split_whitespace() {
            assert!(ls.iter().any(|l| l.kernel_name.contains(p)), "{p}");
        }
        for p in no.split_whitespace() {
            assert!(!ls.iter().any(|l| l.kernel_name.contains(p)), "!{p}");
        }
    }
    pub(crate) fn rotate(&mut self, arena: &mut DeviceArena) -> usize {
        let before = self.sink.launch_count();
        arena.reset().unwrap();
        let _ = arena.reserve(4096).unwrap();
        let fresh = self.alloc("rot", 4096);
        arena.materialize_synthetic(fresh).unwrap();
        before
    }
}

pub(crate) fn assert_err(res: Result<(), EngineError>, needle: &str) {
    let e = res.expect_err(needle).to_string();
    assert!(e.contains(needle), "expected `{needle}`, got `{e}`");
}

macro_rules! check_run {
    ($env:expr, $run:expr, $exp:expr, $no:expr) => {{
        let s = $env.sink.launch_count();
        $run.unwrap();
        $env.assert_branches(s, $exp, $no);
    }};
}

macro_rules! assert_strict_boundaries {
    ($env:expr, $ws_arena:expr, $slice:expr, $run:expr, $no_after:expr) => {{
        $env.assert_pack();
        let saved = std::mem::replace(&mut $slice, $crate::models::offline_harness::BAD_SLICE);
        $crate::models::offline_harness::assert_err($run, "outside all");
        $slice = saved;
        let before = $env.rotate(&mut $ws_arena);
        $crate::models::offline_harness::assert_err($run, "arena");
        if $no_after.is_empty() {
            assert_eq!($env.sink.launch_count(), before);
        } else {
            $env.assert_branches(before, "", $no_after);
        }
    }};
}
pub(crate) use {assert_strict_boundaries, check_run};
