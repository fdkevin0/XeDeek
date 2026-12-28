//! Offline tests for [`CompiledProgram`], peephole fusion, [`CompiledEngine`] (`B=1` & `B=2`
//! continuous batching, `rewind_keep`, L2 NVMe `DirectBlockIo` roundtrip, `DC-Box` sparse mode,
//! `OpProfiler`, `CommandListGraph` arena bindings), and Tiny FP32 CPU reference numerical parity.

use xedeek_core::arch::{EngineRoute, ModelPlan};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, ModelFamily};
use xedeek_l0::DeviceArena;

use crate::causal_target::{argmax_tie_smallest, ExpertQuant};
use crate::kv::dc_box::{
    compact_sparse_page_table, select_pages_dual_channel, DcBoxConfig, DcBoxIndex,
};
use crate::kv::nvme_cache::NvmeStateCache;
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::WeightQuant;
use crate::models::offline_harness::*;
use crate::prefix_cache::inkling_l1::LoopedL1RestorePlan;
use crate::prefix_cache::RewindKeepConfig;
use crate::state::{SnapshotMask, StateArena};
use crate::telemetry::op_profiler::OpClass;
use crate::EngineError;

use super::super::exec::{execute_program, record_decode_step_into_sink};
use super::super::loader::build_compiled_state_layout;
use super::super::*;

struct CompiledHarness {
    env: SyntheticModelHarness,
    cfg: ModelConfig,
    program: CompiledProgram,
    weight_arena: DeviceArena,
    state_arena: StateArena,
    ws_arena: DeviceArena,
    norm_weights: Vec<DevSlice>,
    ws: CompiledWsSlices,
    layers: Vec<CompiledLayerWeights>,
    kv_planes: Vec<CompiledQuadIds>,
    addrs: CompiledStaticAddrs,
    max_slots: usize,
    sparse_overrides: Vec<Option<CompiledSparseOverride>>,
}

impl CompiledHarness {
    fn open(max_slots: usize) -> Self {
        let mut env = SyntheticModelHarness::open();
        let mut cfg = base_cfg(ModelFamily::GptOssMoe, [2, 320, 256, 4, 2, 64, 256]);
        cfg.mixer.swa_window_size = 128;
        cfg.mixer.global_attn_stride = 2;
        cfg.mixer.attn_sinks = true;
        cfg.moe.moe_intermediate_size = 256;
        cfg.moe.num_experts = 8;
        cfg.moe.num_experts_per_tok = 2;
        cfg.moe.swiglu_limit = 7.0;
        let plan = ModelPlan::from_config(&cfg).unwrap();
        assert_eq!(plan.route(), EngineRoute::Compiled);

        let sb = build_compiled_state_layout(&plan, &cfg, 256, 16, max_slots).unwrap();
        let (state_layout, kv_planes, wins, swa_ring_cap) =
            (sb.layout, sb.kv_planes, sb.windows, sb.swa_ring_cap);
        let program = CompiledProgram::compile(
            &plan,
            &LowerConfig {
                pad_k: 384,
                swa_ring_cap,
                kv_quant: KvQuantMode::Q8_0,
                use_gpt_oss_swiglu: true,
            },
        )
        .unwrap();

        let state_base = env.alloc(
            "state",
            (state_layout.total_reserved_bytes() + 65_536) as u64,
        );
        let state_arena = state_layout.materialize_synthetic(state_base).unwrap();
        let (ws_arena, ws) = env.layout::<CompiledWsSlices>(
            "ws",
            compiled_ws_spec_full(&cfg, 384, 16, cfg.qkv_dim() as usize, false),
        );

        let (qd, qkvd) = (cfg.q_dim() as usize, cfg.qkv_dim() as usize);
        let (q, eq) = (
            WeightQuant::Q8G128,
            (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
        );
        let mut w = env.weights();
        let mut norm_weights = Vec::with_capacity(wins.len() * 2 + 1);
        let layers = wins
            .into_iter()
            .map(|window| {
                norm_weights.push(w.s());
                norm_weights.push(w.s());
                CompiledLayerWeights {
                    token_mixer: TokenMixerWeights::Gqa(GqaLayerWeights::from_linear_qkv(
                        w.lin(q, qkvd, 384),
                        w.s(),
                        w.lin(q, 320, qd),
                        w.s(),
                        w.s(),
                        window,
                    )),
                    channel_mixer: ChannelMixerWeights::Moe(MoeLayerWeights {
                        router_w: w.s(),
                        router_bias: w.s(),
                        quants: (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
                        experts: w.exp(eq, [8, 320, 256], false),
                        experts_gu_bias: w.s(),
                        experts_dn_bias: w.s(),
                        shared_mlp: None,
                    }),
                }
            })
            .collect();
        norm_weights.push(w.s());

        let fp = 256usize.div_ceil(KV_PAGE_TOKENS);
        let (rope_cos, rope_sin) = env.rope(256, COMPILED_HEAD_DIM_GQA64, 2);
        let addrs = CompiledStaticAddrs::uniform(
            rope_cos,
            rope_sin,
            env.alloc("pt", (fp * 4) as u64),
            env.alloc("st", (2 * 8 * 2) as u64),
        );
        let sparse_overrides = vec![None; program.num_visits() * max_slots];
        Self {
            env,
            cfg,
            program,
            weight_arena: w.arena,
            state_arena,
            ws_arena,
            norm_weights,
            ws,
            layers,
            kv_planes,
            addrs,
            max_slots,
            sparse_overrides,
        }
    }

    fn run_with(
        &mut self,
        batch: ExecBatch<'_>,
        lm_mode: CompiledLmMode,
        use_sparse: bool,
        patches: Option<&mut Vec<MutableDecodePatch>>,
    ) -> Result<xedeek_l0::GraphArenaBindings, EngineError> {
        let ops = self.program.ops_for_m(batch.m());
        let sparse_overrides = if use_sparse {
            SparseOverrideSource::Slice(&self.sparse_overrides, self.max_slots)
        } else {
            SparseOverrideSource::None
        };
        let mut ctx = args!(CompiledDispatchCtx;
            catalog: &self.env.catalog, cfg: &self.cfg, weight_arena: &mut self.weight_arena,
            state_arena: &self.state_arena, ws_arena: &mut self.ws_arena, norm_weights: &self.norm_weights,
            wide_conns: &[], wide_readout_w: DevSlice::null(),
            dhc_hc: &[], dhc_final: DhcFinalWeights::default(), dhc_exec: DhcExecFlags::default(),
            gdn_rec_alt_addr: 0, gdn_rec_swapped: false,
            layers: &self.layers, kv: CompiledKvView::Arena { kv_planes: &self.kv_planes, page_table: self.addrs.page_table, kv_quant: KvQuantMode::Q8_0 },
            gdn_planes: None, qsa_k_idx_planes: &[], gdp_planes: &[], dsa_planes: &[], ws: &self.ws, nvfp4_seq: None, addrs: self.addrs, sparse_overrides: sparse_overrides,
            pad_k: 384, prefill_chunk_m: 16, batch: batch, lm_mode: lm_mode,
            moe_pass: if batch.m() == 1 { MoePass::Decode } else { MoePass::Prefill },
            moe_top_p: 1.0, moe_min_k: self.cfg.moe.num_experts_per_tok as i32,
            capture_aux: false, record_gdn_replay: false, record_gdp_snaps: false, probe_blocks: &[],
            spec_rollback: None, attn_res: None, mutable_patches: patches);
        record_decode_step_into_sink(ops, &mut ctx, &mut self.env.sink)
    }

    fn run_single(&mut self, slot: usize, m: usize, pos: usize) -> Result<(), EngineError> {
        self.run_with(
            ExecBatch::Single {
                slot,
                m,
                pos_start: pos,
            },
            CompiledLmMode::LastOnly {
                write_logits_f32: false,
            },
            true,
            None,
        )
        .map(|_| ())
    }

    fn run_batch(&mut self, slots: &[usize], positions: &[usize]) -> Result<(), EngineError> {
        self.run_with(
            ExecBatch::Multi { slots, positions },
            CompiledLmMode::AllRows,
            true,
            None,
        )
        .map(|_| ())
    }
}

fn count_launches(h: &CompiledHarness, start: usize, substr: &str) -> usize {
    h.env.sink.launches()[start..]
        .iter()
        .filter(|l| l.kernel_name.contains(substr))
        .count()
}

fn verify_nvme_roundtrip_segments(
    state_arena: &StateArena,
    slot: usize,
    tokens: &[i32],
    wrong_fp: &str,
) {
    let dir = tempfile::tempdir().unwrap();
    let segs = state_arena.snapshot_segments(slot, tokens.len(), SnapshotMask::Full);
    assert_eq!(segs.len(), 8);
    let lens: Vec<usize> = segs.iter().map(|s| s.byte_len).collect();
    let total: usize = lens.iter().sum();
    let payload: Vec<u8> = (0..total).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
    {
        let cache =
            NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, "compiled-fp-v1".into()).unwrap();
        cache.store_bytes(tokens, payload.clone(), None);
        cache.flush();
    }
    let mut query = tokens.to_vec();
    query.push(999);
    let reopened =
        NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, "compiled-fp-v1".into()).unwrap();
    let loaded = reopened
        .find_and_load_segments(&query, tokens.len(), true, |_| Some(lens.clone()))
        .expect("L2 NVMe checkpoint hit");
    assert_eq!(loaded.token_count(), tokens.len());
    let restored: Vec<u8> = loaded
        .segments()
        .unwrap()
        .into_iter()
        .flatten()
        .copied()
        .collect();
    assert_eq!(restored, payload);
    assert_eq!(reopened.hits(), 1);

    let mismatch = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, wrong_fp.into()).unwrap();
    assert!(mismatch
        .find_and_load_segments(&query, tokens.len(), true, |_| Some(lens.clone()))
        .is_none());
}

// ============================================================================
// Independent Tiny FP32 CPU Reference & CompiledProgram FP32 Semantic Evaluator
// ============================================================================

struct TinyRng(u64);
impl TinyRng {
    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let u = (((z ^ (z >> 31)) >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }
}

struct TinyGptOssWeights {
    h: usize,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    inter: usize,
    ne: usize,
    top_k: usize,
    vocab: usize,
    eps: f32,
    theta: f32,
    swiglu_limit: f32,
    embed: Vec<f32>,
    norms: Vec<Vec<f32>>,
    qkv_w: Vec<Vec<f32>>,
    qkv_b: Vec<Vec<f32>>,
    o_w: Vec<Vec<f32>>,
    o_b: Vec<Vec<f32>>,
    sinks: Vec<Vec<f32>>,
    router_w: Vec<Vec<f32>>,
    router_b: Vec<Vec<f32>>,
    exp_gu_w: Vec<Vec<f32>>,
    exp_gu_b: Vec<Vec<f32>>,
    exp_dn_w: Vec<Vec<f32>>,
    exp_dn_b: Vec<Vec<f32>>,
    lm_head: Vec<f32>,
    windows: Vec<usize>,
}

impl TinyGptOssWeights {
    fn synthetic(seed: u64) -> (ModelConfig, ModelPlan, Self) {
        let mut rng = TinyRng(seed);
        let (nl, h, n_heads, n_kv, hd, inter, ne, top_k, vocab) = (2, 64, 4, 2, 64, 64, 4, 2, 32);
        let mut cfg = base_cfg(
            ModelFamily::GptOssMoe,
            [
                nl as u32,
                h as u32,
                inter as u32,
                n_heads as u32,
                n_kv as u32,
                hd as u32,
                64,
            ],
        );
        cfg.vocab_size = vocab as u32;
        cfg.active_lm_head_vocab = vocab as u32;
        cfg.mixer.swa_window_size = 2;
        cfg.mixer.global_attn_stride = 2;
        cfg.mixer.attn_sinks = true;
        cfg.moe.moe_intermediate_size = inter as u32;
        cfg.moe.num_experts = ne as u32;
        cfg.moe.num_experts_per_tok = top_k as u32;
        cfg.moe.swiglu_limit = 7.0;
        cfg.rms_norm_eps = 1e-5;
        cfg.rope_theta = 10_000.0;
        let plan = ModelPlan::from_config(&cfg).unwrap();

        let (q_dim, qkv_dim) = (n_heads * hd, (n_heads + 2 * n_kv) * hd);
        let mut norms = Vec::new();
        let (mut qkv_w, mut qkv_b, mut o_w, mut o_b, mut sinks) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut router_w, mut router_b) = (Vec::new(), Vec::new());
        let (mut exp_gu_w, mut exp_gu_b, mut exp_dn_w, mut exp_dn_b) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..nl {
            norms.push(rng.vec(h, 0.2).into_iter().map(|v| 1.0 + v).collect());
            norms.push(rng.vec(h, 0.2).into_iter().map(|v| 1.0 + v).collect());
            qkv_w.push(rng.vec(qkv_dim * h, 0.15));
            qkv_b.push(rng.vec(qkv_dim, 0.05));
            o_w.push(rng.vec(h * q_dim, 0.15));
            o_b.push(rng.vec(h, 0.05));
            sinks.push(rng.vec(n_heads, 0.3));
            router_w.push(rng.vec(ne * h, 0.2));
            router_b.push(rng.vec(ne, 0.05));
            exp_gu_w.push(rng.vec(ne * 2 * inter * h, 0.12));
            exp_gu_b.push(rng.vec(ne * 2 * inter, 0.04));
            exp_dn_w.push(rng.vec(ne * h * inter, 0.12));
            exp_dn_b.push(rng.vec(ne * h, 0.04));
        }
        norms.push(rng.vec(h, 0.2).into_iter().map(|v| 1.0 + v).collect());
        let weights = Self {
            h,
            n_heads,
            n_kv,
            hd,
            inter,
            ne,
            top_k,
            vocab,
            eps: cfg.rms_norm_eps,
            theta: cfg.rope_theta,
            swiglu_limit: cfg.moe.swiglu_limit,
            embed: rng.vec(vocab * h, 0.3),
            norms,
            qkv_w,
            qkv_b,
            o_w,
            o_b,
            sinks,
            router_w,
            router_b,
            exp_gu_w,
            exp_gu_b,
            exp_dn_w,
            exp_dn_b,
            lm_head: rng.vec(vocab * h, 0.15),
            windows: vec![2, 0],
        };
        (cfg, plan, weights)
    }
}

fn fp32_rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter().zip(w).map(|(&xv, &wv)| xv * inv * wv).collect()
}

fn fp32_matvec(w: &[f32], x: &[f32], rows: usize, cols: usize, bias: Option<&[f32]>) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = bias.map_or(0.0, |b| b[r]);
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
    out
}

fn fp32_rope(v: &mut [f32], pos: usize, hd: usize, theta: f32) {
    let half = hd / 2;
    for i in 0..half {
        let freq = 1.0 / theta.powf((2 * i) as f32 / hd as f32);
        let ang = (pos as f32) * freq;
        let (s, c) = ang.sin_cos();
        let (x0, x1) = (v[i], v[i + half]);
        v[i] = x0 * c - x1 * s;
        v[i + half] = x1 * c + x0 * s;
    }
}

fn fp32_gqa_sink(
    q_rot: &[f32],
    k_hist: &[Vec<f32>],
    v_hist: &[Vec<f32>],
    sinks: &[f32],
    (n_heads, n_kv, hd, swa_window): (usize, usize, usize, usize),
) -> Vec<f32> {
    let gqa_ratio = n_heads / n_kv;
    let scale = 1.0 / (hd as f32).sqrt();
    let kv_len = k_hist.len();
    let kv_start = if swa_window > 0 && kv_len > swa_window {
        kv_len - swa_window
    } else {
        0
    };
    let mut out = vec![0.0f32; n_heads * hd];
    for h_idx in 0..n_heads {
        let kvh = h_idx / gqa_ratio;
        let qh = &q_rot[h_idx * hd..(h_idx + 1) * hd];
        let mut scores = Vec::with_capacity(kv_len - kv_start + 1);
        for k_row in &k_hist[kv_start..kv_len] {
            let kh = &k_row[kvh * hd..(kvh + 1) * hd];
            let dot: f32 = qh.iter().zip(kh).map(|(&a, &b)| a * b).sum();
            scores.push(dot * scale);
        }
        scores.push(sinks[h_idx]);
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let inv_sum = 1.0 / exps.iter().sum::<f32>();
        let oh = &mut out[h_idx * hd..(h_idx + 1) * hd];
        for (idx, t) in (kv_start..kv_len).enumerate() {
            let p = exps[idx] * inv_sum;
            let vh = &v_hist[t][kvh * hd..(kvh + 1) * hd];
            for d in 0..hd {
                oh[d] += p * vh[d];
            }
        }
    }
    out
}

fn fp32_gpt_oss_moe(w: &TinyGptOssWeights, l: usize, x: &[f32]) -> Vec<f32> {
    let logits = fp32_matvec(&w.router_w[l], x, w.ne, w.h, Some(&w.router_b[l]));
    let mut order: Vec<usize> = (0..w.ne).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    let top = &order[..w.top_k];
    let max_l = top
        .iter()
        .map(|&e| logits[e])
        .fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = top.iter().map(|&e| (logits[e] - max_l).exp()).collect();
    let inv_s = 1.0 / exps.iter().sum::<f32>();
    let mut acc = vec![0.0f32; w.h];
    for (&eid, &ew) in top.iter().zip(&exps) {
        let wt = ew * inv_s;
        let gu_w = &w.exp_gu_w[l][eid * 2 * w.inter * w.h..(eid + 1) * 2 * w.inter * w.h];
        let gu_b = &w.exp_gu_b[l][eid * 2 * w.inter..(eid + 1) * 2 * w.inter];
        let gu = fp32_matvec(gu_w, x, 2 * w.inter, w.h, Some(gu_b));
        let mut mid = vec![0.0f32; w.inter];
        for i in 0..w.inter {
            let g = gu[i].min(w.swiglu_limit);
            let u = gu[w.inter + i].clamp(-w.swiglu_limit, w.swiglu_limit);
            let sig = 1.0 / (1.0 + (-GPT_OSS_SWIGLU_ALPHA * g).exp());
            mid[i] = g * sig * (u + 1.0);
        }
        let dn_w = &w.exp_dn_w[l][eid * w.h * w.inter..(eid + 1) * w.h * w.inter];
        let dn_b = &w.exp_dn_b[l][eid * w.h..(eid + 1) * w.h];
        let y = fp32_matvec(dn_w, &mid, w.h, w.inter, Some(dn_b));
        for d in 0..w.h {
            acc[d] += wt * y[d];
        }
    }
    acc
}

/// Independent textbook FP32 reference forward over `tokens`, returning final-token logits.
fn eval_independent_gpt_oss_ref(w: &TinyGptOssWeights, tokens: &[i32]) -> Vec<f32> {
    let nl = w.windows.len();
    let (q_dim, kv_dim) = (w.n_heads * w.hd, w.n_kv * w.hd);
    let mut k_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); nl];
    let mut v_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); nl];
    let mut last_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        let mut res = w.embed[tok as usize * w.h..(tok as usize + 1) * w.h].to_vec();
        for l in 0..nl {
            let x = fp32_rmsnorm(&res, &w.norms[l * 2], w.eps);
            let mut qkv = fp32_matvec(&w.qkv_w[l], &x, q_dim + 2 * kv_dim, w.h, Some(&w.qkv_b[l]));
            for head in 0..w.n_heads {
                fp32_rope(&mut qkv[head * w.hd..(head + 1) * w.hd], pos, w.hd, w.theta);
            }
            for kvh in 0..w.n_kv {
                let off = q_dim + kvh * w.hd;
                fp32_rope(&mut qkv[off..off + w.hd], pos, w.hd, w.theta);
            }
            let q_rot = qkv[..q_dim].to_vec();
            k_hist[l].push(qkv[q_dim..q_dim + kv_dim].to_vec());
            v_hist[l].push(qkv[q_dim + kv_dim..q_dim + 2 * kv_dim].to_vec());
            let attn = fp32_gqa_sink(
                &q_rot,
                &k_hist[l],
                &v_hist[l],
                &w.sinks[l],
                (w.n_heads, w.n_kv, w.hd, w.windows[l]),
            );
            let o = fp32_matvec(&w.o_w[l], &attn, w.h, q_dim, Some(&w.o_b[l]));
            for d in 0..w.h {
                res[d] += o[d];
            }
            let x2 = fp32_rmsnorm(&res, &w.norms[l * 2 + 1], w.eps);
            let moe_y = fp32_gpt_oss_moe(w, l, &x2);
            for d in 0..w.h {
                res[d] += moe_y[d];
            }
        }
        let fn_x = fp32_rmsnorm(&res, w.norms.last().unwrap(), w.eps);
        last_logits = fp32_matvec(&w.lm_head, &fn_x, w.vocab, w.h, None);
    }
    last_logits
}

fn apply_qkv_rope(buf: &mut [f32], pos: usize, w: &TinyGptOssWeights) {
    let q_dim = w.n_heads * w.hd;
    for head in 0..w.n_heads {
        fp32_rope(&mut buf[head * w.hd..(head + 1) * w.hd], pos, w.hd, w.theta);
    }
    for kvh in 0..w.n_kv {
        let off = q_dim + kvh * w.hd;
        fp32_rope(&mut buf[off..off + w.hd], pos, w.hd, w.theta);
    }
}

type LayerKvHist = [Vec<Vec<f32>>];

fn eval_attn_op_step(
    op: FusedOp,
    w: &TinyGptOssWeights,
    pos: usize,
    slots: &mut [Vec<f32>; 8],
    (k_hist, v_hist): (&mut LayerKvHist, &mut LayerKvHist),
) {
    let (q_dim, kv_dim) = (w.n_heads * w.hd, w.n_kv * w.hd);
    match op {
        FusedOp::QkvProj { layer, src, dst } => {
            let l = layer as usize;
            let x = &slots[src as usize][..w.h];
            slots[dst as usize] =
                fp32_matvec(&w.qkv_w[l], x, q_dim + 2 * kv_dim, w.h, Some(&w.qkv_b[l]));
        }
        FusedOp::Rope { qkv, q_rot, .. } => {
            apply_qkv_rope(&mut slots[qkv as usize], pos, w);
            slots[q_rot as usize] = slots[qkv as usize][..q_dim].to_vec();
        }
        FusedOp::KvWrite { visit, qkv, .. } => {
            let buf = &slots[qkv as usize];
            k_hist[visit as usize].push(buf[q_dim..q_dim + kv_dim].to_vec());
            v_hist[visit as usize].push(buf[q_dim + kv_dim..q_dim + 2 * kv_dim].to_vec());
        }
        FusedOp::FusedQkvRopeKvWrite {
            layer,
            visit,
            src,
            qkv,
            q_rot,
            ..
        } => {
            let l = layer as usize;
            let x = &slots[src as usize][..w.h];
            let mut buf = fp32_matvec(&w.qkv_w[l], x, q_dim + 2 * kv_dim, w.h, Some(&w.qkv_b[l]));
            apply_qkv_rope(&mut buf, pos, w);
            slots[q_rot as usize] = buf[..q_dim].to_vec();
            k_hist[visit as usize].push(buf[q_dim..q_dim + kv_dim].to_vec());
            v_hist[visit as usize].push(buf[q_dim + kv_dim..q_dim + 2 * kv_dim].to_vec());
            slots[qkv as usize] = buf;
        }
        FusedOp::GqaAttention {
            layer,
            visit,
            q_rot,
            out,
            swa_window,
            ..
        } => {
            slots[out as usize] = fp32_gqa_sink(
                &slots[q_rot as usize],
                &k_hist[visit as usize],
                &v_hist[visit as usize],
                &w.sinks[layer as usize],
                (w.n_heads, w.n_kv, w.hd, swa_window as usize),
            );
        }
        FusedOp::LinearProj { layer, src, dst } => {
            let l = layer as usize;
            slots[dst as usize] =
                fp32_matvec(&w.o_w[l], &slots[src as usize], w.h, q_dim, Some(&w.o_b[l]));
        }
        FusedOp::OProjAddResidual { layer, src, acc } => {
            let l = layer as usize;
            let o = fp32_matvec(&w.o_w[l], &slots[src as usize], w.h, q_dim, Some(&w.o_b[l]));
            slots[acc as usize]
                .iter_mut()
                .zip(&o)
                .for_each(|(a, b)| *a += *b);
        }
        _ => unreachable!(),
    }
}

fn eval_compiled_op_step(
    op: FusedOp,
    w: &TinyGptOssWeights,
    (pos, tok): (usize, i32),
    slots: &mut [Vec<f32>; 8],
    hist: (&mut LayerKvHist, &mut LayerKvHist),
    last_logits: &mut Vec<f32>,
) {
    match op {
        FusedOp::EmbedLookup { dst } => {
            slots[dst as usize] = w.embed[tok as usize * w.h..(tok as usize + 1) * w.h].to_vec();
        }
        FusedOp::RmsNorm { src, norm, dst } => {
            slots[dst as usize] =
                fp32_rmsnorm(&slots[src as usize], &w.norms[norm as usize], w.eps);
        }
        FusedOp::ZeroPadRows {
            src, dst, dst_cols, ..
        } => {
            let mut v = slots[src as usize].clone();
            v.resize(dst_cols as usize, 0.0);
            slots[dst as usize] = v;
        }
        FusedOp::AddResidual { acc, addend } => {
            let add = slots[addend as usize].clone();
            slots[acc as usize]
                .iter_mut()
                .zip(&add)
                .for_each(|(a, b)| *a += *b);
        }
        FusedOp::FusedResidualRmsNorm {
            acc,
            addend,
            norm,
            norm_dst,
        } => {
            let add = slots[addend as usize].clone();
            slots[acc as usize]
                .iter_mut()
                .zip(&add)
                .for_each(|(a, b)| *a += *b);
            slots[norm_dst as usize] =
                fp32_rmsnorm(&slots[acc as usize], &w.norms[norm as usize], w.eps);
        }
        FusedOp::QkvProj { .. }
        | FusedOp::Rope { .. }
        | FusedOp::KvWrite { .. }
        | FusedOp::FusedQkvRopeKvWrite { .. }
        | FusedOp::GqaAttention { .. }
        | FusedOp::LinearProj { .. }
        | FusedOp::OProjAddResidual { .. } => eval_attn_op_step(op, w, pos, slots, hist),
        FusedOp::MoeBlock {
            layer, src, acc, ..
        } => {
            let y = fp32_gpt_oss_moe(w, layer as usize, &slots[src as usize]);
            slots[acc as usize]
                .iter_mut()
                .zip(&y)
                .for_each(|(a, b)| *a += *b);
        }
        FusedOp::LmHeadArgmax { src } => {
            *last_logits = fp32_matvec(&w.lm_head, &slots[src as usize][..w.h], w.vocab, w.h, None);
        }
        FusedOp::FusedFinalNormLmHead {
            src,
            norm,
            norm_dst,
        } => {
            slots[norm_dst as usize] =
                fp32_rmsnorm(&slots[src as usize], &w.norms[norm as usize], w.eps);
            *last_logits = fp32_matvec(
                &w.lm_head,
                &slots[norm_dst as usize][..w.h],
                w.vocab,
                w.h,
                None,
            );
        }
        FusedOp::DenseMlp { .. }
        | FusedOp::GdnRecurrent { .. }
        | FusedOp::LoopPassPrep(..)
        | FusedOp::AttnResDepthNorm(..)
        | FusedOp::SwaRelAttn { .. }
        | FusedOp::OProjSconvRes(..)
        | FusedOp::MoeSconvBlock(..)
        | FusedOp::MlaAttention { .. }
        | FusedOp::SharedExpert { .. }
        | FusedOp::FusedAttnResFinalLmHead(..)
        | FusedOp::WideResInit(..)
        | FusedOp::WideResReadNorm(..)
        | FusedOp::WideResWrite(..)
        | FusedOp::WideResReadout
        | FusedOp::GdpRecurrent(..)
        | FusedOp::DsaAttention(..)
        | FusedOp::DenseRelu2Mlp(..)
        | FusedOp::LatentMoeRoute(..)
        | FusedOp::LatentSharedExpert(..)
        | FusedOp::LatentMoeFinish(..)
        | FusedOp::PleInject { .. }
        | FusedOp::DhcInputMix { .. }
        | FusedOp::QsaAttention { .. }
        | FusedOp::DhcBlockInject { .. }
        | FusedOp::DhcMoeBlock { .. }
        | FusedOp::DhcFinalCollapse { .. } => unreachable!(),
    }
}

/// Executes any `&[FusedOp]` tape (unfused OR peephole-fused) op-by-op in FP32.
fn eval_compiled_ops_fp32(ops: &[FusedOp], w: &TinyGptOssWeights, tokens: &[i32]) -> Vec<f32> {
    let nl = w.windows.len();
    let mut k_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); nl];
    let mut v_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); nl];
    let mut last_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        let mut slots: [Vec<f32>; 8] = Default::default();
        for &op in ops {
            eval_compiled_op_step(
                op,
                w,
                (pos, tok),
                &mut slots,
                (&mut k_hist, &mut v_hist),
                &mut last_logits,
            );
        }
    }
    last_logits
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

// ============================================================================
// Linear Offline Unit Tests (strict test-hygiene: 0 control flow inside #[test])
// ============================================================================

#[test]
fn peephole_fusion_reduces_ops_and_preserves_residual_norm_fusion() {
    let mut cfg = base_cfg(ModelFamily::GptOssMoe, [4, 320, 256, 4, 2, 64, 256]);
    cfg.mixer.swa_window_size = 128;
    cfg.mixer.global_attn_stride = 2;
    cfg.mixer.attn_sinks = true;
    cfg.moe.moe_intermediate_size = 256;
    cfg.moe.num_experts = 8;
    cfg.moe.num_experts_per_tok = 2;
    cfg.moe.swiglu_limit = 7.0;
    let plan = ModelPlan::from_config(&cfg).unwrap();
    let prog = CompiledProgram::compile(
        &plan,
        &LowerConfig {
            pad_k: 384,
            swa_ring_cap: 640,
            kv_quant: KvQuantMode::Q8_0,
            use_gpt_oss_swiglu: true,
        },
    )
    .unwrap();

    let ds = prog.decode_stats();
    let ps = prog.prefill_stats();
    assert_eq!(ds.ops_before, prog.unfused_op_count());
    assert!(ds.ops_after < ds.ops_before);
    assert_eq!(ds.pad_elisions, 5);
    assert_eq!(ds.qkv_rope_kv_fusions, 4);
    assert_eq!(ds.oproj_residual_fusions, 4);
    assert_eq!(ds.final_norm_lm_head_fusions, 1);
    assert_eq!(ps.pad_elisions, 0);
    assert_eq!(ps.qkv_rope_kv_fusions, 4);
    assert_eq!(ps.oproj_residual_fusions, 4);
    assert_eq!(ps.final_norm_lm_head_fusions, 1);

    // Explicit AddResidual + RmsNorm -> FusedResidualRmsNorm rule verification.
    let raw_rn = vec![
        FusedOp::AddResidual {
            acc: WsSlot::Residual,
            addend: WsSlot::MlpOut,
        },
        FusedOp::RmsNorm {
            src: WsSlot::Residual,
            norm: 1,
            dst: WsSlot::Norm,
        },
    ];
    let (fused_rn, rn_stats) = peephole_fuse(raw_rn, true);
    assert_eq!(rn_stats.residual_norm_fusions, 1);
    assert_eq!(
        fused_rn,
        vec![FusedOp::FusedResidualRmsNorm {
            acc: WsSlot::Residual,
            addend: WsSlot::MlpOut,
            norm: 1,
            norm_dst: WsSlot::Norm,
        }]
    );
}

#[test]
fn compiled_engine_decode_prefill_strict_boundaries_and_continuous_batching() {
    let mut h = CompiledHarness::open(2);
    check_run!(
        h.env,
        h.run_single(0, 1, 12),
        "gqa64_sink_decode moe_mxfp4_gate_up_swiglu_impl",
        "zero_pad_rows_f16"
    );
    check_run!(
        h.env,
        h.run_single(0, 16, 0),
        "zero_pad_rows_f16 gqa64_sink_prefill moe_mxfp4_gate_up_swiglu_grouped",
        "gqa64_sink_decode"
    );

    // Continuous batching B = 2 across distinct StateArena slots [0, 1] at positions [5, 19].
    let start = h.env.sink.launch_count();
    h.run_batch(&[0, 1], &[5, 19]).unwrap();
    h.env.assert_branches(
        start,
        "zero_pad_rows_f16 qkv_bias_rope_kvwrite_64 gqa64_sink_decode moe_mxfp4_gate_up_swiglu_grouped",
        "gqa64_sink_prefill",
    );
    assert_eq!(count_launches(&h, start, "gqa64_sink_decode"), 4);
    assert_eq!(count_launches(&h, start, "qkv_bias_rope_kvwrite_64"), 4);

    assert_strict_boundaries!(
        h.env,
        h.ws_arena,
        h.ws.d_router_ids,
        h.run_single(0, 1, 0),
        ""
    );
}

#[test]
fn compiled_engine_rewind_keep_l2_nvme_dc_box_profiler_and_graph_bindings() {
    let mut h = CompiledHarness::open(2);

    // 1. Algebraic rewind_keep via StateArena (SWA window=128, ring_cap=640).
    let rewind = RewindKeepConfig {
        min_keep_tokens: 16,
        max_discard_tokens: 1024,
        min_keep_ratio: 0.50,
    };
    assert!(rewind.allows_rewind(700, 500) && h.state_arena.can_rewind_in_place(500, 700));
    assert!(!(rewind.allows_rewind(1000, 400) && h.state_arena.can_rewind_in_place(400, 1000)));

    // 2. L2 NVMe DirectBlockIo prefix checkpoint roundtrip via StateArena::snapshot_segments.
    let prompt: Vec<i32> = (10..74).collect();
    verify_nvme_roundtrip_segments(&h.state_arena, 1, &prompt, "compiled-other-fp");

    // 3. Opt-in DC-Box sparse decode override on full-attention visit 1 (visit 0 is SWA).
    let dc_cfg = DcBoxConfig {
        min_context_tokens: 256,
        sink_pages: 1,
        local_window_pages: 1,
        top_k_ub: 2,
        top_k_mid: 2,
    };
    let idx = DcBoxIndex::new_gqa(2, 2, 64, 8).unwrap();
    let scores = idx.score_gqa_pages(1, &[0.5f32; 256], 8).unwrap();
    let selected = select_pages_dual_channel(&scores, 8, &dc_cfg);
    let full_pt: Vec<i32> = (0..8).collect();
    let compacted = compact_sparse_page_table(&full_pt, &selected, 450, 1).unwrap();
    let sparse_pt_addr = h.env.alloc(
        "sparse_pt",
        (compacted.physical_page_table.len() * 4) as u64,
    );
    h.sparse_overrides[h.max_slots] = Some(CompiledSparseOverride {
        page_table_addr: sparse_pt_addr,
        sparse_pos: compacted.sparse_pos_start as i32,
    });
    check_run!(
        h.env,
        h.run_single(0, 1, 450),
        "gqa64_sink_decode",
        "gqa64_sink_prefill"
    );

    // 4. OpProfiler per-token bytes accounting covers all active op classes.
    let bytes = compute_compiled_op_bytes(
        &h.cfg,
        &h.norm_weights,
        &h.layers,
        (4096, 256, None, None),
        64,
        None,
    );
    assert!(bytes[OpClass::NormResidual as usize] > 0);
    assert!(bytes[OpClass::AttnGqa as usize] > 0);
    assert!(bytes[OpClass::MoeRouterPack as usize] > 0);
    assert!(bytes[OpClass::MoeW3Gu as usize] > 0);
    assert!(bytes[OpClass::MoeW4Dn as usize] > 0);
    assert!(bytes[OpClass::LmHeadArgmax as usize] > 0);

    // 5. CommandListGraph recording path + GraphArenaBindings staleness rejection.
    let bindings = h
        .run_with(
            ExecBatch::Single {
                slot: 0,
                m: 1,
                pos_start: 10,
            },
            CompiledLmMode::LastOnly {
                write_logits_f32: false,
            },
            false,
            None,
        )
        .unwrap();
    let live = [
        h.weight_arena.arena_id(),
        h.state_arena.arena_id(),
        h.ws_arena.arena_id(),
    ];
    bindings.verify_all_live(&live).unwrap();
    let _ = h.env.rotate(&mut h.ws_arena);
    let stale = [
        h.weight_arena.arena_id(),
        h.state_arena.arena_id(),
        h.ws_arena.arena_id(),
    ];
    assert!(bindings.verify_all_live(&stale).is_err());
}

#[test]
fn compiled_program_matches_independent_tiny_fp32_cpu_ref() {
    let (_cfg, plan, weights) = TinyGptOssWeights::synthetic(0x00C0_FFEE_5EED);
    let lower_cfg = LowerConfig {
        pad_k: 128,
        swa_ring_cap: 64,
        kv_quant: KvQuantMode::Q8_0,
        use_gpt_oss_swiglu: true,
    };
    let unfused = lower_model_plan(&plan, &lower_cfg).unwrap();
    let compiled = CompiledProgram::compile(&plan, &lower_cfg).unwrap();
    let tokens = [3i32, 11, 7, 19, 2];

    let ref_logits = eval_independent_gpt_oss_ref(&weights, &tokens);
    let unfused_logits = eval_compiled_ops_fp32(&unfused, &weights, &tokens);
    let fused_decode_logits = eval_compiled_ops_fp32(compiled.decode_ops(), &weights, &tokens);
    let fused_prefill_logits = eval_compiled_ops_fp32(compiled.prefill_ops(), &weights, &tokens);

    assert!(max_abs_diff(&ref_logits, &unfused_logits) < 1e-5);
    assert!(max_abs_diff(&ref_logits, &fused_decode_logits) < 1e-5);
    assert!(max_abs_diff(&ref_logits, &fused_prefill_logits) < 1e-5);
    assert_eq!(
        argmax_tie_smallest(&ref_logits),
        argmax_tie_smallest(&fused_decode_logits)
    );
    assert_eq!(
        argmax_tie_smallest(&ref_logits),
        argmax_tie_smallest(&fused_prefill_logits)
    );
}

// ============================================================================
// Looped AttnRes + SConv4 + SWA/Global + SparseMoE Offline Verification & Parity
// ============================================================================

fn attnres_cfg() -> ModelConfig {
    let mut cfg = base_cfg(
        ModelFamily::InklingLoopedMoe,
        [4, xedeek_l0::INKLING_HIDDEN as u32, 256, 4, 2, 128, 512],
    );
    cfg.active_lm_head_vocab = 512;
    cfg.mixer.swa_window_size = 64;
    cfg.mixer.global_attn_stride = 2;
    cfg.mixer.attn_sinks = true;
    cfg.mixer.qk_clip = 0.0;
    cfg.mixer.rel_pos_clip = 0.0;
    cfg.moe.moe_intermediate_size = 256;
    cfg.moe.num_experts = 128;
    cfg.moe.num_experts_per_tok = 8;
    cfg.moe.route_scale = 1.0;
    cfg.moe.swiglu_gate_cap = 7.0;
    cfg.moe.swiglu_up_cap = 7.0;
    cfg.residual.loop_start_layer = 1;
    cfg.residual.loop_end_layer = 3;
    cfg.residual.loop_count = 2;
    cfg.residual.attnres_block_size = 2;
    cfg.residual.final_logit_softcap = 30.0;
    cfg
}

struct AttnResHarness {
    env: SyntheticModelHarness,
    cfg: ModelConfig,
    plan: ModelPlan,
    program: CompiledProgram,
    weight_arena: DeviceArena,
    state_arena: StateArena,
    ws_arena: DeviceArena,
    ws: CompiledWsSlices,
    layers: Vec<CompiledLayerWeights>,
    kv_planes: Vec<CompiledQuadIds>,
    ring_planes: Vec<CompiledQuadIds>,
    visit_kv_slots: Vec<usize>,
    globals: AttnResGlobals,
    ar_layers: Vec<AttnResLayerWeights>,
    addrs: CompiledStaticAddrs,
}

impl AttnResHarness {
    fn open(max_slots: usize, kv_quant: KvQuantMode) -> Self {
        let mut env = SyntheticModelHarness::open();
        let cfg = attnres_cfg();
        let plan = ModelPlan::from_config(&cfg).unwrap();
        let sb = build_compiled_state_layout(&plan, &cfg, 128, 16, max_slots).unwrap();
        let program = CompiledProgram::compile(
            &plan,
            &LowerConfig {
                pad_k: xedeek_l0::INKLING_HIDDEN as usize,
                swa_ring_cap: sb.swa_ring_cap,
                kv_quant,
                use_gpt_oss_swiglu: false,
            },
        )
        .unwrap();
        let state_base = env.alloc(
            "ar_state",
            (sb.layout.total_reserved_bytes() + 65_536) as u64,
        );
        let state_arena = sb.layout.materialize_synthetic(state_base).unwrap();
        let (ws_arena, ws) =
            env.layout::<CompiledWsSlices>("ar_ws", compiled_ws_spec_full(&cfg, 0, 16, 6560, true));
        let (h, kvd, qd) = (
            cfg.hidden_size as usize,
            cfg.kv_dim() as usize,
            cfg.q_dim() as usize,
        );
        let mut w = env.weights();
        let globals = AttnResGlobals {
            w: [w.s(), w.s(), w.s(), w.s(), w.s()],
            lm_head: w.lin(WeightQuant::W4A16G128, 512, h),
        };
        let mut layers = Vec::with_capacity(sb.windows.len());
        let mut ar_layers = Vec::with_capacity(sb.windows.len());
        for (l, &win) in sb.windows.iter().enumerate() {
            let eq = if l % 2 == 0 {
                ExpertQuant::Nvfp4G16
            } else {
                ExpertQuant::W4A16G128
            };
            let lw = CompiledLayerWeights::gqa_moe(
                w.lin(WeightQuant::W4A16G128, 6560, h),
                w.lin(WeightQuant::W4A16G128, h, qd),
                (w.s(), w.s()),
                &(eq, w.exp((eq, eq), [128, h, 256], false)),
                win,
            );
            let ar = AttnResLayerWeights {
                in_norms: [w.s(), w.s(), w.s()],
                sconv: [w.s(), w.s(), w.s(), w.s(), w.s(), w.s()],
                wk: w.lin(WeightQuant::W4A16G128, kvd, h),
                wv: w.lin(WeightQuant::W4A16G128, kvd, h),
                rel: [w.s(), w.s(), w.s()],
                rel_dims: [128, 16],
                norms_q: [w.s(), w.s(), w.s()],
                ctrl: [w.s(), w.s(), w.s()],
            };
            layers.push(lw);
            ar_layers.push(ar);
        }
        let addrs = CompiledStaticAddrs::uniform(0, 0, 0, env.alloc("ar_st", (4 * 128 * 2) as u64));
        Self {
            env,
            cfg,
            plan,
            program,
            weight_arena: w.arena,
            state_arena,
            ws_arena,
            ws,
            layers,
            kv_planes: sb.kv_planes,
            ring_planes: sb.ring_planes,
            visit_kv_slots: sb.visit_kv_slots,
            globals,
            ar_layers,
            addrs,
        }
    }

    fn run(&mut self, batch: ExecBatch<'_>, lm_mode: CompiledLmMode) -> Result<(), EngineError> {
        let ops = self.program.ops_for_m(batch.m());
        let ar = AttnResExecCtx {
            globals: self.globals,
            layers: &self.ar_layers,
            ring_planes: &self.ring_planes,
            visit_kv_slots: &self.visit_kv_slots,
            moe_top_p: 0.9,
            moe_min_k: 1,
        };
        let mut ctx = args!(CompiledDispatchCtx;
            catalog: &self.env.catalog, cfg: &self.cfg, weight_arena: &mut self.weight_arena,
            state_arena: &self.state_arena, ws_arena: &mut self.ws_arena, norm_weights: &[],
            wide_conns: &[], wide_readout_w: DevSlice::null(),
            dhc_hc: &[], dhc_final: DhcFinalWeights::default(), dhc_exec: DhcExecFlags::default(),
            gdn_rec_alt_addr: 0, gdn_rec_swapped: false,
            layers: &self.layers, kv: CompiledKvView::Arena { kv_planes: &self.kv_planes, page_table: 0, kv_quant: KvQuantMode::Q8_0 },
            gdn_planes: None, qsa_k_idx_planes: &[], gdp_planes: &[], dsa_planes: &[], ws: &self.ws, nvfp4_seq: None, addrs: self.addrs,
            sparse_overrides: SparseOverrideSource::None, pad_k: 0, prefill_chunk_m: 16, batch: batch,
            lm_mode: lm_mode, moe_pass: MoePass::Decode, moe_top_p: 0.9, moe_min_k: 1,
            capture_aux: false, record_gdn_replay: false, record_gdp_snaps: false, probe_blocks: &[],
            spec_rollback: None, attn_res: Some(ar), mutable_patches: None);
        execute_program(ops, &mut ctx, &mut self.env.sink)
    }

    fn count_from(&self, start: usize, substr: &str) -> usize {
        self.env.sink.launches()[start..]
            .iter()
            .filter(|l| l.kernel_name.contains(substr))
            .count()
    }
}

fn verify_attnres_l1_and_nvme(h: &AttnResHarness) {
    let prompt: Vec<i32> = (100..132).collect();
    let wrap = h
        .state_arena
        .snapshot_segments(0, prompt.len(), SnapshotMask::WrappingOnly);
    let full = h
        .state_arena
        .snapshot_segments(0, prompt.len(), SnapshotMask::Full);
    let wrap_bytes: usize = wrap.iter().map(|s| s.byte_len).sum();
    let full_bytes: usize = full.iter().map(|s| s.byte_len).sum();
    assert!(wrap_bytes > 0 && wrap_bytes < full_bytes);
    assert!(full.len() > wrap.len());

    let dir = tempfile::tempdir().unwrap();
    let lens: Vec<usize> = full.iter().map(|s| s.byte_len).collect();
    let payload: Vec<u8> = (0..full_bytes)
        .map(|i| ((i * 19 + 3) & 0xFF) as u8)
        .collect();
    {
        let cache =
            NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, "attnres-fp-v1".into()).unwrap();
        cache.store_bytes(&prompt, payload.clone(), None);
        cache.flush();
    }
    let mut query = prompt.clone();
    query.push(777);
    let reopened =
        NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, "attnres-fp-v1".into()).unwrap();
    let hit = reopened
        .find_and_load_segments(&query, prompt.len(), true, |_| Some(lens.clone()))
        .expect("AttnRes L2 NVMe hit");
    let restored: Vec<u8> = hit
        .segments()
        .unwrap()
        .into_iter()
        .flatten()
        .copied()
        .collect();
    assert_eq!(restored, payload);
    let bad = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, "attnres-fp-other".into()).unwrap();
    assert!(bad
        .find_and_load_segments(&query, prompt.len(), true, |_| Some(lens.clone()))
        .is_none());

    let fp1 = LoopedAttnResFingerprint::from_plan(
        "inkling-test",
        &h.plan,
        &h.cfg,
        (128, h.ring_planes.len(), INKLING_SCONV_RING_SLOTS),
        (1.0, 2),
    );
    let fp2 = LoopedAttnResFingerprint::from_plan(
        "inkling-test",
        &h.plan,
        &h.cfg,
        (128, h.ring_planes.len(), INKLING_SCONV_RING_SLOTS),
        (0.85, 1),
    );
    let mut l1 = LoopedL1PrefixIndex::new(fp1);
    l1.record_prefill(0, &prompt[..16], None);
    let (snap_id, _) = l1
        .reserve_snapshot(&prompt[..16], true)
        .expect("snapshot at len 16");
    l1.record_prefill(16, &prompt[16..], Some(555));
    let mut ext = prompt.clone();
    ext.push(555);
    assert!(matches!(
        l1.plan_restore(&ext, ext.len(), false, fp1),
        LoopedL1RestorePlan::LiveAppend { cached_tokens: 32 }
    ));
    let mut rewind_q = prompt[..24].to_vec();
    rewind_q.push(888);
    assert!(matches!(
        l1.plan_restore(&rewind_q, rewind_q.len(), false, fp1),
        LoopedL1RestorePlan::LiveRewind {
            keep_tokens: 24,
            ..
        }
    ));
    let mut diverge = prompt[..16].to_vec();
    diverge.push(999);
    let p_snap = l1.plan_restore(&diverge, diverge.len(), false, fp1);
    assert!(matches!(
        p_snap,
        LoopedL1RestorePlan::SnapshotRestore { id, cached_tokens: 16 } if id == snap_id
    ));
    let evicted = l1.sync_fingerprint(fp2);
    assert!(evicted.contains(&snap_id));
}

fn verify_attnres_graph_bindings(h: &mut AttnResHarness) {
    let ops = h.program.decode_ops();
    let bindings = {
        let ar = AttnResExecCtx {
            globals: h.globals,
            layers: &h.ar_layers,
            ring_planes: &h.ring_planes,
            visit_kv_slots: &h.visit_kv_slots,
            moe_top_p: 0.9,
            moe_min_k: 1,
        };
        let mut ctx = CompiledDispatchCtx {
            catalog: &h.env.catalog,
            cfg: &h.cfg,
            weight_arena: &mut h.weight_arena,
            state_arena: &h.state_arena,
            ws_arena: &mut h.ws_arena,
            norm_weights: &[],
            wide_conns: &[],
            wide_readout_w: DevSlice::null(),
            dhc_hc: &[],
            dhc_final: DhcFinalWeights::default(),
            dhc_exec: DhcExecFlags::default(),
            gdn_rec_alt_addr: 0,
            gdn_rec_swapped: false,
            layers: &h.layers,
            kv: CompiledKvView::Arena {
                kv_planes: &h.kv_planes,
                page_table: 0,
                kv_quant: KvQuantMode::Q8_0,
            },
            gdn_planes: None,
            qsa_k_idx_planes: &[],
            gdp_planes: &[],
            dsa_planes: &[],
            ws: &h.ws,
            nvfp4_seq: None,
            addrs: h.addrs,
            sparse_overrides: SparseOverrideSource::None,
            pad_k: 0,
            prefill_chunk_m: 16,
            batch: ExecBatch::Single {
                slot: 0,
                m: 1,
                pos_start: 7,
            },
            lm_mode: CompiledLmMode::LastOnly {
                write_logits_f32: false,
            },
            moe_pass: MoePass::Decode,
            moe_top_p: 0.9,
            moe_min_k: 1,
            capture_aux: false,
            record_gdn_replay: false,
            record_gdp_snaps: false,
            probe_blocks: &[],
            spec_rollback: None,
            attn_res: Some(ar),
            mutable_patches: None,
        };
        record_decode_step_into_sink(ops, &mut ctx, &mut h.env.sink).unwrap()
    };
    let live = [
        h.weight_arena.arena_id(),
        h.state_arena.arena_id(),
        h.ws_arena.arena_id(),
    ];
    bindings.verify_all_live(&live).unwrap();
    let _ = h.env.rotate(&mut h.ws_arena);
    let stale = [
        h.weight_arena.arena_id(),
        h.state_arena.arena_id(),
        h.ws_arena.arena_id(),
    ];
    assert!(bindings.verify_all_live(&stale).is_err());
}

#[test]
fn compiled_attnres_strict_decode_prefill_batch_l1_nvme_profiler_k8v4() {
    let mut h = AttnResHarness::open(2, KvQuantMode::K8V4);
    assert_eq!(h.plan.route(), EngineRoute::Compiled);
    assert!(h.program.is_attn_res());
    assert_eq!(h.program.num_visits(), 6);
    assert_eq!(h.program.decode_stats().final_norm_lm_head_fusions, 1);
    assert!(h.program.decode_stats().ops_after < h.program.unfused_op_count());

    check_run!(
        h.env,
        h.run(
            ExecBatch::Single {
                slot: 0,
                m: 1,
                pos_start: 9,
            },
            CompiledLmMode::LastOnly {
                write_logits_f32: false,
            },
        ),
        "inkling_depth_norm inkling_controller_v2 inkling_qrgs_kv_w4a16 inkling_attn_prep_store_q8 inkling_attn_decode_q8 inkling_o_proj_sconv_res inkling_moe_router_topk moe_nvfp4_gate_up_swiglu moe_nvfp4_down_sconv_res inkling_moe_gate_up_swiglu inkling_moe_down_sconv_res inkling_f16_softcap_argmax",
        "inkling_attn_verify_q8"
    );
    check_run!(
        h.env,
        h.run(
            ExecBatch::Single {
                slot: 0,
                m: 4,
                pos_start: 0,
            },
            CompiledLmMode::LastOnly {
                write_logits_f32: true,
            },
        ),
        "inkling_attn_verify_q8 moe_build_batch_hot_meta_dev moe_nvfp4_gate_up_swiglu_grouped inkling_sconv_res_batched inkling_f16_softcap_argmax",
        "inkling_attn_decode_q8"
    );
    check_run!(
        h.env,
        h.run(
            ExecBatch::Single {
                slot: 0,
                m: 16,
                pos_start: 0,
            },
            CompiledLmMode::Skip,
        ),
        "inkling_attn_verify_q8 moe_build_prefill_hot_meta_dev",
        "inkling_f16_softcap_argmax"
    );

    let b_start = h.env.sink.launch_count();
    h.run(
        ExecBatch::Multi {
            slots: &[0, 1],
            positions: &[5, 19],
        },
        CompiledLmMode::AllRows,
    )
    .unwrap();
    h.env.assert_branches(
        b_start,
        "inkling_attn_decode_q8 inkling_attn_prep_store_q8 inkling_sconv_res_batched",
        "inkling_attn_verify_q8 inkling_f16_softcap_argmax",
    );
    assert_eq!(h.count_from(b_start, "inkling_attn_decode_q8"), 12);
    assert_eq!(h.count_from(b_start, "inkling_attn_prep_store_q8"), 12);

    verify_attnres_l1_and_nvme(&h);
    let op_bytes = compute_compiled_op_bytes(
        &h.cfg,
        &[],
        &h.layers,
        (h.globals.lm_head.vram_bytes(), 256, None, None),
        32,
        Some((&h.globals, &h.ar_layers, &h.visit_kv_slots, &h.program)),
    );
    assert!(op_bytes[OpClass::LoopAttnRes as usize] > 0);
    assert!(op_bytes[OpClass::Sconv as usize] > 0);
    assert!(op_bytes[OpClass::AttnGqa as usize] > 0);
    assert!(op_bytes[OpClass::MoeRouterPack as usize] > 0);
    assert!(op_bytes[OpClass::MoeW3Gu as usize] > 0);
    assert!(op_bytes[OpClass::MoeW4Dn as usize] > 0);
    assert!(op_bytes[OpClass::LmHeadArgmax as usize] > 0);
    verify_attnres_graph_bindings(&mut h);
}

#[test]
fn compiled_attnres_strict_boundaries_reject_corrupted_slice_and_stale_arena() {
    let mut h = AttnResHarness::open(1, KvQuantMode::Q8_0);
    assert_strict_boundaries!(
        h.env,
        h.ws_arena,
        h.ws.d_router_ids,
        h.run(
            ExecBatch::Single {
                slot: 0,
                m: 1,
                pos_start: 0,
            },
            CompiledLmMode::LastOnly {
                write_logits_f32: false,
            },
        ),
        ""
    );
}

// ============================================================================
// Independent Tiny FP32 CPU Reference for Looped + AttnRes + SConv4 + SparseMoE
// ============================================================================

struct TinyAttnResWeights {
    h: usize,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    inter: usize,
    ne: usize,
    top_k: usize,
    vocab: usize,
    eps: f32,
    softcap: f32,
    block_size: usize,
    loop_start: usize,
    loop_end: usize,
    embed: Vec<f32>,
    embed_norm: Vec<f32>,
    output_q: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    cp_q: Vec<Vec<f32>>,
    in_norm: Vec<Vec<f32>>,
    mlp_norm: Vec<Vec<f32>>,
    attn_q: Vec<Vec<f32>>,
    mlp_q: Vec<Vec<f32>>,
    wq: Vec<Vec<f32>>,
    wk: Vec<Vec<f32>>,
    wv: Vec<Vec<f32>>,
    wo: Vec<Vec<f32>>,
    sconv_a: Vec<Vec<f32>>,
    sconv_m: Vec<Vec<f32>>,
    sconv_k: Vec<Vec<f32>>,
    sconv_v: Vec<Vec<f32>>,
    router_w: Vec<Vec<f32>>,
    router_b: Vec<Vec<f32>>,
    exp_gu: Vec<Vec<f32>>,
    exp_dn: Vec<Vec<f32>>,
    is_global: Vec<bool>,
    swa_window: usize,
}

impl TinyAttnResWeights {
    fn synthetic(seed: u64) -> (ModelPlan, Self) {
        let mut rng = TinyRng(seed);
        let (nl, h, n_heads, n_kv, hd, inter, ne, top_k, vocab) = (6, 64, 2, 2, 64, 64, 4, 2, 24);
        let mut cfg = base_cfg(
            ModelFamily::InklingLoopedMoe,
            [
                nl as u32,
                h as u32,
                inter as u32,
                n_heads as u32,
                n_kv as u32,
                hd as u32,
                vocab as u32,
            ],
        );
        cfg.active_lm_head_vocab = vocab as u32;
        cfg.mixer.swa_window_size = 3;
        cfg.mixer.global_attn_stride = 2;
        cfg.mixer.attn_sinks = true;
        cfg.moe.moe_intermediate_size = inter as u32;
        cfg.moe.num_experts = ne as u32;
        cfg.moe.num_experts_per_tok = top_k as u32;
        cfg.residual.loop_start_layer = 1;
        cfg.residual.loop_end_layer = 5;
        cfg.residual.loop_count = 2;
        cfg.residual.attnres_block_size = 2;
        cfg.residual.final_logit_softcap = 30.0;
        let plan = ModelPlan::from_config(&cfg).unwrap();
        let (qd, kvd) = (n_heads * hd, n_kv * hd);
        let w = Self {
            h,
            n_heads,
            n_kv,
            hd,
            inter,
            ne,
            top_k,
            vocab,
            eps: cfg.rms_norm_eps,
            softcap: cfg.residual.final_logit_softcap,
            block_size: 2,
            loop_start: 1,
            loop_end: 5,
            embed: rng.vec(vocab * h, 0.3),
            embed_norm: (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect(),
            output_q: rng.vec(h, 0.25),
            final_norm: (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect(),
            lm_head: rng.vec(vocab * h, 0.25),
            cp_q: (0..nl).map(|_| rng.vec(h, 0.2)).collect(),
            in_norm: (0..nl)
                .map(|_| (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect())
                .collect(),
            mlp_norm: (0..nl)
                .map(|_| (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect())
                .collect(),
            attn_q: (0..nl).map(|_| rng.vec(h, 0.25)).collect(),
            mlp_q: (0..nl).map(|_| rng.vec(h, 0.25)).collect(),
            wq: (0..nl).map(|_| rng.vec(qd * h, 0.2)).collect(),
            wk: (0..nl).map(|_| rng.vec(kvd * h, 0.2)).collect(),
            wv: (0..nl).map(|_| rng.vec(kvd * h, 0.2)).collect(),
            wo: (0..nl).map(|_| rng.vec(h * qd, 0.2)).collect(),
            sconv_a: (0..nl).map(|_| rng.vec(4 * h, 0.2)).collect(),
            sconv_m: (0..nl).map(|_| rng.vec(4 * h, 0.2)).collect(),
            sconv_k: (0..nl).map(|_| rng.vec(4 * kvd, 0.2)).collect(),
            sconv_v: (0..nl).map(|_| rng.vec(4 * kvd, 0.2)).collect(),
            router_w: (0..nl).map(|_| rng.vec(ne * h, 0.3)).collect(),
            router_b: (0..nl).map(|_| rng.vec(ne, 0.05)).collect(),
            exp_gu: (0..nl).map(|_| rng.vec(ne * 2 * inter * h, 0.15)).collect(),
            exp_dn: (0..nl).map(|_| rng.vec(ne * h * inter, 0.15)).collect(),
            is_global: (0..nl).map(|l| (l + 1) % 2 == 0).collect(),
            swa_window: 3,
        };
        (plan, w)
    }
}

fn fp32_rmsnorm_unit(x: &[f32], eps: f32) -> Vec<f32> {
    let ones = vec![1.0f32; x.len()];
    fp32_rmsnorm(x, &ones, eps)
}

fn fp32_depth_mix(x: &[f32], blocks: &[Vec<f32>], q: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let Some(qv) = q else {
        return x.to_vec();
    };
    if blocks.is_empty() {
        return x.to_vec();
    }
    let mut vals: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
    vals.push(x);
    let scores: Vec<f32> = vals
        .iter()
        .map(|v| {
            let n = fp32_rmsnorm_unit(v, eps);
            n.iter().zip(qv).map(|(a, b)| a * b).sum::<f32>()
        })
        .collect();
    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
    let inv = 1.0 / exps.iter().sum::<f32>();
    let mut out = vec![0.0f32; x.len()];
    for (v, &e) in vals.iter().zip(&exps) {
        let wt = e * inv;
        for d in 0..x.len() {
            out[d] += wt * v[d];
        }
    }
    out
}

fn fp32_cross_pass_mix(
    cur: &[f32],
    saved: &[f32],
    prior_last: &[f32],
    cp_q: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; cur.len()];
    let s1 = fp32_rmsnorm_unit(saved, eps)
        .iter()
        .zip(cp_q)
        .map(|(a, b)| a * b)
        .sum::<f32>();
    let s2 = fp32_rmsnorm_unit(prior_last, eps)
        .iter()
        .zip(cp_q)
        .map(|(a, b)| a * b)
        .sum::<f32>();
    let g = 1.0 / (1.0 + (-(s1 - s2)).exp());
    for d in 0..cur.len() {
        out[d] = cur[d] + g * saved[d] + (1.0 - g) * prior_last[d];
    }
    out
}

fn fp32_sconv4_step(cur: &[f32], w4: &[f32], ring: &mut [Vec<f32>; 4], pos: usize) -> Vec<f32> {
    let ch = cur.len();
    ring[pos % 4] = cur.to_vec();
    let mut out = vec![0.0f32; ch];
    for tap in 0..4 {
        if pos >= tap {
            let src = &ring[(pos - tap) % 4];
            for c in 0..ch {
                out[c] += w4[(3 - tap) * ch + c] * src[c];
            }
        }
    }
    out
}

fn fp32_sigmoid_moe(w: &TinyAttnResWeights, l: usize, x: &[f32]) -> Vec<f32> {
    let raw = fp32_matvec(&w.router_w[l], x, w.ne, w.h, Some(&w.router_b[l]));
    let probs: Vec<f32> = raw.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
    let mut idx: Vec<usize> = (0..w.ne).collect();
    idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    let top = &idx[..w.top_k];
    let inv = 1.0 / top.iter().map(|&e| probs[e]).sum::<f32>().max(1e-6);
    let mut acc = vec![0.0f32; w.h];
    for &e in top {
        let wt = probs[e] * inv;
        let gu = fp32_matvec(
            &w.exp_gu[l][e * 2 * w.inter * w.h..(e + 1) * 2 * w.inter * w.h],
            x,
            2 * w.inter,
            w.h,
            None,
        );
        let mid: Vec<f32> = (0..w.inter)
            .map(|i| (gu[i] / (1.0 + (-gu[i]).exp())) * gu[w.inter + i])
            .collect();
        let y = fp32_matvec(
            &w.exp_dn[l][e * w.h * w.inter..(e + 1) * w.h * w.inter],
            &mid,
            w.h,
            w.inter,
            None,
        );
        for d in 0..w.h {
            acc[d] += wt * y[d];
        }
    }
    acc
}

fn fp32_softcap_logits(w: &TinyAttnResWeights, final_h: &[f32]) -> Vec<f32> {
    fp32_matvec(&w.lm_head, final_h, w.vocab, w.h, None)
        .into_iter()
        .map(|v| (v / w.softcap).tanh() * w.softcap)
        .collect()
}

struct TinyAttnResVisitState {
    k_hist: Vec<Vec<f32>>,
    v_hist: Vec<Vec<f32>>,
    rings: [[Vec<f32>; 4]; 4],
}

impl TinyAttnResVisitState {
    fn new(n_visits: usize, h: usize, kvd: usize) -> Vec<Self> {
        (0..n_visits)
            .map(|_| Self {
                k_hist: Vec::new(),
                v_hist: Vec::new(),
                rings: [
                    std::array::from_fn(|_| vec![0.0; h]),
                    std::array::from_fn(|_| vec![0.0; h]),
                    std::array::from_fn(|_| vec![0.0; kvd]),
                    std::array::from_fn(|_| vec![0.0; kvd]),
                ],
            })
            .collect()
    }
}

fn eval_independent_attnres_ref(
    plan: &ModelPlan,
    w: &TinyAttnResWeights,
    tokens: &[i32],
) -> Vec<f32> {
    let visits = expand_plan_visits_with_pass(plan);
    let mut vst = TinyAttnResVisitState::new(visits.len(), w.h, w.n_kv * w.hd);
    let zero_sinks = vec![0.0f32; w.n_heads];
    let mut last_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        let emb = &w.embed[tok as usize * w.h..(tok as usize + 1) * w.h];
        let mut res = fp32_rmsnorm(emb, &w.embed_norm, w.eps);
        let (mut prelude, mut saved, mut prior_last) = (Vec::new(), Vec::new(), Vec::new());
        let (mut blocks, mut has_prior): (Vec<Vec<f32>>, bool) = (Vec::new(), false);
        for (vi, &(pl, pi)) in visits.iter().enumerate() {
            let in_l = (w.loop_start..w.loop_end).contains(&pl);
            if in_l && pl == w.loop_start {
                if pi == 0 {
                    prelude = res.clone();
                } else {
                    saved = blocks[2].clone();
                    prior_last = fp32_rmsnorm_unit(&res, w.eps);
                    res = prelude.clone();
                    blocks.truncate(1);
                    has_prior = true;
                }
            }
            let (up, bnd) = (in_l && has_prior, pl.is_multiple_of(w.block_size));
            let mixed_a = fp32_depth_mix(&res, &blocks, (pl > 0).then_some(&w.attn_q[pl]), w.eps);
            if bnd {
                blocks.push(res.clone());
            }
            let in_a = if up {
                fp32_rmsnorm(
                    &fp32_cross_pass_mix(&mixed_a, &saved, &prior_last, &w.cp_q[pl], w.eps),
                    &w.in_norm[pl],
                    w.eps,
                )
            } else {
                fp32_rmsnorm(&mixed_a, &w.in_norm[pl], w.eps)
            };
            let q = fp32_matvec(&w.wq[pl], &in_a, w.n_heads * w.hd, w.h, None);
            let k = fp32_sconv4_step(
                &fp32_matvec(&w.wk[pl], &in_a, w.n_kv * w.hd, w.h, None),
                &w.sconv_k[pl],
                &mut vst[vi].rings[2],
                pos,
            );
            let v = fp32_sconv4_step(
                &fp32_matvec(&w.wv[pl], &in_a, w.n_kv * w.hd, w.h, None),
                &w.sconv_v[pl],
                &mut vst[vi].rings[3],
                pos,
            );
            vst[vi].k_hist.push(k);
            vst[vi].v_hist.push(v);
            let win = if w.is_global[pl] { 0 } else { w.swa_window };
            let attn = fp32_gqa_sink(
                &q,
                &vst[vi].k_hist,
                &vst[vi].v_hist,
                &zero_sinks,
                (w.n_heads, w.n_kv, w.hd, win),
            );
            let o = fp32_sconv4_step(
                &fp32_matvec(&w.wo[pl], &attn, w.h, w.n_heads * w.hd, None),
                &w.sconv_a[pl],
                &mut vst[vi].rings[0],
                pos,
            );
            let post_a: Vec<f32> = if bnd {
                o
            } else {
                o.iter().zip(&res).map(|(a, b)| a + b).collect()
            };
            let mixed_m = fp32_depth_mix(&post_a, &blocks, Some(&w.mlp_q[pl]), w.eps);
            let in_m = if up {
                fp32_rmsnorm(
                    &fp32_cross_pass_mix(&mixed_m, &saved, &prior_last, &w.cp_q[pl], w.eps),
                    &w.mlp_norm[pl],
                    w.eps,
                )
            } else {
                fp32_rmsnorm(&mixed_m, &w.mlp_norm[pl], w.eps)
            };
            let moe_y = fp32_sconv4_step(
                &fp32_sigmoid_moe(w, pl, &in_m),
                &w.sconv_m[pl],
                &mut vst[vi].rings[1],
                pos,
            );
            res = moe_y.iter().zip(&post_a).map(|(a, b)| a + b).collect();
        }
        let fin_mix = fp32_depth_mix(&res, &blocks, Some(&w.output_q), w.eps);
        let fin_h = fp32_rmsnorm(&fin_mix, &w.final_norm, w.eps);
        last_logits = fp32_softcap_logits(w, &fin_h);
    }
    last_logits
}

fn eval_attnres_norm_op(
    (l, bc, kind, up): (u16, u8, AttnResNormKind, bool),
    w: &TinyAttnResWeights,
    (res, norm, post_a): (&mut Vec<f32>, &mut Vec<f32>, &[f32]),
    (saved, prior_last, blocks): (&[f32], &[f32], &mut Vec<Vec<f32>>),
) {
    match kind {
        AttnResNormKind::Embed => *res = fp32_rmsnorm(norm, &w.embed_norm, w.eps),
        AttnResNormKind::PreAttn(_, bnd) => {
            let pl = l as usize;
            assert_eq!(blocks.len(), usize::from(bc));
            let m = fp32_depth_mix(res, blocks, (pl > 0).then_some(&w.attn_q[pl]), w.eps);
            if bnd {
                blocks.push(res.clone());
            }
            let s = if up {
                fp32_cross_pass_mix(&m, saved, prior_last, &w.cp_q[pl], w.eps)
            } else {
                m
            };
            *norm = fp32_rmsnorm(&s, &w.in_norm[pl], w.eps);
        }
        AttnResNormKind::PreMlp => {
            let pl = l as usize;
            assert_eq!(blocks.len(), usize::from(bc));
            let m = fp32_depth_mix(post_a, blocks, Some(&w.mlp_q[pl]), w.eps);
            let s = if up {
                fp32_cross_pass_mix(&m, saved, prior_last, &w.cp_q[pl], w.eps)
            } else {
                m
            };
            *norm = fp32_rmsnorm(&s, &w.mlp_norm[pl], w.eps);
        }
        AttnResNormKind::Final => {
            assert_eq!(blocks.len(), usize::from(bc));
            let m = fp32_depth_mix(res, blocks, Some(&w.output_q), w.eps);
            *norm = fp32_rmsnorm(&m, &w.final_norm, w.eps);
        }
    }
}

fn eval_attnres_ops_fp32(
    ops: &[FusedOp],
    n_visits: usize,
    w: &TinyAttnResWeights,
    tokens: &[i32],
) -> Vec<f32> {
    let mut vst = TinyAttnResVisitState::new(n_visits, w.h, w.n_kv * w.hd);
    let zero_sinks = vec![0.0f32; w.n_heads];
    let mut last_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        let (mut res, mut norm, mut post_a, mut attn_out) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut prelude, mut saved, mut prior_last) = (Vec::new(), Vec::new(), Vec::new());
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        for &op in ops {
            match op {
                FusedOp::EmbedLookup { .. } => {
                    norm = w.embed[tok as usize * w.h..(tok as usize + 1) * w.h].to_vec();
                }
                FusedOp::LoopPassPrep(0) => prelude = res.clone(),
                FusedOp::LoopPassPrep(_) => {
                    saved = blocks[2].clone();
                    prior_last = fp32_rmsnorm_unit(&res, w.eps);
                    res = prelude.clone();
                    blocks.truncate(1);
                }
                FusedOp::AttnResDepthNorm(l, bc, k, up) => {
                    eval_attnres_norm_op(
                        (l, bc, k, up),
                        w,
                        (&mut res, &mut norm, &post_a),
                        (&saved, &prior_last, &mut blocks),
                    );
                }
                FusedOp::SwaRelAttn {
                    layer,
                    visit,
                    swa_window,
                    ..
                } => {
                    let (pl, vi) = (layer as usize, visit as usize);
                    let q = fp32_matvec(&w.wq[pl], &norm, w.n_heads * w.hd, w.h, None);
                    let k = fp32_sconv4_step(
                        &fp32_matvec(&w.wk[pl], &norm, w.n_kv * w.hd, w.h, None),
                        &w.sconv_k[pl],
                        &mut vst[vi].rings[2],
                        pos,
                    );
                    let v = fp32_sconv4_step(
                        &fp32_matvec(&w.wv[pl], &norm, w.n_kv * w.hd, w.h, None),
                        &w.sconv_v[pl],
                        &mut vst[vi].rings[3],
                        pos,
                    );
                    vst[vi].k_hist.push(k);
                    vst[vi].v_hist.push(v);
                    attn_out = fp32_gqa_sink(
                        &q,
                        &vst[vi].k_hist,
                        &vst[vi].v_hist,
                        &zero_sinks,
                        (w.n_heads, w.n_kv, w.hd, swa_window as usize),
                    );
                }
                FusedOp::OProjSconvRes(l, v, add_res) => {
                    let o = fp32_sconv4_step(
                        &fp32_matvec(&w.wo[l as usize], &attn_out, w.h, w.n_heads * w.hd, None),
                        &w.sconv_a[l as usize],
                        &mut vst[v as usize].rings[0],
                        pos,
                    );
                    post_a = if add_res {
                        o.iter().zip(&res).map(|(a, b)| a + b).collect()
                    } else {
                        o
                    };
                }
                FusedOp::MoeSconvBlock(l, v) => {
                    let y = fp32_sconv4_step(
                        &fp32_sigmoid_moe(w, l as usize, &norm),
                        &w.sconv_m[l as usize],
                        &mut vst[v as usize].rings[1],
                        pos,
                    );
                    res = y.iter().zip(&post_a).map(|(a, b)| a + b).collect();
                }
                FusedOp::LmHeadArgmax { .. } => last_logits = fp32_softcap_logits(w, &norm),
                FusedOp::FusedAttnResFinalLmHead(bc) => {
                    eval_attnres_norm_op(
                        (0, bc, AttnResNormKind::Final, false),
                        w,
                        (&mut res, &mut norm, &post_a),
                        (&saved, &prior_last, &mut blocks),
                    );
                    last_logits = fp32_softcap_logits(w, &norm);
                }
                other => panic!("unexpected AttnRes op {other:?}"),
            }
        }
    }
    last_logits
}

#[test]
fn compiled_attnres_program_matches_independent_tiny_fp32_cpu_ref() {
    let (plan, weights) = TinyAttnResWeights::synthetic(0xA774_3E50_5EED);
    let lower_cfg = LowerConfig {
        pad_k: weights.h,
        swa_ring_cap: weights.swa_window as i32,
        kv_quant: KvQuantMode::Q8_0,
        use_gpt_oss_swiglu: false,
    };
    let (unfused, compiled, tokens) = (
        lower_model_plan(&plan, &lower_cfg).unwrap(),
        CompiledProgram::compile(&plan, &lower_cfg).unwrap(),
        [2i32, 9, 4, 13, 6],
    );
    let ref_logits = eval_independent_attnres_ref(&plan, &weights, &tokens);
    let unfused_logits = eval_attnres_ops_fp32(&unfused, compiled.num_visits(), &weights, &tokens);
    let decode_logits = eval_attnres_ops_fp32(
        compiled.decode_ops(),
        compiled.num_visits(),
        &weights,
        &tokens,
    );
    let prefill_logits = eval_attnres_ops_fp32(
        compiled.prefill_ops(),
        compiled.num_visits(),
        &weights,
        &tokens,
    );
    assert!(max_abs_diff(&ref_logits, &unfused_logits) < 1e-5);
    assert!(max_abs_diff(&ref_logits, &decode_logits) < 1e-5);
    assert!(max_abs_diff(&ref_logits, &prefill_logits) < 1e-5);
    assert_eq!(
        argmax_tie_smallest(&ref_logits),
        argmax_tie_smallest(&decode_logits)
    );
    assert_eq!(
        argmax_tie_smallest(&ref_logits),
        argmax_tie_smallest(&prefill_logits)
    );
}

fn capture_mutable_patches(h: &mut CompiledHarness, pos: usize) -> Vec<MutableDecodePatch> {
    let mut patches = Vec::new();
    let lm = CompiledLmMode::LastOnly {
        write_logits_f32: false,
    };
    let _ = h
        .run_with(
            ExecBatch::Single {
                slot: 0,
                m: 1,
                pos_start: pos,
            },
            lm,
            false,
            Some(&mut patches),
        )
        .unwrap();
    patches
}

fn extract_dynamic_pod_args(h: &CompiledHarness, start: usize) -> Vec<Vec<u8>> {
    h.env.sink.launches()[start..]
        .iter()
        .filter(|l| {
            l.kernel_name.contains("qkv_bias_rope_kvwrite_64")
                || l.kernel_name.contains("gqa64_sink_decode")
        })
        .map(|l| l.args[0].as_scalar_bytes().unwrap().to_vec())
        .collect()
}

#[test]
fn mutable_decode_patches_match_direct_pod_args_and_gate_split_k_transitions() {
    let mut h = CompiledHarness::open(1);
    let patches = capture_mutable_patches(&mut h, 0);
    assert_eq!(patches.len(), 4);
    let start_pos7 = h.env.sink.launches().len();
    h.run_single(0, 1, 7).unwrap();
    let direct_pos7 = extract_dynamic_pod_args(&h, start_pos7);
    let patched_pos7: Vec<Vec<u8>> = patches
        .iter()
        .map(|p| p.pod_bytes_if_compatible(7).unwrap().to_vec())
        .collect();
    assert_eq!(patched_pos7, direct_pos7);
    assert!(patches
        .iter()
        .all(|p| p.pod_bytes_if_compatible(62).is_some()));
    assert!(!patches
        .iter()
        .all(|p| p.pod_bytes_if_compatible(63).is_some()));
    assert!(!GraphReplayPolicy::Auto.should_replay_live());
    assert!(!GraphReplayPolicy::Disabled.should_replay_live());
    assert!(GraphReplayPolicy::Force.should_replay_live());
    let mut gr = CompiledGraphReplay::with_policy(GraphReplayPolicy::Force);
    (gr.recorded_key, gr.patches) = (Some((0, 7)), patches);
    gr.set_policy(GraphReplayPolicy::Auto);
    assert_eq!((gr.recorded_key(), gr.patches.len()), (None, 0));
}
