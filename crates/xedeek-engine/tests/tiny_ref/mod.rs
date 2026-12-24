//! Deterministic Tiny CPU Reference Transformer (`H=64, L=2, heads=4, kv_heads=2, head_dim=16,
//! inter=128, V=256`) implementing real RMSNorm + RoPE + GQA + SwiGLU + paged KV cache +
//! L1/L2 `NvmePrefixStore` prefix caching + rollback snapshots + `CausalTarget` for offline
//! zero-GPU parity verification.

#![allow(
    dead_code,
    reason = "shared offline reference harness helpers used selectively across test scenarios"
)]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use bytemuck::{cast_slice, try_cast_slice};
use xedeek_core::probe::splitmix64;
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_core::rope::build_rope_cos_sin_f32;
use xedeek_engine::kv::{
    build_checkpoints, DiskCheckpointMeta, NvmePrefixStore, NvmePrefixStoreConfig, KV_PAGE_TOKENS,
    MIN_EXACT_PREFIX_LEN,
};
use xedeek_engine::{CausalTarget, EngineError};
use xedeek_hf::{
    load_norm_f32, load_tensor_f16_bytes, write_safetensors, SafetensorsLoader,
    SafetensorsOutputTensor,
};
use xedeek_runtime::api::{PromptCachePlan, StopTokens};
use xedeek_runtime::sampler::{DraftDist, SamplingParams, TokenSampler};
use xedeek_runtime::telemetry::ModelRuntimeInfo;

/// Top-K logit width per verification/batch-decode row (`LM_VERIFY_TOPK`).
pub const VERIFY_TOPK: usize = 64;

/// Static geometry of the Tiny CPU Reference Transformer.
#[derive(Debug, Clone, Copy)]
pub struct TinyConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub inter_size: usize,
    pub vocab_size: usize,
    pub max_ctx: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
}

impl Default for TinyConfig {
    fn default() -> Self {
        Self {
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            inter_size: 128,
            vocab_size: 256,
            max_ctx: 512,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
        }
    }
}

impl TinyConfig {
    pub const fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    pub const fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    pub const fn kv_group_size(&self) -> usize {
        self.num_heads / self.num_kv_heads
    }
}

/// Deterministic zero-mean pseudo-random FP16 weight matrix (`[rows, cols]`) scaled by `scale`.
fn synth_f16_matrix(rows: usize, cols: usize, scale: f32, state: &mut u64) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(rows * cols * 2);
    for _ in 0..(rows * cols) {
        let u = splitmix64(state);
        // Map top 24 bits into [-1.0, 1.0].
        let unit = ((u >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        let bits = f32_to_f16_bits(unit * scale);
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    bytes
}

/// Deterministic positive RMSNorm weight vector (`[len]`) around `1.0`.
fn synth_f32_norm(len: usize, state: &mut u64) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(len * 4);
    for _ in 0..len {
        let u = splitmix64(state);
        let unit = ((u >> 40) as f32 / ((1u32 << 24) as f32)) * 0.2 - 0.1;
        bytes.extend_from_slice(&(1.0f32 + unit).to_le_bytes());
    }
    bytes
}

/// Generates a real HuggingFace-compatible `model.safetensors` file in `dir` with deterministic
/// weights for `cfg`.
pub fn write_synthetic_safetensors(dir: &Path, cfg: &TinyConfig, seed: u64) -> u64 {
    let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15;
    let h = cfg.hidden_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let inter = cfg.inter_size;
    let v = cfg.vocab_size;

    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_f16 = |dst: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                   name: String,
                   rows: usize,
                   cols: usize,
                   scale: f32,
                   rng: &mut u64| {
        dst.push((
            name,
            "F16",
            vec![rows, cols],
            synth_f16_matrix(rows, cols, scale, rng),
        ));
    };
    let add_f32 = |dst: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                   name: String,
                   len: usize,
                   rng: &mut u64| {
        dst.push((name, "F32", vec![len], synth_f32_norm(len, rng)));
    };

    // Embedding and LM head use larger spread so greedy argmax tokens are distinct and diverse.
    add_f16(
        &mut owned,
        "model.embed_tokens.weight".into(),
        v,
        h,
        0.45,
        &mut rng,
    );
    add_f16(&mut owned, "lm_head.weight".into(), v, h, 0.45, &mut rng);
    add_f32(&mut owned, "model.norm.weight".into(), h, &mut rng);

    let inv_h = 0.85 / (h as f32).sqrt();
    let inv_q = 0.85 / (qd as f32).sqrt();
    let inv_i = 0.85 / (inter as f32).sqrt();
    for l in 0..cfg.num_layers {
        let p = format!("model.layers.{l}");
        add_f32(
            &mut owned,
            format!("{p}.input_layernorm.weight"),
            h,
            &mut rng,
        );
        add_f32(
            &mut owned,
            format!("{p}.post_attention_layernorm.weight"),
            h,
            &mut rng,
        );
        add_f16(
            &mut owned,
            format!("{p}.self_attn.q_proj.weight"),
            qd,
            h,
            inv_h,
            &mut rng,
        );
        add_f16(
            &mut owned,
            format!("{p}.self_attn.k_proj.weight"),
            kvd,
            h,
            inv_h,
            &mut rng,
        );
        add_f16(
            &mut owned,
            format!("{p}.self_attn.v_proj.weight"),
            kvd,
            h,
            inv_h,
            &mut rng,
        );
        add_f16(
            &mut owned,
            format!("{p}.self_attn.o_proj.weight"),
            h,
            qd,
            inv_q,
            &mut rng,
        );
        add_f16(
            &mut owned,
            format!("{p}.mlp.gate_proj.weight"),
            inter,
            h,
            inv_h,
            &mut rng,
        );
        add_f16(
            &mut owned,
            format!("{p}.mlp.up_proj.weight"),
            inter,
            h,
            inv_h,
            &mut rng,
        );
        add_f16(
            &mut owned,
            format!("{p}.mlp.down_proj.weight"),
            h,
            inter,
            inv_i,
            &mut rng,
        );
    }

    let mut map: BTreeMap<String, SafetensorsOutputTensor<'_>> = BTreeMap::new();
    for (name, dtype, shape, data) in &owned {
        map.insert(
            name.clone(),
            SafetensorsOutputTensor {
                dtype,
                shape: shape.clone(),
                data: data.as_slice(),
            },
        );
    }
    let meta = BTreeMap::from([("format".into(), "pt".into())]);
    write_safetensors(dir.join("model.safetensors"), &map, Some(&meta))
        .expect("write synthetic model.safetensors")
}

/// Dequantized FP32 layer weights loaded from a synthetic Safetensors file.
#[derive(Debug, Clone)]
struct TinyLayerWeights {
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
}

/// Complete CPU reference transformer weights loaded via `xedeek_hf::SafetensorsLoader`.
#[derive(Debug, Clone)]
pub struct TinyWeights {
    pub cfg: TinyConfig,
    embed_tokens: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    layers: Vec<TinyLayerWeights>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

fn load_f16_as_f32(
    loader: &SafetensorsLoader,
    name: &str,
    expected_rows: usize,
    expected_cols: usize,
) -> Vec<f32> {
    let (shape, raw) = load_tensor_f16_bytes(loader, name).expect("load f16 tensor");
    assert_eq!(
        shape,
        vec![expected_rows, expected_cols],
        "shape mismatch for {name}"
    );
    let bits: &[u16] = cast_slice(&raw);
    bits.iter().copied().map(f16_bits_to_f32).collect()
}

fn load_norm_vec(loader: &SafetensorsLoader, name: &str, expected_len: usize) -> Vec<f32> {
    let w = load_norm_f32(loader, name, false).expect("load f32 norm");
    assert_eq!(w.len(), expected_len, "norm len mismatch for {name}");
    w
}

impl TinyWeights {
    /// Opens `dir` with `SafetensorsLoader` and decodes all reference weights + RoPE tables.
    pub fn load_from_dir(dir: &Path, cfg: TinyConfig) -> Self {
        let loader = SafetensorsLoader::open(dir).expect("open synthetic safetensors dir");
        let (h, qd, kvd, inter, v) = (
            cfg.hidden_size,
            cfg.q_dim(),
            cfg.kv_dim(),
            cfg.inter_size,
            cfg.vocab_size,
        );
        let embed_tokens = load_f16_as_f32(&loader, "model.embed_tokens.weight", v, h);
        let lm_head = load_f16_as_f32(&loader, "lm_head.weight", v, h);
        let final_norm = load_norm_vec(&loader, "model.norm.weight", h);

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("model.layers.{l}");
            layers.push(TinyLayerWeights {
                input_norm: load_norm_vec(&loader, &format!("{p}.input_layernorm.weight"), h),
                post_attn_norm: load_norm_vec(
                    &loader,
                    &format!("{p}.post_attention_layernorm.weight"),
                    h,
                ),
                q_proj: load_f16_as_f32(&loader, &format!("{p}.self_attn.q_proj.weight"), qd, h),
                k_proj: load_f16_as_f32(&loader, &format!("{p}.self_attn.k_proj.weight"), kvd, h),
                v_proj: load_f16_as_f32(&loader, &format!("{p}.self_attn.v_proj.weight"), kvd, h),
                o_proj: load_f16_as_f32(&loader, &format!("{p}.self_attn.o_proj.weight"), h, qd),
                gate_proj: load_f16_as_f32(&loader, &format!("{p}.mlp.gate_proj.weight"), inter, h),
                up_proj: load_f16_as_f32(&loader, &format!("{p}.mlp.up_proj.weight"), inter, h),
                down_proj: load_f16_as_f32(&loader, &format!("{p}.mlp.down_proj.weight"), h, inter),
            });
        }
        let (cos_bytes, sin_bytes) =
            build_rope_cos_sin_f32(cfg.max_ctx, cfg.head_dim / 2, cfg.rope_theta as f32, None);
        let rope_cos = cast_slice::<u8, f32>(&cos_bytes).to_vec();
        let rope_sin = cast_slice::<u8, f32>(&sin_bytes).to_vec();
        Self {
            cfg,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            rope_cos,
            rope_sin,
        }
    }

    /// Writes a deterministic Safetensors checkpoint into a fresh `TempDir` and reloads it.
    pub fn synthetic(cfg: TinyConfig, seed: u64) -> (tempfile::TempDir, Self) {
        let dir = tempfile::tempdir().expect("create synthetic model tempdir");
        write_synthetic_safetensors(dir.path(), &cfg, seed);
        let weights = Self::load_from_dir(dir.path(), cfg);
        (dir, weights)
    }
}

/// Fixed-size 64-token KV page for one transformer layer.
#[derive(Debug, Clone)]
struct KvPage {
    k: Vec<f32>,
    v: Vec<f32>,
}

impl KvPage {
    fn new(kv_dim: usize) -> Self {
        Self {
            k: vec![0.0; KV_PAGE_TOKENS * kv_dim],
            v: vec![0.0; KV_PAGE_TOKENS * kv_dim],
        }
    }
}

/// Per-sequence paged KV cache (`KV_PAGE_TOKENS = 64` per page) with exact rollback and
/// prefix serialization/restoration.
#[derive(Debug, Clone)]
pub struct PagedSlotKv {
    num_layers: usize,
    kv_dim: usize,
    /// `layers[l][page_idx]`
    layers: Vec<Vec<KvPage>>,
    len: usize,
}

impl PagedSlotKv {
    fn new(num_layers: usize, kv_dim: usize) -> Self {
        Self {
            num_layers,
            kv_dim,
            layers: (0..num_layers).map(|_| Vec::new()).collect(),
            len: 0,
        }
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    fn reset(&mut self) {
        for pages in &mut self.layers {
            pages.clear();
        }
        self.len = 0;
    }

    fn write(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        debug_assert_eq!(k.len(), self.kv_dim);
        debug_assert_eq!(v.len(), self.kv_dim);
        let page_idx = pos / KV_PAGE_TOKENS;
        let in_page = pos % KV_PAGE_TOKENS;
        let pages = &mut self.layers[layer];
        while pages.len() <= page_idx {
            pages.push(KvPage::new(self.kv_dim));
        }
        let off = in_page * self.kv_dim;
        pages[page_idx].k[off..off + self.kv_dim].copy_from_slice(k);
        pages[page_idx].v[off..off + self.kv_dim].copy_from_slice(v);
        if pos + 1 > self.len {
            self.len = pos + 1;
        }
    }

    fn read(&self, layer: usize, pos: usize) -> (&[f32], &[f32]) {
        let page_idx = pos / KV_PAGE_TOKENS;
        let in_page = pos % KV_PAGE_TOKENS;
        let off = in_page * self.kv_dim;
        let page = &self.layers[layer][page_idx];
        (
            &page.k[off..off + self.kv_dim],
            &page.v[off..off + self.kv_dim],
        )
    }

    /// Truncates KV to `valid_len`, dropping full trailing pages and zeroing partial tail slots.
    pub fn truncate(&mut self, valid_len: usize) {
        let keep_pages = valid_len.div_ceil(KV_PAGE_TOKENS);
        let tail_in_page = valid_len % KV_PAGE_TOKENS;
        for pages in &mut self.layers {
            pages.truncate(keep_pages);
            if tail_in_page != 0 && keep_pages > 0 {
                let last = &mut pages[keep_pages - 1];
                let start = tail_in_page * self.kv_dim;
                last.k[start..].fill(0.0);
                last.v[start..].fill(0.0);
            }
        }
        self.len = self.len.min(valid_len);
    }

    /// Serializes exact KV state for `[0..prefix_len)` into a deterministic little-endian byte slab.
    pub fn serialize_prefix(&self, prefix_len: usize) -> Vec<u8> {
        assert!(prefix_len <= self.len, "prefix_len exceeds populated KV");
        let per_layer_floats = prefix_len * self.kv_dim;
        let mut floats = Vec::with_capacity(self.num_layers * 2 * per_layer_floats);
        for l in 0..self.num_layers {
            for pos in 0..prefix_len {
                let (k, _) = self.read(l, pos);
                floats.extend_from_slice(k);
            }
            for pos in 0..prefix_len {
                let (_, v) = self.read(l, pos);
                floats.extend_from_slice(v);
            }
        }
        cast_slice(&floats).to_vec()
    }

    /// Restores exact KV state for `[0..prefix_len)` from a serialized byte slab.
    pub fn restore_prefix(&mut self, bytes: &[u8], prefix_len: usize) {
        self.reset();
        let floats: &[f32] = try_cast_slice(bytes).expect("aligned serialized KV f32 slice");
        let per_layer_floats = prefix_len * self.kv_dim;
        assert_eq!(floats.len(), self.num_layers * 2 * per_layer_floats);
        for l in 0..self.num_layers {
            let base = l * 2 * per_layer_floats;
            let k_all = &floats[base..base + per_layer_floats];
            let v_all = &floats[base + per_layer_floats..base + 2 * per_layer_floats];
            for pos in 0..prefix_len {
                let off = pos * self.kv_dim;
                self.write(
                    l,
                    pos,
                    &k_all[off..off + self.kv_dim],
                    &v_all[off..off + self.kv_dim],
                );
            }
        }
        self.len = prefix_len;
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&xi, &wi)| xi * inv_rms * wi)
        .collect()
}

fn linear_matvec(w: &[f32], out_dim: usize, in_dim: usize, x: &[f32]) -> Vec<f32> {
    debug_assert_eq!(x.len(), in_dim);
    debug_assert_eq!(w.len(), out_dim * in_dim);
    let mut y = vec![0.0f32; out_dim];
    for (o, yo) in y.iter_mut().enumerate() {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = 0.0f32;
        for (&wij, &xj) in row.iter().zip(x.iter()) {
            acc += wij * xj;
        }
        *yo = acc;
    }
    y
}

fn apply_rope_neox(
    x: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    cos_row: &[f32],
    sin_row: &[f32],
) {
    let half = head_dim / 2;
    for h in 0..num_heads {
        let base = h * head_dim;
        for d in 0..half {
            let x0 = x[base + d];
            let x1 = x[base + half + d];
            let c = cos_row[d];
            let s = sin_row[d];
            x[base + d] = x0 * c - x1 * s;
            x[base + half + d] = x0 * s + x1 * c;
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Deterministic greedy argmax (breaks ties by lowest token ID).
pub fn argmax_id(logits: &[f32]) -> i32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(ia, va), (ib, vb)| va.total_cmp(vb).then_with(|| ib.cmp(ia)))
        .map_or(0, |(i, _)| i as i32)
}

/// Extracts top-64 `(val, id)` pairs sorted descending into `out_vals` / `out_ids`.
pub fn fill_topk64(logits: &[f32], out_vals: &mut [f32], out_ids: &mut [i32]) {
    let mut pairs: Vec<(f32, i32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i as i32))
        .collect();
    pairs.sort_by(|(va, ia), (vb, ib)| vb.total_cmp(va).then_with(|| ia.cmp(ib)));
    let k = VERIFY_TOPK.min(pairs.len());
    for i in 0..k {
        out_vals[i] = pairs[i].0;
        out_ids[i] = pairs[i].1;
    }
    for i in k..VERIFY_TOPK {
        out_vals[i] = f32::NEG_INFINITY;
        out_ids[i] = 0;
    }
}

/// Multi-slot CPU reference transformer executing real RMSNorm + RoPE + GQA + SwiGLU + LM head.
#[derive(Debug, Clone)]
pub struct TinyCpuModel {
    pub weights: Arc<TinyWeights>,
    pub slots: Vec<PagedSlotKv>,
}

impl TinyCpuModel {
    pub fn new(weights: Arc<TinyWeights>, max_batch_size: usize) -> Self {
        let cfg = weights.cfg;
        let slots = (0..max_batch_size.max(1))
            .map(|_| PagedSlotKv::new(cfg.num_layers, cfg.kv_dim()))
            .collect();
        Self { weights, slots }
    }

    pub fn cfg(&self) -> TinyConfig {
        self.weights.cfg
    }

    fn embed_token(&self, token_id: i32) -> Vec<f32> {
        let cfg = self.weights.cfg;
        let id = token_id.clamp(0, (cfg.vocab_size - 1) as i32) as usize;
        let off = id * cfg.hidden_size;
        self.weights.embed_tokens[off..off + cfg.hidden_size].to_vec()
    }

    fn gqa_attend_single(&self, slot: usize, layer: usize, q: &[f32], pos: usize) -> Vec<f32> {
        let cfg = self.weights.cfg;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let group = cfg.kv_group_size();
        let kv = &self.slots[slot];
        let mut out = vec![0.0f32; cfg.q_dim()];
        let n_kv_tokens = pos + 1;
        let mut scores = vec![0.0f32; n_kv_tokens];

        for h in 0..cfg.num_heads {
            let kvh = h / group;
            let q_head = &q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for (t, st) in scores.iter_mut().enumerate() {
                let (k_row, _) = kv.read(layer, t);
                let k_head = &k_row[kvh * cfg.head_dim..(kvh + 1) * cfg.head_dim];
                let mut dot = 0.0f32;
                for (&qi, &ki) in q_head.iter().zip(k_head.iter()) {
                    dot += qi * ki;
                }
                let s = dot * scale;
                *st = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_exp += *s;
            }
            let inv_sum = 1.0 / sum_exp;
            let o_head = &mut out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            for (t, &prob_unnorm) in scores.iter().enumerate() {
                let w = prob_unnorm * inv_sum;
                let (_, v_row) = kv.read(layer, t);
                let v_head = &v_row[kvh * cfg.head_dim..(kvh + 1) * cfg.head_dim];
                for (od, &vd) in o_head.iter_mut().zip(v_head.iter()) {
                    *od += w * vd;
                }
            }
        }
        out
    }

    fn run_mlp_residual(&self, lw: &TinyLayerWeights, hidden: &mut [f32]) {
        let cfg = self.weights.cfg;
        let normed = rms_norm(hidden, &lw.post_attn_norm, cfg.rms_norm_eps);
        let gate = linear_matvec(&lw.gate_proj, cfg.inter_size, cfg.hidden_size, &normed);
        let up = linear_matvec(&lw.up_proj, cfg.inter_size, cfg.hidden_size, &normed);
        let mid: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| silu(g) * u)
            .collect();
        let down = linear_matvec(&lw.down_proj, cfg.hidden_size, cfg.inter_size, &mid);
        for (h, d) in hidden.iter_mut().zip(down.iter()) {
            *h += *d;
        }
    }

    fn project_lm_head(&self, hidden: &[f32]) -> Vec<f32> {
        let cfg = self.weights.cfg;
        let normed = rms_norm(hidden, &self.weights.final_norm, cfg.rms_norm_eps);
        linear_matvec(
            &self.weights.lm_head,
            cfg.vocab_size,
            cfg.hidden_size,
            &normed,
        )
    }

    /// Single-token (`M=1`) forward pass writing K/V at `pos` in `slot` and returning FP32 logits.
    pub fn forward_token_slot(&mut self, slot: usize, token_id: i32, pos: usize) -> Vec<f32> {
        let cfg = self.weights.cfg;
        assert!(pos < cfg.max_ctx, "pos {pos} >= max_ctx {}", cfg.max_ctx);
        let half = cfg.head_dim / 2;
        let cos_row = &self.weights.rope_cos[pos * half..(pos + 1) * half];
        let sin_row = &self.weights.rope_sin[pos * half..(pos + 1) * half];

        let mut hidden = self.embed_token(token_id);
        for l in 0..cfg.num_layers {
            let lw = &self.weights.layers[l];
            let normed = rms_norm(&hidden, &lw.input_norm, cfg.rms_norm_eps);
            let mut q = linear_matvec(&lw.q_proj, cfg.q_dim(), cfg.hidden_size, &normed);
            let mut k = linear_matvec(&lw.k_proj, cfg.kv_dim(), cfg.hidden_size, &normed);
            let v = linear_matvec(&lw.v_proj, cfg.kv_dim(), cfg.hidden_size, &normed);
            apply_rope_neox(&mut q, cfg.num_heads, cfg.head_dim, cos_row, sin_row);
            apply_rope_neox(&mut k, cfg.num_kv_heads, cfg.head_dim, cos_row, sin_row);
            self.slots[slot].write(l, pos, &k, &v);

            let attn_out = self.gqa_attend_single(slot, l, &q, pos);
            let o = linear_matvec(&lw.o_proj, cfg.hidden_size, cfg.q_dim(), &attn_out);
            for (h, oi) in hidden.iter_mut().zip(o.iter()) {
                *h += *oi;
            }
            self.run_mlp_residual(lw, &mut hidden);
        }
        self.project_lm_head(&hidden)
    }

    /// Chunked (`M >= 1`) forward pass executing layer-by-layer batched QKV + KV write + causal
    /// attention + MLP across `tokens` at `[pos_start..pos_start + tokens.len())`.
    pub fn forward_chunk_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
        pos_start: usize,
        compute_all_logits: bool,
    ) -> Vec<Vec<f32>> {
        let cfg = self.weights.cfg;
        let m = tokens.len();
        assert!(m > 0 && pos_start + m <= cfg.max_ctx);
        let half = cfg.head_dim / 2;

        let mut states: Vec<Vec<f32>> = tokens.iter().map(|&t| self.embed_token(t)).collect();
        for l in 0..cfg.num_layers {
            let lw = &self.weights.layers[l];
            // Stage 1: batched QKV + RoPE + paged KV write for all rows in the chunk.
            let mut q_rows = Vec::with_capacity(m);
            for (ti, st) in states.iter().enumerate() {
                let pos = pos_start + ti;
                let cos_row = &self.weights.rope_cos[pos * half..(pos + 1) * half];
                let sin_row = &self.weights.rope_sin[pos * half..(pos + 1) * half];
                let normed = rms_norm(st, &lw.input_norm, cfg.rms_norm_eps);
                let mut q = linear_matvec(&lw.q_proj, cfg.q_dim(), cfg.hidden_size, &normed);
                let mut k = linear_matvec(&lw.k_proj, cfg.kv_dim(), cfg.hidden_size, &normed);
                let v = linear_matvec(&lw.v_proj, cfg.kv_dim(), cfg.hidden_size, &normed);
                apply_rope_neox(&mut q, cfg.num_heads, cfg.head_dim, cos_row, sin_row);
                apply_rope_neox(&mut k, cfg.num_kv_heads, cfg.head_dim, cos_row, sin_row);
                self.slots[slot].write(l, pos, &k, &v);
                q_rows.push(q);
            }
            // Stage 2: causal GQA attention + O-proj + SwiGLU MLP for each row.
            for (ti, st) in states.iter_mut().enumerate() {
                let pos = pos_start + ti;
                let attn_out = self.gqa_attend_single(slot, l, &q_rows[ti], pos);
                let o = linear_matvec(&lw.o_proj, cfg.hidden_size, cfg.q_dim(), &attn_out);
                for (h, oi) in st.iter_mut().zip(o.iter()) {
                    *h += *oi;
                }
                self.run_mlp_residual(lw, st);
            }
        }
        if compute_all_logits {
            states.iter().map(|s| self.project_lm_head(s)).collect()
        } else {
            vec![self.project_lm_head(states.last().expect("non-empty chunk"))]
        }
    }
}

/// Entry cached in the L1 in-memory prefix cache.
#[derive(Debug, Clone)]
struct L1PrefixEntry {
    tokens: Vec<i32>,
    kv_bytes: Vec<u8>,
    exact_next_token: Option<i32>,
}

/// Outcome of restoring a prefix from L1 or L2 `NvmePrefixStore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefPrefixRestore {
    pub cache_tier: i32,
    pub cached_tokens: usize,
    pub exact_next_token: Option<i32>,
}

/// Speculative rollback snapshot taken by `verify_batch_topk64` before `commit_verify`.
struct VerifySnapshot {
    pos_start: usize,
    last_m: usize,
    kv_before: PagedSlotKv,
}

/// Telemetry counters observed on `TinyCpuTarget`.
#[derive(Debug, Clone, Copy, Default)]
pub struct TargetCounters {
    pub idle_calls: usize,
    pub reset_calls: usize,
    pub prefill_calls: usize,
    pub decode_calls: usize,
    pub batch_decode_calls: usize,
    pub max_batch_observed: usize,
    pub checkpoint_saves: usize,
    pub l1_hits: usize,
    pub l2_hits: usize,
}

/// Real CPU-backed [`CausalTarget`] implementing paged KV, L1/L2 prefix caching, speculative
/// verify + rollback, and multi-slot continuous batching for `ManagedCausalEngine`.
pub struct TinyCpuTarget {
    pub model: TinyCpuModel,
    pub max_batch: usize,
    fingerprint: String,
    l1_cache: Vec<L1PrefixEntry>,
    l2_store: Option<NvmePrefixStore>,
    verify_snap: Option<VerifySnapshot>,
    pub counters: TargetCounters,
}

impl TinyCpuTarget {
    pub fn new(weights: Arc<TinyWeights>, max_batch: usize) -> Self {
        Self {
            model: TinyCpuModel::new(weights, max_batch),
            max_batch: max_batch.max(1),
            fingerprint: "tiny-cpu-ref-v1".into(),
            l1_cache: Vec::new(),
            l2_store: None,
            verify_snap: None,
            counters: TargetCounters::default(),
        }
    }

    /// Attaches a real disk-backed L2 [`NvmePrefixStore`] in `cache_dir`.
    pub fn with_nvme_store(mut self, cache_dir: &Path) -> Self {
        let cfg = NvmePrefixStoreConfig {
            cache_dir: cache_dir.to_path_buf(),
            ..Default::default()
        };
        self.l2_store = Some(NvmePrefixStore::new(cfg).expect("open NvmePrefixStore"));
        self
    }

    /// Drops and reopens the L2 [`NvmePrefixStore`] at `cache_dir` (simulating process restart)
    /// and clears L1 so subsequent restores must come from disk.
    pub fn reopen_l2_cold(&mut self, cache_dir: &Path) {
        if let Some(ref s) = self.l2_store {
            s.flush();
        }
        self.l2_store = None;
        self.l1_cache.clear();
        let cfg = NvmePrefixStoreConfig {
            cache_dir: cache_dir.to_path_buf(),
            ..Default::default()
        };
        self.l2_store = Some(NvmePrefixStore::new(cfg).expect("reopen NvmePrefixStore"));
    }

    /// Saves `[0..tokens.len())` of `slot`'s KV into L1 and (if attached) L2 `NvmePrefixStore`.
    pub fn save_prefix_with_next(&mut self, slot: usize, tokens: &[i32], next_tok: Option<i32>) {
        if tokens.len() < MIN_EXACT_PREFIX_LEN || self.model.slots[slot].len() < tokens.len() {
            return;
        }
        let kv_bytes = self.model.slots[slot].serialize_prefix(tokens.len());
        self.l1_cache.retain(|e| e.tokens != tokens);
        self.l1_cache.push(L1PrefixEntry {
            tokens: tokens.to_vec(),
            kv_bytes: kv_bytes.clone(),
            exact_next_token: next_tok,
        });
        if let Some(ref store) = self.l2_store {
            let mut meta =
                DiskCheckpointMeta::new(&self.fingerprint, tokens.to_vec(), kv_bytes.len() as u64);
            if let Some(nt) = next_tok {
                meta.has_next_token = true;
                meta.next_token = nt;
            }
            meta.qsa_num_pages = tokens.len().div_ceil(KV_PAGE_TOKENS) as u64;
            let state_len = kv_bytes.len();
            store.store_async(meta, Some(Arc::new(kv_bytes)), state_len, None);
            store.flush();
        }
        self.counters.checkpoint_saves += 1;
    }

    /// Restores the longest matching prefix (`<= max_restore`) from L1 or L2 `NvmePrefixStore`.
    pub fn restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_restore: usize,
        need_logits: bool,
    ) -> RefPrefixRestore {
        let cap = max_restore.min(prompt_ids.len());
        // 1. Try L1 in-memory cache first.
        let mut best_l1: Option<usize> = None;
        for (idx, entry) in self.l1_cache.iter().enumerate() {
            let n = entry.tokens.len();
            if n > cap || !prompt_ids.starts_with(&entry.tokens) {
                continue;
            }
            if n == prompt_ids.len() && (need_logits || entry.exact_next_token.is_none()) {
                continue;
            }
            if best_l1.is_none_or(|b| n > self.l1_cache[b].tokens.len()) {
                best_l1 = Some(idx);
            }
        }
        if let Some(idx) = best_l1 {
            let entry = self.l1_cache[idx].clone();
            let n = entry.tokens.len();
            self.model.slots[slot].restore_prefix(&entry.kv_bytes, n);
            self.counters.l1_hits += 1;
            return RefPrefixRestore {
                cache_tier: 1,
                cached_tokens: n,
                exact_next_token: (n == prompt_ids.len())
                    .then_some(entry.exact_next_token)
                    .flatten(),
            };
        }

        // 2. Fall back to L2 disk-backed NvmePrefixStore.
        if let Some(ref store) = self.l2_store {
            let search_slice = &prompt_ids[..cap];
            if let Some(meta) = store.find_longest_prefix(
                &self.fingerprint,
                search_slice,
                need_logits && cap == prompt_ids.len(),
                false,
                0,
                0,
            ) {
                let n = meta.tokens.len();
                let mut buf = vec![0u8; meta.state_bytes as usize];
                if store
                    .load_blob(&meta, &mut buf, meta.state_bytes as usize, None)
                    .is_ok()
                {
                    self.model.slots[slot].restore_prefix(&buf, n);
                    self.counters.l2_hits += 1;
                    return RefPrefixRestore {
                        cache_tier: 2,
                        cached_tokens: n,
                        exact_next_token: (n == prompt_ids.len() && meta.has_next_token)
                            .then_some(meta.next_token),
                    };
                }
            }
        }

        self.model.slots[slot].reset();
        RefPrefixRestore {
            cache_tier: 0,
            cached_tokens: 0,
            exact_next_token: None,
        }
    }

    /// Runs a prefix-cached prefill + greedy decode sequence using `build_checkpoints`, returning
    /// `(restore_info, prefill_last_logits, generated_ids)`.
    pub fn run_prefix_cached_greedy(
        &mut self,
        prompt_ids: &[i32],
        gen_steps: usize,
        plan: &PromptCachePlan,
        want_prefill_logits: bool,
    ) -> (RefPrefixRestore, Option<Vec<f32>>, Vec<i32>) {
        let restore =
            self.restore_prefix_slot(0, prompt_ids, prompt_ids.len(), want_prefill_logits);
        let (first_tok, prefill_logits) = if restore.cached_tokens == prompt_ids.len() {
            (
                restore.exact_next_token.expect("exact hit next_token"),
                None,
            )
        } else {
            let mut off = restore.cached_tokens;
            for cp in build_checkpoints(prompt_ids.len(), off, 0, plan) {
                let _ = self
                    .model
                    .forward_chunk_slot(0, &prompt_ids[off..cp], off, false);
                self.save_prefix_with_next(0, &prompt_ids[..cp], None);
                off = cp;
            }
            let logits = self
                .model
                .forward_chunk_slot(0, &prompt_ids[off..], off, false)
                .pop()
                .expect("last logits");
            let tok = argmax_id(&logits);
            self.save_prefix_with_next(0, prompt_ids, Some(tok));
            (tok, want_prefill_logits.then_some(logits))
        };

        let mut generated = Vec::with_capacity(gen_steps);
        if gen_steps > 0 {
            let mut cur = first_tok;
            generated.push(cur);
            let mut pos = prompt_ids.len();
            while generated.len() < gen_steps {
                let logits = self.model.forward_token_slot(0, cur, pos);
                cur = argmax_id(&logits);
                generated.push(cur);
                pos += 1;
            }
        }
        (restore, prefill_logits, generated)
    }
}

impl CausalTarget for TinyCpuTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "tiny-cpu-ref".into(),
            max_ctx: self.model.cfg().max_ctx as i32,
            ..Default::default()
        }
    }

    fn load_ms(&self) -> f64 {
        1.0
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.counters.idle_calls += 1;
        Ok(())
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.counters.reset_calls += 1;
        for slot in &mut self.model.slots {
            slot.reset();
        }
        self.verify_snap = None;
        Ok(())
    }

    fn prefill(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.prefill_chunk_slot(0, prompt_ids, pos_start, compute_last, want_logits)
    }

    fn decode_one(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.counters.decode_calls += 1;
        let logits = self.model.forward_token_slot(0, token_id, pos);
        let tok = argmax_id(&logits);
        Ok((tok, want_logits.then_some(logits)))
    }

    fn save_prefix_checkpoint(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        self.save_prefix_with_next(0, tokens, None);
        Ok(())
    }

    fn clear_prefix_cache(&mut self) {
        self.l1_cache.clear();
    }

    fn verify_batch_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        _aux_layer_ids: &[u32],
        _capture_aux: bool,
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        let m = tokens.len();
        if m == 0 || m > 8 {
            return Err(EngineError::InvalidInput(format!(
                "verify_batch_topk64 invalid m={m}"
            )));
        }
        self.verify_snap = Some(VerifySnapshot {
            pos_start,
            last_m: m,
            kv_before: self.model.slots[0].clone(),
        });
        let all_logits = self.model.forward_chunk_slot(0, tokens, pos_start, true);
        for (i, logits) in all_logits.iter().enumerate() {
            let off = i * VERIFY_TOPK;
            fill_topk64(
                logits,
                &mut out_topk_vals[off..off + VERIFY_TOPK],
                &mut out_topk_ids[off..off + VERIFY_TOPK],
            );
        }
        Ok(0)
    }

    fn commit_verify(&mut self, n_valid: usize) -> Result<(), EngineError> {
        let snap = self.verify_snap.take().ok_or_else(|| {
            EngineError::Runtime("commit_verify without active verify_batch".into())
        })?;
        if n_valid > snap.last_m {
            return Err(EngineError::InvalidInput(format!(
                "commit_verify n_valid={n_valid} > last_m={}",
                snap.last_m
            )));
        }
        if n_valid == 0 {
            self.model.slots[0] = snap.kv_before;
        } else if n_valid < snap.last_m {
            self.model.slots[0].truncate(snap.pos_start + n_valid);
        }
        Ok(())
    }

    fn max_batch_size(&self) -> usize {
        self.max_batch
    }

    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        slot < self.max_batch && total_tokens <= self.model.cfg().max_ctx
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.max_batch {
            return Err(EngineError::InvalidInput(format!(
                "reset_slot {slot} >= max_batch {}",
                self.max_batch
            )));
        }
        self.model.slots[slot].reset();
        Ok(())
    }

    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        self.save_prefix_with_next(slot, tokens, None);
        Ok(())
    }

    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        chunk_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if slot >= self.max_batch {
            return Err(EngineError::InvalidInput(format!(
                "prefill_chunk_slot {slot} >= max_batch {}",
                self.max_batch
            )));
        }
        self.counters.prefill_calls += 1;
        let logits = self
            .model
            .forward_chunk_slot(slot, chunk_ids, pos_start, false)
            .pop()
            .expect("last chunk logits");
        let tok = if compute_last { argmax_id(&logits) } else { 0 };
        Ok((tok, (compute_last && want_logits).then_some(logits)))
    }

    fn decode_batch_topk64(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let b = slots.len();
        self.counters.batch_decode_calls += 1;
        self.counters.max_batch_observed = self.counters.max_batch_observed.max(b);
        for bi in 0..b {
            let logits = self
                .model
                .forward_token_slot(slots[bi], tokens[bi], positions[bi]);
            let off = bi * VERIFY_TOPK;
            fill_topk64(
                &logits,
                &mut out_topk_vals[off..off + VERIFY_TOPK],
                &mut out_topk_ids[off..off + VERIFY_TOPK],
            );
        }
        Ok(())
    }
}

/// Draft proposal policy for offline greedy speculative verification tests.
#[derive(Debug, Clone, Copy)]
pub enum GreedyDraftPolicy {
    /// Drafts the exact target greedy tokens (100% acceptance).
    Oracle { k: usize },
    /// Drafts exact tokens up to `mismatch_at`, then deliberately corrupts the rest.
    MismatchAt { k: usize, mismatch_at: usize },
    /// Always proposes wrong tokens (`(tok + 1) % V`, 0% acceptance, 100% rollback).
    AlwaysWrong { k: usize },
}

/// Summary of a speculative decoding run against `TinyCpuTarget`.
#[derive(Debug, Clone)]
pub struct SpecRunOutcome {
    pub generated: Vec<i32>,
    pub rounds: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub rollbacks: usize,
    pub final_kv_len: usize,
    pub elapsed_ms: f64,
}

/// Runs pure greedy speculative verification using `CausalTarget::verify_batch_topk64` +
/// `CausalTarget::commit_verify` + `StopTokens`, verifying exact rollback & stop truncation.
pub fn run_speculative_greedy(
    target: &mut TinyCpuTarget,
    oracle_tokens: &[i32],
    prompt_ids: &[i32],
    max_gen: usize,
    stops: StopTokens<'_>,
    policy: GreedyDraftPolicy,
) -> SpecRunOutcome {
    let t0 = Instant::now();
    target.reset_state().expect("reset target");
    let (first_tok, _) = target
        .prefill(prompt_ids, 0, true, false)
        .expect("prefill target");

    let mut generated = Vec::with_capacity(max_gen);
    let mut cur_tok = first_tok;
    let mut cur_pos = prompt_ids.len();
    let (mut rounds, mut total_drafted, mut total_accepted, mut rollbacks) = (0, 0, 0, 0);

    if max_gen > 0 {
        generated.push(cur_tok);
    }
    if stops.contains(cur_tok) || generated.len() >= max_gen {
        return SpecRunOutcome {
            generated,
            rounds,
            total_drafted,
            total_accepted,
            rollbacks,
            final_kv_len: target.model.slots[0].len(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    let vocab = target.model.cfg().vocab_size as i32;
    let mut vvals = vec![0.0f32; 8 * VERIFY_TOPK];
    let mut vids = vec![0i32; 8 * VERIFY_TOPK];

    while generated.len() < max_gen {
        let rem = max_gen - generated.len();
        let max_k = match policy {
            GreedyDraftPolicy::Oracle { k }
            | GreedyDraftPolicy::MismatchAt { k, .. }
            | GreedyDraftPolicy::AlwaysWrong { k } => k,
        }
        .min(7)
        .min(rem.saturating_sub(1));
        let gen_idx = generated.len();

        let mut batch = Vec::with_capacity(1 + max_k);
        batch.push(cur_tok);
        for j in 0..max_k {
            let oracle = oracle_tokens.get(gen_idx + j).copied().unwrap_or(0);
            let draft = match policy {
                GreedyDraftPolicy::Oracle { .. } => oracle,
                GreedyDraftPolicy::MismatchAt { mismatch_at, .. } => {
                    if j < mismatch_at {
                        oracle
                    } else {
                        (oracle + 1 + j as i32) % vocab
                    }
                }
                GreedyDraftPolicy::AlwaysWrong { .. } => (oracle + 1 + j as i32) % vocab,
            };
            batch.push(draft);
        }

        let m = batch.len();
        target
            .verify_batch_topk64(
                &batch,
                cur_pos,
                &[],
                false,
                &mut vvals[..m * VERIFY_TOPK],
                &mut vids[..m * VERIFY_TOPK],
            )
            .expect("verify_batch_topk64");

        let mut accepted = 0usize;
        let mut emitted = Vec::with_capacity(m);
        let mut hit_stop = false;

        for j in 0..max_k {
            let target_tok = vids[j * VERIFY_TOPK];
            if target_tok == batch[j + 1] {
                accepted += 1;
                emitted.push(target_tok);
                if stops.contains(target_tok) || generated.len() + emitted.len() >= max_gen {
                    hit_stop = true;
                    break;
                }
            } else {
                // Emit target's exact correction token and reject remaining drafts.
                emitted.push(target_tok);
                if stops.contains(target_tok) || generated.len() + emitted.len() >= max_gen {
                    hit_stop = true;
                }
                break;
            }
        }
        // If all `max_k` drafts were accepted without hitting stop or max_gen, emit bonus token.
        if !hit_stop && accepted == max_k && generated.len() + emitted.len() < max_gen {
            let bonus = vids[max_k * VERIFY_TOPK];
            emitted.push(bonus);
            if stops.contains(bonus) {
                hit_stop = true;
            }
        }

        // Exact KV commit count: the anchor row (`batch[0]`) + each accepted draft that was
        // itself consumed to produce the next token (when stopping mid-burst, do not commit
        // tokens strictly after the stop token).
        let n_valid = if hit_stop {
            emitted.len().min(m)
        } else if accepted == max_k {
            m
        } else {
            accepted + 1
        };
        if n_valid < m {
            rollbacks += 1;
        }
        target.commit_verify(n_valid).expect("commit_verify");

        rounds += 1;
        total_drafted += max_k;
        total_accepted += accepted;
        cur_pos += n_valid;
        generated.extend_from_slice(&emitted);
        cur_tok = *generated.last().expect("emitted non-empty");
        if hit_stop {
            break;
        }
    }

    SpecRunOutcome {
        generated,
        rounds,
        total_drafted,
        total_accepted,
        rollbacks,
        final_kv_len: target.model.slots[0].len(),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Runs stochastic speculative verification using `TokenSampler::build_draft_dist_from_topk` and
/// `TokenSampler::verify_draft_from_topk`, optionally perturbing draft logits by `perturb_logit`
/// to trigger real rejection sampling + KV rollback.
pub fn run_speculative_stochastic(
    target: &mut TinyCpuTarget,
    draft_model: &mut TinyCpuModel,
    prompt_ids: &[i32],
    max_gen: usize,
    k: usize,
    sampling: &SamplingParams,
    perturb_logit: f32,
) -> SpecRunOutcome {
    let t0 = Instant::now();
    target.reset_state().expect("reset target");
    draft_model.slots[0].reset();

    let mut sampler = TokenSampler::new(sampling.clone());
    let mut recent = prompt_ids.to_vec();

    let (_, first_logits_opt) = target
        .prefill(prompt_ids, 0, true, true)
        .expect("prefill target");
    let _ = draft_model.forward_chunk_slot(0, prompt_ids, 0, false);
    let mut first_logits = first_logits_opt.expect("prefill logits");
    let mut cur_tok = sampler.sample(&mut first_logits, &recent);
    recent.push(cur_tok);

    let mut generated = Vec::with_capacity(max_gen);
    if max_gen > 0 {
        generated.push(cur_tok);
    }

    let mut cur_pos = prompt_ids.len();
    let (mut rounds, mut total_drafted, mut total_accepted, mut rollbacks) = (0, 0, 0, 0);
    let mut dvals = [0.0f32; VERIFY_TOPK];
    let mut dids = [0i32; VERIFY_TOPK];
    let mut vvals = vec![0.0f32; 8 * VERIFY_TOPK];
    let mut vids = vec![0i32; 8 * VERIFY_TOPK];

    while generated.len() < max_gen {
        let step_k = k.min(7).min((max_gen - generated.len()).saturating_sub(1));
        let draft_snap = draft_model.slots[0].clone();

        let mut batch = Vec::with_capacity(1 + step_k);
        let mut draft_dists: Vec<DraftDist> = Vec::with_capacity(step_k);
        let mut draft_recent = recent.clone();
        batch.push(cur_tok);

        let mut d_tok = cur_tok;
        for j in 0..step_k {
            let mut d_logits = draft_model.forward_token_slot(0, d_tok, cur_pos + j);
            if perturb_logit != 0.0 {
                for (tid, lv) in d_logits.iter_mut().enumerate() {
                    let sign = if (tid + j) % 2 == 0 { 1.0 } else { -1.0 };
                    *lv += sign * perturb_logit;
                }
            }
            fill_topk64(&d_logits, &mut dvals, &mut dids);
            let dist = sampler.build_draft_dist_from_topk(&dvals, &dids, &draft_recent);
            let next_d = sampler.sample_from_draft_dist(&dist);
            draft_dists.push(dist);
            batch.push(next_d);
            draft_recent.push(next_d);
            d_tok = next_d;
        }

        let m = batch.len();
        target
            .verify_batch_topk64(
                &batch,
                cur_pos,
                &[],
                false,
                &mut vvals[..m * VERIFY_TOPK],
                &mut vids[..m * VERIFY_TOPK],
            )
            .expect("verify_batch_topk64");

        let mut accepted = 0usize;
        let mut emitted = Vec::with_capacity(m);
        let mut rejected = false;
        for j in 0..step_k {
            let off = j * VERIFY_TOPK;
            let vr = sampler.verify_draft_from_topk(
                &vvals[off..off + VERIFY_TOPK],
                &vids[off..off + VERIFY_TOPK],
                batch[j + 1],
                &draft_dists[j],
                &recent,
            );
            recent.push(vr.token);
            emitted.push(vr.token);
            if vr.accepted {
                accepted += 1;
            } else {
                rejected = true;
                break;
            }
            if generated.len() + emitted.len() >= max_gen {
                break;
            }
        }
        if !rejected && accepted == step_k && generated.len() + emitted.len() < max_gen {
            let off = step_k * VERIFY_TOPK;
            let bonus = sampler.sample_from_topk(
                &vvals[off..off + VERIFY_TOPK],
                &vids[off..off + VERIFY_TOPK],
                &recent,
            );
            recent.push(bonus);
            emitted.push(bonus);
        }

        let n_valid = if !rejected && accepted == step_k {
            m
        } else {
            accepted + 1
        };
        if n_valid < m {
            rollbacks += 1;
        }
        target.commit_verify(n_valid).expect("commit_verify");

        // Synchronize draft model KV with target's committed prefix.
        draft_model.slots[0] = draft_snap;
        for (j, &tok) in batch.iter().enumerate().take(n_valid) {
            let _ = draft_model.forward_token_slot(0, tok, cur_pos + j);
        }

        rounds += 1;
        total_drafted += step_k;
        total_accepted += accepted;
        cur_pos += n_valid;
        generated.extend_from_slice(&emitted);
        cur_tok = *generated.last().expect("emitted non-empty");
    }

    SpecRunOutcome {
        generated,
        rounds,
        total_drafted,
        total_accepted,
        rollbacks,
        final_kv_len: target.model.slots[0].len(),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}
