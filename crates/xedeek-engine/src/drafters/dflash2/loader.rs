//! Direct HuggingFace Safetensors loader for DFlash1/DFlash2 weights, ring KV, workspace,
//! and optional candidate path selector.

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::{DFlash2Config, ModelConfig, TensorDType, EAGLE3_MAX_AUX_LAYERS};
use xedeek_gpu::{DeviceArena, ImmediateList, L0Context, PinnedHostBuffer};
use xedeek_model_io::{
    f32_slice_to_f16_bits, inspect_hf_draft_dir, load_fused_gate_up, load_fused_qkv,
    load_pruned_draft_lm_head_for_dirs, CheckpointSource, HfDraftFamily, SafetensorsLoader,
};

use crate::arena_upload::{define_arena_workspace, ArenaLayout, ArenaPlanner, SliceResolver};
use crate::arena_upload::{run_two_pass, WeightPass};
use crate::causal_target::{upload_bytes_arena, with_upload_ring, DevSlice};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::policy::{DFlash2FactoredRope, DFlash2PathSelector, DFlash2RingKvLayout};
use crate::EngineError;

pub(crate) const DFLASH2_TOPK: usize = 16;
pub(crate) const DFLASH2_TOPK_BLOCKS: usize = 32;
pub(crate) const DFLASH2_MAX_CTX_CHUNK: usize = 512;

define_arena_workspace! {
    /// Named GPU workspace slices for [`DFlash2LoadedState`] (exact Pass-1 reservation order).
    pub(crate) struct DFlash2WsSlices {
        spec: DFlash2WsSpec,
        plan: DFlash2WsPlan,
        fields: {
            rope_lo,
            rope_hi,
            ctrl,
            residual,
            norm,
            conv_tmp,
            conv_delta,
            qkv,
            attn_out,
            mlp_mid,
            ctx_fc_tmp,
            ctx_fc_out,
            ctx_kv_tmp,
            logits_f16,
            topk_vals,
            topk_ids,
            topk_svals,
            topk_sids,
            sel_gates,
        }
    }
}

/// Default pruned draft LM head row count (`32,768`, 64-aligned) synthesized from
/// Target's `lm_head` when a DFlash / DFlash2 checkpoint omits its own `lm_head.weight` and
/// Target's shared `lm_head` is wider than 4-bit (`Q8_0`).
pub const DFLASH2_PRUNED_DRAFT_VOCAB: usize = 32_768;

/// Returns `true` when synthesizing a pruned `32K` draft LM head is beneficial over
/// sharing Target's full-vocab `lm_head`.
///
/// Targets with `Q8_0` LM heads pay full-vocab traffic across `M = 7..15` draft tokens; pruning to
/// `32K` rows avoids full-vocab projection without lossy W4 re-quantization. Targets already using
/// 4-bit FP16 LM heads (`W4A16G128` / `Nvfp4G16`, e.g. `Qwen3.5-27B`) run fast 4-bit drafting
/// with zero vocabulary truncation and zero extra VRAM.
#[must_use]
pub const fn should_prune_dflash2_lm_head(target_lm_dtype: TensorDType) -> bool {
    matches!(target_lm_dtype, TensorDType::Q8_0)
}

pub use xedeek_model_io::PrunedDraftLmHead;

/// Extracts a pruned draft LM head directly from `target_dir`'s `lm_head` /
/// `embed_tokens` Safetensors when a DFlash / DFlash2 checkpoint omits its own `lm_head`.
pub fn load_dflash2_pruned_lm_head(
    draft_dir: &Path,
    target_dir: &Path,
    full_vocab: usize,
    pruned_vocab: usize,
) -> Result<Option<PrunedDraftLmHead>, EngineError> {
    load_pruned_draft_lm_head_for_dirs(draft_dir, target_dir, full_vocab, pruned_vocab)
        .map_err(EngineError::from)
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ConvSlices {
    pub(crate) base: DevSlice,
    pub(crate) proj: LinearWeight,
}

impl ConvSlices {
    #[inline]
    pub(crate) const fn is_active(self) -> bool {
        self.base.addr() != 0 && self.proj.w.addr() != 0
    }
}

/// Device weight slices for one DFlash2 block-diffusion layer.
#[derive(Debug, Clone, Copy, Default)]
pub struct DFlash2LayerWeights {
    pub(crate) attn_norm: DevSlice,
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) qkv: LinearWeight,
    pub(crate) o: LinearWeight,
    pub(crate) attn_conv: ConvSlices,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) gate_up: LinearWeight,
    pub(crate) down: LinearWeight,
    pub(crate) mlp_conv: ConvSlices,
}

pub(crate) struct DFlash2LoadedState {
    pub(crate) cfg: ModelConfig,
    pub(crate) ext: DFlash2Config,
    pub(crate) max_ctx: usize,
    pub(crate) kv_ring_cap: usize,
    pub(crate) has_own_lm_head: bool,
    pub(crate) weight_arena: DeviceArena,
    #[expect(
        dead_code,
        reason = "owns device ring-KV allocations referenced via DevSlice"
    )]
    pub(crate) kv_arena: DeviceArena,
    pub(crate) workspace_arena: DeviceArena,
    pub(crate) vram_bytes: u64,
    pub(crate) host_selector_bytes: u64,
    pub(crate) d_fc: LinearWeight,
    pub(crate) d_hidden_norm: DevSlice,
    pub(crate) d_final_norm: DevSlice,
    pub(crate) d_lm_head: LinearWeight,
    pub(crate) d_draft_vocab_map: DevSlice,
    pub(crate) draft_to_target: Vec<u32>,
    pub(crate) d_selector_h_proj: DevSlice,
    pub(crate) layers: Vec<DFlash2LayerWeights>,
    pub(crate) d_k_ctx: Vec<DevSlice>,
    pub(crate) d_v_ctx: Vec<DevSlice>,
    pub(crate) ws: DFlash2WsSlices,
    pub(crate) h_draft_ctrl: PinnedHostBuffer,
    pub(crate) h_embed_block: PinnedHostBuffer,
    pub(crate) h_topk_vals: PinnedHostBuffer,
    pub(crate) h_topk_ids: PinnedHostBuffer,
    pub(crate) h_selector_gates: PinnedHostBuffer,
    pub(crate) selector: Option<DFlash2PathSelector<'static>>,
}

const DENSE_FB: TensorDType = TensorDType::Q8_0;

fn find_pfx(ld: &SafetensorsLoader, sfx: &str) -> Option<String> {
    [
        sfx.to_owned(),
        format!("draft_model.{sfx}"),
        format!("model.{sfx}"),
    ]
    .into_iter()
    .find(|c| ld.has(c))
}

fn find_layer(ld: &SafetensorsLoader, l: usize, sfx: &str) -> Option<String> {
    find_pfx(ld, &format!("layers.{l}.{sfx}"))
}

fn req_layer(ld: &SafetensorsLoader, l: usize, sfx: &str) -> Result<String, EngineError> {
    find_layer(ld, l, sfx)
        .ok_or_else(|| EngineError::Runtime(format!("missing DFlash2 layer {l} tensor `{sfx}`")))
}

fn strip_w(k: &str) -> &str {
    k.strip_suffix(".weight").unwrap_or(k)
}

fn expect_2d(shape: &[usize], name: &str) -> Result<(usize, usize), EngineError> {
    match shape {
        &[r, c] => Ok((r, c)),
        _ => Err(EngineError::Runtime(format!(
            "expected 2D tensor for {name}, got shape {shape:?}"
        ))),
    }
}

fn load_conv_pass(
    p: &mut WeightPass<'_>,
    ld: &SafetensorsLoader,
    l: usize,
    pfx: &str,
) -> Result<ConvSlices, EngineError> {
    let base = match find_layer(ld, l, &format!("{pfx}.base_kernel")) {
        Some(k) => p.f16(&k, ld.tensor_info(&k)?.2.numel())?,
        None => DevSlice::null(),
    };
    let proj_k = find_layer(ld, l, &format!("{pfx}.kernel_projection.weight"))
        .or_else(|| find_layer(ld, l, &format!("{pfx}.kernel_proj.weight")));
    let proj = match proj_k {
        Some(k) => {
            let (r, c) = expect_2d(&ld.tensor_info(&k)?.2.shape, &k)?;
            p.linear_fixed(
                strip_w(&k),
                WeightQuant::W4A16G128,
                TensorDType::W4A16G128,
                r,
                c,
            )?
        }
        None => LinearWeight::default(),
    };
    Ok(ConvSlices { base, proj })
}

fn load_dflash2_layer_pass(
    p: &mut WeightPass<'_>,
    ld: &SafetensorsLoader,
    l: usize,
    dims: (usize, usize, usize, usize, usize),
) -> Result<DFlash2LayerWeights, EngineError> {
    let (hidden, inter, q_dim, qkv_dim, head_dim) = dims;
    let attn_norm = p.norm(&req_layer(ld, l, "input_layernorm.weight")?, false, hidden)?;
    let q_norm = match find_layer(ld, l, "self_attn.q_norm.weight") {
        Some(k) => p.norm(&k, false, head_dim)?,
        None => DevSlice::null(),
    };
    let k_norm = match find_layer(ld, l, "self_attn.k_norm.weight") {
        Some(k) => p.norm(&k, false, head_dim)?,
        None => DevSlice::null(),
    };
    let fp8 = p.fp8_block();
    let qk = req_layer(ld, l, "self_attn.q_proj.weight")?;
    let qkv = p.custom_packed_probed(strip_w(&qk), DENSE_FB, qkv_dim, hidden, || {
        let kk = req_layer(ld, l, "self_attn.k_proj.weight")?;
        let vk = req_layer(ld, l, "self_attn.v_proj.weight")?;
        Ok(load_fused_qkv(
            ld,
            strip_w(&qk),
            strip_w(&kk),
            strip_w(&vk),
            DENSE_FB,
            fp8,
        )?)
    })?;
    let o = p.linear_probed(
        strip_w(&req_layer(ld, l, "self_attn.o_proj.weight")?),
        DENSE_FB,
        hidden,
        q_dim,
    )?;
    let attn_conv = load_conv_pass(p, ld, l, "attention_conv")?;
    let mlp_norm = p.norm(
        &req_layer(ld, l, "post_attention_layernorm.weight")?,
        false,
        hidden,
    )?;
    let gk = req_layer(ld, l, "mlp.gate_proj.weight")?;
    let gate_up = p.custom_packed_probed(strip_w(&gk), DENSE_FB, 2 * inter, hidden, || {
        let uk = req_layer(ld, l, "mlp.up_proj.weight")?;
        Ok(load_fused_gate_up(
            ld,
            strip_w(&gk),
            strip_w(&uk),
            DENSE_FB,
            fp8,
        )?)
    })?;
    let down = p.linear_probed(
        strip_w(&req_layer(ld, l, "mlp.down_proj.weight")?),
        DENSE_FB,
        hidden,
        inter,
    )?;
    let mlp_conv = load_conv_pass(p, ld, l, "mlp_conv")?;
    Ok(DFlash2LayerWeights {
        attn_norm,
        q_norm,
        k_norm,
        qkv,
        o,
        attn_conv,
        mlp_norm,
        gate_up,
        down,
        mlp_conv,
    })
}

fn load_nonzero_indices_i64(ld: &SafetensorsLoader, name: &str) -> Result<Vec<i64>, EngineError> {
    let (info, raw) = ld.load_raw_bytes(name)?;
    let step = match info.dtype.as_str() {
        "BOOL" | "U8" | "I8" => 1,
        "I32" | "U32" => 4,
        "I64" | "U64" => 8,
        other => {
            return Err(EngineError::Runtime(format!(
                "unsupported t2d dtype {other:?} for {name}"
            )))
        }
    };
    Ok(raw
        .chunks_exact(step)
        .enumerate()
        .filter_map(|(i, c)| c.iter().any(|&b| b != 0).then_some(i as i64))
        .collect())
}

fn resolve_d2t_vocab_map(
    d2t: &[i64],
    t2d_nz: Option<&[i64]>,
    vocab_size: usize,
) -> Result<Vec<u32>, EngineError> {
    let raw_ids: Vec<i64> = if let Some(t2d) = t2d_nz {
        let is_off = d2t.len() == t2d.len()
            && d2t
                .iter()
                .enumerate()
                .all(|(i, &d)| (i as i64).saturating_add(d) == t2d[i]);
        if is_off {
            t2d.to_vec()
        } else if d2t == t2d {
            d2t.to_vec()
        } else {
            return Err(EngineError::Runtime(
                "d2t does not match t2d as either offset or absolute index".into(),
            ));
        }
    } else {
        d2t.iter()
            .enumerate()
            .map(|(i, &d)| (i as i64).saturating_add(d))
            .collect()
    };
    raw_ids
        .into_iter()
        .map(|id| {
            if id < 0 || (id as usize) >= vocab_size {
                Err(EngineError::Runtime(format!(
                    "DFlash2 draft_vocab_map entry {id} out of range [0, {vocab_size})"
                )))
            } else {
                Ok(id as u32)
            }
        })
        .collect()
}

struct DFlash2WeightKeys {
    fc_key: String,
    fc_dims: (usize, usize),
    hnorm_key: Option<String>,
    fnorm_key: String,
    lm_key: Option<String>,
    lm_dims: Option<(usize, usize)>,
    pruned_lm: Option<PrunedDraftLmHead>,
    d2t_key: Option<String>,
    t2d_key: Option<String>,
    sel_a_key: Option<String>,
    sel_b_key: Option<String>,
    sel_h_key: Option<String>,
    sel_h_elems: usize,
}

fn discover_dflash2_keys(
    hf_dir: &Path,
    ld: &SafetensorsLoader,
    cfg: &mut ModelConfig,
    ext: &DFlash2Config,
    target_lm_source: Option<(&Path, TensorDType)>,
) -> Result<DFlash2WeightKeys, EngineError> {
    let find_opt = |names: &[&str]| ld.find_first(names).map(str::to_owned);
    let fc_key = find_pfx(ld, "fc.weight")
        .ok_or_else(|| EngineError::Runtime("DFlash2 missing fc.weight".into()))?;
    let hnorm_key = find_pfx(ld, "hidden_norm.weight");
    let fnorm_key = find_pfx(ld, "norm.weight")
        .ok_or_else(|| EngineError::Runtime("DFlash2 missing norm.weight".into()))?;
    let lm_key = find_opt(&["lm_head.weight", "draft_model.lm_head.weight"]);
    let pruned_lm = match (lm_key.as_ref(), target_lm_source) {
        (None, Some((tdir, dt))) if should_prune_dflash2_lm_head(dt) => {
            load_dflash2_pruned_lm_head(
                hf_dir,
                tdir,
                cfg.vocab_size as usize,
                DFLASH2_PRUNED_DRAFT_VOCAB,
            )?
        }
        _ => None,
    };
    let d2t_key = lm_key
        .as_ref()
        .and_then(|_| find_opt(&["d2t", "draft_model.d2t"]));
    let t2d_key = d2t_key
        .as_ref()
        .and_then(|_| find_opt(&["t2d", "draft_model.t2d"]));
    let sel_a_key = find_opt(&[
        "candidate_selector.predecessor_codebook",
        "candidate_selector.codebook_a.weight",
        "candidate_selector.A.weight",
        "selector.A.weight",
    ]);
    let sel_b_key = find_opt(&[
        "candidate_selector.successor_codebook",
        "candidate_selector.codebook_b.weight",
        "candidate_selector.B.weight",
        "selector.B.weight",
    ]);
    let sel_h_key = find_opt(&[
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.hidden_proj.weight",
        "candidate_selector.H.weight",
        "selector.H.weight",
    ]);

    let hidden = cfg.hidden_size as usize;
    let (fc_r, fc_c) = expect_2d(&ld.tensor_info(&fc_key)?.2.shape, &fc_key)?;
    let exp_fc_c = (cfg.mtp.num_aux_layers as usize) * hidden;
    if fc_r != hidden || fc_c != exp_fc_c {
        return Err(EngineError::Runtime(format!(
            "DFlash2 {fc_key} shape [{fc_r}, {fc_c}] mismatches expected [{hidden}, {exp_fc_c}] ({} aux layers)",
            cfg.mtp.num_aux_layers
        )));
    }
    let lm_dims = if let Some(ref lk) = lm_key {
        let (r, c) = expect_2d(&ld.tensor_info(lk)?.2.shape, lk)?;
        cfg.active_lm_head_vocab = r as u32;
        Some((r, c))
    } else if let Some(ref plm) = pruned_lm {
        cfg.active_lm_head_vocab = plm.draft_to_target.len() as u32;
        None
    } else {
        None
    };
    cfg.normalize_active_vocab();

    let sel_h_elems = match sel_h_key.as_deref().filter(|_| ext.has_selector) {
        Some(hk) => {
            let (r, c) = expect_2d(&ld.tensor_info(hk)?.2.shape, hk)?;
            r * c
        }
        None => 0,
    };
    Ok(DFlash2WeightKeys {
        fc_key,
        fc_dims: (fc_r, fc_c),
        hnorm_key,
        fnorm_key,
        lm_key,
        lm_dims,
        pruned_lm,
        d2t_key,
        t2d_key,
        sel_a_key,
        sel_b_key,
        sel_h_key,
        sel_h_elems,
    })
}

struct UploadedDFlash2Weights {
    weight_arena: DeviceArena,
    d_fc: LinearWeight,
    d_hidden_norm: DevSlice,
    d_final_norm: DevSlice,
    d_lm_head: LinearWeight,
    d_draft_vocab_map: DevSlice,
    draft_to_target: Vec<u32>,
    d_selector_h_proj: DevSlice,
    layers: Vec<DFlash2LayerWeights>,
}

fn upload_dflash2_vocab_map(
    p: &mut WeightPass<'_>,
    ld: &SafetensorsLoader,
    keys: &DFlash2WeightKeys,
    vocab_size: usize,
) -> Result<(DevSlice, Vec<u32>), EngineError> {
    if let Some(ref dk) = keys.d2t_key {
        let a = p.step_alloc(ld.tensor_info(dk)?.2.numel() * 4)?;
        if p.is_upload() {
            let (_, raw_d2t) = ld.load_i64(dk)?;
            let t2d_nz = keys
                .t2d_key
                .as_deref()
                .map(|tk| load_nonzero_indices_i64(ld, tk))
                .transpose()?;
            let vmap = resolve_d2t_vocab_map(&raw_d2t, t2d_nz.as_deref(), vocab_size)?;
            Ok((p.upload_alloc(a, cast_slice(&vmap))?, vmap))
        } else {
            Ok((DevSlice::null(), Vec::new()))
        }
    } else if let Some(ref plm) = keys.pruned_lm {
        Ok((
            p.slice(&plm.draft_to_target)?,
            if p.is_upload() {
                plm.draft_to_target.clone()
            } else {
                Vec::new()
            },
        ))
    } else {
        Ok((DevSlice::null(), Vec::new()))
    }
}

fn upload_dflash2_weights(
    ctx: &L0Context,
    list: &mut ImmediateList,
    source: &CheckpointSource,
    fp8_block: (usize, usize),
    cfg: &ModelConfig,
    keys: &DFlash2WeightKeys,
) -> Result<UploadedDFlash2Weights, EngineError> {
    let ld = source.as_safetensors().ok_or_else(|| {
        EngineError::Runtime("DFlash2 requires a Safetensors draft directory".into())
    })?;
    let (hidden, inter, q_dim, qkv_dim, head_dim) = (
        cfg.hidden_size as usize,
        cfg.intermediate_size as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
        cfg.head_dim as usize,
    );
    let n_layers = cfg.num_hidden_layers as usize;
    let (fc_r, fc_c) = keys.fc_dims;

    // Declarative two-pass reserve + stream upload into `weight_arena`.
    let tp = run_two_pass(
        ctx,
        list,
        DeviceArena::for_device(ctx),
        Some(source),
        fp8_block,
        |p| {
            let d_fc = p.linear_probed(strip_w(&keys.fc_key), DENSE_FB, fc_r, fc_c)?;
            let d_hidden_norm = match keys.hnorm_key.as_deref() {
                Some(k) => p.norm(k, false, hidden)?,
                None => DevSlice::null(),
            };
            let d_final_norm = p.norm(&keys.fnorm_key, false, hidden)?;
            let d_lm_head = if let (Some(lk), Some((r, c))) = (keys.lm_key.as_deref(), keys.lm_dims)
            {
                p.linear_probed(strip_w(lk), DENSE_FB, r, c)?
            } else if let Some(ref plm) = keys.pruned_lm {
                let q = WeightQuant::from_tensor_dtype(plm.linear.dtype())?;
                p.raw_linear(
                    q,
                    plm.linear.rows(),
                    plm.linear.cols(),
                    plm.linear.qweight_bytes(),
                    plm.linear.scale_bytes(),
                )?
            } else {
                LinearWeight::default()
            };
            let (d_vmap, d2t) = upload_dflash2_vocab_map(p, ld, keys, cfg.vocab_size as usize)?;
            let d_sel_h = match keys.sel_h_key.as_deref().filter(|_| keys.sel_h_elems > 0) {
                Some(k) => p.f16(k, keys.sel_h_elems)?,
                None => DevSlice::null(),
            };
            let layers = (0..n_layers)
                .map(|l| {
                    load_dflash2_layer_pass(p, ld, l, (hidden, inter, q_dim, qkv_dim, head_dim))
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok((
                d_fc,
                d_hidden_norm,
                d_final_norm,
                d_lm_head,
                d_vmap,
                d2t,
                d_sel_h,
                layers,
            ))
        },
    )?;
    let (
        d_fc,
        d_hidden_norm,
        d_final_norm,
        d_lm_head,
        d_draft_vocab_map,
        draft_to_target,
        d_selector_h_proj,
        layers,
    ) = tp.value;
    Ok(UploadedDFlash2Weights {
        weight_arena: tp.arena,
        d_fc,
        d_hidden_norm,
        d_final_norm,
        d_lm_head,
        d_draft_vocab_map,
        draft_to_target,
        d_selector_h_proj,
        layers,
    })
}

fn load_dflash2_selector(
    ld: &SafetensorsLoader,
    enabled: bool,
    sel_a_key: Option<&str>,
    sel_b_key: Option<&str>,
) -> Result<(Option<DFlash2PathSelector<'static>>, u64), EngineError> {
    let (true, Some(ak), Some(bk)) = (enabled, sel_a_key, sel_b_key) else {
        return Ok((None, 0));
    };
    let (a_sh, a_vals) = ld.load_f32(ak)?;
    let (a_r, a_c) = expect_2d(&a_sh, ak)?;
    let a_u16 = f32_slice_to_f16_bits(&a_vals);
    let (b_sh, b_vals) = ld.load_f32(bk)?;
    let _ = expect_2d(&b_sh, bk)?;
    let b_u16 = f32_slice_to_f16_bits(&b_vals);
    let host_bytes = ((a_u16.len() + b_u16.len()) * 2) as u64;
    Ok((
        Some(DFlash2PathSelector::new(a_u16, b_u16, a_r, a_c)?),
        host_bytes,
    ))
}

struct DFlash2RuntimeBufs {
    kv_ring_cap: usize,
    kv_arena: DeviceArena,
    d_k_ctx: Vec<DevSlice>,
    d_v_ctx: Vec<DevSlice>,
    ws_arena: DeviceArena,
    ws: DFlash2WsSlices,
}

fn alloc_dflash2_runtime_bufs(
    ctx: &L0Context,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    ext: &DFlash2Config,
    max_ctx: usize,
    has_own_lm_head: bool,
    sel_rank: usize,
) -> Result<DFlash2RuntimeBufs, EngineError> {
    let (hidden, inter, q_dim, kv_dim, qkv_dim, head_dim) = (
        cfg.hidden_size as usize,
        cfg.intermediate_size as usize,
        cfg.q_dim() as usize,
        cfg.kv_dim() as usize,
        cfg.qkv_dim() as usize,
        cfg.head_dim as usize,
    );
    let n_layers = cfg.num_hidden_layers as usize;
    let kv_ring_cap = DFlash2RingKvLayout::create(max_ctx, ext.sliding_window)?.kv_ring_cap;
    let kv_bytes = kv_ring_cap * kv_dim * 2;
    let mut kv_planner = ArenaPlanner::for_device(ctx);
    let mut k_slots = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        k_slots.push(kv_planner.reserve(kv_bytes)?);
    }
    let mut v_slots = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        v_slots.push(kv_planner.reserve(kv_bytes)?);
    }
    let kv_mat = kv_planner.materialize(ctx)?;
    let d_k_ctx = k_slots
        .into_iter()
        .map(|s| kv_mat.resolve_slot(s))
        .collect::<Result<Vec<_>, _>>()?;
    let d_v_ctx = v_slots
        .into_iter()
        .map(|s| kv_mat.resolve_slot(s))
        .collect::<Result<Vec<_>, _>>()?;
    let kv_arena = kv_mat.into_arena();

    let vocab = if has_own_lm_head {
        cfg.active_lm_head_vocab as usize
    } else {
        cfg.vocab_size.max(cfg.active_lm_head_vocab) as usize
    };
    let b = ext.block_size as usize;
    let num_groups = if ext.gated_conv_enabled() {
        hidden / (ext.conv_group_size as usize)
    } else {
        0
    };
    let (mut ws_arena, ws) = DFlash2WsSlices::allocate(
        ctx,
        DeviceArena::for_device(ctx),
        DFlash2WsSpec {
            rope_lo: DFlash2FactoredRope::lo_elems(max_ctx, head_dim) * 4,
            rope_hi: DFlash2FactoredRope::hi_elems(max_ctx, head_dim) * 4,
            ctrl: 8,
            residual: b * hidden * 4,
            norm: b * hidden * 2,
            conv_tmp: b * hidden * 2,
            conv_delta: b * 4 * num_groups * 2,
            qkv: b * qkv_dim * 2,
            attn_out: b * q_dim * 2,
            mlp_mid: b * inter * 2,
            ctx_fc_tmp: DFLASH2_MAX_CTX_CHUNK * hidden * 2,
            ctx_fc_out: DFLASH2_MAX_CTX_CHUNK * hidden * 2,
            ctx_kv_tmp: DFLASH2_MAX_CTX_CHUNK * 2 * kv_dim * 2,
            logits_f16: b * vocab * 2,
            topk_vals: b * DFLASH2_TOPK * 4,
            topk_ids: b * DFLASH2_TOPK * 4,
            topk_svals: b * DFLASH2_TOPK_BLOCKS * DFLASH2_TOPK * 4,
            topk_sids: b * DFLASH2_TOPK_BLOCKS * DFLASH2_TOPK * 4,
            sel_gates: b * sel_rank * 4,
        },
    )?;
    let rope = DFlash2FactoredRope::build(max_ctx, cfg.rope_theta, head_dim)?;
    with_upload_ring(ctx, list, |ring, list| {
        upload_bytes_arena(&mut ws_arena, list, ring, ws.rope_lo, cast_slice(&rope.lo))?;
        upload_bytes_arena(&mut ws_arena, list, ring, ws.rope_hi, cast_slice(&rope.hi))
    })?;
    Ok(DFlash2RuntimeBufs {
        kv_ring_cap,
        kv_arena,
        d_k_ctx,
        d_v_ctx,
        ws_arena,
        ws,
    })
}

pub(crate) fn load_dflash2_state(
    ctx: &L0Context,
    list: &mut ImmediateList,
    hf_dir: &Path,
    target_lm_source: Option<(&Path, TensorDType)>,
    max_ctx: usize,
) -> Result<DFlash2LoadedState, EngineError> {
    if max_ctx == 0 {
        return Err(EngineError::Runtime("DFlash2 requires max_ctx > 0".into()));
    }
    let manifest = inspect_hf_draft_dir(hf_dir)?;
    if manifest.draft_family != Some(HfDraftFamily::DFlash2) {
        return Err(EngineError::Runtime(format!(
            "Not a DFlash2 HF directory: {}",
            hf_dir.display()
        )));
    }
    let ext = manifest.dflash2.ok_or_else(|| {
        EngineError::Runtime(format!(
            "missing DFlash2Config in manifest for {}",
            hf_dir.display()
        ))
    })?;
    let mut cfg = manifest.config;
    if !(2..=16).contains(&ext.block_size)
        || (ext.gated_conv_enabled() && ext.conv_group_size != 16)
        || cfg.mtp.num_aux_layers == 0
        || (cfg.mtp.num_aux_layers as usize) > EAGLE3_MAX_AUX_LAYERS
    {
        return Err(EngineError::Runtime(
            "DFlash2 config out of supported range".into(),
        ));
    }

    let source = CheckpointSource::open(hf_dir)?;
    let ld = source.as_safetensors().ok_or_else(|| {
        EngineError::Runtime("DFlash2 requires a Safetensors draft directory".into())
    })?;
    let keys = discover_dflash2_keys(hf_dir, ld, &mut cfg, &ext, target_lm_source)?;
    let has_own_lm_head = keys.lm_key.is_some() || keys.pruned_lm.is_some();
    let weights = upload_dflash2_weights(ctx, list, &source, manifest.fp8_block_size, &cfg, &keys)?;
    let (selector, host_selector_bytes) = load_dflash2_selector(
        ld,
        ext.has_selector && weights.d_selector_h_proj.addr() != 0,
        keys.sel_a_key.as_deref(),
        keys.sel_b_key.as_deref(),
    )?;
    drop(keys);

    let sel_rank = selector.as_ref().map_or(1, DFlash2PathSelector::rank);
    let bufs =
        alloc_dflash2_runtime_bufs(ctx, list, &cfg, &ext, max_ctx, has_own_lm_head, sel_rank)?;
    let weight_vram = weights.weight_arena.total_allocated_bytes() as u64;
    let kv_vram = bufs.kv_arena.total_allocated_bytes() as u64;
    let ws_vram = bufs.ws_arena.total_allocated_bytes() as u64;
    let (b, hidden) = (ext.block_size as usize, cfg.hidden_size as usize);

    Ok(DFlash2LoadedState {
        cfg,
        ext,
        max_ctx,
        kv_ring_cap: bufs.kv_ring_cap,
        has_own_lm_head,
        weight_arena: weights.weight_arena,
        kv_arena: bufs.kv_arena,
        workspace_arena: bufs.ws_arena,
        vram_bytes: weight_vram + kv_vram + ws_vram,
        host_selector_bytes,
        d_fc: weights.d_fc,
        d_hidden_norm: weights.d_hidden_norm,
        d_final_norm: weights.d_final_norm,
        d_lm_head: weights.d_lm_head,
        d_draft_vocab_map: weights.d_draft_vocab_map,
        draft_to_target: weights.draft_to_target,
        d_selector_h_proj: weights.d_selector_h_proj,
        layers: weights.layers,
        d_k_ctx: bufs.d_k_ctx,
        d_v_ctx: bufs.d_v_ctx,
        ws: bufs.ws,
        h_draft_ctrl: PinnedHostBuffer::alloc_aligned(ctx, 8)?,
        h_embed_block: PinnedHostBuffer::alloc_aligned(ctx, b * hidden * 2)?,
        h_topk_vals: PinnedHostBuffer::alloc_aligned(ctx, b * DFLASH2_TOPK * 4)?,
        h_topk_ids: PinnedHostBuffer::alloc_aligned(ctx, b * DFLASH2_TOPK * 4)?,
        h_selector_gates: PinnedHostBuffer::alloc_aligned(ctx, b * sel_rank * 4)?,
        selector,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fs;
    use xedeek_core::quant::q8::Q8G128Spec;
    use xedeek_model_io::{
        load_pruned_draft_vocab_map, write_safetensors, SafetensorsOutputTensor,
    };

    #[test]
    fn load_dflash2_pruned_lm_head_extracts_mapped_q8_rows() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (target_dir, draft_dir) = (tmp.path().join("target"), tmp.path().join("draft"));
        fs::create_dir_all(&target_dir).expect("mkdir target");
        fs::create_dir_all(&draft_dir).expect("mkdir draft");

        let (full_vocab, hidden, pruned_vocab) = (512usize, 128usize, 320usize);
        fs::write(target_dir.join("config.json"), "{}").expect("write config");
        fs::write(
            target_dir.join("tokenizer.json"),
            r#"{"added_tokens":[{"id":500,"content":"<|im_end|>"},{"id":511,"content":"<|endoftext|>"}],"model":{"vocab":{}}}"#,
        )
        .expect("write tokenizer");

        let bf16: Vec<u8> = (0..full_vocab * hidden)
            .flat_map(|i| {
                (((((i / hidden) as f32 + 1.0) * 0.01).to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        let tensors = BTreeMap::from([(
            "lm_head.weight".to_owned(),
            SafetensorsOutputTensor {
                dtype: "BF16",
                shape: vec![full_vocab, hidden],
                data: &bf16,
            },
        )]);
        write_safetensors(target_dir.join("model.safetensors"), &tensors, None)
            .expect("write safetensors");

        let pruned = load_dflash2_pruned_lm_head(&draft_dir, &target_dir, full_vocab, pruned_vocab)
            .expect("load pruned lm head")
            .expect("pruned head active");

        assert_eq!(pruned.draft_to_target.len(), pruned_vocab);
        assert!(pruned.draft_to_target.windows(2).all(|w| w[0] < w[1]));
        assert!(pruned.draft_to_target.contains(&0));
        assert!(pruned.draft_to_target.contains(&255));
        assert!(pruned.draft_to_target.contains(&500));
        assert!(pruned.draft_to_target.contains(&511));
        assert_eq!(pruned.linear.dtype(), TensorDType::Q8_0);
        assert_eq!(
            pruned.linear.qweight_bytes().len(),
            Q8G128Spec::qweight_u32_count(pruned_vocab, hidden) * 4
        );
        assert_eq!(
            pruned.linear.scale_bytes().len(),
            Q8G128Spec::scale_f16_count(pruned_vocab, hidden) * 2
        );
        assert!(
            load_pruned_draft_vocab_map(&draft_dir, &target_dir, 256, 32_768)
                .expect("skip small vocab")
                .is_none()
        );
        assert!(should_prune_dflash2_lm_head(TensorDType::Q8_0));
        assert!(!should_prune_dflash2_lm_head(TensorDType::W4A16G128));
        assert!(!should_prune_dflash2_lm_head(TensorDType::Nvfp4G16));
    }
}
