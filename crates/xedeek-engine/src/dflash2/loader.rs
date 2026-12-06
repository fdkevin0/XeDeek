//! Direct HuggingFace Safetensors loader for DFlash1/DFlash2 weights, ring KV, workspace,
//! and optional candidate path selector.

use std::path::Path;

use crate::policy::{DFlash2FactoredRope, DFlash2PathSelector, DFlash2RingKvLayout};
use bytemuck::cast_slice;
use xedeek_core::{DFlash2Config, ModelConfig, TensorDType, EAGLE3_MAX_AUX_LAYERS};
use xedeek_hf::{
    f32_slice_to_f16_bits, inspect_hf_draft_dir, load_fused_gate_up, load_fused_qkv, load_linear,
    load_norm_f32, load_pruned_draft_lm_head_for_dirs, load_tensor_f16_bytes, HfDraftFamily,
    SafetensorsLoader,
};
use xedeek_l0::{ArenaAlloc, DeviceArena, ImmediateList, L0Context, PinnedHostBuffer};

use crate::causal_target::{
    upload_bytes_arena, upload_f32_arena, with_upload_ring, DevSlice, ZERO_ALLOC,
};
use crate::lm_head::WeightQuant;
use crate::EngineError;

pub(crate) const DFLASH2_TOPK: usize = 16;
pub(crate) const DFLASH2_TOPK_BLOCKS: usize = 32;
pub(crate) const DFLASH2_MAX_CTX_CHUNK: usize = 512;

/// Default pruned `W4A16_G128` draft LM head row count (`32,768`, 64-aligned) synthesized from
/// Target's `lm_head` when a DFlash / DFlash2 checkpoint omits its own `lm_head.weight` and
/// Target's shared `lm_head` is wider than 4-bit (`Q8_0`).
pub const DFLASH2_PRUNED_DRAFT_VOCAB: usize = 32_768;

/// Returns `true` when synthesizing a pruned `32K` `W4A16_G128` draft LM head is beneficial over
/// sharing Target's full-vocab `lm_head`.
///
/// Targets with `Q8_0` LM heads pay 2× weight traffic and FP32 `q8_lm_head` launch overhead across
/// `M = 7..15` draft tokens (`+12%..+16%` speedup with pruned `32K` W4). Targets already using
/// 4-bit FP16 LM heads (`W4A16G128` / `Nvfp4G16`, e.g. `Qwen3.5-27B`) run fast 4-bit drafting
/// with zero vocabulary truncation and zero extra VRAM.
#[must_use]
pub const fn should_prune_dflash2_lm_head(target_lm_dtype: TensorDType) -> bool {
    matches!(target_lm_dtype, TensorDType::Q8_0)
}

pub use xedeek_hf::PrunedDraftLmHead;

/// Extracts a pruned `W4A16_G128` draft LM head directly from `target_dir`'s `lm_head` /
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

/// Device weight slices for one DFlash2 block-diffusion layer.
#[derive(Debug, Clone, Copy, Default)]
pub struct DFlash2LayerWeights {
    pub(crate) attn_norm: DevSlice,
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) qkv_w: DevSlice,
    pub(crate) qkv_s: DevSlice,
    pub(crate) o_w: DevSlice,
    pub(crate) o_s: DevSlice,
    pub(crate) attn_conv_base: DevSlice,
    pub(crate) attn_conv_proj_w: DevSlice,
    pub(crate) attn_conv_proj_s: DevSlice,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) gate_up_w: DevSlice,
    pub(crate) gate_up_s: DevSlice,
    pub(crate) down_w: DevSlice,
    pub(crate) down_s: DevSlice,
    pub(crate) mlp_conv_base: DevSlice,
    pub(crate) mlp_conv_proj_w: DevSlice,
    pub(crate) mlp_conv_proj_s: DevSlice,
}

pub(crate) struct DFlash2LoadedState {
    pub(crate) cfg: ModelConfig,
    pub(crate) ext: DFlash2Config,
    pub(crate) max_ctx: usize,
    pub(crate) kv_ring_cap: usize,
    pub(crate) has_own_lm_head: bool,
    #[expect(
        dead_code,
        reason = "owns device weight allocations referenced via DevSlice"
    )]
    pub(crate) weight_arena: DeviceArena,
    #[expect(
        dead_code,
        reason = "owns device ring-KV allocations referenced via DevSlice"
    )]
    pub(crate) kv_arena: DeviceArena,
    pub(crate) workspace_arena: DeviceArena,
    pub(crate) weight_vram_bytes: u64,
    pub(crate) kv_vram_bytes: u64,
    pub(crate) workspace_vram_bytes: u64,
    pub(crate) host_selector_bytes: u64,
    pub(crate) d_fc_w: DevSlice,
    pub(crate) d_fc_s: DevSlice,
    pub(crate) d_hidden_norm: DevSlice,
    pub(crate) d_final_norm: DevSlice,
    pub(crate) d_lm_head_w: DevSlice,
    pub(crate) d_lm_head_s: DevSlice,
    pub(crate) d_draft_vocab_map: DevSlice,
    pub(crate) draft_to_target: Vec<u32>,
    pub(crate) d_selector_h_proj: DevSlice,
    pub(crate) layers: Vec<DFlash2LayerWeights>,
    pub(crate) d_k_ctx: Vec<DevSlice>,
    pub(crate) d_v_ctx: Vec<DevSlice>,
    pub(crate) d_rope_lo: DevSlice,
    pub(crate) d_rope_hi: DevSlice,
    pub(crate) d_draft_ctrl: DevSlice,
    pub(crate) d_residual_f32: DevSlice,
    pub(crate) d_norm: DevSlice,
    pub(crate) d_conv_tmp: DevSlice,
    pub(crate) d_conv_delta: DevSlice,
    pub(crate) d_qkv: DevSlice,
    pub(crate) d_attn_out: DevSlice,
    pub(crate) d_mlp_mid: DevSlice,
    pub(crate) d_ctx_fc_tmp: DevSlice,
    pub(crate) d_ctx_fc_out: DevSlice,
    pub(crate) d_ctx_kv_tmp: DevSlice,
    pub(crate) d_logits_f16: DevSlice,
    pub(crate) d_topk_vals: DevSlice,
    pub(crate) d_topk_ids: DevSlice,
    pub(crate) d_topk_scratch_vals: DevSlice,
    pub(crate) d_topk_scratch_ids: DevSlice,
    pub(crate) d_selector_gates: DevSlice,
    pub(crate) h_draft_ctrl: PinnedHostBuffer,
    pub(crate) h_embed_block: PinnedHostBuffer,
    pub(crate) h_topk_vals: PinnedHostBuffer,
    pub(crate) h_topk_ids: PinnedHostBuffer,
    pub(crate) h_selector_gates: PinnedHostBuffer,
    pub(crate) selector: Option<DFlash2PathSelector<'static>>,
}

struct DFlash2LayerAllocs {
    attn_norm: ArenaAlloc,
    q_norm_key: Option<String>,
    q_norm: ArenaAlloc,
    k_norm_key: Option<String>,
    k_norm: ArenaAlloc,
    qkv_w: ArenaAlloc,
    qkv_s: ArenaAlloc,
    o_w: ArenaAlloc,
    o_s: ArenaAlloc,
    attn_conv_base_key: Option<String>,
    attn_conv_base: ArenaAlloc,
    attn_conv_proj_key: Option<String>,
    attn_conv_proj_w: ArenaAlloc,
    attn_conv_proj_s: ArenaAlloc,
    mlp_norm: ArenaAlloc,
    gate_up_w: ArenaAlloc,
    gate_up_s: ArenaAlloc,
    down_w: ArenaAlloc,
    down_s: ArenaAlloc,
    mlp_conv_base_key: Option<String>,
    mlp_conv_base: ArenaAlloc,
    mlp_conv_proj_key: Option<String>,
    mlp_conv_proj_w: ArenaAlloc,
    mlp_conv_proj_s: ArenaAlloc,
}

fn find_layer_tensor(loader: &SafetensorsLoader, layer: usize, suffix: &str) -> Option<String> {
    [
        format!("layers.{layer}.{suffix}"),
        format!("draft_model.layers.{layer}.{suffix}"),
        format!("model.layers.{layer}.{suffix}"),
    ]
    .into_iter()
    .find(|c| loader.has(c))
}

fn req_layer_key(
    loader: &SafetensorsLoader,
    layer: usize,
    suffix: &str,
) -> Result<String, EngineError> {
    find_layer_tensor(loader, layer, suffix).ok_or_else(|| {
        EngineError::Runtime(format!("missing DFlash2 layer {layer} tensor `{suffix}`"))
    })
}

fn expect_2d(shape: &[usize], name: &str) -> Result<(usize, usize), EngineError> {
    if shape.len() != 2 {
        return Err(EngineError::Runtime(format!(
            "expected 2D tensor for {name}, got shape {shape:?}"
        )));
    }
    Ok((shape[0], shape[1]))
}

fn load_nonzero_indices_i64(
    loader: &SafetensorsLoader,
    name: &str,
) -> Result<Vec<i64>, EngineError> {
    let (info, raw) = loader.load_raw_bytes(name)?;
    let nonzero: Vec<i64> = match info.dtype.as_str() {
        "BOOL" | "U8" | "I8" => raw
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| (b != 0).then_some(i as i64))
            .collect(),
        "I32" | "U32" => raw
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| (u32::from_le_bytes(b) != 0).then_some(i as i64))
            .collect(),
        "I64" | "U64" => raw
            .as_chunks::<8>()
            .0
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| (u64::from_le_bytes(b) != 0).then_some(i as i64))
            .collect(),
        other => {
            return Err(EngineError::Runtime(format!(
                "unsupported t2d dtype {other:?} for {name}"
            )));
        }
    };
    Ok(nonzero)
}

fn resolve_d2t_vocab_map(
    d2t: &[i64],
    t2d_nonzero: Option<&[i64]>,
    vocab_size: usize,
) -> Result<Vec<u32>, EngineError> {
    let raw_ids: Vec<i64> = if let Some(t2d_idx) = t2d_nonzero {
        let is_offset = d2t.len() == t2d_idx.len()
            && d2t
                .iter()
                .enumerate()
                .all(|(i, &delta)| (i as i64).saturating_add(delta) == t2d_idx[i]);
        let is_absolute = d2t == t2d_idx;
        if is_offset {
            t2d_idx.to_vec()
        } else if is_absolute {
            d2t.to_vec()
        } else {
            return Err(EngineError::Runtime(
                "d2t does not match t2d as either offset or absolute index".into(),
            ));
        }
    } else {
        d2t.iter()
            .enumerate()
            .map(|(i, &delta)| (i as i64).saturating_add(delta))
            .collect()
    };

    let mut out = Vec::with_capacity(raw_ids.len());
    for id in raw_ids {
        if id < 0 || (id as usize) >= vocab_size {
            return Err(EngineError::Runtime(format!(
                "DFlash2 draft_vocab_map entry {id} out of range [0, {vocab_size})"
            )));
        }
        out.push(id as u32);
    }
    Ok(out)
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
        || cfg.num_aux_layers == 0
        || (cfg.num_aux_layers as usize) > EAGLE3_MAX_AUX_LAYERS
    {
        return Err(EngineError::Runtime(
            "DFlash2 config out of supported range".into(),
        ));
    }

    let loader = SafetensorsLoader::open(hf_dir)?;
    let fp8_block = manifest.fp8_block_size;
    let w4 = WeightQuant::W4A16G128;

    let fc_key = loader
        .find_first(&["fc.weight", "draft_model.fc.weight", "model.fc.weight"])
        .ok_or_else(|| EngineError::Runtime("DFlash2 missing fc.weight".into()))?
        .to_owned();
    let hnorm_key = loader
        .find_first(&[
            "hidden_norm.weight",
            "draft_model.hidden_norm.weight",
            "model.hidden_norm.weight",
        ])
        .map(str::to_owned);
    let fnorm_key = loader
        .find_first(&[
            "norm.weight",
            "draft_model.norm.weight",
            "model.norm.weight",
        ])
        .ok_or_else(|| EngineError::Runtime("DFlash2 missing norm.weight".into()))?
        .to_owned();
    let lm_head_key = loader
        .find_first(&["lm_head.weight", "draft_model.lm_head.weight"])
        .map(str::to_owned);
    let pruned_lm = if lm_head_key.is_none() {
        match target_lm_source {
            Some((tdir, t_dtype)) if should_prune_dflash2_lm_head(t_dtype) => {
                load_dflash2_pruned_lm_head(
                    hf_dir,
                    tdir,
                    cfg.vocab_size as usize,
                    DFLASH2_PRUNED_DRAFT_VOCAB,
                )?
            }
            _ => None,
        }
    } else {
        None
    };
    let has_own_lm_head = lm_head_key.is_some() || pruned_lm.is_some();
    let d2t_key = lm_head_key.as_ref().and_then(|_| {
        loader
            .find_first(&["d2t", "draft_model.d2t"])
            .map(str::to_owned)
    });
    let t2d_key = d2t_key.as_ref().and_then(|_| {
        loader
            .find_first(&["t2d", "draft_model.t2d"])
            .map(str::to_owned)
    });

    let sel_a_key = loader
        .find_first(&[
            "candidate_selector.predecessor_codebook",
            "candidate_selector.codebook_a.weight",
            "candidate_selector.A.weight",
            "selector.A.weight",
        ])
        .map(str::to_owned);
    let sel_b_key = loader
        .find_first(&[
            "candidate_selector.successor_codebook",
            "candidate_selector.codebook_b.weight",
            "candidate_selector.B.weight",
            "selector.B.weight",
        ])
        .map(str::to_owned);
    let sel_h_key = loader
        .find_first(&[
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.hidden_proj.weight",
            "candidate_selector.H.weight",
            "selector.H.weight",
        ])
        .map(str::to_owned);

    let (hidden, inter, q_dim, kv_dim, qkv_dim, head_dim) = (
        cfg.hidden_size as usize,
        cfg.intermediate_size as usize,
        cfg.q_dim() as usize,
        cfg.kv_dim() as usize,
        cfg.qkv_dim() as usize,
        cfg.head_dim as usize,
    );
    let n_layers = cfg.num_hidden_layers as usize;

    // Pass 1: metadata-only shape inspection to reserve exact DeviceArena sizes upfront.
    let mut weight_arena = DeviceArena::for_device(ctx);
    let (_, _, fc_info) = loader.tensor_info(&fc_key)?;
    let (fc_r, fc_c) = expect_2d(&fc_info.shape, &fc_key)?;
    let expected_fc_c = (cfg.num_aux_layers as usize) * hidden;
    if fc_r != hidden || fc_c != expected_fc_c {
        return Err(EngineError::Runtime(format!(
            "DFlash2 {fc_key} shape [{fc_r}, {fc_c}] mismatches expected [{hidden}, {expected_fc_c}] ({} aux layers)",
            cfg.num_aux_layers
        )));
    }
    let a_fc_w = weight_arena.reserve(w4.qweight_bytes(fc_r, fc_c))?;
    let a_fc_s = weight_arena.reserve(w4.scale_bytes(fc_r, fc_c))?;
    let a_hnorm = if hnorm_key.is_some() {
        weight_arena.reserve(hidden * 4)?
    } else {
        ZERO_ALLOC
    };
    let a_fnorm = weight_arena.reserve(hidden * 4)?;
    let (a_lm_w, a_lm_s) = if let Some(ref lk) = lm_head_key {
        let (_, _, info) = loader.tensor_info(lk)?;
        let (r, c) = expect_2d(&info.shape, lk)?;
        cfg.active_lm_head_vocab = r as u32;
        (
            weight_arena.reserve(w4.qweight_bytes(r, c))?,
            weight_arena.reserve(w4.scale_bytes(r, c))?,
        )
    } else if let Some(ref plm) = pruned_lm {
        cfg.active_lm_head_vocab = plm.draft_to_target.len() as u32;
        (
            weight_arena.reserve(plm.qw.len() * 4)?,
            weight_arena.reserve(plm.sc.len() * 2)?,
        )
    } else {
        (ZERO_ALLOC, ZERO_ALLOC)
    };
    cfg.normalize_active_vocab();
    let a_vmap = if let Some(ref dk) = d2t_key {
        let (_, _, info) = loader.tensor_info(dk)?;
        weight_arena.reserve(info.numel() * 4)?
    } else if let Some(ref plm) = pruned_lm {
        weight_arena.reserve(plm.draft_to_target.len() * 4)?
    } else {
        ZERO_ALLOC
    };
    let a_sel_h = if ext.has_selector {
        if let Some(ref hk) = sel_h_key {
            let (_, _, info) = loader.tensor_info(hk)?;
            let (r, c) = expect_2d(&info.shape, hk)?;
            weight_arena.reserve(r * c * 2)?
        } else {
            ZERO_ALLOC
        }
    } else {
        ZERO_ALLOC
    };

    let mut l_allocs = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let q_norm_key = find_layer_tensor(&loader, l, "self_attn.q_norm.weight");
        let k_norm_key = find_layer_tensor(&loader, l, "self_attn.k_norm.weight");
        let attn_conv_base_key = find_layer_tensor(&loader, l, "attention_conv.base_kernel");
        let attn_conv_proj_key =
            find_layer_tensor(&loader, l, "attention_conv.kernel_projection.weight")
                .or_else(|| find_layer_tensor(&loader, l, "attention_conv.kernel_proj.weight"));
        let mlp_conv_base_key = find_layer_tensor(&loader, l, "mlp_conv.base_kernel");
        let mlp_conv_proj_key = find_layer_tensor(&loader, l, "mlp_conv.kernel_projection.weight")
            .or_else(|| find_layer_tensor(&loader, l, "mlp_conv.kernel_proj.weight"));

        let attn_conv_base = if let Some(ref k) = attn_conv_base_key {
            let (_, _, info) = loader.tensor_info(k)?;
            weight_arena.reserve(info.numel() * 2)?
        } else {
            ZERO_ALLOC
        };
        let (attn_conv_proj_w, attn_conv_proj_s) = if let Some(ref k) = attn_conv_proj_key {
            let (_, _, info) = loader.tensor_info(k)?;
            let (r, c) = expect_2d(&info.shape, k)?;
            (
                weight_arena.reserve(w4.qweight_bytes(r, c))?,
                weight_arena.reserve(w4.scale_bytes(r, c))?,
            )
        } else {
            (ZERO_ALLOC, ZERO_ALLOC)
        };
        let mlp_conv_base = if let Some(ref k) = mlp_conv_base_key {
            let (_, _, info) = loader.tensor_info(k)?;
            weight_arena.reserve(info.numel() * 2)?
        } else {
            ZERO_ALLOC
        };
        let (mlp_conv_proj_w, mlp_conv_proj_s) = if let Some(ref k) = mlp_conv_proj_key {
            let (_, _, info) = loader.tensor_info(k)?;
            let (r, c) = expect_2d(&info.shape, k)?;
            (
                weight_arena.reserve(w4.qweight_bytes(r, c))?,
                weight_arena.reserve(w4.scale_bytes(r, c))?,
            )
        } else {
            (ZERO_ALLOC, ZERO_ALLOC)
        };

        l_allocs.push(DFlash2LayerAllocs {
            attn_norm: weight_arena.reserve(hidden * 4)?,
            q_norm: if q_norm_key.is_some() {
                weight_arena.reserve(head_dim * 4)?
            } else {
                ZERO_ALLOC
            },
            q_norm_key,
            k_norm: if k_norm_key.is_some() {
                weight_arena.reserve(head_dim * 4)?
            } else {
                ZERO_ALLOC
            },
            k_norm_key,
            qkv_w: weight_arena.reserve(w4.qweight_bytes(qkv_dim, hidden))?,
            qkv_s: weight_arena.reserve(w4.scale_bytes(qkv_dim, hidden))?,
            o_w: weight_arena.reserve(w4.qweight_bytes(hidden, q_dim))?,
            o_s: weight_arena.reserve(w4.scale_bytes(hidden, q_dim))?,
            attn_conv_base_key,
            attn_conv_base,
            attn_conv_proj_key,
            attn_conv_proj_w,
            attn_conv_proj_s,
            mlp_norm: weight_arena.reserve(hidden * 4)?,
            gate_up_w: weight_arena.reserve(w4.qweight_bytes(2 * inter, hidden))?,
            gate_up_s: weight_arena.reserve(w4.scale_bytes(2 * inter, hidden))?,
            down_w: weight_arena.reserve(w4.qweight_bytes(hidden, inter))?,
            down_s: weight_arena.reserve(w4.scale_bytes(hidden, inter))?,
            mlp_conv_base_key,
            mlp_conv_base,
            mlp_conv_proj_key,
            mlp_conv_proj_w,
            mlp_conv_proj_s,
        });
    }
    weight_arena.materialize(ctx)?;
    let weight_vram_bytes = weight_arena.total_allocated_bytes() as u64;

    // Pass 2: stream global weights and per-layer weights from Safetensors into VRAM via staging ring.
    let (
        d_fc_w,
        d_fc_s,
        d_hidden_norm,
        d_final_norm,
        d_lm_head_w,
        d_lm_head_s,
        d_draft_vocab_map,
        draft_to_target,
        d_selector_h_proj,
        layers,
    ) = with_upload_ring(ctx, list, |ring, list| {
        let fc_prefix = fc_key.strip_suffix(".weight").unwrap_or(&fc_key);
        let fc_p = load_linear(&loader, fc_prefix, TensorDType::W4A16G128, fp8_block)?;
        let d_fc_w = DevSlice::from_alloc(&weight_arena, a_fc_w)?;
        let d_fc_s = DevSlice::from_alloc(&weight_arena, a_fc_s)?;
        upload_bytes_arena(&mut weight_arena, list, ring, d_fc_w, fc_p.qweight_bytes())?;
        upload_bytes_arena(&mut weight_arena, list, ring, d_fc_s, fc_p.scale_bytes())?;
        drop(fc_p);

        let d_hidden_norm = if let Some(ref hk) = hnorm_key {
            let ds = DevSlice::from_alloc(&weight_arena, a_hnorm)?;
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                ds,
                &load_norm_f32(&loader, hk, false)?,
            )?;
            ds
        } else {
            DevSlice::null()
        };

        let d_final_norm = DevSlice::from_alloc(&weight_arena, a_fnorm)?;
        upload_f32_arena(
            &mut weight_arena,
            list,
            ring,
            d_final_norm,
            &load_norm_f32(&loader, &fnorm_key, false)?,
        )?;

        let (d_lm_head_w, d_lm_head_s) = if let Some(ref lk) = lm_head_key {
            let lm_prefix = lk.strip_suffix(".weight").unwrap_or(lk);
            let lm_p = load_linear(&loader, lm_prefix, TensorDType::W4A16G128, fp8_block)?;
            let dw = DevSlice::from_alloc(&weight_arena, a_lm_w)?;
            let ds = DevSlice::from_alloc(&weight_arena, a_lm_s)?;
            upload_bytes_arena(&mut weight_arena, list, ring, dw, lm_p.qweight_bytes())?;
            upload_bytes_arena(&mut weight_arena, list, ring, ds, lm_p.scale_bytes())?;
            drop(lm_p);
            (dw, ds)
        } else if let Some(ref plm) = pruned_lm {
            let dw = DevSlice::from_alloc(&weight_arena, a_lm_w)?;
            let ds = DevSlice::from_alloc(&weight_arena, a_lm_s)?;
            upload_bytes_arena(&mut weight_arena, list, ring, dw, cast_slice(&plm.qw))?;
            upload_bytes_arena(&mut weight_arena, list, ring, ds, cast_slice(&plm.sc))?;
            (dw, ds)
        } else {
            (DevSlice::null(), DevSlice::null())
        };

        let (d_draft_vocab_map, draft_to_target) = if let Some(ref dk) = d2t_key {
            let (_, d2t) = loader.load_i64(dk)?;
            let t2d_nz = match t2d_key.as_deref() {
                Some(tk) => Some(load_nonzero_indices_i64(&loader, tk)?),
                None => None,
            };
            let vmap = resolve_d2t_vocab_map(&d2t, t2d_nz.as_deref(), cfg.vocab_size as usize)?;
            let ds = DevSlice::from_alloc(&weight_arena, a_vmap)?;
            upload_bytes_arena(&mut weight_arena, list, ring, ds, cast_slice(&vmap))?;
            (ds, vmap)
        } else if let Some(ref plm) = pruned_lm {
            let ds = DevSlice::from_alloc(&weight_arena, a_vmap)?;
            upload_bytes_arena(
                &mut weight_arena,
                list,
                ring,
                ds,
                cast_slice(&plm.draft_to_target),
            )?;
            (ds, plm.draft_to_target.clone())
        } else {
            (DevSlice::null(), Vec::new())
        };

        let d_selector_h_proj = if a_sel_h.size > 0 {
            if let Some(ref hk) = sel_h_key {
                let ds = DevSlice::from_alloc(&weight_arena, a_sel_h)?;
                let (_, bytes) = load_tensor_f16_bytes(&loader, hk)?;
                upload_bytes_arena(&mut weight_arena, list, ring, ds, &bytes)?;
                ds
            } else {
                DevSlice::null()
            }
        } else {
            DevSlice::null()
        };

        let mut layers = Vec::with_capacity(n_layers);
        for (l, a) in l_allocs.iter().enumerate() {
            let an_key = req_layer_key(&loader, l, "input_layernorm.weight")?;
            let attn_norm = DevSlice::from_alloc(&weight_arena, a.attn_norm)?;
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                attn_norm,
                &load_norm_f32(&loader, &an_key, false)?,
            )?;

            let q_norm = if let Some(ref qk) = a.q_norm_key {
                let ds = DevSlice::from_alloc(&weight_arena, a.q_norm)?;
                upload_f32_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    ds,
                    &load_norm_f32(&loader, qk, false)?,
                )?;
                ds
            } else {
                DevSlice::null()
            };
            let k_norm = if let Some(ref kk) = a.k_norm_key {
                let ds = DevSlice::from_alloc(&weight_arena, a.k_norm)?;
                upload_f32_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    ds,
                    &load_norm_f32(&loader, kk, false)?,
                )?;
                ds
            } else {
                DevSlice::null()
            };

            let q_key = req_layer_key(&loader, l, "self_attn.q_proj.weight")?;
            let k_key = req_layer_key(&loader, l, "self_attn.k_proj.weight")?;
            let v_key = req_layer_key(&loader, l, "self_attn.v_proj.weight")?;
            let qkv_p = load_fused_qkv(
                &loader,
                q_key.strip_suffix(".weight").unwrap_or(&q_key),
                k_key.strip_suffix(".weight").unwrap_or(&k_key),
                v_key.strip_suffix(".weight").unwrap_or(&v_key),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            let qkv_w = DevSlice::from_alloc(&weight_arena, a.qkv_w)?;
            let qkv_s = DevSlice::from_alloc(&weight_arena, a.qkv_s)?;
            upload_bytes_arena(&mut weight_arena, list, ring, qkv_w, qkv_p.qweight_bytes())?;
            upload_bytes_arena(&mut weight_arena, list, ring, qkv_s, qkv_p.scale_bytes())?;
            drop(qkv_p);

            let o_key = req_layer_key(&loader, l, "self_attn.o_proj.weight")?;
            let o_p = load_linear(
                &loader,
                o_key.strip_suffix(".weight").unwrap_or(&o_key),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            let o_w = DevSlice::from_alloc(&weight_arena, a.o_w)?;
            let o_s = DevSlice::from_alloc(&weight_arena, a.o_s)?;
            upload_bytes_arena(&mut weight_arena, list, ring, o_w, o_p.qweight_bytes())?;
            upload_bytes_arena(&mut weight_arena, list, ring, o_s, o_p.scale_bytes())?;
            drop(o_p);

            let attn_conv_base = if let Some(ref k) = a.attn_conv_base_key {
                let ds = DevSlice::from_alloc(&weight_arena, a.attn_conv_base)?;
                let (_, bytes) = load_tensor_f16_bytes(&loader, k)?;
                upload_bytes_arena(&mut weight_arena, list, ring, ds, &bytes)?;
                ds
            } else {
                DevSlice::null()
            };
            let (attn_conv_proj_w, attn_conv_proj_s) = if let Some(ref k) = a.attn_conv_proj_key {
                let p = load_linear(
                    &loader,
                    k.strip_suffix(".weight").unwrap_or(k),
                    TensorDType::W4A16G128,
                    fp8_block,
                )?;
                let dw = DevSlice::from_alloc(&weight_arena, a.attn_conv_proj_w)?;
                let ds = DevSlice::from_alloc(&weight_arena, a.attn_conv_proj_s)?;
                upload_bytes_arena(&mut weight_arena, list, ring, dw, p.qweight_bytes())?;
                upload_bytes_arena(&mut weight_arena, list, ring, ds, p.scale_bytes())?;
                drop(p);
                (dw, ds)
            } else {
                (DevSlice::null(), DevSlice::null())
            };

            let mn_key = req_layer_key(&loader, l, "post_attention_layernorm.weight")?;
            let mlp_norm = DevSlice::from_alloc(&weight_arena, a.mlp_norm)?;
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                mlp_norm,
                &load_norm_f32(&loader, &mn_key, false)?,
            )?;

            let g_key = req_layer_key(&loader, l, "mlp.gate_proj.weight")?;
            let u_key = req_layer_key(&loader, l, "mlp.up_proj.weight")?;
            let gu_p = load_fused_gate_up(
                &loader,
                g_key.strip_suffix(".weight").unwrap_or(&g_key),
                u_key.strip_suffix(".weight").unwrap_or(&u_key),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            let gate_up_w = DevSlice::from_alloc(&weight_arena, a.gate_up_w)?;
            let gate_up_s = DevSlice::from_alloc(&weight_arena, a.gate_up_s)?;
            upload_bytes_arena(
                &mut weight_arena,
                list,
                ring,
                gate_up_w,
                gu_p.qweight_bytes(),
            )?;
            upload_bytes_arena(&mut weight_arena, list, ring, gate_up_s, gu_p.scale_bytes())?;
            drop(gu_p);

            let dn_key = req_layer_key(&loader, l, "mlp.down_proj.weight")?;
            let dn_p = load_linear(
                &loader,
                dn_key.strip_suffix(".weight").unwrap_or(&dn_key),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            let down_w = DevSlice::from_alloc(&weight_arena, a.down_w)?;
            let down_s = DevSlice::from_alloc(&weight_arena, a.down_s)?;
            upload_bytes_arena(&mut weight_arena, list, ring, down_w, dn_p.qweight_bytes())?;
            upload_bytes_arena(&mut weight_arena, list, ring, down_s, dn_p.scale_bytes())?;
            drop(dn_p);

            let mlp_conv_base = if let Some(ref k) = a.mlp_conv_base_key {
                let ds = DevSlice::from_alloc(&weight_arena, a.mlp_conv_base)?;
                let (_, bytes) = load_tensor_f16_bytes(&loader, k)?;
                upload_bytes_arena(&mut weight_arena, list, ring, ds, &bytes)?;
                ds
            } else {
                DevSlice::null()
            };
            let (mlp_conv_proj_w, mlp_conv_proj_s) = if let Some(ref k) = a.mlp_conv_proj_key {
                let p = load_linear(
                    &loader,
                    k.strip_suffix(".weight").unwrap_or(k),
                    TensorDType::W4A16G128,
                    fp8_block,
                )?;
                let dw = DevSlice::from_alloc(&weight_arena, a.mlp_conv_proj_w)?;
                let ds = DevSlice::from_alloc(&weight_arena, a.mlp_conv_proj_s)?;
                upload_bytes_arena(&mut weight_arena, list, ring, dw, p.qweight_bytes())?;
                upload_bytes_arena(&mut weight_arena, list, ring, ds, p.scale_bytes())?;
                drop(p);
                (dw, ds)
            } else {
                (DevSlice::null(), DevSlice::null())
            };

            layers.push(DFlash2LayerWeights {
                attn_norm,
                q_norm,
                k_norm,
                qkv_w,
                qkv_s,
                o_w,
                o_s,
                attn_conv_base,
                attn_conv_proj_w,
                attn_conv_proj_s,
                mlp_norm,
                gate_up_w,
                gate_up_s,
                down_w,
                down_s,
                mlp_conv_base,
                mlp_conv_proj_w,
                mlp_conv_proj_s,
            });
        }
        Ok((
            d_fc_w,
            d_fc_s,
            d_hidden_norm,
            d_final_norm,
            d_lm_head_w,
            d_lm_head_s,
            d_draft_vocab_map,
            draft_to_target,
            d_selector_h_proj,
            layers,
        ))
    })?;
    drop(pruned_lm);

    let mut host_selector_bytes = 0u64;
    let selector = if ext.has_selector && d_selector_h_proj.addr != 0 {
        match (sel_a_key.as_deref(), sel_b_key.as_deref()) {
            (Some(ak), Some(bk)) => {
                let (a_sh, a_vals) = loader.load_f32(ak)?;
                let (a_r, a_c) = expect_2d(&a_sh, ak)?;
                let a_u16 = f32_slice_to_f16_bits(&a_vals);
                drop(a_vals);
                let (b_sh, b_vals) = loader.load_f32(bk)?;
                let _ = expect_2d(&b_sh, bk)?;
                let b_u16 = f32_slice_to_f16_bits(&b_vals);
                drop(b_vals);
                host_selector_bytes = ((a_u16.len() + b_u16.len()) * 2) as u64;
                Some(DFlash2PathSelector::new(a_u16, b_u16, a_r, a_c)?)
            }
            _ => None,
        }
    } else {
        None
    };

    let kv_ring_cap = DFlash2RingKvLayout::create(max_ctx, ext.sliding_window)?.kv_ring_cap;
    let mut kv_arena = DeviceArena::for_device(ctx);
    let mut kv_allocs = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        kv_allocs.push((
            kv_arena.reserve(kv_ring_cap * kv_dim * 2)?,
            kv_arena.reserve(kv_ring_cap * kv_dim * 2)?,
        ));
    }
    kv_arena.materialize(ctx)?;
    let kv_vram_bytes = kv_arena.total_allocated_bytes() as u64;
    let (mut d_k_ctx, mut d_v_ctx) = (Vec::with_capacity(n_layers), Vec::with_capacity(n_layers));
    for (ka, va) in kv_allocs {
        d_k_ctx.push(DevSlice::from_alloc(&kv_arena, ka)?);
        d_v_ctx.push(DevSlice::from_alloc(&kv_arena, va)?);
    }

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
    let sel_rank = selector
        .as_ref()
        .map_or(1, crate::policy::DFlash2PathSelector::rank);

    let mut ws_arena = DeviceArena::for_device(ctx);
    let r_lo = ws_arena.reserve(DFlash2FactoredRope::lo_elems(max_ctx, head_dim) * 4)?;
    let r_hi = ws_arena.reserve(DFlash2FactoredRope::hi_elems(max_ctx, head_dim) * 4)?;
    let r_ctrl = ws_arena.reserve(8)?;
    let r_res = ws_arena.reserve(b * hidden * 4)?;
    let r_norm = ws_arena.reserve(b * hidden * 2)?;
    let r_ctmp = ws_arena.reserve(b * hidden * 2)?;
    let r_cdelta = if num_groups > 0 {
        ws_arena.reserve(b * 4 * num_groups * 2)?
    } else {
        ZERO_ALLOC
    };
    let r_qkv = ws_arena.reserve(b * qkv_dim * 2)?;
    let r_aout = ws_arena.reserve(b * q_dim * 2)?;
    let r_mmid = ws_arena.reserve(b * inter * 2)?;
    let r_fctmp = ws_arena.reserve(DFLASH2_MAX_CTX_CHUNK * hidden * 2)?;
    let r_fcout = ws_arena.reserve(DFLASH2_MAX_CTX_CHUNK * hidden * 2)?;
    let r_kvtmp = ws_arena.reserve(DFLASH2_MAX_CTX_CHUNK * 2 * kv_dim * 2)?;
    let r_log_f16 = ws_arena.reserve(b * vocab * 2)?;
    let r_tkv = ws_arena.reserve(b * DFLASH2_TOPK * 4)?;
    let r_tki = ws_arena.reserve(b * DFLASH2_TOPK * 4)?;
    let r_tksv = ws_arena.reserve(b * DFLASH2_TOPK_BLOCKS * DFLASH2_TOPK * 4)?;
    let r_tksi = ws_arena.reserve(b * DFLASH2_TOPK_BLOCKS * DFLASH2_TOPK * 4)?;
    let r_gates = ws_arena.reserve(b * sel_rank * 4)?;
    ws_arena.materialize(ctx)?;
    let workspace_vram_bytes = ws_arena.total_allocated_bytes() as u64;

    let (d_rope_lo, d_rope_hi) = (
        DevSlice::from_alloc(&ws_arena, r_lo)?,
        DevSlice::from_alloc(&ws_arena, r_hi)?,
    );
    let rope = DFlash2FactoredRope::build(max_ctx, cfg.rope_theta, head_dim)?;
    with_upload_ring(ctx, list, |ring, list| {
        upload_bytes_arena(&mut ws_arena, list, ring, d_rope_lo, cast_slice(&rope.lo))?;
        upload_bytes_arena(&mut ws_arena, list, ring, d_rope_hi, cast_slice(&rope.hi))?;
        Ok(())
    })?;

    let d_conv_delta = if r_cdelta.size > 0 {
        DevSlice::from_alloc(&ws_arena, r_cdelta)?
    } else {
        DevSlice::null()
    };
    let d_draft_ctrl = DevSlice::from_alloc(&ws_arena, r_ctrl)?;
    let d_residual_f32 = DevSlice::from_alloc(&ws_arena, r_res)?;
    let d_norm = DevSlice::from_alloc(&ws_arena, r_norm)?;
    let d_conv_tmp = DevSlice::from_alloc(&ws_arena, r_ctmp)?;
    let d_qkv = DevSlice::from_alloc(&ws_arena, r_qkv)?;
    let d_attn_out = DevSlice::from_alloc(&ws_arena, r_aout)?;
    let d_mlp_mid = DevSlice::from_alloc(&ws_arena, r_mmid)?;
    let d_ctx_fc_tmp = DevSlice::from_alloc(&ws_arena, r_fctmp)?;
    let d_ctx_fc_out = DevSlice::from_alloc(&ws_arena, r_fcout)?;
    let d_ctx_kv_tmp = DevSlice::from_alloc(&ws_arena, r_kvtmp)?;
    let d_logits_f16 = DevSlice::from_alloc(&ws_arena, r_log_f16)?;
    let d_topk_vals = DevSlice::from_alloc(&ws_arena, r_tkv)?;
    let d_topk_ids = DevSlice::from_alloc(&ws_arena, r_tki)?;
    let d_topk_scratch_vals = DevSlice::from_alloc(&ws_arena, r_tksv)?;
    let d_topk_scratch_ids = DevSlice::from_alloc(&ws_arena, r_tksi)?;
    let d_selector_gates = DevSlice::from_alloc(&ws_arena, r_gates)?;
    Ok(DFlash2LoadedState {
        cfg,
        ext,
        max_ctx,
        kv_ring_cap,
        has_own_lm_head,
        weight_arena,
        kv_arena,
        weight_vram_bytes,
        kv_vram_bytes,
        workspace_vram_bytes,
        host_selector_bytes,
        d_fc_w,
        d_fc_s,
        d_hidden_norm,
        d_final_norm,
        d_lm_head_w,
        d_lm_head_s,
        d_draft_vocab_map,
        draft_to_target,
        d_selector_h_proj,
        layers,
        d_k_ctx,
        d_v_ctx,
        d_rope_lo,
        d_rope_hi,
        d_draft_ctrl,
        d_residual_f32,
        d_norm,
        d_conv_tmp,
        d_conv_delta,
        d_qkv,
        d_attn_out,
        d_mlp_mid,
        d_ctx_fc_tmp,
        d_ctx_fc_out,
        d_ctx_kv_tmp,
        d_logits_f16,
        d_topk_vals,
        d_topk_ids,
        d_topk_scratch_vals,
        d_topk_scratch_ids,
        d_selector_gates,
        workspace_arena: ws_arena,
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
    use xedeek_core::quant::w4a16::W4A16G128Spec;
    use xedeek_hf::{load_pruned_draft_vocab_map, write_safetensors, SafetensorsOutputTensor};

    #[test]
    fn load_dflash2_pruned_lm_head_extracts_mapped_w4a16_rows() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let target_dir = tmp.path().join("target");
        let draft_dir = tmp.path().join("draft");
        fs::create_dir_all(&target_dir).expect("mkdir target");
        fs::create_dir_all(&draft_dir).expect("mkdir draft");

        let full_vocab = 512usize;
        let hidden = 128usize;
        let pruned_vocab = 320usize;

        fs::write(target_dir.join("config.json"), "{}").expect("write config");
        fs::write(
            target_dir.join("tokenizer.json"),
            r#"{"added_tokens":[{"id":500,"content":"<|im_end|>"},{"id":511,"content":"<|endoftext|>"}],"model":{"vocab":{}}}"#,
        )
        .expect("write tokenizer");

        let bf16_bytes: Vec<u8> = (0..full_vocab * hidden)
            .flat_map(|idx| {
                let v = ((idx / hidden) as f32 + 1.0) * 0.01;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        let tensors = BTreeMap::from([(
            "lm_head.weight".to_owned(),
            SafetensorsOutputTensor {
                dtype: "BF16",
                shape: vec![full_vocab, hidden],
                data: &bf16_bytes,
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
        assert_eq!(
            pruned.qw.len(),
            W4A16G128Spec::qweight_u32_count(pruned_vocab, hidden)
        );
        assert_eq!(
            pruned.sc.len(),
            W4A16G128Spec::scale_f16_count(pruned_vocab, hidden)
        );

        let skipped = load_pruned_draft_vocab_map(&draft_dir, &target_dir, 256, 32_768)
            .expect("skip small vocab");
        assert!(skipped.is_none());

        assert!(should_prune_dflash2_lm_head(TensorDType::Q8_0));
        assert!(!should_prune_dflash2_lm_head(TensorDType::W4A16G128));
        assert!(!should_prune_dflash2_lm_head(TensorDType::Nvfp4G16));
    }
}
