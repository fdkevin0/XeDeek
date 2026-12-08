//! Direct HuggingFace Safetensors loader for DFlash1/DFlash2 weights, ring KV, workspace,
//! and optional candidate path selector.

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::{DFlash2Config, ModelConfig, TensorDType, EAGLE3_MAX_AUX_LAYERS};
use xedeek_hf::{
    f32_slice_to_f16_bits, inspect_hf_draft_dir, load_fused_gate_up, load_fused_qkv, load_linear,
    load_norm_f32, load_pruned_draft_lm_head_for_dirs, load_tensor_f16_bytes, HfDraftFamily,
    PackedLinear, SafetensorsLoader,
};
use xedeek_l0::{ArenaAlloc, DeviceArena, ImmediateList, L0Context, PinnedHostBuffer};

use crate::causal_target::{
    upload_bytes_arena, upload_f32_arena, with_upload_ring, DevSlice, UploadStagingRing, ZERO_ALLOC,
};
use crate::lm_head::{upload_packed_linear_arena, LinearWeight, WeightQuant};
use crate::policy::{DFlash2FactoredRope, DFlash2PathSelector, DFlash2RingKvLayout};
use crate::EngineError;

pub(crate) const DFLASH2_TOPK: usize = 16;
pub(crate) const DFLASH2_TOPK_BLOCKS: usize = 32;
pub(crate) const DFLASH2_MAX_CTX_CHUNK: usize = 512;

/// Workspace slice indices inside [`DFlash2LoadedState::ws`].
pub(crate) const WS_ROPE_LO: usize = 0;
pub(crate) const WS_ROPE_HI: usize = 1;
pub(crate) const WS_CTRL: usize = 2;
pub(crate) const WS_RESIDUAL: usize = 3;
pub(crate) const WS_NORM: usize = 4;
pub(crate) const WS_CONV_TMP: usize = 5;
pub(crate) const WS_CONV_DELTA: usize = 6;
pub(crate) const WS_QKV: usize = 7;
pub(crate) const WS_ATTN_OUT: usize = 8;
pub(crate) const WS_MLP_MID: usize = 9;
pub(crate) const WS_CTX_FC_TMP: usize = 10;
pub(crate) const WS_CTX_FC_OUT: usize = 11;
pub(crate) const WS_CTX_KV_TMP: usize = 12;
pub(crate) const WS_LOGITS_F16: usize = 13;
pub(crate) const WS_TOPK_VALS: usize = 14;
pub(crate) const WS_TOPK_IDS: usize = 15;
pub(crate) const WS_TOPK_SVALS: usize = 16;
pub(crate) const WS_TOPK_SIDS: usize = 17;
pub(crate) const WS_SEL_GATES: usize = 18;
pub(crate) const WS_COUNT: usize = 19;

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

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ConvSlices {
    pub(crate) base: DevSlice,
    pub(crate) proj: LinearWeight,
}

impl ConvSlices {
    #[inline]
    pub(crate) const fn is_active(self) -> bool {
        self.base.addr != 0 && self.proj.w.addr != 0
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
    pub(crate) ws: [DevSlice; WS_COUNT],
    pub(crate) h_draft_ctrl: PinnedHostBuffer,
    pub(crate) h_embed_block: PinnedHostBuffer,
    pub(crate) h_topk_vals: PinnedHostBuffer,
    pub(crate) h_topk_ids: PinnedHostBuffer,
    pub(crate) h_selector_gates: PinnedHostBuffer,
    pub(crate) selector: Option<DFlash2PathSelector<'static>>,
}

type LinAlloc = (ArenaAlloc, ArenaAlloc);
const ZERO_LIN: LinAlloc = (ZERO_ALLOC, ZERO_ALLOC);
const W4: WeightQuant = WeightQuant::W4A16G128;

struct ConvAlloc {
    base: (Option<String>, ArenaAlloc),
    proj: (Option<String>, LinAlloc),
}

struct LayerAlloc {
    attn_norm: ArenaAlloc,
    q_norm: (Option<String>, ArenaAlloc),
    k_norm: (Option<String>, ArenaAlloc),
    qkv: LinAlloc,
    o: LinAlloc,
    attn_conv: ConvAlloc,
    mlp_norm: ArenaAlloc,
    gate_up: LinAlloc,
    down: LinAlloc,
    mlp_conv: ConvAlloc,
}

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

fn res_w4(arena: &mut DeviceArena, r: usize, c: usize) -> Result<LinAlloc, EngineError> {
    Ok((
        arena.reserve(W4.qweight_bytes(r, c))?,
        arena.reserve(W4.scale_bytes(r, c))?,
    ))
}

fn res_opt(arena: &mut DeviceArena, on: bool, bytes: usize) -> Result<ArenaAlloc, EngineError> {
    if on {
        Ok(arena.reserve(bytes)?)
    } else {
        Ok(ZERO_ALLOC)
    }
}

fn res_conv(
    ld: &SafetensorsLoader,
    arena: &mut DeviceArena,
    l: usize,
    pfx: &str,
) -> Result<ConvAlloc, EngineError> {
    let bk = find_layer(ld, l, &format!("{pfx}.base_kernel"));
    let pk = find_layer(ld, l, &format!("{pfx}.kernel_projection.weight"))
        .or_else(|| find_layer(ld, l, &format!("{pfx}.kernel_proj.weight")));
    let ba = match bk.as_deref() {
        Some(k) => arena.reserve(ld.tensor_info(k)?.2.numel() * 2)?,
        None => ZERO_ALLOC,
    };
    let pa = match pk.as_deref() {
        Some(k) => {
            let (r, c) = expect_2d(&ld.tensor_info(k)?.2.shape, k)?;
            res_w4(arena, r, c)?
        }
        None => ZERO_LIN,
    };
    Ok(ConvAlloc {
        base: (bk, ba),
        proj: (pk, pa),
    })
}

fn alloc_arena_vec(
    ctx: &L0Context,
    sizes: &[usize],
) -> Result<(DeviceArena, u64, Vec<DevSlice>), EngineError> {
    let mut arena = DeviceArena::for_device(ctx);
    let mut allocs = Vec::with_capacity(sizes.len());
    for &sz in sizes {
        allocs.push(res_opt(&mut arena, sz > 0, sz)?);
    }
    arena.materialize(ctx)?;
    let vram = arena.total_allocated_bytes() as u64;
    let slices = allocs
        .into_iter()
        .map(|a| {
            Ok(if a.size > 0 {
                DevSlice::from_alloc(&arena, a)?
            } else {
                DevSlice::null()
            })
        })
        .collect::<Result<Vec<_>, EngineError>>()?;
    Ok((arena, vram, slices))
}

struct Uploader<'a> {
    ld: &'a SafetensorsLoader,
    arena: &'a mut DeviceArena,
    list: &'a mut ImmediateList,
    ring: &'a mut UploadStagingRing,
    fp8: (usize, usize),
}

impl Uploader<'_> {
    fn bytes(&mut self, a: ArenaAlloc, data: &[u8]) -> Result<DevSlice, EngineError> {
        let ds = DevSlice::from_alloc(self.arena, a)?;
        upload_bytes_arena(self.arena, self.list, self.ring, ds, data)?;
        Ok(ds)
    }

    fn packed(&mut self, a: LinAlloc, p: &PackedLinear) -> Result<LinearWeight, EngineError> {
        let (dw, ds) = (
            DevSlice::from_alloc(self.arena, a.0)?,
            DevSlice::from_alloc(self.arena, a.1)?,
        );
        upload_packed_linear_arena(self.arena, self.list, self.ring, p, dw, ds)
    }

    fn lin(&mut self, a: LinAlloc, key: &str) -> Result<LinearWeight, EngineError> {
        let p = load_linear(self.ld, strip_w(key), TensorDType::W4A16G128, self.fp8)?;
        self.packed(a, &p)
    }

    fn norm(&mut self, a: ArenaAlloc, key: &str) -> Result<DevSlice, EngineError> {
        let ds = DevSlice::from_alloc(self.arena, a)?;
        upload_f32_arena(
            self.arena,
            self.list,
            self.ring,
            ds,
            &load_norm_f32(self.ld, key, false)?,
        )?;
        Ok(ds)
    }

    fn opt_norm(
        &mut self,
        (key, a): &(Option<String>, ArenaAlloc),
    ) -> Result<DevSlice, EngineError> {
        match key.as_deref() {
            Some(k) => self.norm(*a, k),
            None => Ok(DevSlice::null()),
        }
    }

    fn opt_f16(&mut self, a: ArenaAlloc, key: Option<&str>) -> Result<DevSlice, EngineError> {
        match key.filter(|_| a.size > 0) {
            Some(k) => self.bytes(a, &load_tensor_f16_bytes(self.ld, k)?.1),
            None => Ok(DevSlice::null()),
        }
    }

    fn conv(&mut self, c: &ConvAlloc) -> Result<ConvSlices, EngineError> {
        let base = self.opt_f16(c.base.1, c.base.0.as_deref())?;
        let proj = match c.proj.0.as_deref() {
            Some(k) => self.lin(c.proj.1, k)?,
            None => LinearWeight::default(),
        };
        Ok(ConvSlices { base, proj })
    }

    fn layer(&mut self, l: usize, a: &LayerAlloc) -> Result<DFlash2LayerWeights, EngineError> {
        let ld = self.ld;
        let attn_norm = self.norm(a.attn_norm, &req_layer(ld, l, "input_layernorm.weight")?)?;
        let (q_norm, k_norm) = (self.opt_norm(&a.q_norm)?, self.opt_norm(&a.k_norm)?);
        let qk = req_layer(ld, l, "self_attn.q_proj.weight")?;
        let kk = req_layer(ld, l, "self_attn.k_proj.weight")?;
        let vk = req_layer(ld, l, "self_attn.v_proj.weight")?;
        let qkv_p = load_fused_qkv(
            ld,
            strip_w(&qk),
            strip_w(&kk),
            strip_w(&vk),
            TensorDType::W4A16G128,
            self.fp8,
        )?;
        let qkv = self.packed(a.qkv, &qkv_p)?;
        let o = self.lin(a.o, &req_layer(ld, l, "self_attn.o_proj.weight")?)?;
        let attn_conv = self.conv(&a.attn_conv)?;
        let mlp_norm = self.norm(
            a.mlp_norm,
            &req_layer(ld, l, "post_attention_layernorm.weight")?,
        )?;
        let gk = req_layer(ld, l, "mlp.gate_proj.weight")?;
        let uk = req_layer(ld, l, "mlp.up_proj.weight")?;
        let gu_p = load_fused_gate_up(
            ld,
            strip_w(&gk),
            strip_w(&uk),
            TensorDType::W4A16G128,
            self.fp8,
        )?;
        let gate_up = self.packed(a.gate_up, &gu_p)?;
        let down = self.lin(a.down, &req_layer(ld, l, "mlp.down_proj.weight")?)?;
        let mlp_conv = self.conv(&a.mlp_conv)?;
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

    let ld = SafetensorsLoader::open(hf_dir)?;
    let find_opt = |names: &[&str]| ld.find_first(names).map(str::to_owned);
    let fc_key = find_pfx(&ld, "fc.weight")
        .ok_or_else(|| EngineError::Runtime("DFlash2 missing fc.weight".into()))?;
    let hnorm_key = find_pfx(&ld, "hidden_norm.weight");
    let fnorm_key = find_pfx(&ld, "norm.weight")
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
    let has_own_lm_head = lm_key.is_some() || pruned_lm.is_some();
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
    let (fc_r, fc_c) = expect_2d(&ld.tensor_info(&fc_key)?.2.shape, &fc_key)?;
    let exp_fc_c = (cfg.num_aux_layers as usize) * hidden;
    if fc_r != hidden || fc_c != exp_fc_c {
        return Err(EngineError::Runtime(format!(
            "DFlash2 {fc_key} shape [{fc_r}, {fc_c}] mismatches expected [{hidden}, {exp_fc_c}] ({} aux layers)",
            cfg.num_aux_layers
        )));
    }
    let a_fc = res_w4(&mut weight_arena, fc_r, fc_c)?;
    let a_hnorm_alloc = res_opt(&mut weight_arena, hnorm_key.is_some(), hidden * 4)?;
    let a_hnorm = (hnorm_key, a_hnorm_alloc);
    let a_fnorm = weight_arena.reserve(hidden * 4)?;
    let a_lm = if let Some(ref lk) = lm_key {
        let (r, c) = expect_2d(&ld.tensor_info(lk)?.2.shape, lk)?;
        cfg.active_lm_head_vocab = r as u32;
        res_w4(&mut weight_arena, r, c)?
    } else if let Some(ref plm) = pruned_lm {
        cfg.active_lm_head_vocab = plm.draft_to_target.len() as u32;
        (
            weight_arena.reserve(plm.qw.len() * 4)?,
            weight_arena.reserve(plm.sc.len() * 2)?,
        )
    } else {
        ZERO_LIN
    };
    cfg.normalize_active_vocab();
    let a_vmap = if let Some(ref dk) = d2t_key {
        weight_arena.reserve(ld.tensor_info(dk)?.2.numel() * 4)?
    } else if let Some(ref plm) = pruned_lm {
        weight_arena.reserve(plm.draft_to_target.len() * 4)?
    } else {
        ZERO_ALLOC
    };
    let a_sel_h = match sel_h_key.as_deref().filter(|_| ext.has_selector) {
        Some(hk) => {
            let (r, c) = expect_2d(&ld.tensor_info(hk)?.2.shape, hk)?;
            weight_arena.reserve(r * c * 2)?
        }
        None => ZERO_ALLOC,
    };

    let mut l_allocs = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let (qk, kk) = (
            find_layer(&ld, l, "self_attn.q_norm.weight"),
            find_layer(&ld, l, "self_attn.k_norm.weight"),
        );
        let (qa, ka) = (
            res_opt(&mut weight_arena, qk.is_some(), head_dim * 4)?,
            res_opt(&mut weight_arena, kk.is_some(), head_dim * 4)?,
        );
        l_allocs.push(LayerAlloc {
            attn_norm: weight_arena.reserve(hidden * 4)?,
            q_norm: (qk, qa),
            k_norm: (kk, ka),
            qkv: res_w4(&mut weight_arena, qkv_dim, hidden)?,
            o: res_w4(&mut weight_arena, hidden, q_dim)?,
            attn_conv: res_conv(&ld, &mut weight_arena, l, "attention_conv")?,
            mlp_norm: weight_arena.reserve(hidden * 4)?,
            gate_up: res_w4(&mut weight_arena, 2 * inter, hidden)?,
            down: res_w4(&mut weight_arena, hidden, inter)?,
            mlp_conv: res_conv(&ld, &mut weight_arena, l, "mlp_conv")?,
        });
    }
    weight_arena.materialize(ctx)?;
    let weight_vram = weight_arena.total_allocated_bytes() as u64;

    // Pass 2: stream global and per-layer weights from Safetensors into VRAM via staging ring.
    let up_res = with_upload_ring(ctx, list, |ring, list| {
        let mut up = Uploader {
            ld: &ld,
            arena: &mut weight_arena,
            list,
            ring,
            fp8: manifest.fp8_block_size,
        };
        let d_fc = up.lin(a_fc, &fc_key)?;
        let d_hidden_norm = up.opt_norm(&a_hnorm)?;
        let d_final_norm = up.norm(a_fnorm, &fnorm_key)?;
        let d_lm_head = if let Some(ref lk) = lm_key {
            up.lin(a_lm, lk)?
        } else if let Some(ref plm) = pruned_lm {
            LinearWeight {
                quant: W4,
                w: up.bytes(a_lm.0, cast_slice(&plm.qw))?,
                s: up.bytes(a_lm.1, cast_slice(&plm.sc))?,
                global_scale: 1.0,
                out_features: plm.draft_to_target.len() as i32,
                in_features: hidden as i32,
            }
        } else {
            LinearWeight::default()
        };
        let (d_vmap, d2t) = if let Some(ref dk) = d2t_key {
            let (_, raw_d2t) = up.ld.load_i64(dk)?;
            let t2d_nz = t2d_key
                .as_deref()
                .map(|tk| load_nonzero_indices_i64(up.ld, tk))
                .transpose()?;
            let vmap = resolve_d2t_vocab_map(&raw_d2t, t2d_nz.as_deref(), cfg.vocab_size as usize)?;
            (up.bytes(a_vmap, cast_slice(&vmap))?, vmap)
        } else if let Some(ref plm) = pruned_lm {
            (
                up.bytes(a_vmap, cast_slice(&plm.draft_to_target))?,
                plm.draft_to_target.clone(),
            )
        } else {
            (DevSlice::null(), Vec::new())
        };
        let d_sel_h = up.opt_f16(a_sel_h, sel_h_key.as_deref())?;
        let layers = l_allocs
            .iter()
            .enumerate()
            .map(|(l, a)| up.layer(l, a))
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
    })?;
    drop(pruned_lm);
    let (
        d_fc,
        d_hidden_norm,
        d_final_norm,
        d_lm_head,
        d_draft_vocab_map,
        draft_to_target,
        d_selector_h_proj,
        layers,
    ) = up_res;

    let mut host_selector_bytes = 0u64;
    let selector = match (
        ext.has_selector && d_selector_h_proj.addr != 0,
        sel_a_key.as_deref(),
        sel_b_key.as_deref(),
    ) {
        (true, Some(ak), Some(bk)) => {
            let (a_sh, a_vals) = ld.load_f32(ak)?;
            let (a_r, a_c) = expect_2d(&a_sh, ak)?;
            let a_u16 = f32_slice_to_f16_bits(&a_vals);
            let (b_sh, b_vals) = ld.load_f32(bk)?;
            let _ = expect_2d(&b_sh, bk)?;
            let b_u16 = f32_slice_to_f16_bits(&b_vals);
            host_selector_bytes = ((a_u16.len() + b_u16.len()) * 2) as u64;
            Some(DFlash2PathSelector::new(a_u16, b_u16, a_r, a_c)?)
        }
        _ => None,
    };

    let kv_ring_cap = DFlash2RingKvLayout::create(max_ctx, ext.sliding_window)?.kv_ring_cap;
    let (kv_arena, kv_vram, mut kv_slices) =
        alloc_arena_vec(ctx, &vec![kv_ring_cap * kv_dim * 2; 2 * n_layers])?;
    let d_v_ctx = kv_slices.split_off(n_layers);
    let d_k_ctx = kv_slices;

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
    let sel_rank = selector.as_ref().map_or(1, DFlash2PathSelector::rank);
    let (mut ws_arena, ws_vram, ws_vec) = alloc_arena_vec(
        ctx,
        &[
            DFlash2FactoredRope::lo_elems(max_ctx, head_dim) * 4,
            DFlash2FactoredRope::hi_elems(max_ctx, head_dim) * 4,
            8,
            b * hidden * 4,
            b * hidden * 2,
            b * hidden * 2,
            b * 4 * num_groups * 2,
            b * qkv_dim * 2,
            b * q_dim * 2,
            b * inter * 2,
            DFLASH2_MAX_CTX_CHUNK * hidden * 2,
            DFLASH2_MAX_CTX_CHUNK * hidden * 2,
            DFLASH2_MAX_CTX_CHUNK * 2 * kv_dim * 2,
            b * vocab * 2,
            b * DFLASH2_TOPK * 4,
            b * DFLASH2_TOPK * 4,
            b * DFLASH2_TOPK_BLOCKS * DFLASH2_TOPK * 4,
            b * DFLASH2_TOPK_BLOCKS * DFLASH2_TOPK * 4,
            b * sel_rank * 4,
        ],
    )?;
    let ws: [DevSlice; WS_COUNT] = ws_vec
        .try_into()
        .map_err(|_| EngineError::Runtime("ws len".into()))?;
    let rope = DFlash2FactoredRope::build(max_ctx, cfg.rope_theta, head_dim)?;
    with_upload_ring(ctx, list, |ring, list| {
        upload_bytes_arena(
            &mut ws_arena,
            list,
            ring,
            ws[WS_ROPE_LO],
            cast_slice(&rope.lo),
        )?;
        upload_bytes_arena(
            &mut ws_arena,
            list,
            ring,
            ws[WS_ROPE_HI],
            cast_slice(&rope.hi),
        )
    })?;

    Ok(DFlash2LoadedState {
        cfg,
        ext,
        max_ctx,
        kv_ring_cap,
        has_own_lm_head,
        weight_arena,
        kv_arena,
        workspace_arena: ws_arena,
        vram_bytes: weight_vram + kv_vram + ws_vram,
        host_selector_bytes,
        d_fc,
        d_hidden_norm,
        d_final_norm,
        d_lm_head,
        d_draft_vocab_map,
        draft_to_target,
        d_selector_h_proj,
        layers,
        d_k_ctx,
        d_v_ctx,
        ws,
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
        assert_eq!(
            pruned.qw.len(),
            W4A16G128Spec::qweight_u32_count(pruned_vocab, hidden)
        );
        assert_eq!(
            pruned.sc.len(),
            W4A16G128Spec::scale_f16_count(pruned_vocab, hidden)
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
