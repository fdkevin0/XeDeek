//! Device weights, workspace buffers, compressed KV L2 cache, and state for [`MlaMoeTarget`].

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use bytemuck::cast_slice;
use xedeek_core::ModelConfig;
use xedeek_cpu_moe::{CpuExpertView, CpuMoeEngine};
use xedeek_hf::PackedExpertBank;
use xedeek_l0::{
    DeviceArena, DeviceBuffer, Event, EventPool, ImmediateList, KernelCatalog, L0Runtime,
    PinnedHostBuffer,
};

use crate::causal_target::{DevSlice, ExpertQuant};
use crate::flash_next::prep::budget::DEFAULT_VRAM_HEADROOM_BYTES;
use crate::kv::{RadixPrefixIndex, KV_PAGE_TOKENS, MIN_EXACT_PREFIX_LEN};
use crate::lm_head::{LinearWeight, LmHeadDevice};
use crate::policy::{ExpertResidencyTracker, SwapDecision};
use crate::EngineError;

/// Compressed MLA KV latent rank (`512`).
pub const MLA_KV_LORA_RANK: usize = 512;
/// Compressed MLA RoPE head dimension (`64`).
pub const MLA_ROPE_DIM: usize = 64;
/// Compressed MLA `Q8_0_G32` groups per token (`512 / 32 = 16`).
pub const MLA_KV_GROUPS: usize = MLA_KV_LORA_RANK / 32;
/// Total compressed KV bytes per token per layer (`512 + 32 + 128 = 672 B`).
pub const MLA_KV_BYTES_PER_TOK_LAYER: usize = 672;
/// Maximum Split-KV split count allocated in workspace (`16`).
pub(crate) const MLA_MAX_SPLITS: usize = 64;
/// Reusable pinned staging cap for L2 compressed KV D2H/H2D transfers (`16 MiB`).
pub(crate) const MLA_L2_STAGE_CAP_BYTES: usize = 16 * 1024 * 1024;

/// Configuration options for loading a Unified MLA (`GLM-4.7-Flash`, `DeepSeek-V3`) runner.
#[derive(Debug, Clone)]
pub struct MlaLoadOptions {
    /// Directory or `.zebin_pack` file containing compiled ESIMD kernels.
    pub kernels_dir: PathBuf,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt tokens processed per prefill chunk (`1..=256`).
    pub prefill_chunk_m: usize,
    /// Hot experts pinned in VRAM per MoE layer (`None` = auto-fit within VRAM budget).
    pub hot_experts_per_layer: Option<usize>,
    /// CPU worker threads for cold MoE evaluation (`0` = auto-detect physical cores).
    pub cpu_threads: usize,
    /// Explicit VRAM budget cap in bytes (`None` = auto-probe / default A770 cap).
    pub vram_cap_bytes: Option<u64>,
    /// Safety headroom subtracted from probed VRAM when `vram_cap_bytes` is `None`.
    pub vram_headroom_bytes: usize,
    /// Enable async BCS TinyLFU hot/cold expert promotion during decode.
    pub enable_eplb: bool,
    /// Host RAM L2 compressed-KV prefix cache budget in MiB (`0` disables L2).
    pub l2_cache_mb: usize,
}

impl Default for MlaLoadOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 16_384,
            prefill_chunk_m: 256,
            hot_experts_per_layer: None,
            cpu_threads: 0,
            vram_cap_bytes: None,
            vram_headroom_bytes: DEFAULT_VRAM_HEADROOM_BYTES,
            enable_eplb: true,
            l2_cache_mb: 1024,
        }
    }
}

/// Device-resident SwiGLU MLP weights (used for dense prefix layers and MoE shared experts).
#[derive(Debug, Clone, Copy)]
pub(crate) struct MlaMlpWeights {
    pub(crate) gate: LinearWeight,
    pub(crate) up: LinearWeight,
    pub(crate) down: LinearWeight,
}

/// Device-resident weights and compressed KV slices for one MLA transformer layer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MlaLayerWeights {
    pub(crate) in_norm: DevSlice,
    pub(crate) q_a_proj: LinearWeight,
    pub(crate) q_a_norm: DevSlice,
    pub(crate) q_b_proj: LinearWeight,
    pub(crate) kv_a_proj: LinearWeight,
    /// `true` when `q_a_proj` and `kv_a_proj` are both `W4a16G128` and packed contiguously in VRAM
    /// so `m <= 8` can dispatch a single fused `w4a16_linear_split` launch.
    pub(crate) qkv_a_fused: bool,
    pub(crate) kv_a_norm: DevSlice,
    pub(crate) kv_b_proj: LinearWeight,
    pub(crate) w_uk_t_q8: DevSlice,
    pub(crate) w_uk_t_sc: DevSlice,
    pub(crate) o_proj: LinearWeight,
    pub(crate) post_norm: DevSlice,

    // Compressed KV cache: c_kv[max_ctx, 512] Q8_0_G32 + k_pe[max_ctx, 64] FP16
    pub(crate) kv_c_i8: DevSlice,
    pub(crate) kv_c_sc: DevSlice,
    pub(crate) kv_k_pe: DevSlice,

    // Dense prefix MLP (layers < first_k_dense_replace)
    pub(crate) dense_mlp: Option<MlaMlpWeights>,

    // Sparse MoE (layers >= first_k_dense_replace)
    pub(crate) shared_mlp: Option<MlaMlpWeights>,
    pub(crate) router_w: DevSlice,
    pub(crate) router_e_bias: DevSlice,
    pub(crate) hot_gu_qw: DevSlice,
    pub(crate) hot_gu_sc: DevSlice,
    pub(crate) hot_dn_qw: DevSlice,
    pub(crate) hot_dn_sc: DevSlice,
}

/// Owned host-memory cold expert storage for one MoE layer (only allocated when `hot_cap < num_experts`).
#[derive(Default)]
pub(crate) struct MlaHostLayerExperts {
    pub(crate) gu_qw: Vec<u32>,
    pub(crate) gu_sc: Vec<u16>,
    pub(crate) dn_qw: Vec<u32>,
    pub(crate) dn_sc: Vec<u16>,
}

impl MlaHostLayerExperts {
    pub(crate) fn from_banks(
        gu: PackedExpertBank,
        dn: PackedExpertBank,
    ) -> Result<Self, EngineError> {
        let (gu_qw, gu_sc) = match gu {
            PackedExpertBank::W4a16 { qw, sc, .. } | PackedExpertBank::W3a16 { qw, sc, .. } => {
                (qw, sc)
            }
            PackedExpertBank::Nvfp4 { .. } => {
                return Err(EngineError::Runtime(
                    "MLA MoE does not support NVFP4 cold expert bank".into(),
                ));
            }
        };
        let (dn_qw, dn_sc) = match dn {
            PackedExpertBank::W4a16 { qw, sc, .. } | PackedExpertBank::W3a16 { qw, sc, .. } => {
                (qw, sc)
            }
            PackedExpertBank::Nvfp4 { .. } => {
                return Err(EngineError::Runtime(
                    "MLA MoE does not support NVFP4 cold expert bank".into(),
                ));
            }
        };
        Ok(Self {
            gu_qw,
            gu_sc,
            dn_qw,
            dn_sc,
        })
    }
}

/// Owned host-memory store for cold MLA routed MoE experts (`layers[moe_idx]`).
pub(crate) struct MlaHostExpertStore {
    pub(crate) layers: Vec<MlaHostLayerExperts>,
    pub(crate) gu_qw_u32: usize,
    pub(crate) gu_sc_u16: usize,
    pub(crate) dn_qw_u32: usize,
    pub(crate) dn_sc_u16: usize,
}

impl MlaHostExpertStore {
    pub(crate) fn view(
        &self,
        moe_idx: usize,
        expert_id: usize,
    ) -> Result<CpuExpertView<'_>, EngineError> {
        let host = self.layers.get(moe_idx).ok_or_else(|| {
            EngineError::Runtime(format!("MlaHostExpertStore layer {moe_idx} out of bounds"))
        })?;
        let gq = expert_id * self.gu_qw_u32;
        let gs = expert_id * self.gu_sc_u16;
        let dq = expert_id * self.dn_qw_u32;
        let ds = expert_id * self.dn_sc_u16;
        Ok(CpuExpertView {
            gate_up_qw: host
                .gu_qw
                .get(gq..gq + self.gu_qw_u32)
                .ok_or_else(|| EngineError::Runtime("cold gu_qw slice out of bounds".into()))?,
            gate_up_sc: host
                .gu_sc
                .get(gs..gs + self.gu_sc_u16)
                .ok_or_else(|| EngineError::Runtime("cold gu_sc slice out of bounds".into()))?,
            down_qw: host
                .dn_qw
                .get(dq..dq + self.dn_qw_u32)
                .ok_or_else(|| EngineError::Runtime("cold dn_qw slice out of bounds".into()))?,
            down_sc: host
                .dn_sc
                .get(ds..ds + self.dn_sc_u16)
                .ok_or_else(|| EngineError::Runtime("cold dn_sc slice out of bounds".into()))?,
        })
    }

    pub(crate) fn view_raw_bytes(
        &self,
        moe_idx: usize,
        expert_id: usize,
    ) -> Result<[&[u8]; 4], EngineError> {
        let v = self.view(moe_idx, expert_id)?;
        Ok([
            cast_slice(v.gate_up_qw),
            cast_slice(v.gate_up_sc),
            cast_slice(v.down_qw),
            cast_slice(v.down_sc),
        ])
    }
}

/// Reusable GPU scratch + pinned host staging workspace for [`MlaMoeTarget`].
pub(crate) struct MlaWorkspace {
    pub(crate) d_residual: DevSlice,
    pub(crate) d_norm: DevSlice,
    pub(crate) d_q_a: DevSlice,
    pub(crate) d_q_a_norm: DevSlice,
    pub(crate) d_q_b: DevSlice,
    pub(crate) d_kv_a: DevSlice,
    pub(crate) d_q_abs: DevSlice,
    pub(crate) d_o_latent: DevSlice,
    pub(crate) d_o_h: DevSlice,
    pub(crate) d_proj_tmp: DevSlice,
    pub(crate) d_mlp_gate: DevSlice,
    pub(crate) d_mlp_up: DevSlice,
    pub(crate) d_part_o: DevSlice,
    pub(crate) d_part_m: DevSlice,
    pub(crate) d_part_l: DevSlice,

    // MoE routing & grouped execution scratch
    pub(crate) d_router_ids: DevSlice,
    pub(crate) d_router_wts: DevSlice,
    pub(crate) d_router_keff: DevSlice,
    pub(crate) d_hot_slots: DevSlice,
    pub(crate) d_hot_wts: DevSlice,
    pub(crate) d_hot_cnt: DevSlice,
    pub(crate) d_moe_mid: DevSlice,
    pub(crate) d_moe_part: DevSlice,
    pub(crate) d_y_cpu: DevSlice,
    pub(crate) d_prefill_moe_meta: DeviceBuffer,
    pub(crate) d_slot_table: DeviceBuffer,

    // Precomputed RoPE tables
    pub(crate) d_rope_cos: DeviceBuffer,
    pub(crate) d_rope_sin: DeviceBuffer,

    // Pinned host staging buffers
    pub(crate) h_embed_stage: PinnedHostBuffer,
    pub(crate) h_x_norm: PinnedHostBuffer,
    pub(crate) h_router_ids: PinnedHostBuffer,
    pub(crate) h_router_wts: PinnedHostBuffer,
    pub(crate) h_y_cpu: PinnedHostBuffer,
    pub(crate) h_prefill_meta: PinnedHostBuffer,
    pub(crate) h_promo_stage: PinnedHostBuffer,
    pub(crate) h_slot_table: Vec<i16>,
    pub(crate) h_l2_stage: PinnedHostBuffer,

    // Synchronization events
    pub(crate) _ev_pool: EventPool,
    pub(crate) ev_route: Event,
    pub(crate) ev_hot_moe: Event,
    pub(crate) ev_promo: Event,
}

/// Host-RAM snapshot of compressed MLA KV (`672 B/tok/layer`) at an exact prefix boundary.
#[derive(Debug, Clone)]
pub(crate) struct MlaL2Snapshot {
    pub(crate) tokens: Vec<i32>,
    pub(crate) c_kv_i8: Vec<u8>,
    pub(crate) c_kv_sc: Vec<u8>,
    pub(crate) k_pe_f16: Vec<u8>,
    pub(crate) exact_next_token: Option<i32>,
    pub(crate) lru_tick: u64,
}

impl MlaL2Snapshot {
    #[must_use]
    pub(crate) fn byte_size(&self) -> usize {
        self.c_kv_i8.len() + self.c_kv_sc.len() + self.k_pe_f16.len() + self.tokens.len() * 4
    }
}

/// Byte-budgeted host-RAM radix L2 cache for compressed MLA KV snapshots (`672 B/tok/layer`).
pub(crate) struct MlaL2Cache {
    max_bytes: usize,
    used_bytes: usize,
    radix: Option<RadixPrefixIndex>,
    entries: HashMap<u64, Arc<MlaL2Snapshot>>,
    page_entries: HashMap<usize, Vec<u64>>,
    page_hashes: HashMap<usize, u64>,
    short_entries: Vec<u64>,
    clock: u64,
    next_id: u64,
}

impl MlaL2Cache {
    pub(crate) fn new(l2_cache_mb: usize) -> Result<Self, EngineError> {
        let max_bytes = l2_cache_mb.saturating_mul(1024 * 1024);
        let radix = if max_bytes > 0 {
            let max_pages = (l2_cache_mb * 16).clamp(512, 65_536);
            Some(
                RadixPrefixIndex::new(max_pages)
                    .map_err(|e| EngineError::Runtime(format!("MLA L2 radix init: {e}")))?,
            )
        } else {
            None
        };
        Ok(Self {
            max_bytes,
            used_bytes: 0,
            radix,
            entries: HashMap::new(),
            page_entries: HashMap::new(),
            page_hashes: HashMap::new(),
            short_entries: Vec::new(),
            clock: 0,
            next_id: 1,
        })
    }

    #[must_use]
    pub(crate) const fn enabled(&self) -> bool {
        self.max_bytes > 0
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.page_entries.clear();
        self.page_hashes.clear();
        self.short_entries.clear();
        self.used_bytes = 0;
        if let Some(r) = self.radix.as_mut() {
            if let Ok(fresh) = RadixPrefixIndex::new(r.capacity()) {
                *r = fresh;
            }
        }
    }

    pub(crate) fn insert(&mut self, mut snap: MlaL2Snapshot) -> bool {
        let bytes = snap.byte_size();
        if self.max_bytes == 0 || snap.tokens.len() < MIN_EXACT_PREFIX_LEN || bytes > self.max_bytes
        {
            return false;
        }
        if let Some((&id, existing)) = self.entries.iter().find(|(_, s)| s.tokens == snap.tokens) {
            self.clock += 1;
            let mut updated = (**existing).clone();
            if updated.exact_next_token.is_none() {
                updated.exact_next_token = snap.exact_next_token;
            }
            updated.lru_tick = self.clock;
            self.entries.insert(id, Arc::new(updated));
            return true;
        }
        while self.used_bytes.saturating_add(bytes) > self.max_bytes && !self.entries.is_empty() {
            if let Some((&victim_id, _)) = self.entries.iter().min_by_key(|(_, s)| s.lru_tick) {
                if let Some(removed) = self.entries.remove(&victim_id) {
                    self.used_bytes = self.used_bytes.saturating_sub(removed.byte_size());
                }
                self.short_entries.retain(|&id| id != victim_id);
                for list in self.page_entries.values_mut() {
                    list.retain(|&id| id != victim_id);
                }
            }
        }
        if self.used_bytes.saturating_add(bytes) > self.max_bytes {
            return false;
        }
        self.clock += 1;
        snap.lru_tick = self.clock;
        let id = self.next_id;
        self.next_id += 1;

        if snap.tokens.len() >= KV_PAGE_TOKENS {
            let Some(radix) = self.radix.as_mut() else {
                return false;
            };
            let mut parent_h = 0u64;
            let mut last_page = None;
            for block in snap.tokens.as_chunks::<KV_PAGE_TOKENS>().0 {
                let Ok(ins) = radix.insert_block(parent_h, block) else {
                    return false;
                };
                if let Some(&prev_h) = self.page_hashes.get(&ins.l2_page_id) {
                    if prev_h != ins.self_hash {
                        self.page_entries.remove(&ins.l2_page_id);
                    }
                }
                self.page_hashes.insert(ins.l2_page_id, ins.self_hash);
                parent_h = ins.self_hash;
                last_page = Some(ins.l2_page_id);
            }
            if let Some(lp) = last_page {
                self.page_entries.entry(lp).or_default().push(id);
            }
        } else {
            self.short_entries.push(id);
        }

        self.used_bytes += bytes;
        self.entries.insert(id, Arc::new(snap));
        true
    }

    pub(crate) fn match_longest(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Option<Arc<MlaL2Snapshot>> {
        let cap = max_restore_tokens.min(prompt_ids.len());
        let max_len = if need_logits {
            cap.min(prompt_ids.len().saturating_sub(1))
        } else {
            cap
        };
        if max_len < MIN_EXACT_PREFIX_LEN || self.entries.is_empty() {
            return None;
        }
        let is_usable = |s: &MlaL2Snapshot| -> bool {
            let elen = s.tokens.len();
            if elen > max_len || !prompt_ids.starts_with(&s.tokens) {
                return false;
            }
            if elen == prompt_ids.len() && (need_logits || s.exact_next_token.is_none()) {
                return false;
            }
            true
        };
        let mut best: Option<(u64, Arc<MlaL2Snapshot>)> = None;
        if let Some(radix) = self.radix.as_mut() {
            let matched = radix.match_prefix(&prompt_ids[..max_len]);
            for &page_id in matched.l2_page_ids.iter().rev() {
                if let Some(ids) = self.page_entries.get(&page_id) {
                    for &id in ids {
                        if let Some(snap) = self.entries.get(&id).filter(|s| is_usable(s)) {
                            if best
                                .as_ref()
                                .is_none_or(|(_, b)| snap.tokens.len() > b.tokens.len())
                            {
                                best = Some((id, Arc::clone(snap)));
                            }
                        }
                    }
                }
            }
        }
        for &id in &self.short_entries {
            if let Some(snap) = self.entries.get(&id).filter(|s| is_usable(s)) {
                if best
                    .as_ref()
                    .is_none_or(|(_, b)| snap.tokens.len() > b.tokens.len())
                {
                    best = Some((id, Arc::clone(snap)));
                }
            }
        }
        if let Some((id, snap)) = best {
            self.clock += 1;
            let mut updated = (*snap).clone();
            updated.lru_tick = self.clock;
            self.entries.insert(id, Arc::new(updated));
            return Some(snap);
        }
        None
    }
}

/// Copies `src_slice[0..total_bytes]` from device arena to `dst` using chunked pinned staging.
pub(crate) fn copy_dev_slice_d2h_chunked(
    arena: &DeviceArena,
    list: &mut ImmediateList,
    slice: DevSlice,
    total_bytes: usize,
    stage: &mut PinnedHostBuffer,
    dst: &mut Vec<u8>,
) -> Result<(), EngineError> {
    let cap = stage.as_bytes().len();
    let mut off = 0usize;
    while off < total_bytes {
        let n = (total_bytes - off).min(cap);
        slice
            .offset_bytes(off)
            .copy_d2h(arena, list, stage, 0, n, None, &[])?;
        list.synchronize()?;
        dst.extend_from_slice(&stage.as_bytes()[..n]);
        off += n;
    }
    Ok(())
}

/// Copies `src[0..total_bytes]` to `dst_slice` in device arena using chunked pinned staging.
pub(crate) fn copy_dev_slice_h2d_chunked(
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    slice: DevSlice,
    src: &[u8],
    stage: &mut PinnedHostBuffer,
) -> Result<(), EngineError> {
    let cap = stage.as_bytes().len();
    let mut off = 0usize;
    while off < src.len() {
        let n = (src.len() - off).min(cap);
        stage.as_bytes_mut()[..n].copy_from_slice(&src[off..off + n]);
        slice
            .offset_bytes(off)
            .copy_h2d(arena, list, stage, 0, n, None, &[])?;
        list.synchronize()?;
        off += n;
    }
    Ok(())
}

/// End-to-end Safe Rust execution state for Unified MLA Sparse MoE models
/// (`GLM-4.7-Flash` `glm4_moe_lite`, `DeepSeek-V3 / R1` `deepseek_v3`).
pub(crate) struct MlaMoeState {
    pub(crate) cfg: ModelConfig,
    pub(crate) model_name: String,
    pub(crate) max_ctx: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) hot_cap: usize,
    pub(crate) gu_quant: ExpertQuant,
    pub(crate) dn_quant: ExpertQuant,
    pub(crate) enable_eplb: bool,
    pub(crate) load_ms: f64,
    pub(crate) vram_used_bytes: u64,
    pub(crate) vram_cap_bytes: u64,

    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) weight_arena: DeviceArena,
    pub(crate) kv_arena: DeviceArena,
    pub(crate) ws_arena: DeviceArena,

    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) layers: Vec<MlaLayerWeights>,
    pub(crate) final_norm: DevSlice,
    pub(crate) lm_head: LmHeadDevice,

    pub(crate) residency: ExpertResidencyTracker,
    pub(crate) expert_store: MlaHostExpertStore,
    pub(crate) cpu_engine: CpuMoeEngine,
    pub(crate) pending_promo: Option<SwapDecision>,
    pub(crate) gu_qw_bytes: usize,
    pub(crate) gu_sc_bytes: usize,
    pub(crate) dn_qw_bytes: usize,
    pub(crate) dn_sc_bytes: usize,

    pub(crate) ws: MlaWorkspace,
    pub(crate) cached_tokens: Vec<i32>,
    pub(crate) l2_cache: MlaL2Cache,
}
