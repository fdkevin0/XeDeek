//! Standalone lazy `VerifyWorkspace` (`0 B` VRAM when unused) for `M=2..8`
//! speculative verification, device-side hot MoE batch grouping, and GDN/QSA/PLE rollback.

use crate::policy::{ExpertResidencyTracker, SwapDecision};
use xedeek_l0::{DeviceBuffer, Event, EventPool, PinnedHostBuffer};

use crate::causal_target::capture_aux_slice;
use crate::dflash2::kernels::{gdn_restore_and_replay_36l, moe_build_batch_hot_meta_dev};
use crate::dflash2::runner::DFlash2Runner;
use crate::flash_next::decode::supports_fused_router_shared_gu;
use crate::flash_next::kernels::{
    moe_router_512_topk_mb_with_batch_meta, moe_router_512_topk_with_hot_pack, qsa_indexer_prep_qk,
    SharedGuFusedArgs,
};
use crate::flash_next::loader::experts::execute_expert_swap;
use crate::flash_next::model_config_types::{
    OP_TAG_LM_HEAD_ARGMAX, OP_TAG_MOE_ROUTER_PACK, OP_TAG_MOE_W3_GU, OP_TAG_MOE_W4_DN,
    OP_TAG_SHARED_EXPERT,
};
use crate::flash_next::model_types::LoadedModel;
pub use crate::flash_next::moe_packs::GPU_VERIFY_TOPK;
pub(crate) use crate::flash_next::moe_packs::{
    VerifyRouteEntry, BATCH_ROUTED_KEFF_OFF, BATCH_ROUTED_WTS_OFF, DEV_HOT_META_GROUP_CNT_OFF,
    DEV_HOT_META_GROUP_PAIRS_OFF, DEV_HOT_META_GROUP_SLOTS_OFF, DEV_HOT_META_GROUP_TOKS_OFF,
    DEV_HOT_META_GROUP_WTS_OFF, DEV_HOT_META_SIZE_BYTES, DEV_HOT_META_TOK_CNT_OFF,
    DEV_HOT_META_TOK_PAIRS_OFF, MAX_ROUTED_EXPERTS_CAP, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::runtime_ops::ensure_kv_backing_for_range;
use crate::lm_head::WeightQuant;
use crate::lm_head::{dispatch_moe_dn_grouped, dispatch_moe_gu_grouped, dispatch_shared_gu_silu};
use crate::EngineError;

struct GdnReplayBuffers {
    conv_snap: DeviceBuffer,
    replay_qkv: DeviceBuffer,
    replay_a: DeviceBuffer,
    replay_b: DeviceBuffer,
    replay_ptrs: DeviceBuffer,
}

pub(crate) struct VerifyGpuBuffers {
    pub(crate) d_aux_hidden: DeviceBuffer,
    gdn_replay: Option<GdnReplayBuffers>,
    pub(crate) d_qsa_k_idx_snap: Option<DeviceBuffer>,
    pub(crate) d_qsa_replay_qk: Option<DeviceBuffer>,
    pub(crate) d_ple_conv_hist_snap: Option<DeviceBuffer>,
    pub(crate) d_dev_hot_batch_meta: DeviceBuffer,
    pub(crate) d_batch_routed_pack: DeviceBuffer,
    pub(crate) h_batch_routed_pack: PinnedHostBuffer,
    pub(crate) d_verify_logits_f16: DeviceBuffer,
    pub(crate) d_verify_topk_vals: DeviceBuffer,
    pub(crate) d_verify_topk_ids: DeviceBuffer,
    pub(crate) h_verify_topk_vals: PinnedHostBuffer,
    pub(crate) h_verify_topk_ids: PinnedHostBuffer,
    pub(crate) ev_gdn_src_ready: Event,
    pub(crate) ev_gdn_snap_stages: [Event; 3],
}

/// Maps 0-indexed DFlash2 target `aux_layer_ids` onto Qwen4 HC-4 capture points.
///
/// Under Hyper-Connections (`HC-4`), layer `l`'s logical 1-stream output is produced by
/// the next layer's (`l + 1`) `attn_hyper_connection` input mixer (`hc_input_mix`), and
/// the final layer (`n_layers - 1`) is collapsed by `final_dhc` / final mixer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct AuxCapturePlan {
    capture_at_layer_input: Vec<i32>,
    capture_at_final_mixer: Option<i32>,
    num_aux: usize,
}

impl AuxCapturePlan {
    pub(crate) const fn new() -> Self {
        Self {
            capture_at_layer_input: Vec::new(),
            capture_at_final_mixer: None,
            num_aux: 0,
        }
    }

    pub(crate) fn build(aux_layer_ids: &[u32], n_layers: usize) -> Result<Self, EngineError> {
        let mut capture_at_layer_input = vec![-1i32; n_layers];
        let mut capture_at_final_mixer = None;
        for (slot, &lid) in aux_layer_ids.iter().enumerate() {
            let idx = lid as usize;
            if idx >= n_layers {
                return Err(EngineError::Runtime(format!(
                    "aux_layer_id {lid} out of range (num_hidden_layers={n_layers})"
                )));
            }
            if idx + 1 < n_layers {
                capture_at_layer_input[idx + 1] = slot as i32;
            } else {
                capture_at_final_mixer = Some(slot as i32);
            }
        }
        Ok(Self {
            capture_at_layer_input,
            capture_at_final_mixer,
            num_aux: aux_layer_ids.len(),
        })
    }

    #[must_use]
    pub(crate) fn slot_for_layer_input(&self, layer: usize) -> Option<i32> {
        self.capture_at_layer_input
            .get(layer)
            .copied()
            .filter(|&slot| slot >= 0)
    }

    #[must_use]
    pub(crate) const fn slot_for_final_mixer(&self) -> Option<i32> {
        self.capture_at_final_mixer
    }

    #[must_use]
    pub(crate) const fn num_aux(&self) -> i32 {
        self.num_aux as i32
    }
}

/// Active GDN state rollback strategy for the current speculative verify step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GdnVerifyMode {
    /// Standard BCS full snapshot (`conv_all` + `rec_all`) and in-place forward + replay.
    Standard,
    /// Zero-copy `M=2` ping-pong (`S_cur -> S_1`, `S_spec -> S_2`; 0 bytes copied on snapshot/accept/reject).
    PingPongM2,
    /// Out-of-place `M=3..4` ping-pong (`S_cur` untouched `S_0`, `S_spec -> S_m`; snapshots tiny `conv_all`
    /// only, skipping the 90 MiB `rec_all` BCS copy; O(1) flip on full accept, single replay on partial accept).
    PingPongBatched,
}

impl GdnVerifyMode {
    #[must_use]
    pub(crate) const fn select(num_gdn: usize, m: usize) -> Self {
        if num_gdn == 0 {
            Self::Standard
        } else if m == 2 {
            Self::PingPongM2
        } else if m == 3 || m == 4 {
            Self::PingPongBatched
        } else {
            Self::Standard
        }
    }
}

/// Returns whether `m` is eligible for `M=2..4` fused verify router-to-meta and 1-stage MoE down paths.
#[must_use]
pub(crate) const fn supports_fused_verify_mb(m: usize) -> bool {
    m >= 2 && m <= 4
}

/// Returns whether `m` is eligible for `M=1..4` fused verify epilogues (`attn_hc`, `ab_conv1d`, `shared_gu`, `shared_dn`).
#[must_use]
pub(crate) const fn supports_fused_verify_m1_4(m: usize) -> bool {
    m >= 1 && m <= 4
}

/// Standalone lazy workspace for speculative batch verification and rollback.
///
/// Allocates `0 B` VRAM until [`VerifyWorkspace::ensure_allocated`] is called.
pub struct VerifyWorkspace {
    gpu: Option<VerifyGpuBuffers>,
    aux_layer_ids: Vec<u32>,
    aux_plan: AuxCapturePlan,
    tok_hist_snap: [i32; 2],
    last_verify_tokens: [i32; MAX_VERIFY_M],
    last_verify_pos_start: usize,
    last_verify_m: usize,
    qsa_first_blk: usize,
    qsa_num_blks: usize,
    qsa_replayed: bool,
    last_verify_straddled_migration: bool,
    last_verify_routes: Vec<VerifyRouteEntry>,
    last_verify_routes_pending: bool,
    gdn_snap_stage_pending: [bool; 3],
    gdn_snap_mid_layer: usize,
    promo_ev_pending: bool,
    last_verify_gdn_mode: GdnVerifyMode,
    eplb_step_id: u64,
    eplb_layer_cursor: usize,
}

impl Default for VerifyWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifyWorkspace {
    /// Creates an empty `VerifyWorkspace` consuming `0 B` VRAM.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            gpu: None,
            aux_layer_ids: Vec::new(),
            aux_plan: AuxCapturePlan::new(),
            tok_hist_snap: [0, 0],
            last_verify_tokens: [0; MAX_VERIFY_M],
            last_verify_pos_start: 0,
            last_verify_m: 0,
            qsa_first_blk: 0,
            qsa_num_blks: 0,
            qsa_replayed: false,
            last_verify_straddled_migration: false,
            last_verify_routes: Vec::new(),
            last_verify_routes_pending: false,
            gdn_snap_stage_pending: [false; 3],
            gdn_snap_mid_layer: 0,
            promo_ev_pending: false,
            last_verify_gdn_mode: GdnVerifyMode::Standard,
            eplb_step_id: 0,
            eplb_layer_cursor: 0,
        }
    }

    /// Lazily allocates GPU/pinned verify & rollback buffers on first use.
    pub fn ensure_allocated(
        &mut self,
        model: &mut LoadedModel,
        aux_layer_ids: &[u32],
    ) -> Result<(), EngineError> {
        if self.gpu.is_some() && self.aux_layer_ids == aux_layer_ids {
            return Ok(());
        }
        let n_layers = model.layers.len();
        let aux_plan = AuxCapturePlan::build(aux_layer_ids, n_layers)?;
        self.aux_layer_ids = aux_layer_ids.to_vec();
        self.aux_plan = aux_plan;
        if self.gpu.is_some() {
            return Ok(());
        }

        model.ensure_gdn_rec_alt()?;
        let ctx = model.runtime.context().clone();
        let cfg = &model.config;
        let (hidden, vocab) = (cfg.hidden_size as usize, cfg.active_lm_head_vocab as usize);
        let d_aux_hidden = DeviceBuffer::alloc_aligned(
            &ctx,
            (MAX_VERIFY_M * aux_layer_ids.len().max(1) * hidden * 2).max(64),
        )?;

        let num_gdn = model.num_gdn_layers;
        let gdn_replay = if num_gdn > 0 {
            let (gdn_qkv, gdn_vh) = (cfg.gdn_qkv_dim() as usize, cfg.gdn_num_v_heads as usize);
            let conv_snap = DeviceBuffer::alloc_aligned(&ctx, num_gdn * 4 * gdn_qkv * 2)?;
            let replay_qkv =
                DeviceBuffer::alloc_aligned(&ctx, num_gdn * MAX_VERIFY_M * gdn_qkv * 2)?;
            let replay_a = DeviceBuffer::alloc_aligned(&ctx, num_gdn * MAX_VERIFY_M * gdn_vh * 2)?;
            let replay_b = DeviceBuffer::alloc_aligned(&ctx, num_gdn * MAX_VERIFY_M * gdn_vh * 2)?;
            let mut ptr_bytes = Vec::with_capacity(num_gdn * 24);
            for dl in model.layers.iter() {
                if dl.is_gdn {
                    ptr_bytes.extend_from_slice(&dl.gdn_conv_w.addr.to_le_bytes());
                    ptr_bytes.extend_from_slice(&dl.gdn_a_log.addr.to_le_bytes());
                    ptr_bytes.extend_from_slice(&dl.gdn_dt_bias.addr.to_le_bytes());
                }
            }
            let mut replay_ptrs = DeviceBuffer::alloc_aligned(&ctx, ptr_bytes.len())?;
            let mut h_stage = PinnedHostBuffer::alloc_aligned(&ctx, ptr_bytes.len())?;
            h_stage.write_bytes(&ptr_bytes)?;
            let list = model.runtime.compute()?;
            list.copy_h2d(&mut replay_ptrs, &h_stage, ptr_bytes.len(), None, &[])?;
            list.synchronize()?;
            Some(GdnReplayBuffers {
                conv_snap,
                replay_qkv,
                replay_a,
                replay_b,
                replay_ptrs,
            })
        } else {
            None
        };

        let n_qsa = model.kv_layers.len();
        let (d_qsa_k_idx_snap, d_qsa_replay_qk) =
            if n_qsa > 0 && cfg.qsa_indexer_heads > 0 && cfg.qsa_indexer_head_dim > 0 {
                let hd = cfg.qsa_indexer_head_dim as usize;
                let qk_dim = ((cfg.qsa_indexer_heads + 1) * cfg.qsa_indexer_head_dim) as usize;
                (
                    Some(DeviceBuffer::alloc_aligned(
                        &ctx,
                        n_qsa * MAX_VERIFY_M * hd * 4,
                    )?),
                    Some(DeviceBuffer::alloc_aligned(
                        &ctx,
                        n_qsa * MAX_VERIFY_M * qk_dim * 2,
                    )?),
                )
            } else {
                (None, None)
            };

        let d_ple_conv_hist_snap = model
            .ple
            .is_real()
            .then(|| DeviceBuffer::alloc_aligned(&ctx, 10 * 4 * hidden * 4))
            .transpose()?;
        let snap_pool = EventPool::new(&ctx, 4)?;
        let ev_gdn_src_ready = snap_pool.create_event()?;
        let ev_gdn_snap_stages = [
            snap_pool.create_event()?,
            snap_pool.create_event()?,
            snap_pool.create_event()?,
        ];

        let v_logits_bytes = MAX_VERIFY_M * vocab * 2;
        let topk_bytes = MAX_VERIFY_M * GPU_VERIFY_TOPK * 4;

        self.last_verify_routes
            .resize(n_layers * MAX_VERIFY_M, VerifyRouteEntry::default());
        self.gpu = Some(VerifyGpuBuffers {
            d_aux_hidden,
            gdn_replay,
            d_qsa_k_idx_snap,
            d_qsa_replay_qk,
            d_ple_conv_hist_snap,
            d_dev_hot_batch_meta: DeviceBuffer::alloc_aligned(&ctx, DEV_HOT_META_SIZE_BYTES)?,
            d_batch_routed_pack: DeviceBuffer::alloc_aligned(&ctx, SIZEOF_BATCH_ROUTED_PACK)?,
            h_batch_routed_pack: PinnedHostBuffer::alloc_aligned(&ctx, SIZEOF_BATCH_ROUTED_PACK)?,
            d_verify_logits_f16: DeviceBuffer::alloc_aligned(&ctx, v_logits_bytes)?,
            d_verify_topk_vals: DeviceBuffer::alloc_aligned(&ctx, topk_bytes)?,
            d_verify_topk_ids: DeviceBuffer::alloc_aligned(&ctx, topk_bytes)?,
            h_verify_topk_vals: PinnedHostBuffer::alloc_aligned(&ctx, topk_bytes)?,
            h_verify_topk_ids: PinnedHostBuffer::alloc_aligned(&ctx, topk_bytes)?,
            ev_gdn_src_ready,
            ev_gdn_snap_stages,
        });
        Ok(())
    }

    /// Returns device address of captured `[m, num_aux, hidden]` FP16 Target aux states.
    #[must_use]
    pub fn d_aux_hidden_addr(&self) -> u64 {
        self.gpu
            .as_ref()
            .map_or(0, |g| g.d_aux_hidden.device_addr())
    }

    /// Returns the active GDN rollback mode for the current verify step.
    #[must_use]
    pub(crate) const fn gdn_verify_mode(&self) -> GdnVerifyMode {
        self.last_verify_gdn_mode
    }

    pub(crate) fn commit_verify(
        &mut self,
        model: &mut LoadedModel,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        if n_valid > self.last_verify_m {
            return Err(EngineError::Runtime(format!(
                "commit_verify n_valid={n_valid} > last_verify_m={}",
                self.last_verify_m
            )));
        }
        self.record_committed_routes(model, n_valid)?;
        let gdn_mode = self.last_verify_gdn_mode;
        self.last_verify_gdn_mode = GdnVerifyMode::Standard;
        match gdn_mode {
            GdnVerifyMode::PingPongM2 => {
                if n_valid == 0 {
                    return Err(EngineError::Runtime(
                        "commit_verify(n_valid=0) unsupported in M=2 GDN ping-pong mode".into(),
                    ));
                }
                if n_valid == self.last_verify_m {
                    model.flip_gdn_rec_pingpong();
                    self.last_verify_straddled_migration = false;
                    return Ok(());
                }
                // n_valid == 1: S_cur already holds exact S_1 and conv_state ring slots are intact!
                self.restore_states(model, n_valid, true)
            }
            GdnVerifyMode::PingPongBatched => {
                if n_valid == self.last_verify_m {
                    // Full accept: S_spec already holds exact S_m and conv_all holds post-m state.
                    model.flip_gdn_rec_pingpong();
                    self.last_verify_straddled_migration = false;
                    return Ok(());
                }
                if model.num_gdn_layers > 0 {
                    self.wait_gdn_snapshot_for_layer(model, 0)?;
                    let (s_cur_base, s_spec_base) = model.gdn_rec_pingpong_addrs(0)?;
                    if n_valid == 0 {
                        // S_cur still holds untouched S_0; restore tiny conv_snap -> gdn_conv_all only.
                        let conv_bytes =
                            model.num_gdn_layers * 4 * (model.config.gdn_qkv_dim() as usize) * 2;
                        let g = self.gpu.as_ref().ok_or_else(|| {
                            EngineError::Runtime("VerifyWorkspace uninitialized".into())
                        })?;
                        if let Some(gdn) = g.gdn_replay.as_ref() {
                            let dst_slab = model
                                .state_arena
                                .slab_mut(model.gdn_conv_all.alloc.slab_idx)?;
                            let dst_off =
                                model.gdn_conv_all.alloc.offset + model.gdn_conv_all.inner_off;
                            model.runtime.compute()?.copy_d2d_at(
                                dst_slab,
                                dst_off,
                                &gdn.conv_snap,
                                0,
                                conv_bytes,
                                None,
                                &[],
                            )?;
                        }
                    } else {
                        // Partial accept (1 <= n_valid < m): replay from untouched S_cur -> S_spec, then flip.
                        let (pos_start, eps) =
                            (self.last_verify_pos_start, model.config.rms_norm_eps);
                        let g = self.gpu.as_ref().ok_or_else(|| {
                            EngineError::Runtime("VerifyWorkspace uninitialized".into())
                        })?;
                        if let Some(gdn) = g.gdn_replay.as_ref() {
                            let list = model.runtime.compute()?;
                            gdn_restore_and_replay_36l(
                                &model.catalog,
                                list,
                                gdn.conv_snap.device_addr(),
                                s_cur_base,
                                model.gdn_conv_all.addr,
                                s_spec_base,
                                gdn.replay_qkv.device_addr(),
                                gdn.replay_a.device_addr(),
                                gdn.replay_b.device_addr(),
                                gdn.replay_ptrs.device_addr(),
                                model.num_gdn_layers as i32,
                                n_valid as i32,
                                MAX_VERIFY_M as i32,
                                pos_start as i32,
                                model.config.gdn_num_k_heads as i32,
                                model.config.gdn_num_v_heads as i32,
                                eps,
                            )?;
                            model.flip_gdn_rec_pingpong();
                        }
                    }
                }
                self.restore_states(model, n_valid, true)
            }
            GdnVerifyMode::Standard => {
                if n_valid == self.last_verify_m {
                    self.last_verify_straddled_migration = false;
                    return Ok(());
                }
                self.restore_states(model, n_valid, false)
            }
        }
    }

    pub(crate) fn prepare_kv_backing(
        &mut self,
        model: &mut LoadedModel,
        pos_start: usize,
        m: usize,
        record_replay: bool,
    ) -> Result<usize, EngineError> {
        let straddles_sparse_cap = model.host_sparse_kv.as_ref().is_some_and(|h| !h.migrated)
            && pos_start < model.qsa_vram_cap_tokens
            && (pos_start + m) > model.qsa_vram_cap_tokens;
        ensure_kv_backing_for_range(model, pos_start, m)?;
        if straddles_sparse_cap && record_replay {
            self.last_verify_straddled_migration = true;
        }
        Ok(if straddles_sparse_cap {
            model.qsa_vram_cap_tokens - pos_start
        } else {
            0
        })
    }

    /// Returns the aux capture slot scheduled at the pre-attention input mixer of `layer`, if any.
    #[must_use]
    pub(crate) fn aux_slot_for_layer_input(&self, layer: usize) -> Option<i32> {
        self.aux_plan.slot_for_layer_input(layer)
    }

    /// Returns the aux capture slot scheduled at the post-backbone final HC mixer, if any.
    #[must_use]
    pub(crate) const fn aux_slot_for_final_mixer(&self) -> Option<i32> {
        self.aux_plan.slot_for_final_mixer()
    }

    /// Captures a collapsed 1-stream `[m, hidden]` FP16 `hc_input_mix` tensor into
    /// `d_aux_hidden[tok, slot, :]` (aligned with `RadixArk/Qwen4-35B-A3B-Dflash2`).
    pub(crate) fn capture_aux_from_mixed_input(
        &self,
        model: &mut LoadedModel,
        slot: i32,
        mixed_addr: u64,
        m_i32: i32,
    ) -> Result<(), EngineError> {
        let num_aux = self.aux_plan.num_aux();
        let aux_addr = self.d_aux_hidden_addr();
        let hidden = model.config.hidden_size as i32;
        let list = model.runtime.compute()?;
        capture_aux_slice(
            &model.catalog,
            list,
            mixed_addr,
            aux_addr,
            m_i32,
            hidden,
            num_aux,
            slot,
        )?;
        Ok(())
    }

    pub(crate) fn gdn_replay_addrs(
        &self,
        model: &LoadedModel,
        gdn_idx: usize,
        record_replay: bool,
    ) -> Result<(u64, u64, u64), EngineError> {
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?;
        let (gdn_qkv, gdn_vh) = (
            model.config.gdn_qkv_dim() as usize,
            model.config.gdn_num_v_heads as usize,
        );
        if record_replay {
            let gdn = gpu
                .gdn_replay
                .as_ref()
                .ok_or_else(|| EngineError::Runtime("GDN replay buffers unallocated".into()))?;
            Ok((
                gdn.replay_qkv.device_addr() + (gdn_idx * MAX_VERIFY_M * gdn_qkv * 2) as u64,
                gdn.replay_a.device_addr() + (gdn_idx * MAX_VERIFY_M * gdn_vh * 2) as u64,
                gdn.replay_b.device_addr() + (gdn_idx * MAX_VERIFY_M * gdn_vh * 2) as u64,
            ))
        } else {
            Ok((
                model.ws.gdn_qkv.addr,
                model.ws.gdn_a.addr,
                model.ws.gdn_b.addr,
            ))
        }
    }

    pub(crate) fn qsa_idx_qk_dst(
        &mut self,
        model: &LoadedModel,
        qsa_idx: usize,
        has_idx: bool,
        record_replay: bool,
    ) -> Result<u64, EngineError> {
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?;
        let idx_qk_dim =
            ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim) as usize;
        Ok(
            match (has_idx && record_replay)
                .then_some(gpu.d_qsa_replay_qk.as_ref())
                .flatten()
            {
                Some(rqk) => {
                    self.qsa_replayed = true;
                    rqk.device_addr() + (qsa_idx * MAX_VERIFY_M * idx_qk_dim * 2) as u64
                }
                None => model.ws.qsa_idx_qk_f16.addr,
            },
        )
    }

    pub(crate) fn compute_lm_head_topk64(
        &mut self,
        model: &mut LoadedModel,
        m: usize,
        record_replay: bool,
        t_lm: std::time::Instant,
        out_topk_vals: Option<&mut [f32]>,
        out_topk_ids: Option<&mut [i32]>,
    ) -> Result<(), EngineError> {
        let (m_i32, vocab) = (m as i32, model.config.active_lm_head_vocab as i32);
        let gpu = self
            .gpu
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?;
        let list = model.runtime.compute()?;
        list.set_profile_tag(OP_TAG_LM_HEAD_ARGMAX);
        model.lm_head.linear_f16(
            &model.catalog,
            list,
            model.ws.norm.addr,
            gpu.d_verify_logits_f16.device_addr(),
            m_i32,
        )?;
        xedeek_l0::MiscKernels::new(&model.catalog).gpu_topk64_logits_f16(
            list,
            gpu.d_verify_logits_f16.device_addr(),
            gpu.d_verify_topk_vals.device_addr(),
            gpu.d_verify_topk_ids.device_addr(),
            m_i32,
            vocab,
            None,
            &[],
        )?;
        let n_bytes = m * GPU_VERIFY_TOPK * 4;
        list.copy_d2h(
            &mut gpu.h_verify_topk_vals,
            &gpu.d_verify_topk_vals,
            n_bytes,
            None,
            &[],
        )?;
        list.copy_d2h(
            &mut gpu.h_verify_topk_ids,
            &gpu.d_verify_topk_ids,
            n_bytes,
            None,
            &[],
        )?;
        list.synchronize()?;
        if record_replay {
            model.step_tracker.record_lm_head(t_lm.elapsed());
        }
        if let Some(dv) = out_topk_vals {
            for (i, c) in gpu.h_verify_topk_vals.as_bytes()[..n_bytes]
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                dv[i] = f32::from_le_bytes(*c);
            }
        }
        if let Some(di) = out_topk_ids {
            for (i, c) in gpu.h_verify_topk_ids.as_bytes()[..n_bytes]
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                di[i] = i32::from_le_bytes(*c);
            }
        }
        Ok(())
    }

    /// Computes LM head + 32-WG 2-stage FP16 argmax for greedy verification (`-0.21 ms` vs 1-WG topk64).
    pub(crate) fn compute_lm_head_argmax(
        &mut self,
        model: &mut LoadedModel,
        m: usize,
        record_replay: bool,
        t_lm: std::time::Instant,
        out_argmax_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let (m_i32, vocab) = (m as i32, model.config.active_lm_head_vocab as i32);
        let gpu = self
            .gpu
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?;
        let list = model.runtime.compute()?;
        list.set_profile_tag(OP_TAG_LM_HEAD_ARGMAX);
        let logits_addr = gpu.d_verify_logits_f16.device_addr();
        model
            .lm_head
            .linear_f16(&model.catalog, list, model.ws.norm.addr, logits_addr, m_i32)?;
        if vocab >= 32_768 && (vocab % 64) == 0 && logits_addr.is_multiple_of(64) {
            const OUT_OFF: usize = 1024;
            let scratch_vals = gpu.d_verify_topk_vals.device_addr();
            let scratch_idxs = gpu.d_verify_topk_ids.device_addr();
            let out_ids_addr = scratch_idxs + OUT_OFF as u64;
            xedeek_l0::MiscKernels::new(&model.catalog).gpu_argmax_f16_2stage(
                list,
                logits_addr,
                out_ids_addr,
                None,
                scratch_vals,
                scratch_idxs,
                m_i32,
                vocab,
                None,
                &[],
            )?;
            let n_bytes = m * 4;
            list.copy_d2h_at(
                &mut gpu.h_verify_topk_ids,
                0,
                &gpu.d_verify_topk_ids,
                OUT_OFF,
                n_bytes,
                None,
                &[],
            )?;
            list.synchronize()?;
            if record_replay {
                model.step_tracker.record_lm_head(t_lm.elapsed());
            }
            for (i, c) in gpu.h_verify_topk_ids.as_bytes()[..n_bytes]
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                out_argmax_ids[i] = i32::from_le_bytes(*c);
            }
            return Ok(());
        }
        xedeek_l0::MiscKernels::new(&model.catalog).gpu_topk64_logits_f16(
            list,
            logits_addr,
            gpu.d_verify_topk_vals.device_addr(),
            gpu.d_verify_topk_ids.device_addr(),
            m_i32,
            vocab,
            None,
            &[],
        )?;
        let n_bytes = m * GPU_VERIFY_TOPK * 4;
        list.copy_d2h(
            &mut gpu.h_verify_topk_ids,
            &gpu.d_verify_topk_ids,
            n_bytes,
            None,
            &[],
        )?;
        list.synchronize()?;
        if record_replay {
            model.step_tracker.record_lm_head(t_lm.elapsed());
        }
        let ids_slice = gpu.h_verify_topk_ids.as_bytes()[..n_bytes]
            .as_chunks::<4>()
            .0;
        for (i, dst) in out_argmax_ids.iter_mut().take(m).enumerate() {
            *dst = i32::from_le_bytes(ids_slice[i * GPU_VERIFY_TOPK]);
        }
        Ok(())
    }

    fn launch_moe_router(
        model: &mut LoadedModel,
        layer: usize,
        m: usize,
        pack_addr: u64,
        fused_meta_dm: Option<u64>,
    ) -> Result<bool, EngineError> {
        let dl = &model.layers[layer];
        let hidden = model.config.hidden_size as i32;
        let (top_k, num_e) = (
            model.config.num_experts_per_tok as i32,
            model.config.num_experts as i32,
        );
        let (has_shared, mlp_dhc_active) = (dl.shared_gu_w.addr != 0, dl.mlp_dhc.active);
        let sh_inter = model.config.shared_inter.max(128) as i32;
        let mlp_post = if mlp_dhc_active {
            model.ws.hc_post.addr
        } else {
            dl.mlp_hc_post.addr
        };
        let (wts_addr, keff_addr) = (
            pack_addr + BATCH_ROUTED_WTS_OFF as u64,
            pack_addr + BATCH_ROUTED_KEFF_OFF as u64,
        );
        let shared_gu = (supports_fused_verify_m1_4(m)
            && supports_fused_router_shared_gu(
                has_shared,
                dl.shared_gu_quant,
                hidden,
                sh_inter,
                num_e,
            ))
        .then_some(SharedGuFusedArgs {
            qw: dl.shared_gu_w.addr,
            sc: dl.shared_gu_s.addr,
            out_mid: model.ws.shared_mid.addr,
            sh_inter,
        });
        let list = model.runtime.compute()?;
        list.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
        if supports_fused_verify_mb(m) {
            if let Some(dm) = fused_meta_dm {
                let d_slot_row =
                    model.d_slot_table.device_addr() + ((layer * (num_e as usize) * 2) as u64);
                moe_router_512_topk_mb_with_batch_meta(
                    &model.catalog,
                    list,
                    model.ws.norm.addr,
                    dl.router_w.addr,
                    dl.router_bias.opt_addr(),
                    model.ws.router_logits.addr,
                    pack_addr,
                    wts_addr,
                    Some(keff_addr),
                    num_e,
                    hidden,
                    top_k,
                    model.config.router_use_sigmoid,
                    model.config.norm_topk_prob,
                    model.config.route_scale,
                    1.0,
                    top_k,
                    dl.shared_gate_w.opt_addr(),
                    Some(mlp_post),
                    has_shared.then_some(model.ws.shared_hc_post.addr),
                    !mlp_dhc_active,
                    d_slot_row,
                    dm,
                    shared_gu,
                    m as i32,
                )?;
                return Ok(shared_gu.is_some());
            }
        }
        moe_router_512_topk_with_hot_pack(
            &model.catalog,
            list,
            model.ws.norm.addr,
            dl.router_w.addr,
            dl.router_bias.opt_addr(),
            model.ws.router_logits.addr,
            pack_addr,
            wts_addr,
            Some(keff_addr),
            num_e,
            hidden,
            top_k,
            model.config.router_use_sigmoid,
            model.config.norm_topk_prob,
            model.config.route_scale,
            1.0,
            top_k,
            dl.shared_gate_w.opt_addr(),
            Some(mlp_post),
            has_shared.then_some(model.ws.shared_hc_post.addr),
            m as i32,
            !mlp_dhc_active,
            None,
            None,
            None,
            shared_gu,
        )?;
        Ok(shared_gu.is_some())
    }

    fn launch_shared_expert(
        model: &mut LoadedModel,
        layer: usize,
        m: usize,
        skip_gu: bool,
        skip_dn: bool,
    ) -> Result<(), EngineError> {
        let dl = &model.layers[layer];
        if dl.shared_gu_w.addr == 0 || (skip_gu && skip_dn) {
            return Ok(());
        }
        let hidden = model.config.hidden_size as i32;
        let sh_inter = model.config.shared_inter.max(128) as i32;
        let list = model.runtime.compute()?;
        list.set_profile_tag(OP_TAG_SHARED_EXPERT);
        if !skip_gu {
            dispatch_shared_gu_silu(
                &model.catalog,
                list,
                dl.shared_gu_quant,
                model.ws.norm.addr,
                dl.shared_gu_w.addr,
                dl.shared_gu_s.addr,
                dl.shared_gu_gs.addr,
                model.nvfp4_seq.as_ref(),
                model.ws.shared_mid.addr,
                m as i32,
                sh_inter,
                hidden,
            )?;
        }
        if !skip_dn {
            dl.shared_dn.linear_f16(
                &model.catalog,
                list,
                model.ws.shared_mid.addr,
                model.ws.shared_out.addr,
                m as i32,
            )?;
        }
        Ok(())
    }

    fn launch_moe_hot_grouped(
        model: &mut LoadedModel,
        layer: usize,
        m: usize,
        pack_addr: u64,
        dm: u64,
        meta_ready: bool,
    ) -> Result<(), EngineError> {
        let dl = &model.layers[layer];
        let (hidden, inter) = (
            model.config.hidden_size as i32,
            model.config.moe_intermediate_size as i32,
        );
        let (top_k, num_e) = (
            model.config.num_experts_per_tok as usize,
            model.config.num_experts as usize,
        );
        let (wts_addr, keff_addr) = (
            pack_addr + BATCH_ROUTED_WTS_OFF as u64,
            pack_addr + BATCH_ROUTED_KEFF_OFF as u64,
        );
        let d_slot_row = model.d_slot_table.device_addr() + ((layer * num_e * 2) as u64);
        let n_grp = (m * top_k) as i32;
        let list = model.runtime.compute()?;
        if !meta_ready {
            list.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
            moe_build_batch_hot_meta_dev(
                &model.catalog,
                list,
                pack_addr,
                wts_addr,
                Some(keff_addr),
                d_slot_row,
                dm,
                m as i32,
                top_k as i32,
            )?;
        }
        list.set_profile_tag(OP_TAG_MOE_W3_GU);
        dispatch_moe_gu_grouped(
            &model.catalog,
            list,
            model.gu_quant,
            model.ws.norm.addr,
            dl.hot_gu_qw.addr,
            dl.hot_gu_sc.addr,
            dl.hot_gu_gs.addr,
            dm + DEV_HOT_META_GROUP_SLOTS_OFF as u64,
            dm + DEV_HOT_META_GROUP_CNT_OFF as u64,
            dm + DEV_HOT_META_GROUP_TOKS_OFF as u64,
            dm + DEV_HOT_META_GROUP_PAIRS_OFF as u64,
            model.ws.moe_mid.addr,
            n_grp,
            inter,
            hidden,
            model.config.swiglu_gate_cap,
            model.config.swiglu_up_cap,
        )?;
        list.set_profile_tag(OP_TAG_MOE_W4_DN);
        dispatch_moe_dn_grouped(
            &model.catalog,
            list,
            model.dn_quant,
            model.ws.moe_mid.addr,
            dl.hot_dn_qw.addr,
            dl.hot_dn_sc.addr,
            dl.hot_dn_gs.addr,
            dm + DEV_HOT_META_GROUP_SLOTS_OFF as u64,
            dm + DEV_HOT_META_GROUP_CNT_OFF as u64,
            dm + DEV_HOT_META_GROUP_PAIRS_OFF as u64,
            dm + DEV_HOT_META_GROUP_WTS_OFF as u64,
            dm + DEV_HOT_META_TOK_CNT_OFF as u64,
            dm + DEV_HOT_META_TOK_PAIRS_OFF as u64,
            model.ws.moe_pair_out.addr,
            model.ws.moe_out.addr,
            m as i32,
            top_k as i32,
            n_grp,
            hidden,
            inter,
            None,
        )?;
        Ok(())
    }

    pub(crate) fn launch_moe_resident(
        &mut self,
        model: &mut LoadedModel,
        layer: usize,
        m: usize,
    ) -> Result<(), EngineError> {
        let (pack_addr, dm) = {
            let gpu = self
                .gpu
                .as_ref()
                .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?;
            (
                gpu.d_batch_routed_pack.device_addr(),
                gpu.d_dev_hot_batch_meta.device_addr(),
            )
        };
        let fuse_meta = supports_fused_verify_mb(m);
        let fused_sh_gu =
            Self::launch_moe_router(model, layer, m, pack_addr, fuse_meta.then_some(dm))?;
        Self::launch_shared_expert(model, layer, m, fused_sh_gu, false)?;
        Self::launch_moe_hot_grouped(model, layer, m, pack_addr, dm, fuse_meta)
    }

    fn can_fuse_shared_dn(model: &LoadedModel, layer: usize, m: usize) -> bool {
        let dl = &model.layers[layer];
        let inter = model.config.moe_intermediate_size as i32;
        let sh_inter = model.config.shared_inter.max(128) as i32;
        dl.shared_gu_w.addr != 0
            && sh_inter == inter
            && supports_fused_verify_m1_4(m)
            && dl.shared_dn.quant == WeightQuant::W4A16G128
    }

    fn launch_moe_hot_grouped_hc_inject(
        model: &mut LoadedModel,
        layer: usize,
        m: usize,
        pack_addr: u64,
        dm: u64,
        fuse_shared_dn: bool,
        meta_ready: bool,
    ) -> Result<(), EngineError> {
        let dl = &model.layers[layer];
        let (hidden, inter) = (
            model.config.hidden_size as i32,
            model.config.moe_intermediate_size as i32,
        );
        let (top_k, num_e) = (
            model.config.num_experts_per_tok as usize,
            model.config.num_experts as usize,
        );
        let (has_shared, has_sh_gate, mlp_dhc_active) = (
            dl.shared_gu_w.addr != 0,
            dl.shared_gate_w.addr != 0,
            dl.mlp_dhc.active,
        );
        let mlp_post = if mlp_dhc_active {
            model.ws.hc_post.addr
        } else {
            dl.mlp_hc_post.addr
        };
        let mlp_post_stride = if mlp_dhc_active { 4 } else { 0 };
        let sh_post = has_shared.then_some(if has_sh_gate {
            model.ws.shared_hc_post.addr
        } else {
            mlp_post
        });
        let sh_post_stride = if mlp_dhc_active || has_sh_gate { 4 } else { 0 };
        let sh_dn = fuse_shared_dn.then_some((
            model.ws.shared_mid.addr,
            dl.shared_dn.w.addr,
            dl.shared_dn.s.addr,
        ));
        let sh_out = (has_shared && !fuse_shared_dn).then_some(model.ws.shared_out.addr);

        let (wts_addr, keff_addr) = (
            pack_addr + BATCH_ROUTED_WTS_OFF as u64,
            pack_addr + BATCH_ROUTED_KEFF_OFF as u64,
        );
        let d_slot_row = model.d_slot_table.device_addr() + ((layer * num_e * 2) as u64);
        let n_grp = (m * top_k) as i32;
        let list = model.runtime.compute()?;
        if !meta_ready {
            list.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
            moe_build_batch_hot_meta_dev(
                &model.catalog,
                list,
                pack_addr,
                wts_addr,
                Some(keff_addr),
                d_slot_row,
                dm,
                m as i32,
                top_k as i32,
            )?;
        }
        list.set_profile_tag(OP_TAG_MOE_W3_GU);
        dispatch_moe_gu_grouped(
            &model.catalog,
            list,
            model.gu_quant,
            model.ws.norm.addr,
            dl.hot_gu_qw.addr,
            dl.hot_gu_sc.addr,
            dl.hot_gu_gs.addr,
            dm + DEV_HOT_META_GROUP_SLOTS_OFF as u64,
            dm + DEV_HOT_META_GROUP_CNT_OFF as u64,
            dm + DEV_HOT_META_GROUP_TOKS_OFF as u64,
            dm + DEV_HOT_META_GROUP_PAIRS_OFF as u64,
            model.ws.moe_mid.addr,
            n_grp,
            inter,
            hidden,
            model.config.swiglu_gate_cap,
            model.config.swiglu_up_cap,
        )?;
        list.set_profile_tag(OP_TAG_MOE_W4_DN);
        crate::flash_next::kernels::moe_w4a16_down_grouped_accum_hc_inject(
            &model.catalog,
            list,
            model.ws.moe_mid.addr,
            dl.hot_dn_qw.addr,
            dl.hot_dn_sc.addr,
            dm + DEV_HOT_META_GROUP_SLOTS_OFF as u64,
            dm + DEV_HOT_META_GROUP_CNT_OFF as u64,
            dm + DEV_HOT_META_GROUP_TOKS_OFF as u64,
            dm + DEV_HOT_META_GROUP_PAIRS_OFF as u64,
            dm + DEV_HOT_META_GROUP_WTS_OFF as u64,
            dm + DEV_HOT_META_TOK_CNT_OFF as u64,
            dm + DEV_HOT_META_TOK_PAIRS_OFF as u64,
            model.ws.moe_pair_out.addr,
            model.ws.x_hc.addr,
            mlp_post,
            mlp_post_stride,
            sh_out,
            sh_post,
            sh_post_stride,
            sh_dn,
            m as i32,
            top_k as i32,
            n_grp,
            hidden,
            inter,
        )?;
        Ok(())
    }

    pub(crate) fn launch_moe_resident_hc_inject(
        &mut self,
        model: &mut LoadedModel,
        layer: usize,
        m: usize,
    ) -> Result<(), EngineError> {
        let (pack_addr, dm) = {
            let gpu = self
                .gpu
                .as_ref()
                .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?;
            (
                gpu.d_batch_routed_pack.device_addr(),
                gpu.d_dev_hot_batch_meta.device_addr(),
            )
        };
        let fuse_shared_dn = Self::can_fuse_shared_dn(model, layer, m);
        let fuse_meta = supports_fused_verify_mb(m);
        let fused_sh_gu =
            Self::launch_moe_router(model, layer, m, pack_addr, fuse_meta.then_some(dm))?;
        Self::launch_shared_expert(model, layer, m, fused_sh_gu, fuse_shared_dn)?;
        Self::launch_moe_hot_grouped_hc_inject(
            model,
            layer,
            m,
            pack_addr,
            dm,
            fuse_shared_dn,
            fuse_meta,
        )
    }

    pub(crate) fn launch_moe_hybrid(
        &mut self,
        model: &mut LoadedModel,
        layer: usize,
        m: usize,
        fuse_hc_inject: bool,
    ) -> Result<(), EngineError> {
        let hidden = model.config.hidden_size as usize;
        let lcap = model.layer_hot_caps[layer];
        let (pack_addr, dm) = {
            let gpu = self
                .gpu
                .as_ref()
                .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?;
            (
                gpu.d_batch_routed_pack.device_addr(),
                gpu.d_dev_hot_batch_meta.device_addr(),
            )
        };

        let fuse_meta = supports_fused_verify_mb(m) && lcap > 0;
        if fuse_meta && self.promo_ev_pending {
            self.promo_ev_pending = false;
            model.runtime.compute()?.barrier(None, &[&model.ev_promo])?;
        }
        let fused_sh_gu =
            Self::launch_moe_router(model, layer, m, pack_addr, fuse_meta.then_some(dm))?;
        {
            let gpu = self
                .gpu
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?;
            let list = model.runtime.compute()?;
            model.ev_route.reset()?;
            model.ws.norm.copy_d2h(
                &model.workspace_arena,
                list,
                &mut model.h_x_norm,
                0,
                m * hidden * 2,
                None,
                &[],
            )?;
            list.copy_d2h(
                &mut gpu.h_batch_routed_pack,
                &gpu.d_batch_routed_pack,
                SIZEOF_BATCH_ROUTED_PACK,
                Some(&model.ev_route),
                &[],
            )?;
        }
        let fuse_shared_dn =
            lcap > 0 && fuse_hc_inject && Self::can_fuse_shared_dn(model, layer, m);
        Self::launch_shared_expert(model, layer, m, fused_sh_gu, fuse_shared_dn)?;
        if lcap > 0 {
            if self.promo_ev_pending {
                self.promo_ev_pending = false;
                model.runtime.compute()?.barrier(None, &[&model.ev_promo])?;
            }
            model.ev_hot_moe.reset()?;
            if fuse_hc_inject {
                Self::launch_moe_hot_grouped_hc_inject(
                    model,
                    layer,
                    m,
                    pack_addr,
                    dm,
                    fuse_shared_dn,
                    fuse_meta,
                )?;
            } else {
                Self::launch_moe_hot_grouped(model, layer, m, pack_addr, dm, fuse_meta)?;
            }
            model
                .runtime
                .compute()?
                .barrier(Some(&model.ev_hot_moe), &[])?;
        }
        Ok(())
    }

    pub(crate) fn wait_and_collect_moe_routes(
        &mut self,
        model: &mut LoadedModel,
        layer: usize,
        m: usize,
        record_replay: bool,
        cold_eids: &mut [usize],
        cold_cnts: &mut [usize],
    ) -> Result<(usize, u64, u64), EngineError> {
        let (top_k, num_e) = (
            model.config.num_experts_per_tok as usize,
            model.config.num_experts as usize,
        );
        let t_rw = std::time::Instant::now();
        model
            .ev_route
            .wait_bounded_spin_us(xedeek_l0::event::ROUTE_SPIN_BUDGET_US)?;
        if record_replay {
            model.step_tracker.record_route_wait(t_rw.elapsed());
        }
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?;
        let rp = gpu.h_batch_routed_pack.as_bytes();
        let ids_all: &[i32] = bytemuck::cast_slice(&rp[..BATCH_ROUTED_WTS_OFF]);
        let wts_all: &[f32] =
            bytemuck::cast_slice(&rp[BATCH_ROUTED_WTS_OFF..BATCH_ROUTED_KEFF_OFF]);
        let keff_all: &[i32] =
            bytemuck::cast_slice(&rp[BATCH_ROUTED_KEFF_OFF..SIZEOF_BATCH_ROUTED_PACK]);
        if model.moe_scratch.cold_tok_ids.len() < cold_eids.len() * 8 {
            model
                .moe_scratch
                .cold_tok_ids
                .resize(cold_eids.len() * 8, 0);
            model.moe_scratch.cold_wts.resize(cold_eids.len() * 8, 0.0);
        }
        let mut n_cold = 0usize;
        let mut hot_seen_stack = [0u64; 8];
        let mut hot_seen_heap = if num_e > 512 {
            vec![0u64; num_e.div_ceil(64)]
        } else {
            Vec::new()
        };
        let hot_seen: &mut [u64] = if num_e > 512 {
            &mut hot_seen_heap
        } else {
            &mut hot_seen_stack
        };
        let (mut hot_unique, mut cold_visits) = (0u64, 0u64);
        for t in 0..m {
            let k_eff = (keff_all[t].max(0) as usize)
                .min(top_k)
                .min(MAX_ROUTED_EXPERTS_CAP);
            let row = t * top_k;
            if record_replay {
                let entry = &mut self.last_verify_routes[layer * MAX_VERIFY_M + t];
                entry.k_eff = k_eff as u8;
                entry.ids[..k_eff].copy_from_slice(&ids_all[row..row + k_eff]);
            } else {
                model.residency.record_prefill_token(
                    layer as u32,
                    &ids_all[row..row + k_eff],
                    top_k as u32,
                )?;
            }
            for j in 0..k_eff {
                let eid = ids_all[row + j];
                if eid >= 0 && (eid as usize) < num_e {
                    let eu = eid as usize;
                    if model.residency.slot_of(layer as u32, eid as u32)? < 0 {
                        cold_visits += 1;
                        let pos = cold_eids[..n_cold]
                            .iter()
                            .position(|&e| e == eu)
                            .unwrap_or_else(|| {
                                let idx = n_cold;
                                cold_eids[idx] = eu;
                                cold_cnts[idx] = 0;
                                n_cold += 1;
                                idx
                            });
                        let c = cold_cnts[pos];
                        if c < 8 {
                            model.moe_scratch.cold_tok_ids[pos * 8 + c] = t;
                            model.moe_scratch.cold_wts[pos * 8 + c] = wts_all[row + j];
                            cold_cnts[pos] = c + 1;
                        }
                    } else {
                        let mask = 1u64 << (eu & 63);
                        if let Some(slot) = hot_seen.get_mut(eu >> 6) {
                            if (*slot & mask) == 0 {
                                *slot |= mask;
                                hot_unique += 1;
                            }
                        }
                    }
                }
            }
        }
        Ok((n_cold, hot_unique, cold_visits))
    }

    pub(crate) fn wait_pending_promo(
        &mut self,
        model: &mut LoadedModel,
    ) -> Result<(), EngineError> {
        if self.promo_ev_pending {
            model.ev_promo.wait()?;
            self.promo_ev_pending = false;
        }
        Ok(())
    }

    pub(crate) fn read_tail_topk64(
        &self,
        tail_len: usize,
        out_vals: &mut [f32; GPU_VERIFY_TOPK],
        out_ids: &mut [i32; GPU_VERIFY_TOPK],
    ) -> Result<(), EngineError> {
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?;
        let last_row = (tail_len - 1) % MAX_VERIFY_M;
        let n_bytes = (last_row + 1) * GPU_VERIFY_TOPK * 4;
        for (dst, c) in out_vals.iter_mut().zip(
            gpu.h_verify_topk_vals.as_bytes()[..n_bytes]
                .as_chunks::<4>()
                .0[last_row * GPU_VERIFY_TOPK..]
                .iter(),
        ) {
            *dst = f32::from_le_bytes(*c);
        }
        for (dst, c) in out_ids.iter_mut().zip(
            gpu.h_verify_topk_ids.as_bytes()[..n_bytes]
                .as_chunks::<4>()
                .0[last_row * GPU_VERIFY_TOPK..]
                .iter(),
        ) {
            *dst = i32::from_le_bytes(*c);
        }
        Ok(())
    }

    pub(crate) fn copy_aux_hidden_d2h(
        &self,
        model: &mut LoadedModel,
        stage_buf: &mut PinnedHostBuffer,
        n_bytes: usize,
    ) -> Result<bool, EngineError> {
        let Some(gpu) = self.gpu.as_ref() else {
            return Ok(false);
        };
        let list = model.runtime.compute()?;
        list.copy_d2h_at(stage_buf, 0, &gpu.d_aux_hidden, 0, n_bytes, None, &[])?;
        list.synchronize()?;
        Ok(true)
    }

    pub(crate) fn restore_aux_hidden_chunk(
        &mut self,
        model: &mut LoadedModel,
        stage: &PinnedHostBuffer,
        dflash2: &mut DFlash2Runner,
        bytes: usize,
        cm: usize,
        pos: usize,
    ) -> Result<(), EngineError> {
        let gpu = self
            .gpu
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?;
        let list = model.runtime.compute()?;
        list.copy_h2d(&mut gpu.d_aux_hidden, stage, bytes, None, &[])?;
        let addr = gpu.d_aux_hidden.device_addr();
        dflash2.append_context_aux(&model.catalog, list, addr, cm, pos)?;
        list.synchronize()?;
        Ok(())
    }

    /// Waits on the staged BCS GDN snapshot covering `gdn_idx` before Layer `gdn_idx` mutates GDN state.
    pub fn wait_gdn_snapshot_for_layer(
        &mut self,
        model: &mut LoadedModel,
        gdn_idx: i32,
    ) -> Result<(), EngineError> {
        let Some(g) = self.gpu.as_ref() else {
            return Ok(());
        };
        let idx = gdn_idx.max(0) as usize;
        let stages = [true, idx >= 1, idx >= self.gdn_snap_mid_layer];
        for (s, need) in stages.into_iter().enumerate() {
            if need && self.gdn_snap_stage_pending[s] {
                self.gdn_snap_stage_pending[s] = false;
                model
                    .runtime
                    .compute()?
                    .barrier(None, &[&g.ev_gdn_snap_stages[s]])?;
            }
        }
        Ok(())
    }

    pub(crate) fn snapshot(
        &mut self,
        model: &mut LoadedModel,
        toks: &[i32],
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let m = toks.len();
        if m == 0 || m > MAX_VERIFY_M {
            return Err(EngineError::InvalidInput(format!(
                "verify_batch token count {m} out of range 1..={MAX_VERIFY_M}"
            )));
        }
        if pos_start.saturating_add(m) > model.max_ctx {
            return Err(EngineError::Runtime("verify_batch exceeded max_ctx".into()));
        }
        self.gdn_snap_stage_pending = [false; 3];
        let num_gdn = model.num_gdn_layers;
        let gdn_mode = GdnVerifyMode::select(num_gdn, m);
        self.last_verify_gdn_mode = gdn_mode;
        match gdn_mode {
            GdnVerifyMode::PingPongBatched => {
                // Out-of-place M=3..4 ping-pong: S_cur stays untouched on GPU, so only snapshot
                // the tiny conv_all ring (~2.4 MiB) and skip the 90 MiB rec_all BCS copy.
                let g = self
                    .gpu
                    .as_mut()
                    .ok_or_else(|| EngineError::Runtime("VerifyWorkspace not allocated".into()))?;
                g.ev_gdn_src_ready.reset()?;
                model
                    .runtime
                    .compute()?
                    .barrier(Some(&g.ev_gdn_src_ready), &[])?;
                let conv_lb = 4 * (model.config.gdn_qkv_dim() as usize) * 2;
                let LoadedModel {
                    state_arena,
                    gdn_conv_all,
                    runtime,
                    ..
                } = model;
                let (conv_slab, conv_off) = (
                    state_arena.slab(gdn_conv_all.alloc.slab_idx)?,
                    gdn_conv_all.alloc.offset + gdn_conv_all.inner_off,
                );
                let VerifyGpuBuffers {
                    gdn_replay,
                    ev_gdn_src_ready,
                    ev_gdn_snap_stages,
                    ..
                } = g;
                let gdn = gdn_replay
                    .as_mut()
                    .ok_or_else(|| EngineError::Runtime("GDN replay buffers unallocated".into()))?;
                let copy = runtime.copy()?;
                ev_gdn_snap_stages[0].reset()?;
                copy.copy_d2d_at(
                    &mut gdn.conv_snap,
                    0,
                    conv_slab,
                    conv_off,
                    num_gdn * conv_lb,
                    Some(&ev_gdn_snap_stages[0]),
                    &[ev_gdn_src_ready],
                )?;
                self.gdn_snap_stage_pending[0] = true;
            }
            GdnVerifyMode::Standard if num_gdn > 0 => {
                model.sync_gdn_rec_to_primary()?;
                let g = self
                    .gpu
                    .as_mut()
                    .ok_or_else(|| EngineError::Runtime("VerifyWorkspace not allocated".into()))?;
                g.ev_gdn_src_ready.reset()?;
                model
                    .runtime
                    .compute()?
                    .barrier(Some(&g.ev_gdn_src_ready), &[])?;
                let (conv_lb, rec_lb) = (
                    4 * (model.config.gdn_qkv_dim() as usize) * 2,
                    model.gdn_rec_layer_bytes,
                );
                let mid = if num_gdn > 2 {
                    (num_gdn / 4).max(2).min(num_gdn)
                } else {
                    num_gdn
                };
                self.gdn_snap_mid_layer = mid;
                let LoadedModel {
                    state_arena,
                    gdn_conv_all,
                    gdn_rec_all,
                    gdn_rec_alt,
                    runtime,
                    ..
                } = model;
                let (conv_slab, conv_off) = (
                    state_arena.slab(gdn_conv_all.alloc.slab_idx)?,
                    gdn_conv_all.alloc.offset + gdn_conv_all.inner_off,
                );
                let (rec_slab, rec_off) = (
                    state_arena.slab(gdn_rec_all.alloc.slab_idx)?,
                    gdn_rec_all.alloc.offset + gdn_rec_all.inner_off,
                );
                let rec_snap = gdn_rec_alt.as_mut().ok_or_else(|| {
                    EngineError::Runtime("GDN ping-pong buffer unallocated".into())
                })?;
                let VerifyGpuBuffers {
                    gdn_replay,
                    ev_gdn_src_ready,
                    ev_gdn_snap_stages,
                    ..
                } = g;
                let gdn = gdn_replay
                    .as_mut()
                    .ok_or_else(|| EngineError::Runtime("GDN replay buffers unallocated".into()))?;
                let copy = runtime.copy()?;
                ev_gdn_snap_stages[0].reset()?;
                copy.copy_d2d_at(
                    &mut gdn.conv_snap,
                    0,
                    conv_slab,
                    conv_off,
                    num_gdn * conv_lb,
                    None,
                    &[ev_gdn_src_ready],
                )?;
                copy.copy_d2d_at(
                    rec_snap,
                    0,
                    rec_slab,
                    rec_off,
                    rec_lb,
                    Some(&ev_gdn_snap_stages[0]),
                    &[],
                )?;
                self.gdn_snap_stage_pending[0] = true;
                for (s, (start_l, end_l)) in [(1usize, (1usize, mid)), (2usize, (mid, num_gdn))] {
                    if end_l > start_l {
                        ev_gdn_snap_stages[s].reset()?;
                        copy.copy_d2d_at(
                            rec_snap,
                            start_l * rec_lb,
                            rec_slab,
                            rec_off + start_l * rec_lb,
                            (end_l - start_l) * rec_lb,
                            Some(&ev_gdn_snap_stages[s]),
                            &[],
                        )?;
                        self.gdn_snap_stage_pending[s] = true;
                    }
                }
            }
            // Zero-copy M=2 GDN ping-pong (0 bytes copied) or models without GDN layers.
            GdnVerifyMode::PingPongM2 | GdnVerifyMode::Standard => {
                if self.gpu.is_none() {
                    return Err(EngineError::Runtime("VerifyWorkspace not allocated".into()));
                }
            }
        }

        self.tok_hist_snap = model.tok_hist;
        let list = model.runtime.compute()?;
        if let (Some(rp), Some(ps)) = (
            model.ple.real_state(),
            self.gpu
                .as_mut()
                .and_then(|x| x.d_ple_conv_hist_snap.as_mut()),
        ) {
            let bytes = 10 * 4 * (model.config.hidden_size as usize) * 4;
            let slab = model.state_arena.slab(rp.conv_hist.alloc.slab_idx)?;
            list.copy_d2d_at(
                ps,
                0,
                slab,
                rp.conv_hist.alloc.offset + rp.conv_hist.inner_off,
                bytes,
                None,
                &[],
            )?;
        }
        let vmax = model.config.vocab_size.saturating_sub(1) as i32;
        for (t, &tok) in toks.iter().enumerate() {
            self.last_verify_tokens[t] = tok.clamp(0, vmax);
        }
        self.last_verify_pos_start = pos_start;
        self.last_verify_m = m;
        self.qsa_first_blk = 0;
        self.qsa_num_blks = 0;
        self.qsa_replayed = false;
        self.last_verify_straddled_migration = false;
        self.last_verify_routes_pending = true;

        if model.config.qsa_compress > 0 {
            if let Some(ks) = self.gpu.as_mut().and_then(|x| x.d_qsa_k_idx_snap.as_mut()) {
                let comp = model.config.qsa_compress as usize;
                let (fb, lb) = (pos_start / comp, (pos_start + m - 1) / comp);
                let nb = lb - fb + 1;
                (self.qsa_first_blk, self.qsa_num_blks) = (fb, nb);
                let hd = model.config.qsa_indexer_head_dim as usize;
                let (ss, cb) = (MAX_VERIFY_M * hd * 4, nb * hd * 4);
                for dl in model.layers.iter() {
                    if dl.is_gdn || dl.qsa_k_idx_cache.addr == 0 {
                        continue;
                    }
                    let src = dl.qsa_k_idx_cache.offset_bytes(fb * hd * 4);
                    let slab = model.state_arena.slab(src.alloc.slab_idx)?;
                    list.copy_d2d_at(
                        ks,
                        (dl.qsa_idx as usize) * ss,
                        slab,
                        src.alloc.offset + src.inner_off,
                        cb,
                        None,
                        &[],
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn record_committed_routes(
        &mut self,
        model: &mut LoadedModel,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        if !self.last_verify_routes_pending {
            return Ok(());
        }
        self.last_verify_routes_pending = false;
        if n_valid == 0 {
            return Ok(());
        }
        let (num_e, top_k) = (
            model.config.num_experts as usize,
            model.config.num_experts_per_tok as usize,
        );
        let mut rr = Vec::with_capacity(n_valid * top_k);
        for l in 0..model.layers.len() {
            rr.clear();
            for t in 0..n_valid {
                let e = &self.last_verify_routes[l * MAX_VERIFY_M + t];
                rr.extend(
                    e.ids[..e.k_eff as usize]
                        .iter()
                        .copied()
                        .filter(|&id| id >= 0 && (id as usize) < num_e),
                );
            }
            if !rr.is_empty() {
                model
                    .residency
                    .record_decode_round(l as u32, &rr, n_valid, top_k)?;
            }
        }
        if model.enable_eplb {
            let step_id = self.eplb_step_id;
            self.eplb_step_id = self.eplb_step_id.wrapping_add(1);
            let round_swap_budget = model
                .residency
                .adaptive_round_swap_budget(MAX_GLOBAL_EPLB_SWAPS_PER_ROUND);
            let swaps = select_round_robin_eplb_swaps(
                &mut model.residency,
                &model.layer_hot_caps,
                num_e,
                step_id,
                &mut self.eplb_layer_cursor,
                round_swap_budget,
            )?;
            for dec in &swaps {
                execute_expert_swap(model, dec, false, &mut self.promo_ev_pending)?;
            }
        }
        Ok(())
    }

    pub(crate) fn restore_states(
        &mut self,
        model: &mut LoadedModel,
        n_valid: usize,
        skip_gdn: bool,
    ) -> Result<(), EngineError> {
        if !skip_gdn && model.num_gdn_layers > 0 {
            self.wait_gdn_snapshot_for_layer(
                model,
                (model.num_gdn_layers as i32).saturating_sub(1),
            )?;
        }
        let g = self
            .gpu
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?;
        let (pos_start, eps) = (self.last_verify_pos_start, model.config.rms_norm_eps);
        let list = model.runtime.compute()?;
        if !skip_gdn {
            if let (Some(gdn), Some(rec_snap)) = (
                g.gdn_replay.as_ref().filter(|_| model.num_gdn_layers > 0),
                model.gdn_rec_alt.as_ref(),
            ) {
                gdn_restore_and_replay_36l(
                    &model.catalog,
                    list,
                    gdn.conv_snap.device_addr(),
                    rec_snap.device_addr(),
                    model.gdn_conv_all.addr,
                    model.gdn_rec_all.addr,
                    gdn.replay_qkv.device_addr(),
                    gdn.replay_a.device_addr(),
                    gdn.replay_b.device_addr(),
                    gdn.replay_ptrs.device_addr(),
                    model.num_gdn_layers as i32,
                    n_valid as i32,
                    MAX_VERIFY_M as i32,
                    pos_start as i32,
                    model.config.gdn_num_k_heads as i32,
                    model.config.gdn_num_v_heads as i32,
                    eps,
                )?;
            }
        }
        if self.qsa_num_blks > 0 {
            if let Some(ks) = g.d_qsa_k_idx_snap.as_ref() {
                let hd = model.config.qsa_indexer_head_dim as usize;
                let (ss, cb) = (MAX_VERIFY_M * hd * 4, self.qsa_num_blks * hd * 4);
                let qkd = ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim)
                    as usize;
                for dl in model.layers.iter() {
                    if dl.is_gdn || dl.qsa_k_idx_cache.addr == 0 {
                        continue;
                    }
                    let qi = dl.qsa_idx as usize;
                    let dst = dl.qsa_k_idx_cache.offset_bytes(self.qsa_first_blk * hd * 4);
                    let slab = model.state_arena.slab_mut(dst.alloc.slab_idx)?;
                    list.copy_d2d_at(
                        slab,
                        dst.alloc.offset + dst.inner_off,
                        ks,
                        qi * ss,
                        cb,
                        None,
                        &[],
                    )?;
                    if n_valid > 0 && self.qsa_replayed {
                        if let Some(rqk) = g.d_qsa_replay_qk.as_ref() {
                            qsa_indexer_prep_qk(
                                &model.catalog,
                                list,
                                rqk.device_addr() + (qi * MAX_VERIFY_M * qkd * 2) as u64,
                                dl.idx_q_norm.opt_addr(),
                                dl.idx_k_norm.opt_addr(),
                                None,
                                dl.qsa_k_idx_cache.opt_addr(),
                                n_valid as i32,
                                pos_start as i32,
                                None,
                                model.config.qsa_compress as i32,
                                eps,
                            )?;
                        }
                    }
                }
            }
        }
        model.tok_hist = self.tok_hist_snap;
        for &tok in self.last_verify_tokens.iter().take(n_valid) {
            model.tok_hist = [model.tok_hist[1], tok];
        }
        if let (Some(rp), Some(ps)) = (model.ple.real_state(), g.d_ple_conv_hist_snap.as_ref()) {
            let sb = 4 * (model.config.hidden_size as usize) * 4;
            for t in n_valid..self.last_verify_m {
                let slot = (pos_start + t) % 10;
                let dst = rp.conv_hist.offset_bytes(slot * sb);
                let slab = model.state_arena.slab_mut(dst.alloc.slab_idx)?;
                list.copy_d2d_at(
                    slab,
                    dst.alloc.offset + dst.inner_off,
                    ps,
                    slot * sb,
                    sb,
                    None,
                    &[],
                )?;
            }
        }
        let valid_end = pos_start + n_valid;
        if self.last_verify_straddled_migration {
            self.last_verify_straddled_migration = false;
            if valid_end <= model.qsa_vram_cap_tokens {
                crate::flash_next::sparse_qsa::restore_vram_kv_prefix_from_host(model, valid_end)?;
            } else if let Some(hsk) = model.host_sparse_kv.as_mut().filter(|h| h.migrated) {
                for sc in &mut hsk.slot_caches {
                    sc.invalidate_from(valid_end as i32);
                }
                if let Some(ref mut pool) = hsk.cold_pool {
                    pool.invalidate_from_pos(valid_end);
                }
            }
        } else if let Some(hsk) = model.host_sparse_kv.as_mut().filter(|h| h.migrated) {
            for sc in &mut hsk.slot_caches {
                sc.invalidate_from(valid_end as i32);
            }
            if let Some(ref mut pool) = hsk.cold_pool {
                pool.invalidate_from_pos(valid_end);
            }
        }
        model.kv_alloc.truncate_to_tokens(valid_end);
        self.last_verify_m = n_valid;
        Ok(())
    }
}

pub(crate) const MAX_GLOBAL_EPLB_SWAPS_PER_ROUND: u32 = 2;

/// Selects up to `max_swaps_per_round` EPLB swaps globally across layers using a round-robin cursor
/// and `ExpertResidencyTracker::step_swaps_scheduled` / `record_step_swap`.
pub(crate) fn select_round_robin_eplb_swaps(
    residency: &mut ExpertResidencyTracker,
    layer_hot_caps: &[u32],
    num_experts: usize,
    step_id: u64,
    layer_cursor: &mut usize,
    max_swaps_per_round: u32,
) -> Result<Vec<SwapDecision>, EngineError> {
    let n_layers = layer_hot_caps.len();
    let mut selected = Vec::new();
    if n_layers == 0 || max_swaps_per_round == 0 {
        return Ok(selected);
    }
    let start = *layer_cursor % n_layers;
    let mut decisions = Vec::new();
    for offset in 0..n_layers {
        let scheduled = residency.step_swaps_scheduled(step_id);
        if scheduled >= max_swaps_per_round {
            break;
        }
        let l = (start + offset) % n_layers;
        *layer_cursor = (l + 1) % n_layers;
        let lcap = layer_hot_caps[l] as usize;
        if lcap == 0 || lcap >= num_experts {
            continue;
        }
        residency.plan_rebalance(l as u32, &mut decisions)?;
        if decisions.is_empty() {
            continue;
        }
        let budget = (max_swaps_per_round - scheduled) as usize;
        let take = decisions.len().min(budget);
        if take > 0 {
            selected.extend_from_slice(&decisions[..take]);
            residency.record_step_swap(step_id, take as u32);
        }
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::ExpertResidencyConfig;

    #[test]
    fn round_robin_eplb_enforces_global_per_round_swap_cap() {
        let mut tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 8,
            num_experts: 8,
            hot_capacity: 2,
            halve_interval: 384,
            rebalance_interval: 6,
            cooldown_steps: 0,
            max_swaps_per_rebalance: 2,
            hysteresis_ratio: 1.5,
            min_freq_margin: 5,
            ..Default::default()
        })
        .unwrap();
        for l in 0..8 {
            tracker
                .init_hot_order(l, &[0, 1, 2, 3, 4, 5, 6, 7])
                .unwrap();
        }
        for _ in 0..24 {
            for l in 0..8 {
                tracker.record_decode_round(l, &[6, 7], 1, 2).unwrap();
            }
        }
        let caps = [2u32; 8];
        let mut cursor = 0usize;
        let mut visited_layers = Vec::new();
        for step_id in 0..4u64 {
            let swaps = select_round_robin_eplb_swaps(
                &mut tracker,
                &caps,
                8,
                step_id,
                &mut cursor,
                MAX_GLOBAL_EPLB_SWAPS_PER_ROUND,
            )
            .unwrap();
            assert!(swaps.len() <= MAX_GLOBAL_EPLB_SWAPS_PER_ROUND as usize);
            assert_eq!(swaps.len(), 2);
            assert_eq!(tracker.step_swaps_scheduled(step_id), 2);
            for sw in swaps {
                visited_layers.push(sw.layer_idx);
                tracker.commit_swap(&sw, false).unwrap();
            }
        }
        assert_eq!(visited_layers, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn aux_capture_plan_maps_each_layer_to_next_layer_hc_input_mix_and_handles_final_layer() {
        let plan = AuxCapturePlan::build(&[1, 9, 17, 25, 33], 40).expect("valid 40L DFlash2 plan");
        assert_eq!(plan.num_aux(), 5);
        assert_eq!(plan.slot_for_layer_input(0), None);
        assert_eq!(plan.slot_for_layer_input(1), None);
        assert_eq!(plan.slot_for_layer_input(2), Some(0));
        assert_eq!(plan.slot_for_layer_input(10), Some(1));
        assert_eq!(plan.slot_for_layer_input(18), Some(2));
        assert_eq!(plan.slot_for_layer_input(26), Some(3));
        assert_eq!(plan.slot_for_layer_input(34), Some(4));
        assert_eq!(plan.slot_for_final_mixer(), None);

        // Final-layer boundary (`lid == n_layers - 1`) routes to `final_dhc` / final mixer.
        let boundary = AuxCapturePlan::build(&[0, 39], 40).expect("valid boundary plan");
        assert_eq!(boundary.num_aux(), 2);
        assert_eq!(boundary.slot_for_layer_input(1), Some(0));
        assert_eq!(boundary.slot_for_layer_input(39), None);
        assert_eq!(boundary.slot_for_final_mixer(), Some(1));

        // Out-of-range layer ID is rejected.
        assert!(AuxCapturePlan::build(&[40], 40).is_err());
    }

    #[test]
    fn gdn_verify_mode_and_fused_verify_m_gates_cover_m1_through_m5() {
        assert_eq!(GdnVerifyMode::select(0, 2), GdnVerifyMode::Standard);
        assert_eq!(GdnVerifyMode::select(30, 1), GdnVerifyMode::Standard);
        assert_eq!(GdnVerifyMode::select(30, 2), GdnVerifyMode::PingPongM2);
        assert_eq!(GdnVerifyMode::select(30, 3), GdnVerifyMode::PingPongBatched);
        assert_eq!(GdnVerifyMode::select(30, 4), GdnVerifyMode::PingPongBatched);
        assert_eq!(GdnVerifyMode::select(30, 5), GdnVerifyMode::Standard);

        assert!(!supports_fused_verify_mb(1));
        assert!(supports_fused_verify_mb(2));
        assert!(supports_fused_verify_mb(3));
        assert!(supports_fused_verify_mb(4));
        assert!(!supports_fused_verify_mb(5));

        assert!(!supports_fused_verify_m1_4(0));
        assert!(supports_fused_verify_m1_4(1));
        assert!(supports_fused_verify_m1_4(2));
        assert!(supports_fused_verify_m1_4(3));
        assert!(supports_fused_verify_m1_4(4));
        assert!(!supports_fused_verify_m1_4(5));
    }
}
