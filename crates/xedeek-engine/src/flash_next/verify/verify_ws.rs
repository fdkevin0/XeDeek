//! Standalone lazy `VerifyWorkspace` (`0 B` VRAM when unused) for `M=1..8`
//! speculative verification, device-side hot MoE batch grouping, and GDN/QSA/PLE rollback.

use crate::policy::{eplb::EplbRounds, SwapDecision};
use xedeek_l0::{
    DeviceBuffer, Event, EventPool, GdnKernels, GdnRestoreReplay36lArgs, PinnedHostBuffer,
};

use crate::causal_target::capture_aux_slice;
use crate::dflash2::runner::DFlash2Runner;
use crate::flash_next::decode::moe::{run_single_moe_step, SingleMoeRoutes};
use crate::flash_next::decode::run_target_moe;
use crate::flash_next::kernels::qsa_indexer_prep_qk;
use crate::flash_next::loader::experts::{execute_expert_swap, ExpertSwapMode};
use crate::flash_next::model_types::{BatchDecodeScratch, LayerDeviceWeights, LoadedModel};
pub use crate::flash_next::moe_packs::GPU_VERIFY_TOPK;
pub(crate) use crate::flash_next::moe_packs::{
    VerifyRouteEntry, DEV_HOT_META_GROUP_CNT_OFF, DEV_HOT_META_GROUP_PAIRS_OFF,
    DEV_HOT_META_GROUP_SLOTS_OFF, DEV_HOT_META_GROUP_TOKS_OFF, DEV_HOT_META_GROUP_WTS_OFF,
    DEV_HOT_META_SIZE_BYTES, DEV_HOT_META_TOK_CNT_OFF, DEV_HOT_META_TOK_PAIRS_OFF,
};
use crate::flash_next::prep::budget::{MAX_FUSED_VERIFY_M, MAX_VERIFY_M};
use crate::flash_next::runtime_ops::ensure_kv_backing_for_range;
use crate::flash_next::runtime_ple_lm::{run_target_lm_head, TargetReadout};
use crate::EngineError;

struct GdnReplayBuffers {
    conv_snap: DeviceBuffer,
    replay_qkv: DeviceBuffer,
    replay_a: DeviceBuffer,
    replay_b: DeviceBuffer,
    replay_ptrs: DeviceBuffer,
}

struct VerifyGpuBuffers {
    d_aux_hidden: DeviceBuffer,
    gdn_replay: Option<GdnReplayBuffers>,
    d_qsa_k_idx_snap: Option<DeviceBuffer>,
    d_qsa_replay_qk: Option<DeviceBuffer>,
    d_ple_conv_hist_snap: Option<DeviceBuffer>,
    batch_moe: BatchDecodeScratch,
    ev_gdn_src_ready: Event,
    ev_gdn_snap_stages: [Event; 3],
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

/// Returns whether `m` is eligible for `M=1..4` fused verify epilogues (`attn_hc`, `ab_conv1d`, `shared_gu`, `shared_dn`).
#[must_use]
pub(crate) const fn supports_fused_verify_m1_4(m: usize) -> bool {
    m >= 1 && m <= MAX_FUSED_VERIFY_M
}

#[derive(Default)]
struct VerifyQsaSnap {
    first_blk: usize,
    num_blks: usize,
    replayed: bool,
    straddled_migration: bool,
}

impl VerifyQsaSnap {
    const fn new() -> Self {
        Self {
            first_blk: 0,
            num_blks: 0,
            replayed: false,
            straddled_migration: false,
        }
    }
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
    qsa_snap: VerifyQsaSnap,
    last_verify_routes: Vec<VerifyRouteEntry>,
    last_verify_routes_pending: bool,
    gdn_snap_stage_pending: [bool; 3],
    gdn_snap_mid_layer: usize,
    promo_ev_pending: bool,
    last_verify_gdn_mode: GdnVerifyMode,
    eplb_rounds: EplbRounds,
    planned_swaps: Vec<SwapDecision>,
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
            qsa_snap: VerifyQsaSnap::new(),
            last_verify_routes: Vec::new(),
            last_verify_routes_pending: false,
            gdn_snap_stage_pending: [false; 3],
            gdn_snap_mid_layer: 0,
            promo_ev_pending: false,
            last_verify_gdn_mode: GdnVerifyMode::Standard,
            eplb_rounds: EplbRounds::new(),
            planned_swaps: Vec::new(),
        }
    }

    fn gpu(&self) -> Result<&VerifyGpuBuffers, EngineError> {
        self.gpu
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))
    }

    fn gpu_mut(&mut self) -> Result<&mut VerifyGpuBuffers, EngineError> {
        self.gpu
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))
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
        let hidden = cfg.hidden_size as usize;
        let alloc = |n| DeviceBuffer::alloc_aligned(&ctx, n);
        let d_aux_hidden = alloc((MAX_VERIFY_M * aux_layer_ids.len().max(1) * hidden * 2).max(64))?;

        let num_gdn = model.num_gdn_layers;
        let gdn_replay = if num_gdn > 0 {
            let (gdn_qkv, gdn_vh) = (cfg.gdn_qkv_dim() as usize, cfg.gdn_num_v_heads as usize);
            let conv_snap = alloc(num_gdn * 4 * gdn_qkv * 2)?;
            let replay_qkv = alloc(num_gdn * MAX_VERIFY_M * gdn_qkv * 2)?;
            let replay_a = alloc(num_gdn * MAX_VERIFY_M * gdn_vh * 2)?;
            let replay_b = alloc(num_gdn * MAX_VERIFY_M * gdn_vh * 2)?;
            let mut ptr_bytes = Vec::with_capacity(num_gdn * 24);
            for gdn in model.layers.iter().filter_map(LayerDeviceWeights::gdn) {
                ptr_bytes.extend_from_slice(&gdn.conv_w.addr.to_le_bytes());
                ptr_bytes.extend_from_slice(&gdn.a_log.addr.to_le_bytes());
                ptr_bytes.extend_from_slice(&gdn.dt_bias.addr.to_le_bytes());
            }
            let mut replay_ptrs = alloc(ptr_bytes.len())?;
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
                    Some(alloc(n_qsa * MAX_VERIFY_M * hd * 4)?),
                    Some(alloc(n_qsa * MAX_VERIFY_M * qk_dim * 2)?),
                )
            } else {
                (None, None)
            };

        let d_ple_conv_hist_snap = model
            .ple
            .is_real()
            .then(|| alloc(10 * 4 * hidden * 4))
            .transpose()?;
        let snap_pool = EventPool::new(&ctx, 4)?;
        let ev_gdn_src_ready = snap_pool.create_event()?;
        let ev_gdn_snap_stages = [
            snap_pool.create_event()?,
            snap_pool.create_event()?,
            snap_pool.create_event()?,
        ];

        let topk_bytes = MAX_VERIFY_M * GPU_VERIFY_TOPK * 4;
        self.last_verify_routes
            .resize(n_layers * MAX_VERIFY_M, VerifyRouteEntry::default());
        self.gpu = Some(VerifyGpuBuffers {
            d_aux_hidden,
            gdn_replay,
            d_qsa_k_idx_snap,
            d_qsa_replay_qk,
            d_ple_conv_hist_snap,
            batch_moe: BatchDecodeScratch::alloc(&ctx, topk_bytes)?,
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

    fn replay_gdn_layers(
        &self,
        model: &mut LoadedModel,
        rec_src: u64,
        rec_dst: u64,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        let Some(gdn) = self.gpu()?.gdn_replay.as_ref() else {
            return Ok(());
        };
        let list = model.runtime.compute()?;
        GdnKernels::new(&model.catalog).gdn_restore_and_replay_36l(
            list,
            &GdnRestoreReplay36lArgs {
                conv_snap: gdn.conv_snap.device_addr(),
                rec_snap: rec_src,
                conv_base: model.gdn_conv_all.addr,
                rec_base: rec_dst,
                replay_qkv: gdn.replay_qkv.device_addr(),
                replay_a: gdn.replay_a.device_addr(),
                replay_b: gdn.replay_b.device_addr(),
                d_layer_weights: gdn.replay_ptrs.device_addr(),
                num_layers: model.num_gdn_layers as i32,
                n_valid: n_valid as i32,
                replay_max_m: MAX_VERIFY_M as i32,
                pos_start: self.last_verify_pos_start as i32,
                num_k_heads: model.config.gdn_num_k_heads as i32,
                num_v_heads: model.config.gdn_num_v_heads as i32,
                eps: model.config.rms_norm_eps,
            },
            None,
            &[],
        )?;
        Ok(())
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
        let gdn_mode = self.last_verify_gdn_mode;
        if gdn_mode == GdnVerifyMode::PingPongM2 && n_valid == 0 {
            return Err(EngineError::Runtime(
                "commit_verify(n_valid=0) unsupported in M=2 GDN ping-pong mode".into(),
            ));
        }
        self.record_committed_routes(model, n_valid)?;
        self.last_verify_gdn_mode = GdnVerifyMode::Standard;
        match gdn_mode {
            GdnVerifyMode::PingPongM2 => {
                if n_valid == self.last_verify_m {
                    model.gdn_rec_swapped = !model.gdn_rec_swapped;
                    self.qsa_snap.straddled_migration = false;
                    return Ok(());
                }
                // n_valid == 1: S_cur already holds exact S_1 and conv_state ring slots are intact.
                self.restore_states(model, n_valid, true)
            }
            GdnVerifyMode::PingPongBatched => {
                if n_valid == self.last_verify_m {
                    model.gdn_rec_swapped = !model.gdn_rec_swapped;
                    self.qsa_snap.straddled_migration = false;
                    return Ok(());
                }
                if model.num_gdn_layers > 0 {
                    self.wait_gdn_snapshot_for_layer(model, 0)?;
                    let (s_cur_base, s_spec_base) = model.gdn_rec_pingpong_addrs(0)?;
                    if n_valid == 0 {
                        let conv_bytes =
                            model.num_gdn_layers * 4 * (model.config.gdn_qkv_dim() as usize) * 2;
                        if let Some(gdn) = self.gpu()?.gdn_replay.as_ref() {
                            let list = model.runtime.compute()?;
                            model.gdn_conv_all.copy_d2d_from_buf(
                                &mut model.state_arena,
                                list,
                                &gdn.conv_snap,
                                0,
                                conv_bytes,
                                None,
                                &[],
                            )?;
                        }
                    } else if self.gpu()?.gdn_replay.is_some() {
                        self.replay_gdn_layers(model, s_cur_base, s_spec_base, n_valid)?;
                        model.gdn_rec_swapped = !model.gdn_rec_swapped;
                    }
                }
                self.restore_states(model, n_valid, true)
            }
            GdnVerifyMode::Standard => {
                if n_valid == self.last_verify_m {
                    self.qsa_snap.straddled_migration = false;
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
            self.qsa_snap.straddled_migration = true;
        }
        Ok(if straddles_sparse_cap {
            model.qsa_vram_cap_tokens - pos_start
        } else {
            0
        })
    }

    #[must_use]
    pub(crate) fn aux_slot_for_layer_input(&self, layer: usize) -> Option<i32> {
        self.aux_plan.slot_for_layer_input(layer)
    }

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
        row: usize,
    ) -> Result<(), EngineError> {
        let list = model.runtime.compute()?;
        capture_aux_slice(
            &model.catalog,
            list,
            mixed_addr,
            self.d_aux_hidden_addr()
                + (row * model.config.hidden_size as usize * self.aux_plan.num_aux() as usize * 2)
                    as u64,
            m_i32,
            model.config.hidden_size as i32,
            self.aux_plan.num_aux(),
            slot,
        )?;
        Ok(())
    }

    pub(crate) fn gdn_replay_addrs(
        &self,
        model: &LoadedModel,
        gdn_idx: usize,
        replay_row: Option<usize>,
    ) -> Result<(u64, u64, u64), EngineError> {
        let gpu = self.gpu()?;
        let Some(row) = replay_row else {
            return Ok((
                model.ws.gdn_qkv.addr,
                model.ws.gdn_a.addr,
                model.ws.gdn_b.addr,
            ));
        };
        let (gdn_qkv, gdn_vh) = (
            model.config.gdn_qkv_dim() as usize,
            model.config.gdn_num_v_heads as usize,
        );
        let gdn = gpu
            .gdn_replay
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("GDN replay buffers unallocated".into()))?;
        let base = gdn_idx * MAX_VERIFY_M + row;
        Ok((
            gdn.replay_qkv.device_addr() + (base * gdn_qkv * 2) as u64,
            gdn.replay_a.device_addr() + (base * gdn_vh * 2) as u64,
            gdn.replay_b.device_addr() + (base * gdn_vh * 2) as u64,
        ))
    }

    pub(crate) fn qsa_idx_qk_dst(
        &mut self,
        model: &LoadedModel,
        qsa_idx: usize,
        has_idx: bool,
        replay_row: Option<usize>,
    ) -> Result<u64, EngineError> {
        let rqk_addr = has_idx
            .then_some(self.gpu()?.d_qsa_replay_qk.as_ref())
            .flatten()
            .map(DeviceBuffer::device_addr);
        let idx_qk_dim =
            ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim) as usize;
        Ok(match rqk_addr.zip(replay_row) {
            Some((base, row)) => {
                self.qsa_snap.replayed = true;
                base + ((qsa_idx * MAX_VERIFY_M + row) * idx_qk_dim * 2) as u64
            }
            None => model.ws.qsa_idx_qk_f16.addr,
        })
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
        let gpu = self.gpu_mut()?;
        run_target_lm_head(model, m as i32, TargetReadout::TopK64)?;
        let list = model.runtime.compute()?;
        let n_bytes = m * GPU_VERIFY_TOPK * 4;
        if out_topk_vals.is_some() {
            model.ws.argmax_vals.copy_d2h(
                &model.workspace_arena,
                list,
                &mut gpu.batch_moe.h_topk_vals,
                0,
                n_bytes,
                None,
                &[],
            )?;
        }
        model.ws.argmax_idxs.copy_d2h(
            &model.workspace_arena,
            list,
            &mut gpu.batch_moe.h_topk_ids,
            0,
            n_bytes,
            None,
            &[],
        )?;
        list.synchronize()?;
        if record_replay {
            model.step_tracker.record_lm_head(t_lm.elapsed());
        }
        gpu.batch_moe
            .copy_topk64_slices(m, out_topk_vals, out_topk_ids);
        Ok(())
    }

    /// Computes the same target argmax as single-token decode for every verified row.
    pub(crate) fn compute_lm_head_argmax(
        &mut self,
        model: &mut LoadedModel,
        m: usize,
        record_replay: bool,
        t_lm: std::time::Instant,
        out_argmax_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let gpu = self.gpu_mut()?;
        run_target_lm_head(model, m as i32, TargetReadout::Argmax)?;
        let list = model.runtime.compute()?;
        let n_bytes = m * 4;
        model.ws.out_token.copy_d2h(
            &model.workspace_arena,
            list,
            &mut gpu.batch_moe.h_topk_ids,
            0,
            n_bytes,
            None,
            &[],
        )?;
        list.synchronize()?;
        if record_replay {
            model.step_tracker.record_lm_head(t_lm.elapsed());
        }
        out_argmax_ids[..m].copy_from_slice(bytemuck::cast_slice(
            &gpu.batch_moe.h_topk_ids.as_bytes()[..n_bytes],
        ));
        Ok(())
    }

    pub(crate) fn run_moe_verify_batch(
        &mut self,
        model: &mut LoadedModel,
        layer: usize,
        m: usize,
        replay_row: Option<usize>,
    ) -> Result<(), EngineError> {
        let gpu = self
            .gpu
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?;
        // The grouped down projection rounds intermediate results differently at M=1.
        if m == 1 {
            // Order slot reads after the previous round's copy-queue promotion.
            if self.promo_ev_pending {
                model.runtime.compute()?.barrier(None, &[&model.ev_promo])?;
                self.promo_ev_pending = false;
            }
            let routes = if let Some(row) = replay_row {
                SingleMoeRoutes::Verify(&mut self.last_verify_routes[layer * MAX_VERIFY_M + row])
            } else {
                SingleMoeRoutes::Prefill
            };
            return run_single_moe_step(model, layer, routes);
        }
        let routes = replay_row.map(|row| {
            let start = layer * MAX_VERIFY_M + row;
            &mut self.last_verify_routes[start..start + m]
        });
        run_target_moe(
            model,
            &mut gpu.batch_moe,
            layer,
            m,
            &mut self.promo_ev_pending,
            routes,
        )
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
        let gpu = self.gpu()?;
        let last_row = (tail_len - 1) % MAX_VERIFY_M;
        let start = last_row * GPU_VERIFY_TOPK * 4;
        let end = start + GPU_VERIFY_TOPK * 4;
        out_vals.copy_from_slice(bytemuck::cast_slice(
            &gpu.batch_moe.h_topk_vals.as_bytes()[start..end],
        ));
        out_ids.copy_from_slice(bytemuck::cast_slice(
            &gpu.batch_moe.h_topk_ids.as_bytes()[start..end],
        ));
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
        let gpu = self.gpu_mut()?;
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
        gdn_idx: usize,
    ) -> Result<(), EngineError> {
        let Some(g) = self.gpu.as_ref() else {
            return Ok(());
        };
        let stages = [true, gdn_idx >= 1, gdn_idx >= self.gdn_snap_mid_layer];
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

    fn copy_gdn_rec_snapshot_stages(
        copy: &mut xedeek_l0::ImmediateList,
        rec_snap: &mut DeviceBuffer,
        (rec_slab, rec_off): (&DeviceBuffer, usize),
        (rec_lb, mid, num_gdn): (usize, usize, usize),
        ev_stages: &[Event; 3],
        pending: &mut [bool; 3],
    ) -> Result<(), EngineError> {
        copy.copy_d2d_at(
            rec_snap,
            0,
            rec_slab,
            rec_off,
            rec_lb,
            Some(&ev_stages[0]),
            &[],
        )?;
        for (s, (start_l, end_l)) in [(1usize, (1usize, mid)), (2usize, (mid, num_gdn))] {
            if end_l > start_l {
                ev_stages[s].reset()?;
                copy.copy_d2d_at(
                    rec_snap,
                    start_l * rec_lb,
                    rec_slab,
                    rec_off + start_l * rec_lb,
                    (end_l - start_l) * rec_lb,
                    Some(&ev_stages[s]),
                    &[],
                )?;
                pending[s] = true;
            }
        }
        Ok(())
    }

    fn snapshot_gdn_state(
        &mut self,
        model: &mut LoadedModel,
        gdn_mode: GdnVerifyMode,
    ) -> Result<(), EngineError> {
        let num_gdn = model.num_gdn_layers;
        if !matches!(
            gdn_mode,
            GdnVerifyMode::PingPongBatched | GdnVerifyMode::Standard
        ) || num_gdn == 0
        {
            return Ok(());
        }
        let full_rec_snap = gdn_mode == GdnVerifyMode::Standard;
        if full_rec_snap {
            model.sync_gdn_rec_to_primary()?;
        }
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
        let mut pending = [true, false, false];
        let g = self.gpu_mut()?;
        g.ev_gdn_src_ready.reset()?;
        model
            .runtime
            .compute()?
            .barrier(Some(&g.ev_gdn_src_ready), &[])?;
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
            (!full_rec_snap).then_some(&ev_gdn_snap_stages[0]),
            &[ev_gdn_src_ready],
        )?;
        if full_rec_snap {
            let (rec_slab, rec_off) = (
                state_arena.slab(gdn_rec_all.alloc.slab_idx)?,
                gdn_rec_all.alloc.offset + gdn_rec_all.inner_off,
            );
            let rec_snap = gdn_rec_alt
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("GDN ping-pong buffer unallocated".into()))?;
            Self::copy_gdn_rec_snapshot_stages(
                copy,
                rec_snap,
                (rec_slab, rec_off),
                (rec_lb, mid, num_gdn),
                ev_gdn_snap_stages,
                &mut pending,
            )?;
        }
        self.gdn_snap_stage_pending = pending;
        Ok(())
    }

    fn snapshot_qsa_k_idx(
        &mut self,
        model: &mut LoadedModel,
        pos_start: usize,
        m: usize,
    ) -> Result<(), EngineError> {
        if model.config.qsa_compress == 0 {
            return Ok(());
        }
        let Some(ks) = self.gpu.as_mut().and_then(|x| x.d_qsa_k_idx_snap.as_mut()) else {
            return Ok(());
        };
        let comp = model.config.qsa_compress as usize;
        let (fb, lb) = (pos_start / comp, (pos_start + m - 1) / comp);
        let nb = lb - fb + 1;
        (self.qsa_snap.first_blk, self.qsa_snap.num_blks) = (fb, nb);
        let hd = model.config.qsa_indexer_head_dim as usize;
        let (ss, cb) = (MAX_VERIFY_M * hd * 4, nb * hd * 4);
        let list = model.runtime.compute()?;
        for qsa in model
            .layers
            .iter()
            .filter_map(LayerDeviceWeights::qsa)
            .filter(|q| q.has_k_idx_cache())
        {
            let src = qsa.k_idx_cache.offset_bytes(fb * hd * 4);
            src.copy_d2d_to_buf(
                &model.state_arena,
                list,
                ks,
                qsa.qsa_idx * ss,
                cb,
                None,
                &[],
            )?;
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
        if self.gpu.is_none() {
            return Err(EngineError::Runtime("VerifyWorkspace not allocated".into()));
        }
        self.gdn_snap_stage_pending = [false; 3];
        let gdn_mode = GdnVerifyMode::select(model.num_gdn_layers, m);
        self.last_verify_gdn_mode = gdn_mode;
        self.snapshot_gdn_state(model, gdn_mode)?;

        self.tok_hist_snap = model.tok_hist;
        let list = model.runtime.compute()?;
        if let (Some(rp), Some(ps)) = (
            model.ple.real_state(),
            self.gpu
                .as_mut()
                .and_then(|x| x.d_ple_conv_hist_snap.as_mut()),
        ) {
            let bytes = 10 * 4 * (model.config.hidden_size as usize) * 4;
            rp.conv_hist
                .copy_d2d_to_buf(&model.state_arena, list, ps, 0, bytes, None, &[])?;
        }
        let vmax = model.config.vocab_size.saturating_sub(1) as i32;
        for (t, &tok) in toks.iter().enumerate() {
            self.last_verify_tokens[t] = tok.clamp(0, vmax);
        }
        self.last_verify_pos_start = pos_start;
        self.last_verify_m = m;
        self.qsa_snap = VerifyQsaSnap::new();
        self.last_verify_routes_pending = true;
        self.snapshot_qsa_k_idx(model, pos_start, m)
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
            self.eplb_rounds
                .plan(&mut model.residency, &mut self.planned_swaps)?;
            for dec in &self.planned_swaps {
                execute_expert_swap(
                    model,
                    dec,
                    ExpertSwapMode::VerifyCopy,
                    &mut self.promo_ev_pending,
                )?;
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
            self.wait_gdn_snapshot_for_layer(model, model.num_gdn_layers.saturating_sub(1))?;
            if let Some(rec_snap) = model.gdn_rec_alt.as_ref().map(DeviceBuffer::device_addr) {
                let rec_dst = model.gdn_rec_all.addr;
                self.replay_gdn_layers(model, rec_snap, rec_dst, n_valid)?;
            }
        }
        let g = self.gpu()?;
        let (pos_start, eps) = (self.last_verify_pos_start, model.config.rms_norm_eps);
        let list = model.runtime.compute()?;
        if self.qsa_snap.num_blks > 0 {
            if let Some(ks) = g.d_qsa_k_idx_snap.as_ref() {
                let hd = model.config.qsa_indexer_head_dim as usize;
                let (ss, cb) = (MAX_VERIFY_M * hd * 4, self.qsa_snap.num_blks * hd * 4);
                let qkd = ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim)
                    as usize;
                for qsa in model
                    .layers
                    .iter()
                    .filter_map(LayerDeviceWeights::qsa)
                    .filter(|q| q.has_k_idx_cache())
                {
                    let qi = qsa.qsa_idx;
                    let dst = qsa
                        .k_idx_cache
                        .offset_bytes(self.qsa_snap.first_blk * hd * 4);
                    dst.copy_d2d_from_buf(
                        &mut model.state_arena,
                        list,
                        ks,
                        qi * ss,
                        cb,
                        None,
                        &[],
                    )?;
                    if n_valid > 0 && self.qsa_snap.replayed {
                        if let Some(rqk) = g.d_qsa_replay_qk.as_ref() {
                            qsa_indexer_prep_qk(
                                &model.catalog,
                                list,
                                rqk.device_addr() + (qi * MAX_VERIFY_M * qkd * 2) as u64,
                                qsa.idx_q_norm.opt_addr(),
                                qsa.idx_k_norm.opt_addr(),
                                None,
                                qsa.k_idx_cache.opt_addr(),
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
                rp.conv_hist.offset_bytes(slot * sb).copy_d2d_from_buf(
                    &mut model.state_arena,
                    list,
                    ps,
                    slot * sb,
                    sb,
                    None,
                    &[],
                )?;
            }
        }
        let valid_end = pos_start + n_valid;
        let straddled = std::mem::take(&mut self.qsa_snap.straddled_migration);
        if straddled && valid_end <= model.qsa_vram_cap_tokens {
            crate::flash_next::sparse_qsa::restore_vram_kv_prefix_from_host(model, valid_end)?;
        } else if let Some(hsk) = model.host_sparse_kv.as_mut().filter(|h| h.migrated) {
            hsk.invalidate_from(valid_end);
        }
        model.kv_alloc.truncate_to_tokens(valid_end);
        self.last_verify_m = n_valid;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next::decode::supports_fused_verify_mb;

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn q8_verify_rows_preserve_target_scores() -> Result<(), EngineError> {
        check_target_scores(
            xedeek_core::model_registry::WeightPrecision::W4,
            crate::linear_dispatch::WeightQuant::Q8G128,
        )
    }

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn native_verify_rows_preserve_target_scores() -> Result<(), EngineError> {
        check_target_scores(
            xedeek_core::model_registry::WeightPrecision::Native,
            crate::linear_dispatch::WeightQuant::F16,
        )
    }

    fn check_target_scores(
        weight_precision: xedeek_core::model_registry::WeightPrecision,
        expected: crate::linear_dispatch::WeightQuant,
    ) -> Result<(), EngineError> {
        use crate::flash_next::prefill::prefill_tokens;
        use crate::{load_flash_next_model, FlashNextLoadOptions};
        use std::{path::PathBuf, time::Instant};

        let dir = PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("model root"))
            .join("qwen4-35b-a3b");
        let opts = FlashNextLoadOptions {
            weight_precision,
            hot_experts_per_layer: Some(128),
            enable_eplb: false,
            ..FlashNextLoadOptions::default()
        };
        let mut model = load_flash_next_model(&dir, &opts)?;
        assert_eq!(model.lm_head.quant, expected);
        let mut vws = VerifyWorkspace::new();
        vws.ensure_allocated(&mut model, &[])?;
        let prompt = [100, 101, 102, 103, 104, 105, 106, 107];
        let (winner, logits) = prefill_tokens(&mut model, &prompt, 0, true, true)?;
        let score = logits.unwrap()[winner as usize];

        // Duplicate the normalized row so the comparison only exercises the readout.
        let norm = model.ws.norm;
        let bytes = model.config.hidden_size as usize * 2;
        let list = model.runtime.compute()?;
        norm.copy_d2h(
            &model.workspace_arena,
            list,
            &mut model.h_x_norm,
            0,
            bytes,
            None,
            &[],
        )?;
        norm.offset_bytes(bytes).copy_h2d(
            &mut model.workspace_arena,
            list,
            &model.h_x_norm,
            0,
            bytes,
            None,
            &[],
        )?;

        let mut vals = [0.0; 2 * GPU_VERIFY_TOPK];
        let mut ids = [-1; 2 * GPU_VERIFY_TOPK];
        let mut argmax = [-1; 2];
        let now = Instant::now();
        vws.compute_lm_head_topk64(&mut model, 2, false, now, Some(&mut vals), Some(&mut ids))?;
        vws.compute_lm_head_argmax(&mut model, 2, false, now, &mut argmax)?;
        assert_eq!(argmax, [winner; 2]);
        assert_eq!([ids[0], ids[GPU_VERIFY_TOPK]], argmax);
        assert_eq!(
            [vals[0].to_bits(), vals[GPU_VERIFY_TOPK].to_bits()],
            [score.to_bits(); 2]
        );
        Ok(())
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

        let boundary = AuxCapturePlan::build(&[0, 39], 40).expect("valid boundary plan");
        assert_eq!(boundary.num_aux(), 2);
        assert_eq!(boundary.slot_for_layer_input(1), Some(0));
        assert_eq!(boundary.slot_for_layer_input(39), None);
        assert_eq!(boundary.slot_for_final_mixer(), Some(1));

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
