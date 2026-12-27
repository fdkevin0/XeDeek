//! [`PrefixCacheHost`] adapter for `flash_next`'s [`LoadedModel`].

use std::path::Path;

use xedeek_l0::{DeviceArena, L0Runtime};

use crate::flash_next::model_types::LoadedModel;
use crate::flash_next::runtime_ops::{reset_slot_state, reset_states, sync_kv_page_table_slot};
use crate::kv::dc_box::{DEFAULT_L4_LOCAL_WINDOW_TOKENS, DEFAULT_L4_SINK_TOKENS};
use crate::kv::nvme::{ColdBoxDirectory, MountedCheckpointGuard};
use crate::kv::paged::QsaLayerKvBuffers;
use crate::kv::KV_PAGE_TOKENS;
use crate::prefix_cache::store::{
    compute_precision_digest, format_moe_pruning_fingerprint, prefill_arith_tag, ColdExtentCapture,
    HostCacheMeta, PrefixCacheHost, SlotTransferMeta, SKETCH_TOP_K,
};
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

/// Zero-cost adapter implementing [`PrefixCacheHost`] over a mutable [`LoadedModel`] borrow.
pub(crate) struct FlashPrefixHost<'a>(pub(crate) &'a mut LoadedModel);

impl PrefixCacheHost for FlashPrefixHost<'_> {
    fn cache_meta(&self) -> HostCacheMeta<'_> {
        let m = &*self.0;
        HostCacheMeta {
            config: &m.config,
            kv_quant: m.kv_quant,
            num_gdn_layers: m.num_gdn_layers,
            has_ple: m.ple.is_some(),
            max_ctx: m.max_ctx,
            qsa_vram_cap_tokens: m.qsa_vram_cap_tokens,
            prefill_plan: m.prefill_plan,
            slot0_qsa_k_idx: &m.slots[0].qsa_k_idx,
        }
    }

    fn model_fingerprint(&self, hf_dir: &Path) -> String {
        let m = &*self.0;
        let dir_fp = if m.hf_fingerprint.is_empty() {
            xedeek_hf::compute_hf_dir_fingerprint(hf_dir)
                .unwrap_or_else(|_| hf_dir.to_string_lossy().into_owned())
        } else {
            m.hf_fingerprint.clone()
        };
        let (ple_tag, ple_quants) = match m.ple.as_deref() {
            Some(state) => (
                state.backing.mode_name(),
                Some((state.key_proj.quant, state.val_proj.quant)),
            ),
            None => ("none", None),
        };
        let prec_hash = compute_precision_digest(
            m.lm_head.quant,
            (m.final_dhc.active, m.final_dhc.quant),
            ple_quants,
            m.layers.iter().map(|dl| {
                (
                    (dl.attn_hc.dhc.active, dl.attn_hc.dhc.quant),
                    (dl.mlp_hc.dhc.active, dl.mlp_hc.dhc.quant),
                )
            }),
        );
        let moe_pruning = format_moe_pruning_fingerprint(m.moe_top_p, m.moe_min_k);
        let mflashkv_tag = m
            .mflashkv_overlay
            .as_deref()
            .map_or_default(|o| format!("|mflashkv={}x{}", o.lookahead_layers, o.total_bytes()));
        let arith = prefill_arith_tag(m.prefill_plan, m.moe.has_indirect_experts());
        let (gu_quant, dn_quant) = m.moe.quants();
        // CPU and GPU reductions affect both recurrent state and the next token.
        // Bump this tag only for incompatible arithmetic changes.
        format!(
            "xedeek-hf-fp32|dir={dir_fp}|gu={gu_quant:?}|dn={dn_quant:?}|kv={:?}|ple={ple_tag}|prec={prec_hash:016x}{moe_pruning}{mflashkv_tag}|ctx={}|vcap={}|l={}|h={}|layers=0..{}|arith={arith}",
            m.kv_quant,
            m.max_ctx,
            m.qsa_vram_cap_tokens,
            m.config.num_hidden_layers,
            m.config.hidden_size,
            m.config.num_hidden_layers,
        )
    }

    fn slot_meta(&self, slot: usize) -> SlotTransferMeta<'_> {
        let (m, s) = (&*self.0, &self.0.slots[slot]);
        SlotTransferMeta {
            gdn_conv_all: s.gdn_conv_all,
            gdn_rec_all: s.gdn_rec_all,
            ple_conv_hist: s.ple_conv_hist,
            tok_hist: s.tok_hist,
            qsa_k_idx: &s.qsa_k_idx,
            has_host_sparse_kv: s.host_sparse_kv.is_some(),
            migrated: s.host_sparse_kv.as_ref().is_some_and(|h| h.migrated),
            use_paged_vram: m.kv_pool.is_some(),
            page_table: m.kv_page_table_host_slot(slot),
        }
    }

    fn state_transfer_mut(
        &mut self,
    ) -> (&mut L0Runtime, &mut DeviceArena, &mut [QsaLayerKvBuffers]) {
        let m = &mut *self.0;
        (&mut m.runtime, &mut m.state_arena, &mut m.kv_layers)
    }

    fn on_l1_hit(&mut self, cached_tokens: usize) {
        self.0.moe.reset_prefill_window(cached_tokens as u32);
    }

    fn can_rewind_l1_in_place(&self, resident_tokens: usize, keep_tokens: usize) -> bool {
        let m = &*self.0;
        let unmigrated = m.slots[0]
            .host_sparse_kv
            .as_ref()
            .is_none_or(|h| !h.migrated);
        m.num_gdn_layers == 0
            && m.ple.is_none()
            && unmigrated
            && keep_tokens > 0
            && keep_tokens < resident_tokens
            && keep_tokens <= m.qsa_vram_cap_tokens
    }

    fn rewind_l1_in_place(&mut self, keep_tokens: usize) -> Result<(), EngineError> {
        let m = &mut *self.0;
        let vram_toks = keep_tokens.min(m.qsa_vram_cap_tokens);
        if let Some(ref mut pool) = m.kv_pool {
            pool.pool.truncate_to_tokens(0, vram_toks);
            m.kv_alloc.truncate_to_tokens(vram_toks);
            sync_kv_page_table_slot(m, 0)?;
        } else {
            m.kv_alloc.truncate_to_tokens(vram_toks);
        }
        m.moe.reset_prefill_window(keep_tokens as u32);
        Ok(())
    }

    fn reset_for_miss(&mut self, slot: usize, allow_l1: bool) -> Result<(), EngineError> {
        if allow_l1 && slot == 0 && self.0.max_batch_size <= 1 {
            reset_states(self.0)
        } else {
            reset_slot_state(self.0, slot)
        }
    }

    fn sync_gdn_rec_to_primary(&mut self) -> Result<(), EngineError> {
        self.0.sync_gdn_rec_to_primary()
    }

    fn read_host_kv_overflow(
        &mut self,
        slot: usize,
        qi: usize,
        (host_start_page, host_pages): (usize, usize),
        (page_k_b, page_s_b): (usize, usize),
        (vram_k_b, k_len, vram_s_b, s_len): (usize, usize, usize, usize),
        on_slices: impl FnOnce(&[u8], &[u8], &[u8], &[u8]),
    ) -> Result<(), EngineError> {
        let hsk = self.0.slots[slot]
            .host_sparse_kv
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
        if hsk.is_nvme_streaming() {
            let (kb, sb) = (host_pages * page_k_b, host_pages * page_s_b);
            let (mut dk, mut dv, mut dks, mut dvs) =
                (vec![0u8; kb], vec![0u8; kb], vec![0u8; sb], vec![0u8; sb]);
            hsk.read_logical_kv_pages(
                qi,
                host_start_page,
                host_pages,
                &mut [&mut dk, &mut dv, &mut dks, &mut dvs],
            )?;
            let (kt, st) = (
                k_len.saturating_sub(vram_k_b),
                s_len.saturating_sub(vram_s_b),
            );
            on_slices(&dk[..kt], &dv[..kt], &dks[..st], &dvs[..st]);
        } else {
            let (kr, sr) = (vram_k_b..k_len.max(vram_k_b), vram_s_b..s_len.max(vram_s_b));
            on_slices(
                &hsk.host_k_pages[qi].as_bytes()[kr.clone()],
                &hsk.host_v_pages[qi].as_bytes()[kr],
                &hsk.host_k_scales[qi].as_bytes()[sr.clone()],
                &hsk.host_v_scales[qi].as_bytes()[sr],
            );
        }
        Ok(())
    }

    fn extract_hot_sketch(&self, top_k: usize) -> Vec<u16> {
        self.0.moe.extract_hot_sketch(top_k)
    }

    fn prepare_restore_kv_backing(
        &mut self,
        slot: usize,
        snap_tokens: usize,
        restore_to_host: bool,
    ) -> Result<(bool, Vec<i32>), EngineError> {
        let m = &mut *self.0;
        if slot == 0 {
            m.gdn_rec_swapped = false;
        }
        if m.slots[slot].host_sparse_kv.is_some() {
            if restore_to_host {
                m.runtime.synchronize_active()?;
                m.ensure_slot_host_kv_capacity(slot, snap_tokens)?;
            }
            if let Some(hsk) = m.slots[slot].host_sparse_kv.as_mut() {
                hsk.reset(m.max_ctx, restore_to_host);
            }
        }
        let Some(ref mut pool) = m.kv_pool else {
            return Ok((false, Vec::new()));
        };
        let vram_toks = snap_tokens.min(m.qsa_vram_cap_tokens);
        let alloc = !restore_to_host && vram_toks > 0;
        pool.pool.reset_slot(slot);
        if alloc {
            pool.pool.ensure_tokens(slot, vram_toks)?;
        }
        if slot == 0 {
            m.kv_alloc.reset();
            if alloc {
                m.kv_alloc.ensure_tokens(vram_toks)?;
            }
        }
        if alloc {
            sync_kv_page_table_slot(m, slot)?;
        }
        Ok((true, m.kv_page_table_host_slot(slot).to_vec()))
    }

    fn write_host_kv_overflow(
        &mut self,
        slot: usize,
        qi: usize,
        (start_page, num_pages): (usize, usize),
        (vram_k_b, vram_s_b): (usize, usize),
        [k_tail, v_tail, ks_tail, vs_tail]: [&[u8]; 4],
    ) -> Result<(), EngineError> {
        let hsk = self.0.slots[slot]
            .host_sparse_kv
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
        if let Some(ref mut pool) = hsk.cold_pool {
            if !ks_tail.is_empty() {
                pool.spill_layer_contiguous_pages(
                    qi,
                    start_page,
                    num_pages,
                    [k_tail, v_tail, ks_tail, vs_tail],
                )?;
            }
        } else {
            for (dst, off, src) in [
                (&mut hsk.host_k_pages[qi], vram_k_b, k_tail),
                (&mut hsk.host_v_pages[qi], vram_k_b, v_tail),
                (&mut hsk.host_k_scales[qi], vram_s_b, ks_tail),
                (&mut hsk.host_v_scales[qi], vram_s_b, vs_tail),
            ] {
                if !src.is_empty() {
                    dst.as_bytes_mut()[off..off + src.len()].copy_from_slice(src);
                }
            }
        }
        Ok(())
    }

    fn finish_restore_metadata(
        &mut self,
        slot: usize,
        tok_hist: [i32; 2],
        (num_tokens, state_bytes_len): (usize, usize),
        hot_sketch: &[u16],
        use_paged_vram: bool,
    ) -> Result<(), EngineError> {
        let m = &mut *self.0;
        m.slots[slot].tok_hist = tok_hist;
        if !use_paged_vram {
            m.kv_alloc.reset();
            m.kv_alloc
                .ensure_tokens(num_tokens.min(m.qsa_vram_cap_tokens))?;
        }
        m.moe.reset_prefill_window(num_tokens as u32);
        if m.moe.enable_eplb()
            && !hot_sketch.is_empty()
            && m.moe.seed_hot_sketch(hot_sketch, SKETCH_TOP_K) > 0
        {
            m.apply_prompt_hot_fill(true, num_tokens)?;
        }
        m.step_tracker
            .record(StepEvent::KvRestore(state_bytes_len as u64));
        Ok(())
    }

    fn capture_cold_extents(
        &mut self,
        slot: usize,
        num_tokens: usize,
    ) -> Result<Option<ColdExtentCapture>, EngineError> {
        let Some(hsk) = self.0.slots[slot].host_sparse_kv.as_mut() else {
            return Ok(None);
        };
        let sink_pages = DEFAULT_L4_SINK_TOKENS.div_ceil(KV_PAGE_TOKENS);
        let tail_pages = DEFAULT_L4_LOCAL_WINDOW_TOKENS.div_ceil(KV_PAGE_TOKENS);
        let Some((hot_sink_pages, hot_tail_start_page, hot_tail_pages, payload)) =
            hsk.capture_cold_extents(num_tokens, sink_pages, tail_pages)?
        else {
            return Ok(None);
        };
        Ok(Some(ColdExtentCapture {
            hot_sink_pages,
            hot_tail_start_page,
            hot_tail_pages,
            payload,
        }))
    }

    fn mount_cold_extents(
        &mut self,
        slot: usize,
        _num_tokens: usize,
        box_dir: &ColdBoxDirectory,
        guard: MountedCheckpointGuard,
    ) -> Result<bool, EngineError> {
        let Some(hsk) = self.0.slots[slot].host_sparse_kv.as_mut() else {
            return Ok(false);
        };
        hsk.mount_cold_session(box_dir.clone(), guard)?;
        hsk.migrated = true;
        Ok(true)
    }
}
