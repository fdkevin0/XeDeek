//! L3 NVMe persistent prefix store helpers and model fingerprint builder.

use std::path::Path;
use std::sync::Arc;

use crate::kv::{DiskCheckpointMeta, NvmePrefixStore, NvmePrefixStoreConfig};
use xedeek_l0::PinnedHostBuffer;

pub use crate::kv::build_checkpoints;

use super::l2_index::L2SnapshotStore;
use super::types::{
    layout_from_disk_meta, AuxTailSnapshot, PrefixSnapshot, StagedSnapshot, StateBytes,
    MIN_EXACT_PREFIX_LEN,
};
use crate::flash_next::model_types::{FlashNextLoadOptions, LoadedModel};
use crate::EngineError;

pub(crate) fn open_nvme_store(
    opts: &FlashNextLoadOptions,
) -> Result<Option<NvmePrefixStore>, EngineError> {
    let Some(dir) = opts
        .kv_cache_dir
        .as_ref()
        .filter(|p| !p.as_os_str().is_empty())
    else {
        return Ok(None);
    };
    let cfg = NvmePrefixStoreConfig {
        cache_dir: dir.clone(),
        max_disk_bytes: (opts.kv_cache_disk_gb.max(0.0) * 1024.0 * 1024.0 * 1024.0) as u64,
        ttl_seconds: (opts.kv_cache_ttl_hours.max(0.0) * 3600.0) as i64,
        ..NvmePrefixStoreConfig::default()
    };
    NvmePrefixStore::new(cfg)
        .map(Some)
        .map_err(|e| EngineError::Runtime(format!("L3 NVMe init failed: {e}")))
}

pub(crate) fn match_l3_meta(
    nvme: &NvmePrefixStore,
    fingerprint: &str,
    prompt_ids: &[i32],
    need_logits: bool,
    is_dflash2: bool,
    min_len: usize,
) -> Option<DiskCheckpointMeta> {
    if prompt_ids.len() < MIN_EXACT_PREFIX_LEN {
        return None;
    }
    let mut meta = nvme.find_longest_prefix(fingerprint, prompt_ids, need_logits, false, 0, 0)?;
    let mlen = meta.token_count as usize;
    if mlen == prompt_ids.len() && is_dflash2 && !meta.has_aux {
        if prompt_ids.len() <= MIN_EXACT_PREFIX_LEN {
            return None;
        }
        // Pass full `prompt_ids` with `need_logits = true` so `NvmeIndex` skips exact
        // `elen == prompt_ids.len()` while still allowing `elen == prompt_ids.len() - 1`
        // checkpoints saved mid-prefill without `has_next_token`.
        meta = nvme.find_longest_prefix(fingerprint, prompt_ids, true, false, 0, 0)?;
    }
    ((meta.token_count as usize) > min_len).then_some(meta)
}

pub(crate) fn load_l3_snapshot(
    nvme: &NvmePrefixStore,
    model: &LoadedModel,
    meta: &DiskCheckpointMeta,
    tick: u64,
) -> Option<Arc<PrefixSnapshot>> {
    let layout = layout_from_disk_meta(model, meta)?;
    let mut state = vec![0u8; layout.total_bytes];
    let mut aux_vec = if meta.has_aux && meta.aux_elems > 0 {
        vec![0u16; meta.aux_elems as usize]
    } else {
        Vec::new()
    };
    nvme.load_blob(
        meta,
        &mut state,
        layout.total_bytes,
        (!aux_vec.is_empty()).then_some(aux_vec.as_mut_slice()),
    )
    .ok()?;
    let aux_tail = (!aux_vec.is_empty()).then(|| AuxTailSnapshot {
        data: Arc::from(aux_vec),
        start_pos: meta.aux_start_pos,
        rows: meta.aux_rows,
        num_aux_layers: meta.num_aux_layers,
    });
    Some(Arc::new(PrefixSnapshot {
        tokens: meta.tokens.clone(),
        next_token: meta.has_next_token.then_some(meta.next_token),
        tok_hist: meta.tok_hist,
        layout,
        state_bytes: StateBytes::Owned(Arc::new(state)),
        aux_tail,
        hot_expert_sketch: meta.hot_expert_sketch.clone(),
        lru_tick: tick,
        persisted_to_l3: true,
        allow_l3: true,
    }))
}

pub(crate) fn spill_to_l3(nvme: &NvmePrefixStore, fingerprint: &str, snap: &mut PrefixSnapshot) {
    let mut meta = DiskCheckpointMeta::new(
        fingerprint.to_owned(),
        snap.tokens.clone(),
        snap.layout.total_bytes as u64,
    );
    meta.has_next_token = snap.next_token.is_some();
    meta.next_token = snap.next_token.unwrap_or(0);
    if let Some(aux) = snap.aux_tail.as_ref() {
        meta.has_aux = true;
        meta.aux_start_pos = aux.start_pos;
        meta.aux_rows = aux.rows;
        meta.num_aux_layers = aux.num_aux_layers;
        meta.aux_elems = aux.data.len() as u64;
    }
    meta.gdn_conv_bytes = snap.layout.gdn_conv_bytes as u64;
    meta.gdn_rec_bytes = snap.layout.gdn_rec_bytes as u64;
    meta.qsa_num_pages = snap.layout.qsa_num_pages as u64;
    meta.qsa_k_bytes_per_layer = snap.layout.qsa_k_bytes_per_layer as u64;
    meta.qsa_s_bytes_per_layer = snap.layout.qsa_s_bytes_per_layer as u64;
    meta.qsa_idx_bytes_per_layer = snap.layout.qsa_idx_bytes_per_layer as u64;
    meta.real_ple_hist_bytes = snap.layout.ple_hist_bytes as u64;
    meta.tok_hist = snap.tok_hist;
    meta.hot_expert_sketch.clone_from(&snap.hot_expert_sketch);

    nvme.store_async(
        meta,
        Some(snap.state_bytes.clone_arc()),
        snap.state_bytes.len(),
        snap.aux_tail.as_ref().map(|a| Arc::clone(&a.data)),
    );
    snap.persisted_to_l3 = true;
}

pub(crate) fn finalize_staged_checkpoint(
    staged: StagedSnapshot,
    stage_buf: Option<&PinnedHostBuffer>,
    l2: &mut L2SnapshotStore,
    nvme: Option<&NvmePrefixStore>,
    fingerprint: &str,
) {
    let mut snap = staged.into_snapshot(stage_buf);
    if snap.allow_l3 {
        if let Some(store) = nvme {
            spill_to_l3(store, fingerprint, &mut snap);
        }
    }
    let arc_snap = Arc::new(snap);
    if l2.max_bytes() > 0 && arc_snap.byte_size() <= l2.max_bytes() {
        l2.insert(arc_snap);
    }
}

/// Computes a deterministic model fingerprint invalidating stale L3 `.blk` pools across model/ctx edits.
#[must_use]
pub fn compute_model_fingerprint(hf_dir: &Path, model: &LoadedModel) -> String {
    let dir_fp = if model.hf_fingerprint.is_empty() {
        xedeek_hf::compute_hf_dir_fingerprint(hf_dir)
            .unwrap_or_else(|_| hf_dir.to_string_lossy().into_owned())
    } else {
        model.hf_fingerprint.clone()
    };
    let ple_tag = match &model.ple {
        crate::flash_next::model_types::PleBackend::Real { state, .. } => state.backing.mode_name(),
        crate::flash_next::model_types::PleBackend::None => "none",
    };
    format!(
        "xedeek-hf-fp32|dir={dir_fp}|gu={:?}|dn={:?}|ple={ple_tag}|ctx={}|vcap={}|l={}|h={}|layers=0..{}",
        model.gu_quant,
        model.dn_quant,
        model.max_ctx,
        model.qsa_vram_cap_tokens,
        model.config.num_hidden_layers,
        model.config.hidden_size,
        model.config.num_hidden_layers,
    )
}
