//! Prefix snapshot data model and L2 NVMe `DirectBlockIo` persistence helpers.

use std::path::Path;
use std::sync::Arc;

use xedeek_l0::PinnedHostBuffer;

use crate::flash_next::model_types::{align64, LoadedModel, WeightQuant};
use crate::flash_next::prep::budget::PrefillPlan;
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
use crate::kv::paged::kv_page_byte_strides;
pub use crate::kv::{build_checkpoints, MIN_EXACT_PREFIX_LEN};
use crate::kv::{DiskCheckpointMeta, NvmePrefixStore};
use crate::models::nvme_cache::NvmeStateCache;

/// Number of top routed experts captured per layer in a snapshot's TinyLFU sketch.
pub(crate) const SKETCH_TOP_K: usize = 16;

/// Byte sizes of each state section inside a serialized [`PrefixSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StateLayout {
    pub gdn_conv_bytes: usize,
    pub gdn_rec_bytes: usize,
    pub qsa_num_pages: usize,
    pub qsa_k_bytes_per_layer: usize,
    pub qsa_s_bytes_per_layer: usize,
    pub qsa_idx_bytes_per_layer: usize,
    pub ple_hist_bytes: usize,
    pub total_bytes: usize,
}

/// Transient checkpoint snapshot materialized only during D2H store or H2D restore from L2 NVMe.
#[derive(Debug, Clone)]
pub(crate) struct PrefixSnapshot {
    pub tokens: Vec<i32>,
    pub next_token: Option<i32>,
    pub tok_hist: [i32; 2],
    pub layout: StateLayout,
    pub state_bytes: Arc<Vec<u8>>,
    pub hot_expert_sketch: Vec<u16>,
}

pub(crate) enum StagedPayload {
    Staged {
        regions: Vec<(usize, usize, usize)>,
        host_copies: Vec<(usize, Vec<u8>)>,
    },
    Assembled(Vec<u8>),
}

pub(crate) struct StagedSnapshot {
    pub tokens: Vec<i32>,
    pub next_token: Option<i32>,
    pub tok_hist: [i32; 2],
    pub layout: StateLayout,
    pub payload: StagedPayload,
    pub hot_expert_sketch: Vec<u16>,
}

impl StagedSnapshot {
    pub fn into_snapshot(self, stage_buf: Option<&PinnedHostBuffer>) -> PrefixSnapshot {
        let buf = match self.payload {
            StagedPayload::Assembled(b) => b,
            StagedPayload::Staged {
                regions,
                host_copies,
            } => {
                let mut b = vec![0u8; self.layout.total_bytes];
                if let Some(st) = stage_buf {
                    let src = st.as_bytes();
                    for (buf_off, st_off, len) in regions {
                        b[buf_off..buf_off + len].copy_from_slice(&src[st_off..st_off + len]);
                    }
                }
                for (buf_off, data) in host_copies {
                    b[buf_off..buf_off + data.len()].copy_from_slice(&data);
                }
                b
            }
        };
        PrefixSnapshot {
            tokens: self.tokens,
            next_token: self.next_token,
            tok_hist: self.tok_hist,
            layout: self.layout,
            state_bytes: Arc::new(buf),
            hot_expert_sketch: self.hot_expert_sketch,
        }
    }
}

/// Computes exact aligned snapshot layout for `n_tok` tokens on `model`.
#[must_use]
pub(crate) fn compute_state_layout(model: &LoadedModel, n_tok: usize) -> StateLayout {
    let cfg = &model.config;
    let (gdn_conv_bytes, gdn_rec_bytes) = if model.num_gdn_layers > 0 {
        (
            model.num_gdn_layers * 4 * (cfg.gdn_qkv_dim() as usize) * 2,
            model.num_gdn_layers
                * (cfg.gdn_num_v_heads as usize)
                * (cfg.gdn_head_dim as usize).pow(2)
                * 4,
        )
    } else {
        (0, 0)
    };
    let qsa_num_pages = n_tok.div_ceil(KV_PAGE_TOKENS);
    let (page_k, page_s) = kv_page_byte_strides(
        model.kv_quant,
        cfg.num_key_value_heads as usize,
        cfg.head_dim as usize,
    );
    let qsa_k_bytes_per_layer = qsa_num_pages * page_k;
    let qsa_s_bytes_per_layer = qsa_num_pages * page_s;
    let qsa_idx_bytes_per_layer = if cfg.qsa_indexer_heads > 0 && cfg.qsa_compress > 0 {
        n_tok.div_ceil(cfg.qsa_compress as usize) * (cfg.qsa_indexer_head_dim as usize) * 4
    } else {
        0
    };
    let ple_hist_bytes = if model.ple.is_some() {
        10 * 4 * (cfg.hidden_size as usize) * 4
    } else {
        0
    };

    let mut layout = StateLayout {
        gdn_conv_bytes,
        gdn_rec_bytes,
        qsa_num_pages,
        qsa_k_bytes_per_layer,
        qsa_s_bytes_per_layer,
        qsa_idx_bytes_per_layer,
        ple_hist_bytes,
        total_bytes: 0,
    };
    let has_idx = model.slots[0].qsa_k_idx.iter().map(|s| s.addr() != 0);
    layout.total_bytes = layout.offsets(has_idx).total;
    layout
}

/// Byte offsets of one full-attention layer's sections inside the serialized state blob.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LayerOffsets {
    pub k: usize,
    pub v: usize,
    pub k_scales: usize,
    pub v_scales: usize,
    /// Compressed QSA indexer cache (`None` when the layer has no indexer buffer).
    pub k_idx: Option<usize>,
}

/// Declarative `align64` section table of a serialized state blob:
/// `[gdn_conv | gdn_rec | per-layer (K, V, K scales, V scales, idx?)... | ple_hist]`.
#[derive(Debug, Clone)]
pub(crate) struct StateOffsets {
    pub gdn_conv: usize,
    pub gdn_rec: usize,
    pub layers: Vec<LayerOffsets>,
    pub ple_hist: usize,
    pub total: usize,
}

impl StateLayout {
    /// Walks the section table for the non-GDN layers whose indexer-cache presence is `has_idx`.
    pub(crate) fn offsets(&self, has_idx: impl IntoIterator<Item = bool>) -> StateOffsets {
        let gdn_rec = align64(self.gdn_conv_bytes);
        let mut cur = align64(gdn_rec + self.gdn_rec_bytes);
        let mut section = |len: usize| {
            let off = cur;
            cur = align64(cur + len);
            off
        };
        let layers = has_idx
            .into_iter()
            .map(|idx| {
                let (k_len, s_len) = (self.qsa_k_bytes_per_layer, self.qsa_s_bytes_per_layer);
                LayerOffsets {
                    k: section(k_len),
                    v: section(k_len),
                    k_scales: section(s_len),
                    v_scales: section(s_len),
                    k_idx: idx.then(|| section(self.qsa_idx_bytes_per_layer)),
                }
            })
            .collect();
        StateOffsets {
            gdn_conv: 0,
            gdn_rec,
            layers,
            ple_hist: cur,
            total: align64(cur + self.ple_hist_bytes),
        }
    }
}

/// Validates that a loaded L2 NVMe [`DiskCheckpointMeta`] matches `model`'s exact layout.
#[must_use]
pub(crate) fn layout_from_disk_meta(
    model: &LoadedModel,
    meta: &DiskCheckpointMeta,
) -> Option<StateLayout> {
    let n_tok = meta.token_count as usize;
    if n_tok == 0 || n_tok > model.max_ctx || meta.tokens.len() != n_tok {
        return None;
    }
    let exp = compute_state_layout(model, n_tok);
    let ok = meta.gdn_conv_bytes as usize == exp.gdn_conv_bytes
        && meta.gdn_rec_bytes as usize == exp.gdn_rec_bytes
        && meta.qsa_num_pages as usize == exp.qsa_num_pages
        && meta.qsa_k_bytes_per_layer as usize == exp.qsa_k_bytes_per_layer
        && meta.qsa_s_bytes_per_layer as usize == exp.qsa_s_bytes_per_layer
        && meta.qsa_idx_bytes_per_layer as usize == exp.qsa_idx_bytes_per_layer
        && meta.ple_hist_bytes as usize == exp.ple_hist_bytes
        && meta.state_bytes as usize == exp.total_bytes;
    ok.then_some(exp)
}

pub(crate) fn match_nvme_meta(
    nvme: &NvmeStateCache,
    plan: PrefillPlan,
    prompt_ids: &[i32],
    need_logits: bool,
    min_len: usize,
) -> Option<DiskCheckpointMeta> {
    let total = prompt_ids.len();
    let mut cap = total;
    while cap > min_len {
        let meta = nvme.find_longest(prompt_ids, cap, need_logits)?;
        let n = meta.token_count as usize;
        cap = plan.checkpoint(n, total);
        if cap == n {
            return (n > min_len).then_some(meta);
        }
    }
    None
}

pub(crate) fn load_nvme_snapshot(
    nvme: &NvmePrefixStore,
    model: &LoadedModel,
    meta: &DiskCheckpointMeta,
) -> Option<PrefixSnapshot> {
    let layout = layout_from_disk_meta(model, meta)?;
    let mut state = vec![0u8; layout.total_bytes];
    nvme.load_blob(meta, &mut state, layout.total_bytes, None)
        .ok()?;
    Some(PrefixSnapshot {
        tokens: meta.tokens.clone(),
        next_token: meta.has_next_token.then_some(meta.next_token),
        tok_hist: meta.tok_hist,
        layout,
        state_bytes: Arc::new(state),
        hot_expert_sketch: meta.hot_expert_sketch.clone(),
    })
}

pub(crate) fn finalize_staged_checkpoint(
    staged: StagedSnapshot,
    stage_buf: Option<&PinnedHostBuffer>,
    nvme: Option<&NvmePrefixStore>,
    fingerprint: &str,
) {
    let Some(store) = nvme else {
        return;
    };
    let snap = staged.into_snapshot(stage_buf);
    let mut meta = DiskCheckpointMeta::new(
        fingerprint.to_owned(),
        snap.tokens,
        snap.layout.total_bytes as u64,
    );
    meta.has_next_token = snap.next_token.is_some();
    meta.next_token = snap.next_token.unwrap_or(0);
    meta.gdn_conv_bytes = snap.layout.gdn_conv_bytes as u64;
    meta.gdn_rec_bytes = snap.layout.gdn_rec_bytes as u64;
    meta.qsa_num_pages = snap.layout.qsa_num_pages as u64;
    meta.qsa_k_bytes_per_layer = snap.layout.qsa_k_bytes_per_layer as u64;
    meta.qsa_s_bytes_per_layer = snap.layout.qsa_s_bytes_per_layer as u64;
    meta.qsa_idx_bytes_per_layer = snap.layout.qsa_idx_bytes_per_layer as u64;
    meta.ple_hist_bytes = snap.layout.ple_hist_bytes as u64;
    meta.tok_hist = snap.tok_hist;
    meta.hot_expert_sketch = snap.hot_expert_sketch;
    let state_len = snap.state_bytes.len();
    store.store_async(meta, Some(snap.state_bytes), state_len, None);
}

#[inline]
const fn weight_quant_tag(q: WeightQuant) -> u8 {
    match q {
        WeightQuant::W4A16G128 => 1,
        WeightQuant::Q8G128 => 2,
        WeightQuant::Nvfp4G16 => 3,
        WeightQuant::F16 => 4,
        WeightQuant::W4A16G32Asym => 5,
    }
}

/// Computes an FNV-1a 64-bit digest covering all runtime non-expert precision dimensions
/// (`lm_head`, `final_dhc`, `ple.{key_proj,val_proj}`, and per-layer `attn_dhc`/`mlp_dhc`).
#[must_use]
pub(crate) fn compute_precision_digest(
    lm_head_quant: WeightQuant,
    final_dhc: (bool, WeightQuant),
    ple_quants: Option<(WeightQuant, WeightQuant)>,
    layer_dhcs: impl IntoIterator<Item = ((bool, WeightQuant), (bool, WeightQuant))>,
) -> u64 {
    let mut h = xedeek_core::fnv1a_64(&[weight_quant_tag(lm_head_quant)]);
    h = xedeek_core::fnv1a_64_update(h, &[u8::from(final_dhc.0), weight_quant_tag(final_dhc.1)]);
    h = match ple_quants {
        Some((kq, vq)) => {
            xedeek_core::fnv1a_64_update(h, &[1, weight_quant_tag(kq), weight_quant_tag(vq)])
        }
        None => xedeek_core::fnv1a_64_update(h, &[0]),
    };
    for ((aa, aq), (ma, mq)) in layer_dhcs {
        h = xedeek_core::fnv1a_64_update(
            h,
            &[
                u8::from(aa),
                weight_quant_tag(aq),
                u8::from(ma),
                weight_quant_tag(mq),
            ],
        );
    }
    h
}

/// Formats the optional MoE top-p/min-k router pruning suffix for [`compute_model_fingerprint`].
///
/// Returns an empty string when pruning is disabled (`!top_p.is_finite() || top_p >= 1.0`) so
/// default unpruned L2 NVMe prefix caches remain compatible.
#[must_use]
pub(crate) fn format_moe_pruning_fingerprint(moe_top_p: f32, moe_min_k: i32) -> String {
    if !moe_top_p.is_finite() || moe_top_p >= 1.0 {
        String::new()
    } else {
        format!(
            "|moe_p={:08x},mink={moe_min_k}",
            moe_top_p.clamp(0.01, 1.0).to_bits()
        )
    }
}

/// Arithmetic fingerprint tag isolating L2 NVMe checkpoints across prefill parity plans
/// and indirect-expert execution paths.
#[inline]
#[must_use]
pub(crate) const fn prefill_arith_tag(plan: PrefillPlan, has_indirect_experts: bool) -> u8 {
    match plan {
        PrefillPlan::PageTail => 5,
        PrefillPlan::Chunked(_) if has_indirect_experts => 4,
        PrefillPlan::Chunked(_) => 3,
    }
}

/// Computes a deterministic model fingerprint invalidating stale L2 NVMe `.blk` pools across
/// model, quantization, and context edits.
#[must_use]
pub fn compute_model_fingerprint(hf_dir: &Path, model: &LoadedModel) -> String {
    let dir_fp = if model.hf_fingerprint.is_empty() {
        xedeek_hf::compute_hf_dir_fingerprint(hf_dir)
            .unwrap_or_else(|_| hf_dir.to_string_lossy().into_owned())
    } else {
        model.hf_fingerprint.clone()
    };
    let (ple_tag, ple_quants) = match model.ple.as_deref() {
        Some(state) => (
            state.backing.mode_name(),
            Some((state.key_proj.quant, state.val_proj.quant)),
        ),
        None => ("none", None),
    };
    let prec_hash = compute_precision_digest(
        model.lm_head.quant,
        (model.final_dhc.active, model.final_dhc.quant),
        ple_quants,
        model.layers.iter().map(|dl| {
            (
                (dl.attn_hc.dhc.active, dl.attn_hc.dhc.quant),
                (dl.mlp_hc.dhc.active, dl.mlp_hc.dhc.quant),
            )
        }),
    );
    let moe_pruning = format_moe_pruning_fingerprint(model.moe_top_p, model.moe_min_k);
    let arith = prefill_arith_tag(model.prefill_plan, model.has_indirect_experts());
    // CPU and GPU reductions affect both recurrent state and the next token.
    // Bump this tag only for incompatible arithmetic changes.
    format!(
        "xedeek-hf-fp32|dir={dir_fp}|gu={:?}|dn={:?}|kv={:?}|ple={ple_tag}|prec={prec_hash:016x}{moe_pruning}|ctx={}|vcap={}|l={}|h={}|layers=0..{}|arith={arith}",
        model.gu_quant,
        model.dn_quant,
        model.kv_quant,
        model.max_ctx,
        model.qsa_vram_cap_tokens,
        model.config.num_hidden_layers,
        model.config.hidden_size,
        model.config.num_hidden_layers,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_follow_align64_section_order() {
        let layout = StateLayout {
            gdn_conv_bytes: 100,
            gdn_rec_bytes: 64,
            qsa_num_pages: 1,
            qsa_k_bytes_per_layer: 70,
            qsa_s_bytes_per_layer: 10,
            qsa_idx_bytes_per_layer: 8,
            ple_hist_bytes: 5,
            total_bytes: 0,
        };
        let o = layout.offsets([true, false]);
        assert_eq!((o.gdn_conv, o.gdn_rec), (0, 128));
        let l0 = o.layers[0];
        assert_eq!((l0.k, l0.v, l0.k_scales, l0.v_scales), (192, 320, 448, 512));
        assert_eq!(l0.k_idx, Some(576));
        assert_eq!(o.layers[1].k, 640);
        assert_eq!(o.layers[1].k_idx, None);
        assert_eq!(o.ple_hist, o.layers[1].v_scales + 64);
        assert_eq!(o.total % 64, 0);
    }

    #[test]
    fn precision_digest_changes_on_single_layer_dhc_or_ple_or_lm_head_change() {
        let w4 = WeightQuant::W4A16G128;
        let q8 = WeightQuant::Q8G128;
        let base_layers = [((true, w4), (true, w4)), ((true, w4), (true, w4))];
        let d_base = compute_precision_digest(q8, (true, w4), Some((w4, w4)), base_layers);
        let d_same = compute_precision_digest(q8, (true, w4), Some((w4, w4)), base_layers);
        assert_eq!(d_base, d_same);

        // Single-layer attn_dhc or mlp_dhc flip must invalidate even when final_dhc is unchanged.
        let l1_attn_q8 = [((true, w4), (true, w4)), ((true, q8), (true, w4))];
        let l1_mlp_q8 = [((true, w4), (true, w4)), ((true, w4), (true, q8))];
        let d_l1_attn = compute_precision_digest(q8, (true, w4), Some((w4, w4)), l1_attn_q8);
        let d_l1_mlp = compute_precision_digest(q8, (true, w4), Some((w4, w4)), l1_mlp_q8);
        assert_ne!(d_l1_attn, d_base);
        assert_ne!(d_l1_mlp, d_base);
        assert_ne!(d_l1_attn, d_l1_mlp);

        // final_dhc inactive vs active, PLE val_proj flip, and lm_head flip must all diverge.
        let d_final_q8 = compute_precision_digest(q8, (true, q8), Some((w4, w4)), base_layers);
        let d_final_off = compute_precision_digest(q8, (false, w4), Some((w4, w4)), base_layers);
        let d_ple_val_q8 = compute_precision_digest(q8, (true, w4), Some((w4, q8)), base_layers);
        let d_lm_w4 = compute_precision_digest(w4, (true, w4), Some((w4, w4)), base_layers);
        let d_lm_w4g32 = compute_precision_digest(
            WeightQuant::W4A16G32Asym,
            (true, w4),
            Some((w4, w4)),
            base_layers,
        );
        assert_ne!(d_final_q8, d_base);
        assert_ne!(d_final_off, d_base);
        assert_ne!(d_ple_val_q8, d_base);
        assert_ne!(d_lm_w4, d_base);
        assert_ne!(d_lm_w4g32, d_base);
        assert_ne!(d_lm_w4g32, d_lm_w4);
    }

    #[test]
    fn moe_pruning_fingerprint_distinguishes_active_configs_and_keeps_default_empty() {
        let off = format_moe_pruning_fingerprint(1.0, 8);
        assert_eq!(off, "");
        assert_eq!(format_moe_pruning_fingerprint(1.5, 8), "");
        assert_eq!(format_moe_pruning_fingerprint(f32::NAN, 8), "");

        let p90_k2 = format_moe_pruning_fingerprint(0.9, 2);
        let p90_k2_dup = format_moe_pruning_fingerprint(0.9, 2);
        let p90_k4 = format_moe_pruning_fingerprint(0.9, 4);
        let p85_k2 = format_moe_pruning_fingerprint(0.85, 2);
        assert_eq!(p90_k2, p90_k2_dup);
        assert_ne!(p90_k2, off);
        assert_ne!(p90_k2, p90_k4);
        assert_ne!(p90_k2, p85_k2);
        assert_ne!(p90_k4, p85_k2);
    }

    #[test]
    fn prefill_arith_tag_isolates_fast_and_strict_bitwise_nvme_fingerprints() {
        assert_eq!(prefill_arith_tag(PrefillPlan::Chunked(512), false), 3);
        assert_eq!(prefill_arith_tag(PrefillPlan::Chunked(512), true), 4);
        assert_eq!(prefill_arith_tag(PrefillPlan::PageTail, true), 5);
    }

    #[test]
    fn match_nvme_meta_uses_longest_prefix_in_fast_and_chunk_aligned_in_strict_bitwise() {
        let dir = tempfile::tempdir().unwrap();
        let cache = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, "fp".into()).unwrap();
        let full: Vec<i32> = (100..774).collect();
        cache.store_bytes(&full[..512], vec![1u8; 64], None);
        cache.store_bytes(&full[..600], vec![2u8; 64], Some(999));
        cache.flush();

        let fast_partial =
            match_nvme_meta(&cache, PrefillPlan::Chunked(512), &full, true, 0).unwrap();
        assert_eq!(fast_partial.token_count, 600);

        let strict_partial =
            match_nvme_meta(&cache, PrefillPlan::PageTail, &full, true, 0).unwrap();
        assert_eq!(strict_partial.token_count, 512);

        let fast_exact =
            match_nvme_meta(&cache, PrefillPlan::Chunked(512), &full[..600], false, 0).unwrap();
        assert_eq!(
            (
                fast_exact.token_count,
                fast_exact.has_next_token,
                fast_exact.next_token
            ),
            (600, true, 999)
        );

        let strict_exact =
            match_nvme_meta(&cache, PrefillPlan::PageTail, &full[..600], false, 0).unwrap();
        assert_eq!(
            (
                strict_exact.token_count,
                strict_exact.has_next_token,
                strict_exact.next_token
            ),
            (600, true, 999)
        );
    }
}
