//! Pure data types and layout helpers shared across `prefix_cache` submodules.

use std::sync::Arc;

use crate::kv::DiskCheckpointMeta;
use xedeek_core::quant::kv_q4::KvQ4G32Spec;
use xedeek_l0::PinnedHostBuffer;

use crate::flash_next::model_types::{align64, LoadedModel};
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;

pub use crate::kv::MIN_EXACT_PREFIX_LEN;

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

/// Captured DFlash2 auxiliary hidden-state tail window (`<= 8` rows).
#[derive(Debug, Clone)]
pub(crate) struct AuxTailSnapshot {
    pub data: Arc<[u16]>,
    pub start_pos: i32,
    pub rows: u32,
    pub num_aux_layers: u32,
}

/// Immutable checkpoint byte backing sharing zero-copy `Arc<Vec<u8>>` between L2 and L3.
#[derive(Debug, Clone)]
pub(crate) enum StateBytes {
    Owned(Arc<Vec<u8>>),
}

impl StateBytes {
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
        }
    }

    #[must_use]
    pub fn clone_arc(&self) -> Arc<Vec<u8>> {
        match self {
            Self::Owned(v) => Arc::clone(v),
        }
    }
}

impl core::ops::Deref for StateBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

/// Immutable checkpoint snapshot stored in L2 RAM and/or serialized to L3 NVMe.
#[derive(Debug, Clone)]
pub(crate) struct PrefixSnapshot {
    pub tokens: Vec<i32>,
    pub next_token: Option<i32>,
    pub tok_hist: [i32; 2],
    pub layout: StateLayout,
    pub state_bytes: StateBytes,
    pub aux_tail: Option<AuxTailSnapshot>,
    pub hot_expert_sketch: Vec<u16>,
    pub lru_tick: u64,
    pub persisted_to_l3: bool,
    pub allow_l3: bool,
}

impl PrefixSnapshot {
    /// Approximate host memory footprint in bytes for L2 budget accounting.
    #[must_use]
    pub fn byte_size(&self) -> usize {
        let aux_b = self.aux_tail.as_ref().map_or(0, |a| a.data.len() * 2);
        self.state_bytes.len() + self.tokens.len() * 4 + aux_b + self.hot_expert_sketch.len() * 2
    }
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
    pub aux_tail: Option<AuxTailSnapshot>,
    pub hot_expert_sketch: Vec<u16>,
    pub lru_tick: u64,
    pub allow_l3: bool,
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
            state_bytes: StateBytes::Owned(Arc::new(buf)),
            aux_tail: self.aux_tail,
            hot_expert_sketch: self.hot_expert_sketch,
            lru_tick: self.lru_tick,
            persisted_to_l3: false,
            allow_l3: self.allow_l3,
        }
    }
}

/// Computes exact aligned snapshot layout for `n_tok` tokens on `model`.
#[must_use]
pub(crate) fn compute_state_layout(model: &LoadedModel, n_tok: usize) -> StateLayout {
    let cfg = &model.config;
    let gdn_conv_bytes = if model.num_gdn_layers > 0 {
        model.num_gdn_layers * 4 * (cfg.gdn_qkv_dim() as usize) * 2
    } else {
        0
    };
    let gdn_rec_bytes = if model.num_gdn_layers > 0 {
        model.num_gdn_layers
            * (cfg.gdn_num_v_heads as usize)
            * (cfg.gdn_head_dim as usize).pow(2)
            * 4
    } else {
        0
    };
    let qsa_num_pages = n_tok.div_ceil(KV_PAGE_TOKENS);
    let n_kvh = cfg.num_key_value_heads as usize;
    let data_ht = KvQ4G32Spec::data_bytes_per_head_token(model.kv_quant, cfg.head_dim as usize);
    let scale_ht = KvQ4G32Spec::scale_halves_per_head_token(model.kv_quant, cfg.head_dim as usize);
    let qsa_k_bytes_per_layer = qsa_num_pages * n_kvh * KV_PAGE_TOKENS * data_ht;
    let qsa_s_bytes_per_layer = qsa_num_pages * n_kvh * KV_PAGE_TOKENS * scale_ht * 2;
    let qsa_idx_bytes_per_layer = if cfg.qsa_indexer_heads > 0 && cfg.qsa_compress > 0 {
        n_tok.div_ceil(cfg.qsa_compress as usize) * (cfg.qsa_indexer_head_dim as usize) * 4
    } else {
        0
    };
    let ple_hist_bytes = match &model.ple {
        crate::flash_next::model_types::PleBackend::Real { .. } => {
            10 * 4 * (cfg.hidden_size as usize) * 4
        }
        crate::flash_next::model_types::PleBackend::None => 0,
    };

    let mut cur = align64(gdn_conv_bytes);
    cur = align64(cur + gdn_rec_bytes);
    for dl in model.layers.iter() {
        if dl.is_gdn {
            continue;
        }
        cur = align64(cur + qsa_k_bytes_per_layer);
        cur = align64(cur + qsa_k_bytes_per_layer);
        cur = align64(cur + qsa_s_bytes_per_layer);
        cur = align64(cur + qsa_s_bytes_per_layer);
        if dl.qsa_k_idx_cache.addr != 0 && qsa_idx_bytes_per_layer > 0 {
            cur = align64(cur + qsa_idx_bytes_per_layer);
        }
    }
    cur = align64(cur + ple_hist_bytes);
    StateLayout {
        gdn_conv_bytes,
        gdn_rec_bytes,
        qsa_num_pages,
        qsa_k_bytes_per_layer,
        qsa_s_bytes_per_layer,
        qsa_idx_bytes_per_layer,
        ple_hist_bytes,
        total_bytes: cur,
    }
}

/// Validates that a loaded L3 [`DiskCheckpointMeta`] matches `model`'s exact layout.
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
        && meta.real_ple_hist_bytes as usize == exp.ple_hist_bytes
        && meta.state_bytes as usize == exp.total_bytes;
    ok.then_some(exp)
}
