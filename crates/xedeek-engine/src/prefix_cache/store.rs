//! Prefix snapshot data model, L2 host-RAM radix LRU store, and L3 NVMe persistence helpers.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use xedeek_core::quant::kv_q4::KvQ4G32Spec;
use xedeek_l0::PinnedHostBuffer;

use crate::flash_next::model_types::{align64, FlashNextLoadOptions, LoadedModel, PleBackend};
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
pub use crate::kv::{build_checkpoints, MIN_EXACT_PREFIX_LEN};
use crate::kv::{DiskCheckpointMeta, NvmePrefixStore, NvmePrefixStoreConfig, RadixPrefixIndex};
use crate::EngineError;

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

/// Immutable checkpoint snapshot stored in L2 RAM and/or serialized to L3 NVMe.
#[derive(Debug, Clone)]
pub(crate) struct PrefixSnapshot {
    pub tokens: Vec<i32>,
    pub next_token: Option<i32>,
    pub tok_hist: [i32; 2],
    pub layout: StateLayout,
    pub state_bytes: Arc<Vec<u8>>,
    pub aux_tail: Option<AuxTailSnapshot>,
    pub hot_expert_sketch: Vec<u16>,
    pub lru_tick: u64,
    pub allow_l3: bool,
}

impl PrefixSnapshot {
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
            state_bytes: Arc::new(buf),
            aux_tail: self.aux_tail,
            hot_expert_sketch: self.hot_expert_sketch,
            lru_tick: self.lru_tick,
            allow_l3: self.allow_l3,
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
        PleBackend::Real { .. } => 10 * 4 * (cfg.hidden_size as usize) * 4,
        PleBackend::None => 0,
    };

    let mut cur = align64(align64(gdn_conv_bytes) + gdn_rec_bytes);
    for dl in model.layers.iter().filter(|dl| !dl.is_gdn) {
        cur = align64(align64(cur + qsa_k_bytes_per_layer) + qsa_k_bytes_per_layer);
        cur = align64(align64(cur + qsa_s_bytes_per_layer) + qsa_s_bytes_per_layer);
        if dl.qsa_k_idx_cache.addr != 0 && qsa_idx_bytes_per_layer > 0 {
            cur = align64(cur + qsa_idx_bytes_per_layer);
        }
    }
    StateLayout {
        gdn_conv_bytes,
        gdn_rec_bytes,
        qsa_num_pages,
        qsa_k_bytes_per_layer,
        qsa_s_bytes_per_layer,
        qsa_idx_bytes_per_layer,
        ple_hist_bytes,
        total_bytes: align64(cur + ple_hist_bytes),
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
        && meta.ple_hist_bytes as usize == exp.ple_hist_bytes
        && meta.state_bytes as usize == exp.total_bytes;
    ok.then_some(exp)
}

/// Byte-budgeted L2 host RAM snapshot store backed by [`RadixPrefixIndex`].
pub(crate) struct L2SnapshotStore {
    max_bytes: usize,
    used_bytes: usize,
    radix: Option<RadixPrefixIndex>,
    entries: HashMap<u64, Arc<PrefixSnapshot>>,
    page_entries: HashMap<usize, Vec<u64>>,
    page_hashes: HashMap<usize, u64>,
    short_entries: Vec<u64>,
    clock: u64,
    next_id: u64,
}

impl L2SnapshotStore {
    pub(crate) fn new(l2_cache_mb: usize) -> Result<Self, EngineError> {
        let max_bytes = l2_cache_mb.saturating_mul(1024 * 1024);
        let radix = (max_bytes > 0)
            .then(|| {
                RadixPrefixIndex::new((l2_cache_mb * 16).clamp(512, 65_536))
                    .map_err(|e| EngineError::Runtime(format!("L2 radix init failed: {e}")))
            })
            .transpose()?;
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

    pub(crate) const fn max_bytes(&self) -> usize {
        self.max_bytes
    }
    pub(crate) const fn used_bytes(&self) -> usize {
        self.used_bytes
    }
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
    pub(crate) fn next_tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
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

    pub(crate) fn find_exact(&mut self, tokens: &[i32]) -> Option<(u64, Arc<PrefixSnapshot>)> {
        let ids: &[u64] = if tokens.len() >= KV_PAGE_TOKENS {
            let last_page = *self
                .radix
                .as_mut()?
                .match_prefix(tokens)
                .l2_page_ids
                .last()?;
            self.page_entries.get(&last_page)?
        } else {
            &self.short_entries
        };
        ids.iter().find_map(|&id| {
            self.entries
                .get(&id)
                .filter(|s| s.tokens == tokens)
                .map(|s| (id, Arc::clone(s)))
        })
    }

    pub(crate) fn touch(&mut self, id: u64) {
        self.clock += 1;
        if let Some(existing) = self.entries.get(&id) {
            let mut updated = (**existing).clone();
            updated.lru_tick = self.clock;
            self.entries.insert(id, Arc::new(updated));
        }
    }

    pub(crate) fn match_longest_up_to(
        &mut self,
        prompt_ids: &[i32],
        max_prefix_len: usize,
        need_logits: bool,
        is_dflash2: bool,
    ) -> Option<(u64, Arc<PrefixSnapshot>)> {
        let cap = prompt_ids.len().min(max_prefix_len);
        let max_len = if need_logits {
            prompt_ids.len().saturating_sub(1).min(cap)
        } else {
            cap
        };
        if max_len < MIN_EXACT_PREFIX_LEN {
            return None;
        }
        let entries = &self.entries;
        let pick = |best: &mut Option<(u64, Arc<PrefixSnapshot>)>, ids: &[u64]| {
            for &id in ids {
                let Some(snap) = entries.get(&id) else {
                    continue;
                };
                let elen = snap.tokens.len();
                if elen > max_len || !prompt_ids.starts_with(&snap.tokens) {
                    continue;
                }
                if elen == prompt_ids.len()
                    && (need_logits
                        || snap.next_token.is_none()
                        || (is_dflash2 && snap.aux_tail.is_none()))
                {
                    continue;
                }
                if best.as_ref().is_none_or(|(_, b)| elen > b.tokens.len()) {
                    *best = Some((id, Arc::clone(snap)));
                }
            }
        };

        let mut best: Option<(u64, Arc<PrefixSnapshot>)> = None;
        if let Some(radix) = self.radix.as_mut() {
            let matched = radix.match_prefix(&prompt_ids[..max_len]);
            for &page_id in matched.l2_page_ids.iter().rev() {
                if let Some(ids) = self.page_entries.get(&page_id) {
                    pick(&mut best, ids);
                }
                if best.is_some() {
                    break;
                }
            }
        }
        if best.is_none() {
            pick(&mut best, &self.short_entries);
        }
        best
    }

    pub(crate) fn insert(&mut self, snap: Arc<PrefixSnapshot>) {
        if self.max_bytes == 0 || snap.byte_size() > self.max_bytes {
            return;
        }
        if let Some((old_id, old)) = self.find_exact(&snap.tokens) {
            self.used_bytes = self.used_bytes.saturating_sub(old.byte_size()) + snap.byte_size();
            self.entries.insert(old_id, snap);
            self.evict_until(self.max_bytes, Some(old_id));
            return;
        }
        self.evict_until(self.max_bytes.saturating_sub(snap.byte_size()), None);
        let id = self.next_id;
        self.next_id += 1;
        let bytes = snap.byte_size();

        if snap.tokens.len() >= KV_PAGE_TOKENS {
            let Some(radix) = self.radix.as_mut() else {
                return;
            };
            let (mut parent_h, mut last_page) = (0u64, 0usize);
            let mut evicted_pages = Vec::new();
            for block in snap.tokens.as_chunks::<KV_PAGE_TOKENS>().0 {
                let Ok(res) = radix.insert_block(parent_h, block) else {
                    return;
                };
                if res.inserted_new
                    && self
                        .page_hashes
                        .insert(res.l2_page_id, res.self_hash)
                        .is_some_and(|old_h| old_h != res.self_hash)
                {
                    evicted_pages.push(res.l2_page_id);
                }
                (parent_h, last_page) = (res.self_hash, res.l2_page_id);
            }
            for pid in evicted_pages {
                if let Some(ids) = self.page_entries.remove(&pid) {
                    for eid in ids {
                        if let Some(old) = self.entries.remove(&eid) {
                            self.used_bytes = self.used_bytes.saturating_sub(old.byte_size());
                        }
                    }
                }
            }
            self.page_entries.entry(last_page).or_default().push(id);
        } else {
            self.short_entries.push(id);
        }
        self.used_bytes += bytes;
        self.entries.insert(id, snap);
    }

    fn evict_until(&mut self, budget: usize, protect_id: Option<u64>) {
        while self.used_bytes > budget {
            let Some((&victim, _)) = self
                .entries
                .iter()
                .filter(|(id, _)| Some(**id) != protect_id)
                .min_by_key(|(_, s)| s.lru_tick)
            else {
                break;
            };
            if let Some(old) = self.entries.remove(&victim) {
                self.used_bytes = self.used_bytes.saturating_sub(old.byte_size());
                self.short_entries.retain(|&id| id != victim);
                for ids in self.page_entries.values_mut() {
                    ids.retain(|&id| id != victim);
                }
            }
        }
    }
}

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
    if meta.token_count as usize == prompt_ids.len() && is_dflash2 && !meta.has_aux {
        if prompt_ids.len() <= MIN_EXACT_PREFIX_LEN {
            return None;
        }
        // `need_logits = true` skips exact `elen == prompt_ids.len()` while permitting `len - 1`.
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
        state_bytes: Arc::new(state),
        aux_tail,
        hot_expert_sketch: meta.hot_expert_sketch.clone(),
        lru_tick: tick,
        allow_l3: true,
    }))
}

pub(crate) fn finalize_staged_checkpoint(
    staged: StagedSnapshot,
    stage_buf: Option<&PinnedHostBuffer>,
    l2: &mut L2SnapshotStore,
    nvme: Option<&NvmePrefixStore>,
    fingerprint: &str,
) {
    let snap = staged.into_snapshot(stage_buf);
    if snap.allow_l3 {
        if let Some(store) = nvme {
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
            meta.ple_hist_bytes = snap.layout.ple_hist_bytes as u64;
            meta.tok_hist = snap.tok_hist;
            meta.hot_expert_sketch.clone_from(&snap.hot_expert_sketch);
            store.store_async(
                meta,
                Some(Arc::clone(&snap.state_bytes)),
                snap.state_bytes.len(),
                snap.aux_tail.as_ref().map(|a| Arc::clone(&a.data)),
            );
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
        PleBackend::Real { state, .. } => state.backing.mode_name(),
        PleBackend::None => "none",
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
