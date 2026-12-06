//! L2 Host RAM radix prefix index + byte-budgeted LRU snapshot store.

use std::collections::HashMap;
use std::sync::Arc;

use crate::kv::{RadixPrefixIndex, KV_PAGE_TOKENS};

use super::types::{PrefixSnapshot, MIN_EXACT_PREFIX_LEN};
use crate::EngineError;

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
        let radix = if max_bytes > 0 {
            let max_pages = (l2_cache_mb * 16).clamp(512, 65_536);
            Some(
                RadixPrefixIndex::new(max_pages)
                    .map_err(|e| EngineError::Runtime(format!("L2 radix init failed: {e}")))?,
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
        if tokens.len() >= KV_PAGE_TOKENS {
            let radix = self.radix.as_mut()?;
            let matched = radix.match_prefix(tokens);
            let last_page = *matched.l2_page_ids.last()?;
            for &id in self.page_entries.get(&last_page)? {
                if let Some(s) = self.entries.get(&id).filter(|s| s.tokens == tokens) {
                    return Some((id, Arc::clone(s)));
                }
            }
            None
        } else {
            self.short_entries.iter().find_map(|&id| {
                self.entries
                    .get(&id)
                    .filter(|s| s.tokens == tokens)
                    .map(|s| (id, Arc::clone(s)))
            })
        }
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
        let is_usable = |snap: &PrefixSnapshot| -> bool {
            let elen = snap.tokens.len();
            if elen > max_len || !prompt_ids.starts_with(&snap.tokens) {
                return false;
            }
            if elen == prompt_ids.len()
                && (need_logits
                    || snap.next_token.is_none()
                    || (is_dflash2 && snap.aux_tail.is_none()))
            {
                return false;
            }
            true
        };

        let mut best: Option<(u64, Arc<PrefixSnapshot>)> = None;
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
                if best.is_some() {
                    break;
                }
            }
        }
        if best.is_none() {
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
            self.evict_over_budget(Some(old_id));
            return;
        }
        self.evict_for_bytes(snap.byte_size());
        let id = self.next_id;
        self.next_id += 1;
        let bytes = snap.byte_size();

        if snap.tokens.len() >= KV_PAGE_TOKENS {
            let Some(radix) = self.radix.as_mut() else {
                return;
            };
            let mut parent_h = 0u64;
            let mut last_page = 0usize;
            let mut evicted_pages = Vec::new();
            for block in snap.tokens.as_chunks::<KV_PAGE_TOKENS>().0 {
                let Ok(res) = radix.insert_block(parent_h, block) else {
                    return;
                };
                if res.inserted_new {
                    if let Some(old_h) = self.page_hashes.insert(res.l2_page_id, res.self_hash) {
                        if old_h != res.self_hash {
                            evicted_pages.push(res.l2_page_id);
                        }
                    }
                }
                parent_h = res.self_hash;
                last_page = res.l2_page_id;
            }
            for pid in evicted_pages {
                self.remove_page_entries(pid);
            }
            self.page_entries.entry(last_page).or_default().push(id);
        } else {
            self.short_entries.push(id);
        }
        self.used_bytes += bytes;
        self.entries.insert(id, snap);
    }

    fn remove_page_entries(&mut self, page_id: usize) {
        if let Some(ids) = self.page_entries.remove(&page_id) {
            for id in ids {
                if let Some(old) = self.entries.remove(&id) {
                    self.used_bytes = self.used_bytes.saturating_sub(old.byte_size());
                }
            }
        }
    }

    fn evict_for_bytes(&mut self, needed: usize) {
        while !self.entries.is_empty() && self.used_bytes + needed > self.max_bytes {
            let Some((&victim, _)) = self.entries.iter().min_by_key(|(_, s)| s.lru_tick) else {
                break;
            };
            self.remove_entry(victim);
        }
    }

    fn evict_over_budget(&mut self, protect_id: Option<u64>) {
        while self.entries.len() > 1 && self.used_bytes > self.max_bytes {
            let Some((&victim, _)) = self
                .entries
                .iter()
                .filter(|(id, _)| Some(**id) != protect_id)
                .min_by_key(|(_, s)| s.lru_tick)
            else {
                break;
            };
            self.remove_entry(victim);
        }
    }

    fn remove_entry(&mut self, victim_id: u64) {
        if let Some(old) = self.entries.remove(&victim_id) {
            self.used_bytes = self.used_bytes.saturating_sub(old.byte_size());
            self.short_entries.retain(|&id| id != victim_id);
            for ids in self.page_entries.values_mut() {
                ids.retain(|&id| id != victim_id);
            }
        }
    }
}
