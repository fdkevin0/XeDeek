//! Page-granularity zero-copy COW Radix prefix index (`RadixPrefixTree`) backed by
//! [`crate::kv::MultiSlotPagePool`].
//!
//! Indexes immutable full 64-token physical KV pages (and optional checkpoint tail pages)
//! keyed by exact token IDs plus every overlapping [`MultimodalSpanKey`], isolated by model
//! prefix fingerprint. Supports both pure-attention models (`0 B` state copy) and hybrid
//! GDN/Mamba-2/QSA models (attaching exact recurrent checkpoints to matched prefix nodes).

use std::collections::HashMap;

use xedeek_runtime::api::MultimodalSpanKey;

use crate::kv::{KvError, KvPagePool, KV_PAGE_TOKENS, MIN_EXACT_PREFIX_LEN};

/// Default upper bound on host-side recurrent state checkpoints retained in [`RadixPrefixTree`].
pub const DEFAULT_RADIX_RECURRENT_CAP: usize = 8;

/// Page-aligned block key inside [`RadixPrefixTree`].
///
/// Equality compares both exact token IDs and every overlapping [`MultimodalSpanKey`] so
/// identical-length prompts with different images (or literal `<|image_pad|>` text) never collide.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RadixBlockKey {
    tokens: Vec<i32>,
    spans: Vec<MultimodalSpanKey>,
}

impl RadixBlockKey {
    /// Number of tokens covered by this page block (`1..=KV_PAGE_TOKENS`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Returns `true` when this page block covers zero tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Extracts the block key for logical page `page_idx` covering `len` tokens (`1..=64`).
    #[must_use]
    pub fn for_page(
        prompt_ids: &[i32],
        all_spans: &[MultimodalSpanKey],
        page_idx: usize,
        len: usize,
    ) -> Self {
        let page_start = page_idx * KV_PAGE_TOKENS;
        let page_end = page_start + len;
        let mut spans: Vec<MultimodalSpanKey> = all_spans
            .iter()
            .copied()
            .filter(|s| s.token_offset < page_end && s.token_offset + s.num_tokens > page_start)
            .collect();
        spans.sort_by_key(|s| s.token_offset);
        Self {
            tokens: prompt_ids[page_start..page_end].to_vec(),
            spans,
        }
    }

    /// Computes longest common prefix length within this page against `query_tokens` (starting at
    /// `page_start`), clamping at the first mismatched [`MultimodalSpanKey`].
    #[must_use]
    fn overlap_len(
        &self,
        page_start: usize,
        query_tokens: &[i32],
        query_spans: &[MultimodalSpanKey],
    ) -> usize {
        let mut lcp = self
            .tokens
            .iter()
            .zip(query_tokens)
            .take_while(|(a, b)| a == b)
            .count();
        if lcp == 0 {
            return 0;
        }
        let page_end = page_start + lcp;
        let mut si = self.spans.iter().filter(|s| s.token_offset < page_end);
        let mut qi = query_spans
            .iter()
            .filter(|s| s.token_offset < page_end && s.token_offset + s.num_tokens > page_start);
        loop {
            match (si.next(), qi.next()) {
                (Some(a), Some(b)) if a == b => {}
                (Some(a), Some(b)) => {
                    let cut = a.token_offset.min(b.token_offset);
                    lcp = lcp.min(cut.saturating_sub(page_start));
                    break;
                }
                (Some(a), None) => {
                    lcp = lcp.min(a.token_offset.saturating_sub(page_start));
                    break;
                }
                (None, Some(b)) => {
                    lcp = lcp.min(b.token_offset.saturating_sub(page_start));
                    break;
                }
                (None, None) => break,
            }
        }
        lcp
    }
}

/// Lightweight recurrent-state checkpoint (`StateArena` GDN/Mamba-2/PLE/QSA-idx bytes + 2-token
/// history) stored at a [`RadixPrefixTree`] node for exact hybrid-model zero-copy KV sharing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecurrentCheckpoint {
    /// Serialized `StateArena` recurrent/index segment bytes captured at this exact prefix length.
    pub state_bytes: Vec<u8>,
    /// Last 2 prompt tokens (`slot_tok_hist`) for PLE / DHC continuity.
    pub tok_hist: [i32; 2],
}

/// Options controlling how [`RadixPrefixTree::insert_prefix`] registers a prefix path.
#[derive(Debug, Clone, Default)]
pub struct RadixInsertOpts {
    /// When `true`, also index a non-empty partial tail page (`tokens.len() % 64 != 0`).
    pub include_partial_tail: bool,
    /// Optional exact target argmax token following `tokens` (for exact greedy hits).
    pub next_argmax: Option<i32>,
    /// Optional exact recurrent-state checkpoint captured at `tokens.len()` (for hybrid models).
    pub recurrent: Option<RecurrentCheckpoint>,
}

/// Query descriptor for [`RadixPrefixTree::peek_match`] and [`RadixPrefixTree::lookup_and_touch`].
#[derive(Debug, Clone, Copy)]
pub struct RadixQuery<'a> {
    /// Incoming prompt token IDs.
    pub prompt_ids: &'a [i32],
    /// Sorted multimodal span keys attached to `prompt_ids`.
    pub spans: &'a [MultimodalSpanKey],
    /// Upper bound on restored tokens (`<= prompt_ids.len()`).
    pub max_restore_tokens: usize,
    /// `true` when the caller requires logits for the final prompt token (disables exact-hit skip).
    pub need_logits: bool,
    /// `true` when matching into a partial tail page (triggering single-page COW on divergence) is permitted.
    pub allow_partial_tail: bool,
    /// `true` for hybrid models (GDN/Mamba-2/QSA) requiring an exact [`RecurrentCheckpoint`] at match end.
    pub require_recurrent: bool,
    /// Minimum matched tokens required to accept a hit (typically `MIN_EXACT_PREFIX_LEN`).
    pub min_match_tokens: usize,
}

impl<'a> RadixQuery<'a> {
    /// Builds a standard query for pure-attention models (full + partial-tail COW sharing).
    #[must_use]
    pub const fn pure_attention(
        prompt_ids: &'a [i32],
        spans: &'a [MultimodalSpanKey],
        need_logits: bool,
    ) -> Self {
        Self {
            prompt_ids,
            spans,
            max_restore_tokens: prompt_ids.len(),
            need_logits,
            allow_partial_tail: true,
            require_recurrent: false,
            min_match_tokens: MIN_EXACT_PREFIX_LEN,
        }
    }
}

/// Matched prefix returned by [`RadixPrefixTree::peek_match`] / [`RadixPrefixTree::lookup_and_touch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RadixMatch {
    /// Physical KV page IDs to attach zero-copy into the slot's page table.
    pub phys_pages: Vec<i32>,
    /// Exact number of valid cached tokens covered by `phys_pages`.
    pub matched_tokens: usize,
    /// Exact target argmax next token when `matched_tokens == prompt_ids.len() && !need_logits`.
    pub exact_next_token: Option<i32>,
    /// Exact recurrent state checkpoint to restore into the target slot (hybrid models only).
    pub recurrent: Option<RecurrentCheckpoint>,
}

/// Aggregate telemetry counters for [`RadixPrefixTree`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RadixPrefixStats {
    /// Current number of physical KV pages pinned inside the Radix prefix index.
    pub cached_pages: usize,
    /// Current number of host-side recurrent checkpoints attached to Radix nodes.
    pub recurrent_snapshots: usize,
    /// Cumulative zero-copy Radix prefix hits served.
    pub zero_copy_hits: u64,
    /// Cumulative prompt tokens restored via zero-copy Radix sharing.
    pub zero_copy_tokens: u64,
    /// Cumulative physical KV pages mapped zero-copy via Radix sharing.
    pub zero_copy_pages_matched: u64,
    /// Cumulative Radix nodes evicted (LRU unpinned or explicit eviction).
    pub evictions: u64,
}

struct TailMatch {
    lcp: usize,
    last_used: u64,
    child_id: usize,
    phys: i32,
    next_tok: Option<i32>,
    recurrent: Option<RecurrentCheckpoint>,
}

#[derive(Debug, Clone)]
struct RadixNode {
    parent: Option<usize>,
    key: Option<RadixBlockKey>,
    phys_page: Option<i32>,
    last_used: u64,
    exact_next_argmax: Option<i32>,
    recurrent: Option<RecurrentCheckpoint>,
    children: HashMap<RadixBlockKey, usize>,
}

impl RadixNode {
    fn root() -> Self {
        Self {
            parent: None,
            key: None,
            phys_page: None,
            last_used: 0,
            exact_next_argmax: None,
            recurrent: None,
            children: HashMap::new(),
        }
    }

    fn is_leaf(&self) -> bool {
        self.parent.is_some() && self.children.is_empty()
    }
}

/// Arena-indexed page-granularity Radix prefix tree managing L1 physical KV page pins in
/// [`KvPagePool`] with LRU eviction and model-fingerprint + multimodal-span isolation.
#[derive(Debug, Clone)]
pub struct RadixPrefixTree {
    fingerprint_hash: u64,
    nodes: Vec<Option<RadixNode>>,
    free_node_ids: Vec<usize>,
    cached_pages: usize,
    recurrent_snapshots: usize,
    max_recurrent_snapshots: usize,
    clock: u64,
    zero_copy_hits: u64,
    zero_copy_tokens: u64,
    zero_copy_pages_matched: u64,
    evictions: u64,
}

impl Default for RadixPrefixTree {
    fn default() -> Self {
        Self::new(0)
    }
}

impl RadixPrefixTree {
    /// Creates an empty [`RadixPrefixTree`] isolated to `fingerprint_hash`.
    #[must_use]
    pub fn new(fingerprint_hash: u64) -> Self {
        Self::with_recurrent_cap(fingerprint_hash, DEFAULT_RADIX_RECURRENT_CAP)
    }

    /// Creates an empty [`RadixPrefixTree`] with an explicit cap on retained recurrent checkpoints.
    #[must_use]
    pub fn with_recurrent_cap(fingerprint_hash: u64, max_recurrent_snapshots: usize) -> Self {
        Self {
            fingerprint_hash,
            nodes: vec![Some(RadixNode::root())],
            free_node_ids: Vec::new(),
            cached_pages: 0,
            recurrent_snapshots: 0,
            max_recurrent_snapshots: max_recurrent_snapshots.max(1),
            clock: 0,
            zero_copy_hits: 0,
            zero_copy_tokens: 0,
            zero_copy_pages_matched: 0,
            evictions: 0,
        }
    }

    /// Active model prefix fingerprint digest.
    #[must_use]
    pub const fn fingerprint_hash(&self) -> u64 {
        self.fingerprint_hash
    }

    /// Current number of cached physical KV page nodes pinned by this index.
    #[must_use]
    pub const fn cached_pages(&self) -> usize {
        self.cached_pages
    }

    /// Aggregate telemetry snapshot for this Radix prefix index.
    #[must_use]
    pub const fn stats(&self) -> RadixPrefixStats {
        RadixPrefixStats {
            cached_pages: self.cached_pages,
            recurrent_snapshots: self.recurrent_snapshots,
            zero_copy_hits: self.zero_copy_hits,
            zero_copy_tokens: self.zero_copy_tokens,
            zero_copy_pages_matched: self.zero_copy_pages_matched,
            evictions: self.evictions,
        }
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn alloc_node(&mut self, node: RadixNode) -> usize {
        if let Some(id) = self.free_node_ids.pop() {
            self.nodes[id] = Some(node);
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(Some(node));
            id
        }
    }

    /// Updates the model fingerprint; if changed, clears all entries and releases their pool refs.
    pub fn sync_fingerprint<P: KvPagePool + ?Sized>(
        &mut self,
        pool: &mut P,
        fingerprint_hash: u64,
    ) -> usize {
        if self.fingerprint_hash == fingerprint_hash {
            return 0;
        }
        self.fingerprint_hash = fingerprint_hash;
        self.clear(pool)
    }

    /// Releases every page reference held by this Radix tree and resets it to empty.
    ///
    /// Pages still pinned by active slots (`refcount > 1`) stay alive until those slots drop them.
    pub fn clear<P: KvPagePool + ?Sized>(&mut self, pool: &mut P) -> usize {
        let mut freed = 0usize;
        for id in (1..self.nodes.len()).rev() {
            if let Some(node) = self.nodes[id].take() {
                if let Some(phys) = node.phys_page {
                    freed += usize::from(pool.release_page(phys));
                }
            }
        }
        self.nodes.truncate(1);
        if let Some(root) = self.nodes[0].as_mut() {
            root.children.clear();
        }
        self.free_node_ids.clear();
        self.cached_pages = 0;
        self.recurrent_snapshots = 0;
        freed
    }

    /// Counts how many physical pages in this tree can be immediately reclaimed by LRU unpinned
    /// leaf eviction without affecting any page pinned by an active slot (`refcount > 1`).
    #[must_use]
    pub fn reclaimable_pages<P: KvPagePool + ?Sized>(&self, pool: &P) -> usize {
        let n = self.nodes.len();
        let mut child_cnt = vec![0usize; n];
        for (id, opt) in self.nodes.iter().enumerate().skip(1) {
            if let Some(node) = opt {
                child_cnt[id] = node.children.len();
            }
        }
        let mut stack: Vec<usize> = (1..n)
            .filter(|&id| {
                self.nodes[id].as_ref().is_some_and(|node| {
                    child_cnt[id] == 0 && node.phys_page.is_some_and(|p| pool.page_refcount(p) == 1)
                })
            })
            .collect();
        let mut count = 0usize;
        while let Some(id) = stack.pop() {
            count += 1;
            if let Some(parent_id) = self.nodes[id].as_ref().and_then(|node| node.parent) {
                if parent_id == 0 {
                    continue;
                }
                child_cnt[parent_id] = child_cnt[parent_id].saturating_sub(1);
                if child_cnt[parent_id] == 0
                    && self.nodes[parent_id]
                        .as_ref()
                        .and_then(|p| p.phys_page)
                        .is_some_and(|phys| pool.page_refcount(phys) == 1)
                {
                    stack.push(parent_id);
                }
            }
        }
        count
    }

    fn remove_leaf<P: KvPagePool + ?Sized>(&mut self, id: usize, pool: &mut P) -> bool {
        let Some(node) = self.nodes[id].take() else {
            return false;
        };
        if let (Some(pid), Some(key)) = (node.parent, node.key.as_ref()) {
            if let Some(parent) = self.nodes[pid].as_mut() {
                parent.children.remove(key);
            }
        }
        self.free_node_ids.push(id);
        self.cached_pages = self.cached_pages.saturating_sub(1);
        if node.recurrent.is_some() {
            self.recurrent_snapshots = self.recurrent_snapshots.saturating_sub(1);
        }
        self.evictions += 1;
        node.phys_page.is_some_and(|p| pool.release_page(p))
    }

    fn select_lru_leaf<P: KvPagePool + ?Sized>(
        &self,
        pool: &P,
        unpinned_only: bool,
    ) -> Option<usize> {
        self.nodes
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(id, opt)| {
                let node = opt.as_ref()?;
                if !node.is_leaf() {
                    return None;
                }
                if unpinned_only && node.phys_page.is_none_or(|p| pool.page_refcount(p) != 1) {
                    return None;
                }
                Some((node.last_used, id))
            })
            .min()
            .map(|(_, id)| id)
    }

    /// Evicts LRU unpinned (`refcount == 1`) leaf nodes until `pool.free_pages() >= target_free_pages`.
    /// Returns the number of pages freed back to `pool`.
    pub fn evict_lru_unpinned<P: KvPagePool + ?Sized>(
        &mut self,
        pool: &mut P,
        target_free_pages: usize,
    ) -> usize {
        let mut freed = 0usize;
        while pool.free_pages() < target_free_pages {
            let Some(victim) = self.select_lru_leaf(pool, true) else {
                break;
            };
            freed += usize::from(self.remove_leaf(victim, pool));
        }
        freed
    }

    /// Evicts up to `max_entries` LRU leaf entries from the Radix index regardless of active slot
    /// pins, returning `(entries_evicted, pages_freed_to_pool)`.
    ///
    /// Pages still pinned by active slots remain alive (`refcount >= 1`) and are freed only when
    /// the last active slot releases them.
    pub fn evict_lru_entries<P: KvPagePool + ?Sized>(
        &mut self,
        pool: &mut P,
        max_entries: usize,
    ) -> (usize, usize) {
        let (mut evicted, mut freed) = (0usize, 0usize);
        while evicted < max_entries {
            let Some(victim) = self.select_lru_leaf(pool, false) else {
                break;
            };
            freed += usize::from(self.remove_leaf(victim, pool));
            evicted += 1;
        }
        (evicted, freed)
    }

    fn trim_recurrent_snapshots(&mut self, protect_id: usize) {
        while self.recurrent_snapshots > self.max_recurrent_snapshots {
            let victim = self
                .nodes
                .iter()
                .enumerate()
                .skip(1)
                .filter_map(|(id, opt)| {
                    if id == protect_id {
                        return None;
                    }
                    let node = opt.as_ref()?;
                    node.recurrent.as_ref()?;
                    Some((node.last_used, id))
                })
                .min()
                .map(|(_, id)| id);
            let Some(vid) = victim else {
                break;
            };
            if let Some(node) = self.nodes[vid].as_mut() {
                if node.recurrent.take().is_some() {
                    self.recurrent_snapshots = self.recurrent_snapshots.saturating_sub(1);
                }
            }
        }
    }

    /// Registers `tokens`'s completed full 64-token pages (and optional partial tail checkpoint)
    /// into the Radix prefix tree, retaining newly inserted physical pages in `pool`.
    ///
    /// Returns the number of newly inserted Radix nodes.
    pub fn insert_prefix<P: KvPagePool + ?Sized>(
        &mut self,
        pool: &mut P,
        tokens: &[i32],
        spans: &[MultimodalSpanKey],
        page_table: &[i32],
        opts: RadixInsertOpts,
    ) -> Result<usize, KvError> {
        let full_pages = tokens.len() / KV_PAGE_TOKENS;
        let rem = tokens.len() % KV_PAGE_TOKENS;
        let add_partial =
            opts.include_partial_tail && rem > 0 && tokens.len() >= MIN_EXACT_PREFIX_LEN;
        let total_pages = full_pages + usize::from(add_partial);
        if total_pages == 0 || page_table.len() < total_pages {
            return Ok(0);
        }

        let now = self.tick();
        let mut cur = 0usize;
        let mut inserted = 0usize;
        for (page_idx, &phys) in page_table.iter().enumerate().take(total_pages) {
            let len = if page_idx < full_pages {
                KV_PAGE_TOKENS
            } else {
                rem
            };
            let key = RadixBlockKey::for_page(tokens, spans, page_idx, len);
            let existing = self.nodes[cur]
                .as_ref()
                .and_then(|n| n.children.get(&key).copied());
            cur = if let Some(child_id) = existing {
                if let Some(child) = self.nodes[child_id].as_mut() {
                    child.last_used = now;
                }
                child_id
            } else {
                pool.retain_page(phys)?;
                let child_id = self.alloc_node(RadixNode {
                    parent: Some(cur),
                    key: Some(key.clone()),
                    phys_page: Some(phys),
                    last_used: now,
                    exact_next_argmax: None,
                    recurrent: None,
                    children: HashMap::new(),
                });
                if let Some(parent) = self.nodes[cur].as_mut() {
                    parent.children.insert(key, child_id);
                }
                self.cached_pages += 1;
                inserted += 1;
                child_id
            };
        }

        let exact_end = total_pages == full_pages && rem == 0 || add_partial;
        if exact_end && cur != 0 {
            if let Some(term) = self.nodes[cur].as_mut() {
                if opts.next_argmax.is_some() {
                    term.exact_next_argmax = opts.next_argmax;
                }
                if let Some(rec) = opts.recurrent {
                    let was_none = term.recurrent.is_none();
                    term.recurrent = Some(rec);
                    if was_none {
                        self.recurrent_snapshots += 1;
                    }
                }
            }
            self.trim_recurrent_snapshots(cur);
        }
        Ok(inserted)
    }

    fn find_best_tail_child(
        &self,
        cur: usize,
        page_start: usize,
        q_tail: &[i32],
        query: &RadixQuery<'_>,
    ) -> Option<TailMatch> {
        let parent = self.nodes[cur].as_ref()?;
        let mut best: Option<TailMatch> = None;
        for &child_id in parent.children.values() {
            let Some(child) = self.nodes[child_id].as_ref() else {
                continue;
            };
            let (Some(key), Some(phys)) = (child.key.as_ref(), child.phys_page) else {
                continue;
            };
            let lcp = key.overlap_len(page_start, q_tail, query.spans);
            if lcp == 0 {
                continue;
            }
            let exact_node = lcp == key.len();
            if query.require_recurrent && (!exact_node || child.recurrent.is_none()) {
                continue;
            }
            if !query.allow_partial_tail && !exact_node {
                continue;
            }
            let is_better = best.as_ref().is_none_or(|b| {
                (lcp, child.last_used, child_id) > (b.lcp, b.last_used, b.child_id)
            });
            if is_better {
                best = Some(TailMatch {
                    lcp,
                    last_used: child.last_used,
                    child_id,
                    phys,
                    next_tok: exact_node.then_some(child.exact_next_argmax).flatten(),
                    recurrent: exact_node.then(|| child.recurrent.clone()).flatten(),
                });
            }
        }
        best
    }

    fn find_match_path(&self, query: &RadixQuery<'_>) -> Option<(Vec<usize>, RadixMatch)> {
        let cap = query.max_restore_tokens.min(query.prompt_ids.len());
        if cap == 0 || cap < query.min_match_tokens {
            return None;
        }
        let (mut cur, mut path, mut phys_pages, mut matched_tokens) =
            (0usize, Vec::new(), Vec::new(), 0usize);
        let mut best_recurrent: Option<(usize, usize, Option<i32>, RecurrentCheckpoint)> = None;

        for page_idx in 0..(cap / KV_PAGE_TOKENS) {
            let key =
                RadixBlockKey::for_page(query.prompt_ids, query.spans, page_idx, KV_PAGE_TOKENS);
            let Some(&child_id) = self.nodes[cur].as_ref()?.children.get(&key) else {
                break;
            };
            let child = self.nodes[child_id].as_ref()?;
            let phys = child.phys_page?;
            path.push(child_id);
            phys_pages.push(phys);
            matched_tokens += KV_PAGE_TOKENS;
            if let Some(rec) = child.recurrent.as_ref() {
                best_recurrent = Some((
                    path.len(),
                    matched_tokens,
                    child.exact_next_argmax,
                    rec.clone(),
                ));
            }
            cur = child_id;
        }

        let rem = cap.saturating_sub(matched_tokens);
        if rem > 0 && (query.allow_partial_tail || query.require_recurrent) {
            let q_tail = &query.prompt_ids[matched_tokens..matched_tokens + rem];
            if let Some(tail) = self.find_best_tail_child(cur, matched_tokens, q_tail, query) {
                path.push(tail.child_id);
                phys_pages.push(tail.phys);
                matched_tokens += tail.lcp;
                if let Some(r) = tail.recurrent {
                    best_recurrent = Some((path.len(), matched_tokens, tail.next_tok, r));
                }
            }
        }

        if query.require_recurrent {
            let (depth, toks, next_tok, rec) = best_recurrent?;
            path.truncate(depth);
            phys_pages.truncate(depth);
            matched_tokens = toks;
            let exact_hit = matched_tokens == query.prompt_ids.len();
            let exact_next_token = next_tok.filter(|_| exact_hit && !query.need_logits);
            if (exact_hit && exact_next_token.is_none()) || matched_tokens < query.min_match_tokens
            {
                return None;
            }
            return Some((
                path,
                RadixMatch {
                    phys_pages,
                    matched_tokens,
                    exact_next_token,
                    recurrent: Some(rec),
                },
            ));
        }

        if matched_tokens == query.prompt_ids.len() {
            let term_next = path
                .last()
                .and_then(|&id| self.nodes[id].as_ref())
                .and_then(|n| {
                    let tail_len = matched_tokens.saturating_sub((path.len() - 1) * KV_PAGE_TOKENS);
                    (tail_len == n.key.as_ref()?.len()).then_some(n.exact_next_argmax)?
                })
                .filter(|_| !query.need_logits);
            if let Some(tok) = term_next {
                return (matched_tokens >= query.min_match_tokens).then_some((
                    path,
                    RadixMatch {
                        phys_pages,
                        matched_tokens,
                        exact_next_token: Some(tok),
                        recurrent: None,
                    },
                ));
            }
            matched_tokens -= 1;
            let need_pages = matched_tokens.div_ceil(KV_PAGE_TOKENS);
            path.truncate(need_pages);
            phys_pages.truncate(need_pages);
        }

        (matched_tokens >= query.min_match_tokens).then_some((
            path,
            RadixMatch {
                phys_pages,
                matched_tokens,
                exact_next_token: None,
                recurrent: None,
            },
        ))
    }

    /// Read-only prefix lookup (does not mutate LRU timestamps or hit counters).
    #[must_use]
    pub fn peek_match(&self, query: RadixQuery<'_>) -> Option<RadixMatch> {
        self.find_match_path(&query).map(|(_, m)| m)
    }

    /// Matches the longest reusable prefix, updating LRU timestamps and zero-copy hit telemetry.
    pub fn lookup_and_touch(&mut self, query: RadixQuery<'_>) -> Option<RadixMatch> {
        let (path, matched) = self.find_match_path(&query)?;
        let now = self.tick();
        for id in path {
            if let Some(node) = self.nodes[id].as_mut() {
                node.last_used = now;
            }
        }
        self.zero_copy_hits += 1;
        self.zero_copy_tokens += matched.matched_tokens as u64;
        self.zero_copy_pages_matched += matched.phys_pages.len() as u64;
        Some(matched)
    }

    /// Verifies Radix tree structural and refcount conservation invariants against `pool`.
    pub fn check_invariants(
        &self,
        pool: &crate::kv::MultiSlotPagePool,
    ) -> Result<(), &'static str> {
        pool.check_invariants()?;
        let mut live_nodes = 0usize;
        let mut rec_nodes = 0usize;
        let mut radix_refs = vec![0u32; pool.total_pages()];
        for (id, opt) in self.nodes.iter().enumerate().skip(1) {
            let Some(node) = opt else {
                continue;
            };
            live_nodes += 1;
            if node.recurrent.is_some() {
                rec_nodes += 1;
            }
            let Some(phys) = node.phys_page else {
                return Err("non-root RadixNode missing phys_page");
            };
            let Ok(p_idx) = usize::try_from(phys) else {
                return Err("negative phys_page in RadixNode");
            };
            if p_idx >= radix_refs.len() || pool.page_refcount(phys) == 0 {
                return Err("dangling phys_page in RadixNode");
            }
            radix_refs[p_idx] += 1;
            let (Some(pid), Some(key)) = (node.parent, node.key.as_ref()) else {
                return Err("non-root RadixNode missing parent or key");
            };
            let parent_links = self
                .nodes
                .get(pid)
                .and_then(Option::as_ref)
                .and_then(|p| p.children.get(key))
                .copied()
                == Some(id);
            if !parent_links {
                return Err("RadixNode parent-child linkage corrupted");
            }
        }
        if live_nodes != self.cached_pages || rec_nodes != self.recurrent_snapshots {
            return Err("RadixPrefixTree cached_pages or recurrent_snapshots counter drift");
        }
        for (p_idx, &rr) in radix_refs.iter().enumerate() {
            let slot_refs: u32 = (0..pool.max_slots())
                .map(|s| {
                    pool.page_table(s)
                        .iter()
                        .filter(|&&p| p == p_idx as i32)
                        .count() as u32
                })
                .sum();
            if rr + slot_refs != pool.page_refcount(p_idx as i32) {
                return Err("Radix + Slot refcounts do not equal physical page refcount");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::MultiSlotPagePool;

    fn mk_span(offset: usize, num_tokens: usize, tag: u8) -> MultimodalSpanKey {
        MultimodalSpanKey {
            token_offset: offset,
            num_tokens,
            grid_thw: [1, 4, 4],
            content_hash: [tag; 16],
        }
    }

    fn alloc_and_insert_prompt(
        pool: &mut MultiSlotPagePool,
        tree: &mut RadixPrefixTree,
        slot: usize,
        tokens: &[i32],
        spans: &[MultimodalSpanKey],
        opts: RadixInsertOpts,
    ) -> usize {
        pool.ensure_tokens(slot, tokens.len()).unwrap();
        let pt = pool.page_table(slot).to_vec();
        tree.insert_prefix(pool, tokens, spans, &pt, opts).unwrap()
    }

    #[test]
    fn radix_prefix_isolates_multimodal_images_and_model_fingerprints() {
        let mut pool = MultiSlotPagePool::new(16, 8, 4).unwrap();
        let mut tree = RadixPrefixTree::new(0x1111_2222);

        let prompt: Vec<i32> = (0..128).collect();
        let span_a = mk_span(8, 4, 0xAA);
        let span_b = mk_span(8, 4, 0xBB);

        assert_eq!(
            alloc_and_insert_prompt(
                &mut pool,
                &mut tree,
                0,
                &prompt,
                &[span_a],
                RadixInsertOpts {
                    next_argmax: Some(777),
                    ..Default::default()
                },
            ),
            2
        );
        tree.check_invariants(&pool).unwrap();

        // Same image hits both pages zero-copy (exact greedy returns next_argmax).
        let hit_a = tree
            .lookup_and_touch(RadixQuery::pure_attention(&prompt, &[span_a], false))
            .unwrap();
        assert_eq!(hit_a.matched_tokens, 128);
        assert_eq!(hit_a.exact_next_token, Some(777));
        assert_eq!(hit_a.phys_pages, pool.page_table(0));

        // Identical tokens with a different image of identical resolution MUST NOT collide!
        assert!(tree
            .peek_match(RadixQuery::pure_attention(&prompt, &[span_b], false))
            .is_none());
        // Literal `<|image_pad|>` text prompt (no spans) MUST NOT collide!
        assert!(tree
            .peek_match(RadixQuery::pure_attention(&prompt, &[], false))
            .is_none());

        // Fingerprint mismatch clears tree and releases its refs without freeing slot 0's pages.
        pool.reset_slot(0);
        assert_eq!(pool.free_pages(), 14);
        assert_eq!(tree.sync_fingerprint(&mut pool, 0x9999_8888), 2);
        assert_eq!(pool.free_pages(), 16);
        assert_eq!(tree.cached_pages(), 0);
        tree.check_invariants(&pool).unwrap();
    }

    #[test]
    fn radix_eviction_preserves_active_slot_pinned_pages_and_frees_on_last_drop() {
        let mut pool = MultiSlotPagePool::new(8, 4, 2).unwrap();
        let mut tree = RadixPrefixTree::new(1);

        let prompt: Vec<i32> = (0..128).collect();
        alloc_and_insert_prompt(
            &mut pool,
            &mut tree,
            0,
            &prompt,
            &[],
            RadixInsertOpts::default(),
        );
        let p0 = pool.page_table(0)[0];
        let p1 = pool.page_table(0)[1];
        // Refcount = 2 each (slot 0 + radix tree); 0 reclaimable while slot 0 holds them.
        assert_eq!((pool.page_refcount(p0), pool.page_refcount(p1)), (2, 2));
        assert_eq!(tree.reclaimable_pages(&pool), 0);

        // Explicit L1 eviction drops radix refs (2 -> 1); active slot 0 keeps both pages alive!
        assert_eq!(tree.evict_lru_entries(&mut pool, 2), (2, 0));
        assert_eq!(tree.cached_pages(), 0);
        assert_eq!((pool.page_refcount(p0), pool.page_refcount(p1)), (1, 1));
        assert_eq!(pool.free_pages(), 6);

        // Releasing slot 0 drops last refs (1 -> 0) and returns both pages immediately.
        pool.reset_slot(0);
        assert_eq!((pool.page_refcount(p0), pool.page_refcount(p1)), (0, 0));
        assert_eq!(pool.free_pages(), 8);
        tree.check_invariants(&pool).unwrap();
    }

    #[test]
    fn radix_hybrid_recurrent_checkpoint_matches_only_exact_checkpoint_boundary() {
        let mut pool = MultiSlotPagePool::new(12, 6, 2).unwrap();
        let mut tree = RadixPrefixTree::new(42);

        let sys: Vec<i32> = (10..138).collect(); // 128 tokens (2 full pages)
        let full: Vec<i32> = [sys.as_slice(), &(500..564).collect::<Vec<_>>()].concat(); // 192 tokens
        let rec_128 = RecurrentCheckpoint {
            state_bytes: vec![0xAB; 32],
            tok_hist: [136, 137],
        };
        alloc_and_insert_prompt(
            &mut pool,
            &mut tree,
            0,
            &sys,
            &[],
            RadixInsertOpts {
                include_partial_tail: false,
                next_argmax: None,
                recurrent: Some(rec_128.clone()),
            },
        );
        // Extend slot 0 to 192 tokens without saving a recurrent checkpoint at 192.
        alloc_and_insert_prompt(
            &mut pool,
            &mut tree,
            0,
            &full,
            &[],
            RadixInsertOpts::default(),
        );

        // Diverging hybrid query sharing 150 tokens steps back to exact recurrent boundary 128!
        let mut query = full[..150].to_vec();
        query.extend(900..920);
        let m = tree
            .lookup_and_touch(RadixQuery {
                prompt_ids: &query,
                spans: &[],
                max_restore_tokens: query.len(),
                need_logits: true,
                allow_partial_tail: true,
                require_recurrent: true,
                min_match_tokens: MIN_EXACT_PREFIX_LEN,
            })
            .unwrap();
        assert_eq!(m.matched_tokens, 128);
        assert_eq!(m.phys_pages.len(), 2);
        assert_eq!(m.recurrent, Some(rec_128));
        tree.check_invariants(&pool).unwrap();
    }

    #[test]
    fn radix_partial_midpage_divergence_and_lru_unpinned_eviction() {
        let mut pool = MultiSlotPagePool::new(8, 4, 2).unwrap();
        let mut tree = RadixPrefixTree::new(7);

        let p_a: Vec<i32> = (1..129).collect();
        let p_b: Vec<i32> = (1001..1129).collect();
        assert_eq!(
            alloc_and_insert_prompt(
                &mut pool,
                &mut tree,
                0,
                &p_a,
                &[],
                RadixInsertOpts::default()
            ),
            2
        );
        assert_eq!(
            alloc_and_insert_prompt(
                &mut pool,
                &mut tree,
                1,
                &p_b,
                &[],
                RadixInsertOpts::default()
            ),
            2
        );
        let p_a_pages = pool.page_table(0).to_vec();
        pool.reset_slot(0);
        pool.reset_slot(1);
        assert_eq!((pool.free_pages(), tree.reclaimable_pages(&pool)), (4, 4));

        // Partial mid-page match on p_a touches p_a (making p_b strictly LRU).
        let mut divergent = p_a[..100].to_vec();
        divergent.extend(5000..5020);
        let hit = tree
            .lookup_and_touch(RadixQuery::pure_attention(&divergent, &[], true))
            .unwrap();
        assert_eq!(hit.matched_tokens, 100);
        assert_eq!(hit.phys_pages, p_a_pages);

        // Evicting 2 unpinned pages frees LRU prefix B while preserving MRU prefix A.
        assert_eq!(tree.evict_lru_unpinned(&mut pool, 6), 2);
        assert_eq!((pool.free_pages(), tree.cached_pages()), (6, 2));
        assert!(tree
            .peek_match(RadixQuery::pure_attention(&p_b, &[], true))
            .is_none());
        assert_eq!(
            tree.peek_match(RadixQuery::pure_attention(&divergent, &[], true))
                .unwrap()
                .matched_tokens,
            100
        );
        tree.check_invariants(&pool).unwrap();
    }
}
