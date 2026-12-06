//! Safe host-side PLE (Per-Layer Embedding) N-gram table reader with 8-way cache.

use crate::policy::error::PolicyError;
use crate::policy::ple::quant::{
    dequantize_ple_w4a16_row, PleCacheStats, PleNgramConfig, PLE_CACHE_WAYS,
};
use std::fs;
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default)]
struct CacheEntry {
    tag: u64,
    lru_tick: u64,
    valid: bool,
}

/// Safe host-side PLE N-gram table reader with an 8-way set-associative dequantization cache.
#[derive(Clone, Debug)]
pub struct PleNgramReader {
    cfg: PleNgramConfig,
    row_bytes: usize,
    total_table_bytes: usize,
    data: Option<Arc<[u8]>>,
    cache_tags: Vec<CacheEntry>,
    cache_values: Vec<f32>,
    lru_clock: u64,
    stats: PleCacheStats,
}

impl PleNgramReader {
    /// Creates a new [`PleNgramReader`] validating `cfg`.
    pub fn new(cfg: PleNgramConfig) -> Result<Self, PolicyError> {
        let total_table_bytes = cfg.validate()?;
        let lines = (cfg.cache_sets as usize) * PLE_CACHE_WAYS;
        Ok(Self {
            cfg,
            row_bytes: cfg.row_bytes(),
            total_table_bytes,
            data: None,
            cache_tags: vec![CacheEntry::default(); lines],
            cache_values: vec![0.0; lines * (cfg.row_dim as usize)],
            lru_clock: 0,
            stats: PleCacheStats::default(),
        })
    }

    /// Attaches an owned `Vec<u8>` backing table after checking length.
    pub fn attach_bytes(&mut self, bytes: Vec<u8>) -> Result<(), PolicyError> {
        self.attach_shared(Arc::from(bytes))
    }

    /// Attaches a shared `Arc<[u8]>` backing table after checking length.
    pub fn attach_shared(&mut self, data: Arc<[u8]>) -> Result<(), PolicyError> {
        self.close();
        if data.len() < self.total_table_bytes {
            return Err(PolicyError::PleTable(
                "buffer smaller than expected PLE table",
            ));
        }
        self.data = Some(data);
        self.clear_cache();
        Ok(())
    }

    /// Opens a PLE table file safely into an owned buffer after checking file length.
    pub fn open_file(&mut self, path: impl AsRef<Path>) -> Result<(), PolicyError> {
        self.close();
        let meta = fs::metadata(path.as_ref())?;
        if (meta.len() as usize) < self.total_table_bytes {
            return Err(PolicyError::PleTable(
                "file smaller than expected PLE table",
            ));
        }
        let bytes = fs::read(path.as_ref())?;
        self.attach_bytes(bytes)
    }

    /// Releases the attached backing table.
    pub fn close(&mut self) {
        self.data = None;
    }

    /// Returns the reader configuration.
    #[must_use]
    pub const fn config(&self) -> &PleNgramConfig {
        &self.cfg
    }

    /// Returns current cache lookup statistics.
    #[must_use]
    pub const fn stats(&self) -> &PleCacheStats {
        &self.stats
    }

    /// Resets hit/miss statistics.
    pub fn reset_stats(&mut self) {
        self.stats = PleCacheStats::default();
    }

    /// Invalidates all cached dequantized rows.
    pub fn clear_cache(&mut self) {
        for e in &mut self.cache_tags {
            *e = CacheEntry::default();
        }
        self.lru_clock = 0;
    }

    /// Deterministic SplitMix64 N-gram hash into `[0, num_rows_per_head)`.
    #[must_use]
    pub fn hash_ngram(&self, head_idx: u32, tok_prev2: i32, tok_prev1: i32, tok_cur: i32) -> u64 {
        let mut h = self.cfg.hash_seed ^ u64::from(head_idx).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        if head_idx >= self.cfg.heads_per_ngram {
            h = mix64(h ^ u64::from(tok_prev2 as u32));
        }
        h = mix64(h ^ u64::from(tok_prev1 as u32));
        h = mix64(h ^ u64::from(tok_cur as u32));
        h % self.cfg.num_rows_per_head
    }

    /// Bounds-checked $O(1)$ lookup of `(head_idx, row_idx)` through the 8-way cache.
    pub fn fetch_row(&mut self, head_idx: u32, row_idx: u64) -> Result<&[f32], PolicyError> {
        if head_idx >= self.cfg.total_heads() || row_idx >= self.cfg.num_rows_per_head {
            return Err(PolicyError::OutOfRange(
                "PLE head_idx or row_idx out of bounds",
            ));
        }
        let table = self
            .data
            .as_ref()
            .ok_or(PolicyError::PleTable("table not opened"))?;

        let global_row = u64::from(head_idx) * self.cfg.num_rows_per_head + row_idx;
        let set_idx = (global_row & u64::from(self.cfg.cache_sets - 1)) as usize;
        let set_base = set_idx * PLE_CACHE_WAYS;
        let row_dim = self.cfg.row_dim as usize;

        self.stats.lookups += 1;
        self.lru_clock += 1;
        let tick = self.lru_clock;

        let mut victim_way = 0usize;
        let mut oldest_tick = u64::MAX;
        for w in 0..PLE_CACHE_WAYS {
            let entry = &mut self.cache_tags[set_base + w];
            if entry.valid && entry.tag == global_row {
                entry.lru_tick = tick;
                self.stats.cache_hits += 1;
                let off = (set_base + w) * row_dim;
                return Ok(&self.cache_values[off..off + row_dim]);
            }
            if !entry.valid {
                victim_way = w;
                oldest_tick = 0;
            } else if entry.lru_tick < oldest_tick {
                oldest_tick = entry.lru_tick;
                victim_way = w;
            }
        }

        self.stats.cache_misses += 1;
        let line_idx = set_base + victim_way;
        let src_start = (global_row as usize) * self.row_bytes;
        let src_end = src_start + self.row_bytes;
        let src_bytes = table
            .get(src_start..src_end)
            .ok_or(PolicyError::OutOfRange(
                "PLE table byte slice out of bounds",
            ))?;
        let dst_off = line_idx * row_dim;
        self.cache_tags[line_idx].valid = false;
        dequantize_ple_w4a16_row(
            src_bytes,
            &mut self.cache_values[dst_off..dst_off + row_dim],
            self.cfg.row_dim,
            self.cfg.group_size,
        )?;
        self.cache_tags[line_idx] = CacheEntry {
            tag: global_row,
            lru_tick: tick,
            valid: true,
        };
        Ok(&self.cache_values[dst_off..dst_off + row_dim])
    }

    /// Looks up all `total_heads()` N-gram heads for one token into `out_fp32`.
    pub fn lookup_token(
        &mut self,
        tok_prev2: i32,
        tok_prev1: i32,
        tok_cur: i32,
        out_fp32: &mut [f32],
    ) -> Result<(), PolicyError> {
        let heads = self.cfg.total_heads();
        let row_dim = self.cfg.row_dim as usize;
        if out_fp32.len() < (heads as usize) * row_dim {
            return Err(PolicyError::InvalidArgument(
                "lookup_token: out_fp32 too short",
            ));
        }
        for h in 0..heads {
            let row_idx = self.hash_ngram(h, tok_prev2, tok_prev1, tok_cur);
            let row = self.fetch_row(h, row_idx)?;
            let start = (h as usize) * row_dim;
            out_fp32[start..start + row_dim].copy_from_slice(row);
        }
        Ok(())
    }
}

#[inline]
const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
