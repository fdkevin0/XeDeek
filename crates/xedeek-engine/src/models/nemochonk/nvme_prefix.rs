//! L2 NVMe `DirectBlockIo` prefix state codec and multi-session save/restore for [`NemoChonkTarget`].
//!
//! Serializes all NemoChonk recurrent and sparse-attention state at exact prefix length `P`:
//! - 48-byte self-validating header (`XDNCPFX1`, version, flags, architecture dimensions)
//! - `num_gdp` GDP recurrent states (`conv_state` + `rec_state`, `~28.1 MiB` for 32 layers)
//! - `num_dsa` trunk DSA KV + Lightning Indexer K caches sliced strictly to `[0..P]`
//! - Optional embedded MTP DSA KV/IK cache sliced strictly to `[0..P-1]` + `mtp_h_last` (`dim * 2` B)

use xedeek_core::{ModelConfig, NemoChonkMixerKind};

use crate::causal_target::{DevSlice, PrefixRestore};
#[cfg(test)]
use crate::kv::nvme_cache::split_segments;
use crate::kv::nvme_cache::{
    checked_segment_total, copy_dev_slice_h2d_chunked, l1_lcp_prefix_len, save_device_segments,
    SegmentSrc,
};
use crate::kv::MIN_EXACT_PREFIX_LEN;
use crate::EngineError;

use super::{NemoChonkBlockWeights, NemoChonkDims, NemoChonkTarget};

/// Magic tag identifying a NemoChonk L2 NVMe prefix checkpoint header (`8` bytes).
pub(crate) const NEMOCHONK_PFX_MAGIC: [u8; 8] = *b"XDNCPFX1";
/// Current wire format version for NemoChonk L2 NVMe prefix checkpoints.
pub(crate) const NEMOCHONK_PFX_VERSION: u32 = 1;
/// Fixed header byte length (`8` magic + `10 × u32` fields).
pub(crate) const NEMOCHONK_PFX_HEADER_BYTES: usize = 48;
/// Header flag bit indicating MTP DSA KV `[0..prefix_len-1]` and `mtp_h_last` are valid.
pub(crate) const FLAG_HAS_MTP_STATE: u32 = 1;

/// Builds the content-addressed L2 NVMe model fingerprint for NemoChonk.
///
/// Deliberately omits `max_ctx` so checkpoints sliced strictly to `[0..prefix_len]` remain
/// restorable across sessions configured with different context windows.
#[must_use]
pub(crate) fn nemochonk_nvme_fingerprint(manifest_fp: &str, d: &NemoChonkDims) -> String {
    format!(
        "nemochonk-v1|fp={manifest_fp}|b={}|gdp={}|dsa={}|gh={}|hd={}|ih={}|id={}|dim={}|mtp={}",
        d.num_blocks,
        d.num_gdp,
        d.num_dsa,
        d.gdp_heads,
        d.head_dim,
        d.idx_heads,
        d.idx_dim,
        d.dim,
        u8::from(d.has_mtp),
    )
}

/// Architectural dimensions governing the serialized NemoChonk L2 NVMe prefix layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NemoChonkPrefixDims {
    pub(crate) num_gdp: usize,
    pub(crate) num_dsa: usize,
    pub(crate) gdp_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) idx_dim: usize,
    pub(crate) dim: usize,
    pub(crate) has_mtp: bool,
}

impl NemoChonkPrefixDims {
    #[must_use]
    pub(crate) fn from_config(cfg: &ModelConfig, has_mtp: bool) -> Self {
        let nc = cfg.nemochonk;
        let num_blocks = nc.num_blocks as usize;
        let num_dsa = nc.blocks[..num_blocks]
            .iter()
            .filter(|b| matches!(b.mixer, NemoChonkMixerKind::Dsa))
            .count();
        Self {
            num_gdp: num_blocks.saturating_sub(num_dsa),
            num_dsa,
            gdp_heads: nc.gdp_num_heads as usize,
            head_dim: cfg.head_dim as usize,
            idx_dim: nc.dsa_idx_head_dim as usize,
            dim: cfg.hidden_size as usize,
            has_mtp,
        }
    }

    #[inline]
    pub(crate) const fn gdp_conv_bytes(self) -> usize {
        4 * self.gdp_heads * 704 * 2
    }

    #[inline]
    pub(crate) const fn gdp_rec_bytes(self) -> usize {
        self.gdp_heads * 64 * 128 * 4
    }

    #[inline]
    pub(crate) const fn gdp_total_bytes(self) -> usize {
        self.num_gdp * (self.gdp_conv_bytes() + self.gdp_rec_bytes())
    }

    #[inline]
    pub(crate) const fn dsa_kv_bytes(self, n_tokens: usize) -> usize {
        n_tokens * self.head_dim * 2
    }

    #[inline]
    pub(crate) const fn dsa_ik_bytes(self, n_tokens: usize) -> usize {
        n_tokens * self.idx_dim * 2
    }

    #[inline]
    pub(crate) const fn mtp_kv_len(self, prefix_len: usize) -> usize {
        if self.has_mtp {
            prefix_len.saturating_sub(1)
        } else {
            0
        }
    }

    #[inline]
    pub(crate) const fn mtp_h_last_bytes(self) -> usize {
        if self.has_mtp {
            self.dim * 2
        } else {
            0
        }
    }

    #[inline]
    pub(crate) const fn mtp_total_bytes(self, prefix_len: usize) -> usize {
        if !self.has_mtp {
            return 0;
        }
        let mlen = self.mtp_kv_len(prefix_len);
        2 * self.dsa_kv_bytes(mlen) + self.dsa_ik_bytes(mlen) + self.mtp_h_last_bytes()
    }

    /// Computes the deterministic per-segment byte lengths for a prefix of `prefix_len` tokens.
    #[must_use]
    pub(crate) fn segment_lens(self, prefix_len: usize) -> Option<Vec<usize>> {
        if prefix_len == 0 {
            return None;
        }
        let extra_mtp = if self.has_mtp { 4 } else { 0 };
        let mut lens = Vec::with_capacity(2 + self.num_dsa * 3 + extra_mtp);
        lens.push(NEMOCHONK_PFX_HEADER_BYTES);
        lens.push(self.gdp_total_bytes());
        let kv_b = self.dsa_kv_bytes(prefix_len);
        let ik_b = self.dsa_ik_bytes(prefix_len);
        for _ in 0..self.num_dsa {
            lens.push(kv_b);
            lens.push(kv_b);
            lens.push(ik_b);
        }
        if self.has_mtp {
            let mlen = self.mtp_kv_len(prefix_len);
            let mkv_b = self.dsa_kv_bytes(mlen);
            let mik_b = self.dsa_ik_bytes(mlen);
            lens.push(mkv_b);
            lens.push(mkv_b);
            lens.push(mik_b);
            lens.push(self.mtp_h_last_bytes());
        }
        checked_segment_total(&lens)?;
        Some(lens)
    }
}

/// Self-validating fixed 48-byte metadata header prepended to every NemoChonk L2 NVMe blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NemoChonkPrefixHeader {
    pub(crate) flags: u32,
    pub(crate) prefix_len: u32,
    pub(crate) mtp_kv_len: u32,
    pub(crate) num_gdp: u32,
    pub(crate) num_dsa: u32,
    pub(crate) gdp_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) idx_dim: u32,
    pub(crate) dim: u32,
}

impl NemoChonkPrefixHeader {
    #[must_use]
    pub(crate) fn new(dims: NemoChonkPrefixDims, prefix_len: usize, has_mtp_state: bool) -> Self {
        let valid_mtp = dims.has_mtp && has_mtp_state;
        Self {
            flags: if valid_mtp { FLAG_HAS_MTP_STATE } else { 0 },
            prefix_len: prefix_len as u32,
            mtp_kv_len: if valid_mtp {
                dims.mtp_kv_len(prefix_len) as u32
            } else {
                0
            },
            num_gdp: dims.num_gdp as u32,
            num_dsa: dims.num_dsa as u32,
            gdp_heads: dims.gdp_heads as u32,
            head_dim: dims.head_dim as u32,
            idx_dim: dims.idx_dim as u32,
            dim: dims.dim as u32,
        }
    }

    #[must_use]
    pub(crate) const fn has_mtp_state(self) -> bool {
        (self.flags & FLAG_HAS_MTP_STATE) != 0
    }

    #[must_use]
    pub(crate) fn encode(self) -> [u8; NEMOCHONK_PFX_HEADER_BYTES] {
        let mut out = [0u8; NEMOCHONK_PFX_HEADER_BYTES];
        out[0..8].copy_from_slice(&NEMOCHONK_PFX_MAGIC);
        let fields = [
            NEMOCHONK_PFX_VERSION,
            self.flags,
            self.prefix_len,
            self.mtp_kv_len,
            self.num_gdp,
            self.num_dsa,
            self.gdp_heads,
            self.head_dim,
            self.idx_dim,
            self.dim,
        ];
        for (idx, val) in fields.into_iter().enumerate() {
            let off = 8 + idx * 4;
            out[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        out
    }

    /// Decodes and validates a header against expected model dimensions and MTP requirement.
    #[must_use]
    pub(crate) fn decode_checked(
        bytes: &[u8],
        dims: NemoChonkPrefixDims,
        expected_prefix_len: usize,
        require_mtp: bool,
    ) -> Option<Self> {
        if bytes.len() != NEMOCHONK_PFX_HEADER_BYTES || bytes[0..8] != NEMOCHONK_PFX_MAGIC {
            return None;
        }
        let read_u32 = |idx: usize| -> u32 {
            let off = 8 + idx * 4;
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        if read_u32(0) != NEMOCHONK_PFX_VERSION {
            return None;
        }
        let hdr = Self {
            flags: read_u32(1),
            prefix_len: read_u32(2),
            mtp_kv_len: read_u32(3),
            num_gdp: read_u32(4),
            num_dsa: read_u32(5),
            gdp_heads: read_u32(6),
            head_dim: read_u32(7),
            idx_dim: read_u32(8),
            dim: read_u32(9),
        };
        let dims_ok = hdr.prefix_len as usize == expected_prefix_len
            && hdr.num_gdp as usize == dims.num_gdp
            && hdr.num_dsa as usize == dims.num_dsa
            && hdr.gdp_heads as usize == dims.gdp_heads
            && hdr.head_dim as usize == dims.head_dim
            && hdr.idx_dim as usize == dims.idx_dim
            && hdr.dim as usize == dims.dim;
        if !dims_ok {
            return None;
        }
        if hdr.has_mtp_state() {
            if !dims.has_mtp || hdr.mtp_kv_len as usize != dims.mtp_kv_len(expected_prefix_len) {
                return None;
            }
        } else if require_mtp || hdr.mtp_kv_len != 0 {
            return None;
        }
        Some(hdr)
    }
}

#[cfg(test)]
pub(crate) type MtpHostSlices<'a> = (&'a [u8], &'a [u8], &'a [u8], &'a [u8]);

/// Borrowed host-side view of one serialized NemoChonk prefix state (used by offline roundtrip tests).
#[cfg(test)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HostPrefixStateRef<'a> {
    pub(crate) gdp_bytes: &'a [u8],
    pub(crate) trunk_dsa: &'a [(&'a [u8], &'a [u8], &'a [u8])],
    pub(crate) mtp: Option<MtpHostSlices<'a>>,
}

/// Decoded zero-copy view over a validated NemoChonk L2 NVMe prefix blob (used by offline tests).
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct DecodedHostPrefix<'a> {
    pub(crate) header: NemoChonkPrefixHeader,
    pub(crate) gdp_bytes: &'a [u8],
    pub(crate) trunk_dsa: Vec<(&'a [u8], &'a [u8], &'a [u8])>,
    pub(crate) mtp: Option<MtpHostSlices<'a>>,
}

/// Encodes a host-resident NemoChonk prefix state into the canonical flat L2 NVMe payload format.
#[cfg(test)]
pub(crate) fn encode_host_prefix_blob(
    dims: NemoChonkPrefixDims,
    prefix_len: usize,
    state: HostPrefixStateRef<'_>,
) -> Option<Vec<u8>> {
    let lens = dims.segment_lens(prefix_len)?;
    let total = checked_segment_total(&lens)?;
    if state.gdp_bytes.len() != dims.gdp_total_bytes() || state.trunk_dsa.len() != dims.num_dsa {
        return None;
    }
    let has_mtp_state = state.mtp.is_some();
    if has_mtp_state && !dims.has_mtp {
        return None;
    }
    let hdr = NemoChonkPrefixHeader::new(dims, prefix_len, has_mtp_state).encode();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(state.gdp_bytes);
    let (kv_b, ik_b) = (dims.dsa_kv_bytes(prefix_len), dims.dsa_ik_bytes(prefix_len));
    for &(k, v, ik) in state.trunk_dsa {
        if k.len() != kv_b || v.len() != kv_b || ik.len() != ik_b {
            return None;
        }
        out.extend_from_slice(k);
        out.extend_from_slice(v);
        out.extend_from_slice(ik);
    }
    if dims.has_mtp {
        if let Some((mk, mv, mik, h_last)) = state.mtp {
            let mlen = dims.mtp_kv_len(prefix_len);
            if mk.len() != dims.dsa_kv_bytes(mlen)
                || mv.len() != dims.dsa_kv_bytes(mlen)
                || mik.len() != dims.dsa_ik_bytes(mlen)
                || h_last.len() != dims.mtp_h_last_bytes()
            {
                return None;
            }
            out.extend_from_slice(mk);
            out.extend_from_slice(mv);
            out.extend_from_slice(mik);
            out.extend_from_slice(h_last);
        } else {
            out.resize(out.len() + dims.mtp_total_bytes(prefix_len), 0);
        }
    }
    (out.len() == total).then_some(out)
}

/// Validates and decodes a flat NemoChonk L2 NVMe blob into typed zero-copy state slices.
#[cfg(test)]
pub(crate) fn decode_host_prefix_blob(
    blob: &[u8],
    dims: NemoChonkPrefixDims,
    prefix_len: usize,
    require_mtp: bool,
) -> Option<DecodedHostPrefix<'_>> {
    let lens = dims.segment_lens(prefix_len)?;
    let segs = split_segments(blob, &lens)?;
    let header = NemoChonkPrefixHeader::decode_checked(segs[0], dims, prefix_len, require_mtp)?;
    let gdp_bytes = segs[1];
    let mut trunk_dsa = Vec::with_capacity(dims.num_dsa);
    for i in 0..dims.num_dsa {
        let base = 2 + i * 3;
        trunk_dsa.push((segs[base], segs[base + 1], segs[base + 2]));
    }
    let mtp = if header.has_mtp_state() {
        let base = 2 + dims.num_dsa * 3;
        Some((segs[base], segs[base + 1], segs[base + 2], segs[base + 3]))
    } else {
        None
    };
    Some(DecodedHostPrefix {
        header,
        gdp_bytes,
        trunk_dsa,
        mtp,
    })
}

impl NemoChonkTarget {
    #[inline]
    fn prefix_dims(&self) -> NemoChonkPrefixDims {
        NemoChonkPrefixDims::from_config(&self.cfg, self.mtp.is_some())
    }

    /// Returns the number of tokens L1 can restore for `prompt_ids` without touching L2 NVMe.
    pub(crate) fn l1_restorable_len(&self, prompt_ids: &[i32], max_restore_tokens: usize) -> usize {
        let lcp = l1_lcp_prefix_len(&self.cached_tokens, prompt_ids, max_restore_tokens);
        if lcp == 0 {
            return 0;
        }
        if lcp == self.seq_pos {
            return lcp;
        }
        if self.gdp_checkpoint_len > 0 && lcp >= self.gdp_checkpoint_len {
            return self.gdp_checkpoint_len;
        }
        0
    }

    /// Returns the number of tokens L1 can restore for MTP speculative execution.
    pub(crate) fn l1_spec_restorable_len(&self, prompt_ids: &[i32]) -> usize {
        let dim_bytes = (self.cfg.hidden_size as usize) * 2;
        let cap = prompt_ids.len().saturating_sub(1);
        if self.mtp_checkpoint_len == 0
            || self.mtp_checkpoint_len != self.gdp_checkpoint_len
            || self.mtp_checkpoint_h_last.len() != dim_bytes
            || self.mtp_checkpoint_len > cap
        {
            return 0;
        }
        let lcp = l1_lcp_prefix_len(&self.cached_tokens, prompt_ids, self.mtp_checkpoint_len);
        if lcp == self.mtp_checkpoint_len {
            self.mtp_checkpoint_len
        } else {
            0
        }
    }

    /// Saves the current NemoChonk prefix state (32 GDP + 8 trunk DSA + optional MTP DSA & `h_last`)
    /// asynchronously to the L2 NVMe `DirectBlockIo` store.
    pub(crate) fn save_nvme_prefix(
        &mut self,
        tokens: &[i32],
        include_mtp: bool,
    ) -> Result<(), EngineError> {
        let prefix_len = tokens.len();
        if prefix_len < MIN_EXACT_PREFIX_LEN
            || prefix_len > self.max_ctx
            || self.gdp_checkpoint_len != prefix_len
            || !self.nvme_cache.can_store_exact(tokens, false)
        {
            return Ok(());
        }
        let dims = self.prefix_dims();
        if self.gdp_checkpoint_bytes.len() != dims.gdp_total_bytes() {
            return Ok(());
        }
        let has_valid_mtp = include_mtp
            && self.mtp.is_some()
            && self.mtp_checkpoint_len == prefix_len
            && self.mtp_checkpoint_h_last.len() == dims.mtp_h_last_bytes();
        let Some(stage) = self.h_nvme_stage.as_mut() else {
            return Ok(());
        };

        let hdr_bytes = NemoChonkPrefixHeader::new(dims, prefix_len, has_valid_mtp).encode();
        let zero_mtp_pad = if dims.has_mtp && !has_valid_mtp {
            vec![0u8; dims.mtp_total_bytes(prefix_len)]
        } else {
            Vec::new()
        };

        let kv_b = dims.dsa_kv_bytes(prefix_len);
        let ik_b = dims.dsa_ik_bytes(prefix_len);
        let mut segments = Vec::with_capacity(2 + dims.num_dsa * 3 + 4);
        segments.push(SegmentSrc::HostBytes(&hdr_bytes));
        segments.push(SegmentSrc::HostBytes(&self.gdp_checkpoint_bytes));
        for dsa in self.blocks.iter().filter_map(NemoChonkBlockWeights::dsa) {
            segments.push(SegmentSrc::ArenaSlice {
                arena: &self.state_arena,
                slice: dsa.state.k_cache,
                len: kv_b,
            });
            segments.push(SegmentSrc::ArenaSlice {
                arena: &self.state_arena,
                slice: dsa.state.v_cache,
                len: kv_b,
            });
            segments.push(SegmentSrc::ArenaSlice {
                arena: &self.state_arena,
                slice: dsa.state.ik_cache,
                len: ik_b,
            });
        }
        if dims.has_mtp {
            if has_valid_mtp {
                if let Some(mtp) = self.mtp.as_ref() {
                    let mlen = dims.mtp_kv_len(prefix_len);
                    let mkv_b = dims.dsa_kv_bytes(mlen);
                    let mik_b = dims.dsa_ik_bytes(mlen);
                    segments.push(SegmentSrc::ArenaSlice {
                        arena: &self.state_arena,
                        slice: mtp.w.dsa.state.k_cache,
                        len: mkv_b,
                    });
                    segments.push(SegmentSrc::ArenaSlice {
                        arena: &self.state_arena,
                        slice: mtp.w.dsa.state.v_cache,
                        len: mkv_b,
                    });
                    segments.push(SegmentSrc::ArenaSlice {
                        arena: &self.state_arena,
                        slice: mtp.w.dsa.state.ik_cache,
                        len: mik_b,
                    });
                    segments.push(SegmentSrc::HostBytes(&self.mtp_checkpoint_h_last));
                }
            } else {
                segments.push(SegmentSrc::HostBytes(&zero_mtp_pad));
            }
        }
        save_device_segments(
            &self.nvme_cache,
            &mut self.runtime,
            stage,
            tokens,
            None,
            &segments,
        )
    }

    /// Attempts to restore a longer NemoChonk prefix checkpoint from L2 NVMe `DirectBlockIo`
    /// (`token_count > min_tokens_exclusive`). Validates header, dimensions, and MTP presence
    /// before writing into `state_arena`.
    pub(crate) fn try_restore_nvme_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
        require_mtp: bool,
        min_tokens_exclusive: usize,
    ) -> Result<PrefixRestore, EngineError> {
        if !self.nvme_cache.enabled() || max_restore_tokens < MIN_EXACT_PREFIX_LEN {
            return Ok(PrefixRestore::default());
        }
        let dims = self.prefix_dims();
        let max_ctx = self.max_ctx;
        let Some(loaded) = self.nvme_cache.find_and_load_segments(
            prompt_ids,
            max_restore_tokens,
            need_logits,
            |n_tok| {
                if n_tok <= min_tokens_exclusive || n_tok > max_ctx {
                    return None;
                }
                dims.segment_lens(n_tok)
            },
        ) else {
            return Ok(PrefixRestore::default());
        };
        let n_tok = loaded.token_count();
        let Some(segs) = loaded.segments() else {
            return Ok(PrefixRestore::default());
        };
        let Some(hdr) = NemoChonkPrefixHeader::decode_checked(segs[0], dims, n_tok, require_mtp)
        else {
            return Ok(PrefixRestore::default());
        };
        if !self.upload_restored_state_h2d(dims, hdr.has_mtp_state(), &segs)? {
            return Ok(PrefixRestore::default());
        }

        self.gdp_checkpoint_bytes.clear();
        self.gdp_checkpoint_bytes.extend_from_slice(segs[1]);
        self.gdp_checkpoint_len = n_tok;
        if hdr.has_mtp_state() && self.mtp.is_some() {
            let h_last_seg = segs[2 + dims.num_dsa * 3 + 3];
            self.mtp_checkpoint_h_last.clear();
            self.mtp_checkpoint_h_last.extend_from_slice(h_last_seg);
            self.mtp_checkpoint_len = n_tok;
            self.mtp_seq_pos = hdr.mtp_kv_len as usize;
        } else {
            self.mtp_checkpoint_h_last.clear();
            self.mtp_checkpoint_len = 0;
            self.mtp_seq_pos = 0;
        }
        let restore_ms = loaded.elapsed_ms();
        self.cached_tokens.clear();
        self.cached_tokens.extend_from_slice(&loaded.meta.tokens);
        self.seq_pos = n_tok;
        Ok(PrefixRestore {
            cache_tier: 2,
            cached_tokens: n_tok,
            restore_ms,
            exact_next_token: None,
        })
    }

    fn upload_restored_state_h2d(
        &mut self,
        dims: NemoChonkPrefixDims,
        restore_mtp: bool,
        segs: &[&[u8]],
    ) -> Result<bool, EngineError> {
        let Some(stage) = self.h_nvme_stage.as_mut() else {
            return Ok(false);
        };
        let gdp_slices: Vec<(DevSlice, DevSlice)> = self
            .blocks
            .iter()
            .filter_map(NemoChonkBlockWeights::gdp)
            .map(|g| (g.state.conv_state, g.state.rec_state))
            .collect();
        let dsa_slices: Vec<(DevSlice, DevSlice, DevSlice)> = self
            .blocks
            .iter()
            .filter_map(NemoChonkBlockWeights::dsa)
            .map(|d| (d.state.k_cache, d.state.v_cache, d.state.ik_cache))
            .collect();
        if gdp_slices.len() != dims.num_gdp || dsa_slices.len() != dims.num_dsa {
            return Ok(false);
        }

        let (conv_b, rec_b) = (dims.gdp_conv_bytes(), dims.gdp_rec_bytes());
        let list = self.runtime.compute()?;
        let mut gdp_off = 0usize;
        for (conv_s, rec_s) in gdp_slices {
            copy_dev_slice_h2d_chunked(
                &mut self.state_arena,
                list,
                conv_s,
                &segs[1][gdp_off..gdp_off + conv_b],
                stage,
            )?;
            gdp_off += conv_b;
            copy_dev_slice_h2d_chunked(
                &mut self.state_arena,
                list,
                rec_s,
                &segs[1][gdp_off..gdp_off + rec_b],
                stage,
            )?;
            gdp_off += rec_b;
        }
        for (idx, (k_s, v_s, ik_s)) in dsa_slices.into_iter().enumerate() {
            let base = 2 + idx * 3;
            copy_dev_slice_h2d_chunked(&mut self.state_arena, list, k_s, segs[base], stage)?;
            copy_dev_slice_h2d_chunked(&mut self.state_arena, list, v_s, segs[base + 1], stage)?;
            copy_dev_slice_h2d_chunked(&mut self.state_arena, list, ik_s, segs[base + 2], stage)?;
        }
        if restore_mtp {
            if let Some(mtp) = self.mtp.as_ref() {
                let base = 2 + dims.num_dsa * 3;
                let s = mtp.w.dsa.state;
                copy_dev_slice_h2d_chunked(
                    &mut self.state_arena,
                    list,
                    s.k_cache,
                    segs[base],
                    stage,
                )?;
                copy_dev_slice_h2d_chunked(
                    &mut self.state_arena,
                    list,
                    s.v_cache,
                    segs[base + 1],
                    stage,
                )?;
                copy_dev_slice_h2d_chunked(
                    &mut self.state_arena,
                    list,
                    s.ik_cache,
                    segs[base + 2],
                    stage,
                )?;
            }
        }
        Ok(true)
    }
}
