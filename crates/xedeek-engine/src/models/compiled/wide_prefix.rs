//! L1/L2 NVMe `DirectBlockIo` prefix state codec (`XDNCPFX1`) and multi-session save/restore
//! for WideResidual (`NemoChonk`) models inside [`CompiledEngine`].

use std::time::Instant;

use xedeek_core::DenseQuantMode;

use crate::causal_target::PrefixRestore;
use crate::kv::nvme_cache::{l1_lcp_prefix_len, save_device_segments, SegmentSrc};
use crate::kv::MIN_EXACT_PREFIX_LEN;
use crate::EngineError;

pub(crate) use super::NEMOCHONK_PFX_HEADER_BYTES;
use super::{args, CompiledEngine, NemoChonkDims};

pub(crate) const NEMOCHONK_PFX_MAGIC: [u8; 8] = *b"XDNCPFX1";
pub(crate) const NEMOCHONK_PFX_VERSION: u32 = 1;
pub(crate) const FLAG_HAS_MTP_STATE: u32 = 1;

#[must_use]
pub(crate) fn nemochonk_nvme_fingerprint(
    fp: &str,
    d: &NemoChonkDims,
    dense_quant: DenseQuantMode,
) -> String {
    format!(
        "nemochonk-v1|fp={fp}|dq={dense_quant}|b={}|gdp={}|dsa={}|gh={}|hd={}|ih={}|id={}|dim={}|mtp={}",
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NemoChonkPrefixHeader {
    pub(crate) flags: u32,
    pub(crate) prefix_len: u32,
    pub(crate) mtp_kv_len: u32,
    dims: [u32; 6],
}

impl NemoChonkPrefixHeader {
    #[must_use]
    pub(crate) fn new(d: &NemoChonkDims, prefix_len: usize, has_mtp: bool) -> Self {
        let vm = d.has_mtp && has_mtp;
        args!(Self; flags: u32::from(vm) * FLAG_HAS_MTP_STATE, prefix_len: prefix_len as u32,
            mtp_kv_len: if vm { d.mtp_kv_len(prefix_len) as u32 } else { 0 }, dims: d.prefix_dims_u32())
    }

    #[must_use]
    pub(crate) const fn has_mtp_state(self) -> bool {
        (self.flags & FLAG_HAS_MTP_STATE) != 0
    }

    #[must_use]
    pub(crate) fn encode(self) -> [u8; NEMOCHONK_PFX_HEADER_BYTES] {
        let mut out = [0u8; NEMOCHONK_PFX_HEADER_BYTES];
        out[0..8].copy_from_slice(&NEMOCHONK_PFX_MAGIC);
        let words = [
            NEMOCHONK_PFX_VERSION,
            self.flags,
            self.prefix_len,
            self.mtp_kv_len,
        ]
        .into_iter()
        .chain(self.dims);
        for (i, w) in words.enumerate() {
            out[8 + i * 4..12 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    #[must_use]
    pub(crate) fn decode_checked(
        b: &[u8],
        d: &NemoChonkDims,
        exp_len: usize,
        req_mtp: bool,
    ) -> Option<Self> {
        if b.len() != NEMOCHONK_PFX_HEADER_BYTES || b[0..8] != NEMOCHONK_PFX_MAGIC {
            return None;
        }
        let mut w = [0u32; 10];
        for (i, dst) in w.iter_mut().enumerate() {
            *dst = u32::from_le_bytes(b[8 + i * 4..12 + i * 4].try_into().ok()?);
        }
        let exp_dims = d.prefix_dims_u32();
        if w[0] != NEMOCHONK_PFX_VERSION || w[2] as usize != exp_len || w[4..10] != exp_dims {
            return None;
        }
        let h = args!(Self; flags: w[1], prefix_len: w[2], mtp_kv_len: w[3], dims: exp_dims);
        if h.has_mtp_state() {
            (d.has_mtp && h.mtp_kv_len as usize == d.mtp_kv_len(exp_len)).then_some(h)
        } else {
            (!req_mtp && h.mtp_kv_len == 0).then_some(h)
        }
    }
}

impl CompiledEngine {
    #[inline]
    fn wide_prefix_dims(&self) -> NemoChonkDims {
        NemoChonkDims::from_config(
            &self.cfg,
            self.max_ctx,
            self.prefill_chunk_m,
            self.spec.mtp.is_some(),
        )
    }

    pub(crate) fn wide_l1_restorable_len(&self, prompt_ids: &[i32], max_t: usize) -> usize {
        let st = &self.cache.slots[0];
        let lcp = l1_lcp_prefix_len(&st.cached_tokens, prompt_ids, max_t);
        if lcp == 0 {
            0
        } else if lcp == st.kv_high_water {
            lcp
        } else if self.cache.gdp_ckpt_len > 0 && lcp >= self.cache.gdp_ckpt_len {
            self.cache.gdp_ckpt_len
        } else {
            0
        }
    }

    pub(crate) fn wide_l1_spec_restorable_len(&self, prompt_ids: &[i32]) -> usize {
        let (dim_b, cap, len) = (
            (self.cfg.hidden_size as usize) * 2,
            prompt_ids.len().saturating_sub(1),
            self.cache.mtp_ckpt_len,
        );
        if len == 0
            || len != self.cache.gdp_ckpt_len
            || self.cache.mtp_ckpt_h_last.len() != dim_b
            || len > cap
        {
            return 0;
        }
        usize::from(l1_lcp_prefix_len(&self.cache.slots[0].cached_tokens, prompt_ids, len) == len)
            * len
    }

    pub(crate) fn try_restore_wide_l1_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_t: usize,
    ) -> Result<PrefixRestore, EngineError> {
        let len = self.wide_l1_restorable_len(prompt_ids, max_t);
        if len == 0 {
            return Ok(PrefixRestore::default());
        }
        if len == self.cache.slots[0].kv_high_water {
            return Ok(
                args!(PrefixRestore; cache_tier: 1, cached_tokens: len, restore_ms: 0.0, exact_next_token: None),
            );
        }
        let t0 = Instant::now();
        self.transfer_gdp_checkpoint(false)?;
        self.cache.slots[0].cached_tokens.truncate(len);
        self.cache.slots[0].kv_high_water = len;
        Ok(
            args!(PrefixRestore; cache_tier: 1, cached_tokens: len, restore_ms: t0.elapsed().as_secs_f64() * 1000.0, exact_next_token: None),
        )
    }

    pub(crate) fn save_wide_l1_checkpoint(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        let st = &self.cache.slots[0];
        if tokens.is_empty()
            || tokens.len() != st.kv_high_water
            || st.cached_tokens.get(..tokens.len()) != Some(tokens)
        {
            return Ok(());
        }
        self.transfer_gdp_checkpoint(true)?;
        self.cache.gdp_ckpt_len = tokens.len();
        Ok(())
    }

    pub(crate) fn save_wide_nvme_prefix(
        &mut self,
        tokens: &[i32],
        include_mtp: bool,
    ) -> Result<(), EngineError> {
        let (p, d) = (tokens.len(), self.wide_prefix_dims());
        if p < MIN_EXACT_PREFIX_LEN
            || p > self.max_ctx
            || self.cache.gdp_ckpt_len != p
            || self.cache.gdp_ckpt_bytes.len() != d.gdp_total_bytes()
            || !self.cache.nvme_cache.can_store_exact(tokens, false)
        {
            return Ok(());
        }
        let valid_mtp = include_mtp
            && self.spec.mtp.is_some()
            && self.cache.mtp_ckpt_len == p
            && self.cache.mtp_ckpt_h_last.len() == d.mtp_h_last_bytes();
        let Some(stage) = self.cache.h_nvme_stage.as_mut() else {
            return Ok(());
        };
        let hdr = NemoChonkPrefixHeader::new(&d, p, valid_mtp).encode();
        let zero_pad = if d.has_mtp && !valid_mtp {
            vec![0u8; d.mtp_total_bytes(p)]
        } else {
            Vec::new()
        };
        let mut segs = Vec::with_capacity(2 + d.num_dsa * 3 + 4);
        segs.extend([
            SegmentSrc::HostBytes(&hdr),
            SegmentSrc::HostBytes(&self.cache.gdp_ckpt_bytes),
        ]);
        let mut push_dsa = |[k, v, ik]: [usize; 3], n: usize| -> Result<(), EngineError> {
            let (kv_b, ik_b) = (d.dsa_kv_bytes_n(n), d.dsa_ik_bytes_n(n));
            for (id, len) in [(k, kv_b), (v, kv_b), (ik, ik_b)] {
                segs.push(
                    self.state_arena
                        .segment_src_slot_len(id, 0, len)
                        .ok_or_else(|| EngineError::Runtime(format!("missing DSA plane {id}")))?,
                );
            }
            Ok(())
        };
        for &plane in &self.planes.dsa {
            push_dsa(plane, p)?;
        }
        if d.has_mtp {
            if valid_mtp {
                if let Some(plane) = self.planes.mtp_dsa {
                    push_dsa(plane, d.mtp_kv_len(p))?;
                    segs.push(SegmentSrc::HostBytes(&self.cache.mtp_ckpt_h_last));
                }
            } else {
                segs.push(SegmentSrc::HostBytes(&zero_pad));
            }
        }
        save_device_segments(
            &self.cache.nvme_cache,
            &mut self.runtime,
            stage,
            tokens,
            None,
            &segs,
        )
    }

    pub(crate) fn try_restore_wide_nvme_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_t: usize,
        need_logits: bool,
        require_mtp: bool,
        min_excl: usize,
    ) -> Result<PrefixRestore, EngineError> {
        if !self.cache.nvme_cache.enabled() || max_t < MIN_EXACT_PREFIX_LEN {
            return Ok(PrefixRestore::default());
        }
        let (d, max_ctx) = (self.wide_prefix_dims(), self.max_ctx);
        let Some(loaded) =
            self.cache
                .nvme_cache
                .find_and_load_segments(prompt_ids, max_t, need_logits, |n| {
                    (n > min_excl && n <= max_ctx)
                        .then(|| d.segment_lens(n))
                        .flatten()
                })
        else {
            return Ok(PrefixRestore::default());
        };
        let n_tok = loaded.token_count();
        let Some(segs) = loaded.segments() else {
            return Ok(PrefixRestore::default());
        };
        let Some(hdr) = NemoChonkPrefixHeader::decode_checked(segs[0], &d, n_tok, require_mtp)
        else {
            return Ok(PrefixRestore::default());
        };
        if !self.upload_wide_restored_h2d(&d, hdr.has_mtp_state(), &segs)? {
            return Ok(PrefixRestore::default());
        }
        self.cache.gdp_ckpt_bytes.clear();
        self.cache.gdp_ckpt_bytes.extend_from_slice(segs[1]);
        self.cache.gdp_ckpt_len = n_tok;
        self.cache.mtp_ckpt_h_last.clear();
        let (mtp_len, mtp_pos) = if hdr.has_mtp_state() && self.spec.mtp.is_some() {
            self.cache
                .mtp_ckpt_h_last
                .extend_from_slice(segs[2 + d.num_dsa * 3 + 3]);
            (n_tok, hdr.mtp_kv_len as usize)
        } else {
            (0, 0)
        };
        self.cache.mtp_ckpt_len = mtp_len;
        if let Some(mtp) = self.spec.mtp.as_mut() {
            mtp.seq_pos = mtp_pos;
        }
        let st = &mut self.cache.slots[0];
        st.cached_tokens.clear();
        st.cached_tokens.extend_from_slice(&loaded.meta.tokens);
        st.kv_high_water = n_tok;
        Ok(
            args!(PrefixRestore; cache_tier: 2, cached_tokens: n_tok, restore_ms: loaded.elapsed_ms(), exact_next_token: None),
        )
    }

    fn upload_wide_restored_h2d(
        &mut self,
        d: &NemoChonkDims,
        restore_mtp: bool,
        segs: &[&[u8]],
    ) -> Result<bool, EngineError> {
        let Some(stage) = self.cache.h_nvme_stage.as_mut() else {
            return Ok(false);
        };
        if self.planes.gdp.len() != d.num_gdp || self.planes.dsa.len() != d.num_dsa {
            return Ok(false);
        }
        let (conv_b, rec_b, list) = (
            d.gdp_conv_bytes(),
            d.gdp_rec_bytes(),
            self.runtime.compute()?,
        );
        let mut off = 0usize;
        for &[c_id, r_id] in &self.planes.gdp {
            for (id, len) in [(c_id, conv_b), (r_id, rec_b)] {
                self.state_arena.copy_plane_slot_h2d(
                    list,
                    stage,
                    id,
                    0,
                    &segs[1][off..off + len],
                )?;
                off += len;
            }
        }
        let dsa_iter = self
            .planes
            .dsa
            .iter()
            .copied()
            .chain(restore_mtp.then_some(self.planes.mtp_dsa).flatten());
        for (i, triple) in dsa_iter.enumerate() {
            for (j, id) in triple.into_iter().enumerate() {
                self.state_arena
                    .copy_plane_slot_h2d(list, stage, id, 0, segs[2 + i * 3 + j])?;
            }
        }
        Ok(true)
    }
}
