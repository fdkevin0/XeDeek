//! L1/L2 NVMe `DirectBlockIo` prefix state codec (`XDNCPFX1` v2: `Q8_0`/`K8V4`/`Q4_0` paged DSA
//! KV + FP16 IK) and multi-session save/restore for WideResidual (`NemoChonk`) inside [`CompiledEngine`].

use std::time::Instant;

use xedeek_core::model_registry::WeightPrecision;
use xedeek_core::quant::kv_q4::KvQuantMode;

use crate::causal_target::PrefixRestore;
use crate::kv::nvme_cache::{
    copy_host_to_dev_at_chunked, l1_lcp_prefix_len, save_device_segments, SegmentSrc,
};
use crate::kv::{KV_PAGE_TOKENS, MIN_EXACT_PREFIX_LEN};
use crate::EngineError;

pub(crate) use super::NEMOCHONK_PFX_HEADER_BYTES;
use super::{args, CompiledEngine, CompiledKvStore, NemoChonkDims};

pub(crate) const NEMOCHONK_PFX_MAGIC: [u8; 8] = *b"XDNCPFX1";
/// Bumped from `1` (legacy FP16 planar DSA KV) to `2` (quantized paged DSA KV + FP16 IK)
/// so stale v1 NVMe prefix caches are cleanly rejected without corruption.
pub(crate) const NEMOCHONK_PFX_VERSION: u32 = 2;
pub(crate) const FLAG_HAS_MTP_STATE: u32 = 1 << 0;
const FLAG_KV_QUANT_SHIFT: u32 = 1;
const FLAG_KV_QUANT_MASK: u32 = 0b11 << FLAG_KV_QUANT_SHIFT;

#[inline]
const fn encode_kv_quant_flag(q: KvQuantMode) -> u32 {
    (q.index() as u32) << FLAG_KV_QUANT_SHIFT
}

#[inline]
const fn wide_res_quant_cache_tag(precision: WeightPrecision) -> &'static str {
    match precision {
        WeightPrecision::Auto | WeightPrecision::Q8 => "q8_0",
        WeightPrecision::W4 => "w4a16_g128",
        WeightPrecision::W4Conservative => "w4a16_g128_conservative",
        WeightPrecision::Native => "native",
    }
}

#[must_use]
pub(crate) fn nemochonk_nvme_fingerprint(
    fp: &str,
    d: &NemoChonkDims,
    weight_precision: WeightPrecision,
) -> String {
    let dq = wide_res_quant_cache_tag(weight_precision);
    format!(
        "nemochonk-v2|fp={fp}|kvq={:?}|dq={dq}|b={}|gdp={}|dsa={}|gh={}|hd={}|ih={}|id={}|dim={}|mtp={}",
        d.kv_quant,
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
        let flags = (u32::from(vm) * FLAG_HAS_MTP_STATE) | encode_kv_quant_flag(d.kv_quant);
        args!(Self; flags: flags, prefix_len: prefix_len as u32,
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
        if w[0] != NEMOCHONK_PFX_VERSION
            || (w[1] & FLAG_KV_QUANT_MASK) != encode_kv_quant_flag(d.kv_quant)
            || w[2] as usize != exp_len
            || w[4..10] != exp_dims
        {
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
        let kv_quant = match &self.kv_store {
            CompiledKvStore::Tiered(tkv) => tkv.kv_quant,
            CompiledKvStore::Arena { kv_quant, .. } => *kv_quant,
            CompiledKvStore::Paged(kv) => kv.view().kv_quant(),
        };
        NemoChonkDims::from_config_with_kv(
            &self.cfg,
            self.max_ctx,
            self.prefill_chunk_m,
            self.spec.mtp.is_some(),
            kv_quant,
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
        if let CompiledKvStore::Tiered(tkv) = &mut self.kv_store {
            if let Some(hsk) = tkv.host_sparse_kv.first_mut().and_then(Option::as_mut) {
                hsk.invalidate_from(len);
            }
        }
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

    fn capture_dsa_kv_host_if_migrated(
        &mut self,
        d: &NemoChonkDims,
        p: usize,
        valid_mtp: bool,
    ) -> Result<Vec<[Vec<u8>; 4]>, EngineError> {
        let CompiledKvStore::Tiered(tkv) = &mut self.kv_store else {
            return Ok(Vec::new());
        };
        if !tkv.is_host_migrated(0) {
            return Ok(Vec::new());
        }
        let hsk = tkv.host_sparse_kv[0]
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing DSA host_sparse_kv".into()))?;
        let n_layers = d.num_dsa + usize::from(valid_mtp);
        let mut out = Vec::with_capacity(n_layers);
        for qi in 0..n_layers {
            let n = if qi < d.num_dsa { p } else { d.mtp_kv_len(p) };
            let n_pages = n.div_ceil(KV_PAGE_TOKENS);
            let [kd, ks, vd, vs] = d.dsa_kv_plane_bytes_n(n);
            let mut bufs = [vec![0u8; kd], vec![0u8; vd], vec![0u8; ks], vec![0u8; vs]];
            if n_pages > 0 {
                let [bk, bv, bks, bvs] = &mut bufs;
                hsk.read_logical_kv_pages(qi, 0, n_pages, &mut [bk, bv, bks, bvs])?;
            }
            // Reorder from [k, v, ks, vs] into segment order [k, ks, v, vs].
            let [k, v, ks_b, vs_b] = bufs;
            out.push([k, ks_b, v, vs_b]);
        }
        Ok(out)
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
        let host_kv_owned = self.capture_dsa_kv_host_if_migrated(&d, p, valid_mtp)?;
        let Some(stage) = self.cache.h_nvme_stage.as_mut() else {
            return Ok(());
        };
        let CompiledKvStore::Tiered(tkv) = &self.kv_store else {
            return Ok(());
        };
        let hdr = NemoChonkPrefixHeader::new(&d, p, valid_mtp).encode();
        let zero_pad = if d.has_mtp && !valid_mtp {
            vec![0u8; d.mtp_total_bytes(p)]
        } else {
            Vec::new()
        };
        let mut segs = Vec::with_capacity(2 + d.num_dsa * 5 + 6);
        segs.extend([
            SegmentSrc::HostBytes(&hdr),
            SegmentSrc::HostBytes(&self.cache.gdp_ckpt_bytes),
        ]);
        let mut push_dsa = |qi: usize, ik_id: usize, n: usize| -> Result<(), EngineError> {
            let [kd, ks, vd, vs] = d.dsa_kv_plane_bytes_n(n);
            if let Some(owned) = host_kv_owned.get(qi) {
                for b in owned {
                    segs.push(SegmentSrc::HostBytes(b));
                }
            } else {
                let kv = tkv
                    .kv_layers
                    .get(qi)
                    .ok_or_else(|| EngineError::Runtime(format!("missing DSA KV layer {qi}")))?;
                segs.extend([
                    SegmentSrc::DeviceBuf {
                        buf: &kv.k_pages,
                        len: kd,
                    },
                    SegmentSrc::DeviceBuf {
                        buf: &kv.k_scales,
                        len: ks,
                    },
                    SegmentSrc::DeviceBuf {
                        buf: &kv.v_pages,
                        len: vd,
                    },
                    SegmentSrc::DeviceBuf {
                        buf: &kv.v_scales,
                        len: vs,
                    },
                ]);
            }
            segs.push(
                self.state_arena
                    .segment_src_slot_len(ik_id, 0, d.dsa_ik_bytes_n(n))
                    .ok_or_else(|| EngineError::Runtime(format!("missing DSA IK plane {ik_id}")))?,
            );
            Ok(())
        };
        for (qi, &ik_id) in self.planes.dsa.iter().enumerate() {
            push_dsa(qi, ik_id, p)?;
        }
        if d.has_mtp {
            if valid_mtp {
                if let Some(ik_id) = self.planes.mtp_dsa {
                    push_dsa(self.planes.dsa.len(), ik_id, d.mtp_kv_len(p))?;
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
        if !self.upload_wide_restored_h2d(&d, n_tok, hdr.has_mtp_state(), &segs)? {
            return Ok(PrefixRestore::default());
        }
        self.cache.gdp_ckpt_bytes.clear();
        self.cache.gdp_ckpt_bytes.extend_from_slice(segs[1]);
        self.cache.gdp_ckpt_len = n_tok;
        self.cache.mtp_ckpt_h_last.clear();
        let (mtp_len, mtp_pos) = if hdr.has_mtp_state() && self.spec.mtp.is_some() {
            self.cache
                .mtp_ckpt_h_last
                .extend_from_slice(segs[2 + d.num_dsa * 5 + 5]);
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
        n_tok: usize,
        restore_mtp: bool,
        segs: &[&[u8]],
    ) -> Result<bool, EngineError> {
        let Some(stage) = self.cache.h_nvme_stage.as_mut() else {
            return Ok(false);
        };
        let CompiledKvStore::Tiered(tkv) = &mut self.kv_store else {
            return Ok(false);
        };
        if self.planes.gdp.len() != d.num_gdp || self.planes.dsa.len() != d.num_dsa {
            return Ok(false);
        }
        let vram_cap = tkv.qsa_vram_cap_tokens;
        let restore_to_host = n_tok > vram_cap;
        if let Some(hsk) = tkv.host_sparse_kv[0].as_mut() {
            if restore_to_host {
                self.runtime.synchronize_active()?;
                hsk.ensure_host_backing_capacity(&self.runtime.context().clone(), n_tok)?;
            }
            hsk.reset(self.max_ctx, restore_to_host);
        }
        tkv.kv_alloc.reset();
        tkv.kv_alloc.ensure_tokens(n_tok.min(vram_cap))?;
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
        for (qi, ik_id) in dsa_iter.enumerate() {
            let base = 2 + qi * 5;
            let (kp_s, ks_s, vp_s, vs_s, ik_s) = (
                segs[base],
                segs[base + 1],
                segs[base + 2],
                segs[base + 3],
                segs[base + 4],
            );
            let layer_toks = if qi < d.num_dsa {
                n_tok
            } else {
                d.mtp_kv_len(n_tok)
            };
            let vram_pages = layer_toks.min(vram_cap).div_ceil(KV_PAGE_TOKENS);
            let [pkd, pks, pvd, pvs] = d.dsa_page_plane_strides();
            let kv = &mut tkv.kv_layers[qi];
            for (buf, src, n) in [
                (&mut kv.k_pages, kp_s, (vram_pages * pkd).min(kp_s.len())),
                (&mut kv.k_scales, ks_s, (vram_pages * pks).min(ks_s.len())),
                (&mut kv.v_pages, vp_s, (vram_pages * pvd).min(vp_s.len())),
                (&mut kv.v_scales, vs_s, (vram_pages * pvs).min(vs_s.len())),
            ] {
                if n > 0 {
                    copy_host_to_dev_at_chunked(list, buf, 0, stage, &src[..n])?;
                }
            }
            if restore_to_host {
                let hsk = tkv.host_sparse_kv[0]
                    .as_mut()
                    .ok_or_else(|| EngineError::Runtime("missing DSA host_sparse_kv".into()))?;
                let total_pages = layer_toks.div_ceil(KV_PAGE_TOKENS);
                if let Some(ref mut pool) = hsk.cold_pool {
                    if total_pages > 0 {
                        pool.spill_layer_contiguous_pages(
                            qi,
                            0,
                            total_pages,
                            [kp_s, vp_s, ks_s, vs_s],
                        )?;
                    }
                } else {
                    for (dst, src) in [
                        (&mut hsk.host_k_pages[qi], kp_s),
                        (&mut hsk.host_v_pages[qi], vp_s),
                        (&mut hsk.host_k_scales[qi], ks_s),
                        (&mut hsk.host_v_scales[qi], vs_s),
                    ] {
                        dst.as_bytes_mut()[..src.len()].copy_from_slice(src);
                    }
                }
            }
            self.state_arena
                .copy_plane_slot_h2d(list, stage, ik_id, 0, ik_s)?;
        }
        Ok(true)
    }
}
