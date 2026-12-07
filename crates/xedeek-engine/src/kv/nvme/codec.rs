//! Bounds-checked `index.bin` (v5) serializer and deserializer for the content-addressed L3 block pool.

use crate::kv::error::KvError;
use crate::kv::nvme::format::{
    fnv1a_64, DiskCheckpointMeta, PrefixHash, INDEX_MAGIC, INDEX_VERSION_V5, MAX_BLOCK_COUNT,
    MAX_ENTRY_COUNT, MAX_SKETCH_ELEMS, MAX_TOKEN_COUNT,
};

const INDEX_HEADER_BYTES: usize = 24;

/// Serializes index entries into the `index.bin` v5 binary format (including `block_hashes`).
#[must_use]
pub fn encode_index<'a>(entries: impl ExactSizeIterator<Item = &'a DiskCheckpointMeta>) -> Vec<u8> {
    let count = entries.len();
    let mut body = Vec::with_capacity(count * 320);

    for m in entries {
        let hex = m
            .hash
            .unwrap_or_else(|| PrefixHash::compute(&m.model_fingerprint, &m.tokens))
            .to_hex_bytes();
        push_bytes_with_len(&mut body, &hex);
        push_bytes_with_len(&mut body, m.model_fingerprint.as_bytes());
        body.extend_from_slice(&(m.tokens.len() as u32).to_le_bytes());
        body.extend_from_slice(&m.created_epoch_s.to_le_bytes());
        body.extend_from_slice(&m.last_access_epoch_s.to_le_bytes());
        body.extend_from_slice(&m.payload_bytes.to_le_bytes());
        body.extend_from_slice(&m.state_bytes.to_le_bytes());
        let flags = u8::from(m.has_next_token) | (u8::from(m.has_aux) << 1);
        body.push(flags);
        body.extend_from_slice(&m.next_token.to_le_bytes());
        body.extend_from_slice(&m.aux_start_pos.to_le_bytes());
        body.extend_from_slice(&m.aux_rows.to_le_bytes());
        body.extend_from_slice(&m.num_aux_layers.to_le_bytes());
        body.extend_from_slice(&m.aux_elems.to_le_bytes());
        body.extend_from_slice(&m.gdn_conv_bytes.to_le_bytes());
        body.extend_from_slice(&m.gdn_rec_bytes.to_le_bytes());
        body.extend_from_slice(&m.qsa_num_pages.to_le_bytes());
        body.extend_from_slice(&m.qsa_k_bytes_per_layer.to_le_bytes());
        body.extend_from_slice(&m.qsa_s_bytes_per_layer.to_le_bytes());
        body.extend_from_slice(&m.qsa_idx_bytes_per_layer.to_le_bytes());
        body.extend_from_slice(&m.real_ple_hist_bytes.to_le_bytes());
        body.extend_from_slice(&m.tok_hist[0].to_le_bytes());
        body.extend_from_slice(&m.tok_hist[1].to_le_bytes());
        body.extend_from_slice(&m.hit_count.to_le_bytes());
        for &tok in &m.tokens {
            body.extend_from_slice(&tok.to_le_bytes());
        }
        let sketch_n = m.hot_expert_sketch.len().min(MAX_SKETCH_ELEMS);
        body.extend_from_slice(&(sketch_n as u32).to_le_bytes());
        for &s in &m.hot_expert_sketch[..sketch_n] {
            body.extend_from_slice(&s.to_le_bytes());
        }
        let block_n = m.block_hashes.len().min(MAX_BLOCK_COUNT);
        body.extend_from_slice(&(block_n as u32).to_le_bytes());
        for &bh in &m.block_hashes[..block_n] {
            body.extend_from_slice(&bh.as_bytes());
        }
    }

    let mut full = Vec::with_capacity(INDEX_HEADER_BYTES + body.len());
    full.extend_from_slice(&INDEX_MAGIC);
    full.extend_from_slice(&INDEX_VERSION_V5.to_le_bytes());
    full.extend_from_slice(&(count as u32).to_le_bytes());
    full.extend_from_slice(&fnv1a_64(&body).to_le_bytes());
    full.extend_from_slice(&body);
    full
}

/// Decodes `index.bin` (v5) with checksum verification and allocation bounds checks.
pub fn decode_index(raw: &[u8]) -> Result<Vec<DiskCheckpointMeta>, KvError> {
    if raw.len() < INDEX_HEADER_BYTES {
        return Err(KvError::NvmeCorruptIndex(
            "index shorter than 24-byte header",
        ));
    }
    let mut r = SliceReader::new(raw);
    if r.read_bytes(8)? != INDEX_MAGIC {
        return Err(KvError::NvmeCorruptIndex("invalid index magic"));
    }
    let version = r.read_u32()?;
    if version != INDEX_VERSION_V5 {
        return Err(KvError::NvmeCorruptIndex("unsupported index version"));
    }
    let count = r.read_u32()? as usize;
    if count > MAX_ENTRY_COUNT {
        return Err(KvError::NvmeCorruptIndex("entry count exceeds cap"));
    }
    let expected_checksum = r.read_u64()?;
    if fnv1a_64(&raw[INDEX_HEADER_BYTES..]) != expected_checksum {
        return Err(KvError::NvmeCorruptIndex("index checksum mismatch"));
    }

    let mut out = Vec::with_capacity(count.min(r.remaining() / 64));
    for _ in 0..count {
        let hash = PrefixHash::from_hex(&r.read_utf8(64)?).ok();
        let model_fingerprint = r.read_utf8(4096)?;
        let token_count = r.read_u32()?;
        let created_epoch_s = r.read_i64()?;
        let last_access_epoch_s = r.read_i64()?;
        let payload_bytes = r.read_u64()?;
        let state_bytes = r.read_u64()?;
        let flags = r.read_u8()?;
        let next_token = r.read_i32()?;
        let aux_start_pos = r.read_i32()?;
        let aux_rows = r.read_u32()?;
        let num_aux_layers = r.read_u32()?;
        let aux_elems = r.read_u64()?;
        let gdn_conv_bytes = r.read_u64()?;
        let gdn_rec_bytes = r.read_u64()?;
        let qsa_num_pages = r.read_u64()?;
        let qsa_k_bytes_per_layer = r.read_u64()?;
        let qsa_s_bytes_per_layer = r.read_u64()?;
        let qsa_idx_bytes_per_layer = r.read_u64()?;
        let real_ple_hist_bytes = r.read_u64()?;
        let tok_hist = [r.read_i32()?, r.read_i32()?];
        let hit_count = r.read_u32()?;

        let tok_len = token_count as usize;
        if tok_len > MAX_TOKEN_COUNT || tok_len.saturating_mul(4) > r.remaining() {
            return Err(KvError::NvmeCorruptIndex(
                "token_count exceeds bounds or remaining bytes",
            ));
        }
        let mut tokens = Vec::with_capacity(tok_len);
        for _ in 0..tok_len {
            tokens.push(r.read_i32()?);
        }

        let sketch_count = r.read_u32()? as usize;
        if sketch_count > MAX_SKETCH_ELEMS || sketch_count.saturating_mul(2) > r.remaining() {
            return Err(KvError::NvmeCorruptIndex(
                "sketch_count exceeds bounds or remaining bytes",
            ));
        }
        let mut hot_expert_sketch = Vec::with_capacity(sketch_count);
        for _ in 0..sketch_count {
            hot_expert_sketch.push(r.read_u16()?);
        }

        let block_count = r.read_u32()? as usize;
        if block_count > MAX_BLOCK_COUNT || block_count.saturating_mul(16) > r.remaining() {
            return Err(KvError::NvmeCorruptIndex(
                "block_count exceeds bounds or remaining bytes",
            ));
        }
        let mut block_hashes = Vec::with_capacity(block_count);
        for _ in 0..block_count {
            block_hashes.push(PrefixHash::from_bytes(r.read_array::<16>()?));
        }

        out.push(DiskCheckpointMeta {
            hash,
            model_fingerprint,
            token_count,
            created_epoch_s,
            last_access_epoch_s,
            hit_count,
            payload_bytes,
            state_bytes,
            has_next_token: (flags & 0x01) != 0,
            next_token,
            has_aux: (flags & 0x02) != 0,
            aux_start_pos,
            aux_rows,
            num_aux_layers,
            aux_elems,
            gdn_conv_bytes,
            gdn_rec_bytes,
            qsa_num_pages,
            qsa_k_bytes_per_layer,
            qsa_s_bytes_per_layer,
            qsa_idx_bytes_per_layer,
            real_ple_hist_bytes,
            tok_hist,
            tokens,
            hot_expert_sketch,
            block_hashes,
        });
    }
    Ok(out)
}

fn push_bytes_with_len(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

struct SliceReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], KvError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.data.len())
            .ok_or(KvError::NvmeCorruptIndex("unexpected EOF"))?;
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], KvError> {
        let bytes = self.read_bytes(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(bytes);
        Ok(arr)
    }

    fn read_u8(&mut self) -> Result<u8, KvError> {
        Ok(self.read_array::<1>()?[0])
    }

    fn read_u16(&mut self) -> Result<u16, KvError> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, KvError> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_i32(&mut self) -> Result<i32, KvError> {
        Ok(i32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, KvError> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_i64(&mut self) -> Result<i64, KvError> {
        Ok(i64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_utf8(&mut self, max_len: usize) -> Result<String, KvError> {
        let len = self.read_u32()? as usize;
        if len > max_len {
            return Err(KvError::NvmeCorruptIndex("string exceeds max_len"));
        }
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|_| KvError::NvmeCorruptIndex("invalid UTF-8 string"))
    }
}
