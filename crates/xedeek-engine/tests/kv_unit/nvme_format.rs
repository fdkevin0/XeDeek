//! Property and bounds-checking tests for NVMe binary codecs.

use proptest::prelude::*;
use xedeek_engine::kv::nvme::{
    block_disk_bytes, decode_index, encode_index, fnv1a_64, BlockHeader, ColdBoxDirectory,
    DiskCheckpointMeta, PrefixHash, BOX_MAGIC, INDEX_MAGIC, INDEX_VERSION_V5, INDEX_VERSION_V6,
    INDEX_VERSION_V7, KV_BLOCK_DATA_BYTES,
};
use xedeek_engine::kv::KvError;
use xedeek_runtime::api::MultimodalSpanKey;

#[test]
fn prefix_hash_is_deterministic_and_32_lowercase_hex() {
    let (a, b) = ([1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 9]);
    let h1 = PrefixHash::compute("model-rtn-v1", &a);
    let h2 = PrefixHash::compute("model-rtn-v1", &a);
    let h3 = PrefixHash::compute("model-w3a16-v2", &a);
    let h4 = PrefixHash::compute("model-rtn-v1", &b);
    assert_eq!(h1, h2);
    assert!(h1 != h3 && h1 != h4);

    let s = h1.to_hex();
    assert!(s.len() == 32 && s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
    assert_eq!(PrefixHash::from_hex(&s).unwrap(), h1);
    assert!(PrefixHash::from_hex("ABCDEF0123456789ABCDEF0123456789").is_err());
    assert!(PrefixHash::from_hex("short").is_err());
}

#[test]
fn decode_index_rejects_oversized_token_count_without_oom() {
    let hash = PrefixHash::compute("fp", &[1, 2, 3]).to_hex_bytes();
    let body = [
        &(hash.len() as u32).to_le_bytes()[..],
        &hash,
        &2u32.to_le_bytes(),
        b"fp",
        &u32::MAX.to_le_bytes(),
        &[0u8; 108],
    ]
    .concat();
    let full = [
        &INDEX_MAGIC[..],
        &INDEX_VERSION_V5.to_le_bytes(),
        &1u32.to_le_bytes(),
        &fnv1a_64(&body).to_le_bytes(),
        &body,
    ]
    .concat();
    assert!(matches!(
        decode_index(&full),
        Err(KvError::NvmeCorruptIndex(_))
    ));
}

fn encode_legacy_v5_entry(m: &DiskCheckpointMeta) -> Vec<u8> {
    let hex = m
        .hash
        .unwrap_or_else(|| PrefixHash::compute(&m.model_fingerprint, &m.tokens))
        .to_hex_bytes();
    let mut body = Vec::new();
    body.extend_from_slice(&(hex.len() as u32).to_le_bytes());
    body.extend_from_slice(&hex);
    body.extend_from_slice(&(m.model_fingerprint.len() as u32).to_le_bytes());
    body.extend_from_slice(m.model_fingerprint.as_bytes());
    body.extend_from_slice(&(m.tokens.len() as u32).to_le_bytes());
    body.extend_from_slice(&m.created_epoch_s.to_le_bytes());
    body.extend_from_slice(&m.last_access_epoch_s.to_le_bytes());
    body.extend_from_slice(&m.payload_bytes.to_le_bytes());
    body.extend_from_slice(&m.state_bytes.to_le_bytes());
    body.push(u8::from(m.has_next_token) | (u8::from(m.has_aux) << 1));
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
    body.extend_from_slice(&m.ple_hist_bytes.to_le_bytes());
    body.extend_from_slice(&m.tok_hist[0].to_le_bytes());
    body.extend_from_slice(&m.tok_hist[1].to_le_bytes());
    body.extend_from_slice(&m.hit_count.to_le_bytes());
    for &t in &m.tokens {
        body.extend_from_slice(&t.to_le_bytes());
    }
    body.extend_from_slice(&(m.hot_expert_sketch.len() as u32).to_le_bytes());
    for &s in &m.hot_expert_sketch {
        body.extend_from_slice(&s.to_le_bytes());
    }
    body.extend_from_slice(&(m.block_hashes.len() as u32).to_le_bytes());
    for bh in &m.block_hashes {
        body.extend_from_slice(&bh.as_bytes());
    }
    let mut out = Vec::new();
    out.extend_from_slice(&INDEX_MAGIC);
    out.extend_from_slice(&INDEX_VERSION_V5.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&fnv1a_64(&body).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

#[test]
fn prefix_hash_with_multimodal_preserves_text_compat_and_separates_images() {
    let toks = [1, 2, 3, 4, 5, 6, 7, 8];
    let text_legacy = PrefixHash::compute("fp", &toks);
    let text_mm = PrefixHash::compute_with_multimodal("fp", &toks, &[]);
    assert_eq!(text_legacy, text_mm);

    let span_a = MultimodalSpanKey {
        token_offset: 2,
        num_tokens: 4,
        grid_thw: [1, 4, 4],
        content_hash: [0x11; 16],
    };
    let span_b = MultimodalSpanKey {
        content_hash: [0x22; 16],
        ..span_a
    };
    let h_a = PrefixHash::compute_with_multimodal("fp", &toks, &[span_a]);
    let h_b = PrefixHash::compute_with_multimodal("fp", &toks, &[span_b]);
    assert_ne!(h_a, text_legacy);
    assert_ne!(h_a, h_b);
}

fn encode_legacy_v6_entry(m: &DiskCheckpointMeta) -> Vec<u8> {
    let mut v5 = encode_legacy_v5_entry(m);
    let mut body = v5.split_off(24);
    body.extend_from_slice(&(m.multimodal_spans.len() as u32).to_le_bytes());
    for s in &m.multimodal_spans {
        body.extend_from_slice(&(s.token_offset as u64).to_le_bytes());
        body.extend_from_slice(&(s.num_tokens as u64).to_le_bytes());
        for g in s.grid_thw {
            body.extend_from_slice(&g.to_le_bytes());
        }
        body.extend_from_slice(&s.content_hash);
    }
    let mut out = Vec::new();
    out.extend_from_slice(&INDEX_MAGIC);
    out.extend_from_slice(&INDEX_VERSION_V6.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&fnv1a_64(&body).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

#[test]
fn decode_index_accepts_legacy_v5_v6_and_roundtrips_v7_cold_extents() {
    let legacy_meta = DiskCheckpointMeta {
        hash: Some(PrefixHash::compute("fp-v5", &[10, 20, 30])),
        model_fingerprint: "fp-v5".into(),
        token_count: 3,
        tokens: vec![10, 20, 30],
        block_hashes: vec![PrefixHash::compute_block("fp-v5", b"abc")],
        ..DiskCheckpointMeta::default()
    };
    let v5_raw = encode_legacy_v5_entry(&legacy_meta);
    let v5_decoded = decode_index(&v5_raw).expect("v5 index must remain readable");
    assert_eq!(v5_decoded.len(), 1);
    assert_eq!(v5_decoded[0].tokens, vec![10, 20, 30]);
    assert_eq!(v5_decoded[0].multimodal_spans.len(), 0);
    assert!(!v5_decoded[0].has_cold_extents());

    let span = MultimodalSpanKey {
        token_offset: 1,
        num_tokens: 4,
        grid_thw: [1, 4, 4],
        content_hash: [0xAB; 16],
    };
    let mut v6_meta = DiskCheckpointMeta::new("fp-v6", vec![1, 2, 3, 4, 5, 6], 64);
    v6_meta.multimodal_spans = vec![span];
    v6_meta.hash = Some(PrefixHash::compute_with_multimodal(
        "fp-v6",
        &v6_meta.tokens,
        &v6_meta.multimodal_spans,
    ));
    let v6_raw = encode_legacy_v6_entry(&v6_meta);
    let v6_decoded = decode_index(&v6_raw).expect("v6 index must remain readable");
    assert_eq!(v6_decoded.len(), 1);
    assert_eq!(v6_decoded[0].multimodal_spans, vec![span]);
    assert_eq!(v6_decoded[0].checkpoint_gen, 0);

    let mut v7_meta = v6_meta;
    v7_meta.checkpoint_gen = 7;
    v7_meta.box_bytes = 96;
    v7_meta.box_block_hashes = vec![PrefixHash::compute_box("fp-v6", b"box-meta")];
    v7_meta.cold_kv_page_bytes = 512;
    v7_meta.cold_kv_page_count = 2;
    v7_meta.cold_kv_block_hashes = vec![
        PrefixHash::compute_block("fp-v6", &[1u8; 512]),
        PrefixHash::compute_block("fp-v6", &[2u8; 512]),
    ];
    let v7_raw = encode_index(std::iter::once(&v7_meta));
    assert_eq!(&v7_raw[8..12], &INDEX_VERSION_V7.to_le_bytes());
    let v7_decoded = decode_index(&v7_raw).expect("v7 decode succeeds");
    assert_eq!(v7_decoded.len(), 1);
    assert_eq!(v7_decoded[0], v7_meta);

    let box_dir = ColdBoxDirectory {
        num_kv_layers: 2,
        total_pages: 16,
        hot_sink_pages: 1,
        hot_tail_start_page: 12,
        hot_tail_pages: 4,
        cold_entries: vec![(0, 1), (0, 2), (1, 1)],
        dc_box_summary: vec![0x5A; 32],
    };
    let encoded_dir = box_dir.encode();
    assert_eq!(ColdBoxDirectory::decode(&encoded_dir).unwrap(), box_dir);
    let box_hdr = BlockHeader {
        payload_bytes: encoded_dir.len() as u32,
        total_file_bytes: block_disk_bytes(encoded_dir.len()) as u32,
        payload_checksum: fnv1a_64(&encoded_dir),
        hash_bytes: PrefixHash::compute_box("fp-v6", &encoded_dir).to_hex_bytes(),
    };
    assert_eq!(
        BlockHeader::decode_with_magic(&box_hdr.encode_with_magic(BOX_MAGIC), BOX_MAGIC).unwrap(),
        box_hdr
    );
    assert!(BlockHeader::decode(&box_hdr.encode_with_magic(BOX_MAGIC)).is_err());
}

proptest! {
    #[test]
    fn decode_index_and_block_header_never_panic_on_corrupt_bytes(
        bytes in prop::collection::vec(any::<u8>(), 0..512),
    ) {
        let _ = decode_index(&bytes);
        let _ = BlockHeader::decode(&bytes);
    }

    #[test]
    fn block_header_roundtrips(
        payload_bytes in 0u32..=(KV_BLOCK_DATA_BYTES as u32),
        payload_checksum in any::<u64>(),
        payload_seed in prop::collection::vec(any::<u8>(), 1..32),
    ) {
        let hdr = BlockHeader {
            payload_bytes,
            total_file_bytes: block_disk_bytes(payload_bytes as usize) as u32,
            payload_checksum,
            hash_bytes: PrefixHash::compute_block("fp", &payload_seed).to_hex_bytes(),
        };
        prop_assert_eq!(BlockHeader::decode(&hdr.encode()).unwrap(), hdr);
    }
}
