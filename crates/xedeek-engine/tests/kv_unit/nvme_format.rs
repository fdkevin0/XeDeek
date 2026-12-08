//! Property and bounds-checking tests for NVMe binary codecs.

use proptest::prelude::*;
use xedeek_engine::kv::nvme::{
    block_disk_bytes, decode_index, fnv1a_64, BlockHeader, PrefixHash, INDEX_MAGIC,
    INDEX_VERSION_V5, KV_BLOCK_DATA_BYTES,
};
use xedeek_engine::kv::KvError;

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
