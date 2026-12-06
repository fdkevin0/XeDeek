//! Property and bounds-checking tests for NVMe binary codecs.

use proptest::prelude::*;
use xedeek_engine::kv::nvme::{
    decode_index, fnv1a_64, BlobHeader, PrefixHash, INDEX_MAGIC, INDEX_VERSION_V4,
};
use xedeek_engine::kv::KvError;

#[test]
fn prefix_hash_is_deterministic_and_32_lowercase_hex() {
    let a = [1, 2, 3, 4, 5, 6, 7, 8];
    let b = [1, 2, 3, 4, 5, 6, 7, 9];
    let h1 = PrefixHash::compute("model-rtn-v1", &a);
    let h2 = PrefixHash::compute("model-rtn-v1", &a);
    let h3 = PrefixHash::compute("model-w3a16-v2", &a);
    let h4 = PrefixHash::compute("model-rtn-v1", &b);

    assert_eq!(h1, h2);
    assert_ne!(h1, h3);
    assert_ne!(h1, h4);
    let s = h1.to_hex();
    assert_eq!(s.len(), 32);
    assert!(s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
    assert_eq!(PrefixHash::from_hex(&s).unwrap(), h1);
    assert!(PrefixHash::from_hex("ABCDEF0123456789ABCDEF0123456789").is_err());
    assert!(PrefixHash::from_hex("short").is_err());
}

#[test]
fn decode_index_rejects_oversized_token_count_without_oom() {
    let mut body = Vec::new();
    let hash = PrefixHash::compute("fp", &[1, 2, 3]).to_hex_bytes();
    body.extend_from_slice(&(hash.len() as u32).to_le_bytes());
    body.extend_from_slice(&hash);
    body.extend_from_slice(&2u32.to_le_bytes());
    body.extend_from_slice(b"fp");
    body.extend_from_slice(&u32::MAX.to_le_bytes());
    body.extend_from_slice(&[0u8; 108]);

    let mut full = Vec::new();
    full.extend_from_slice(&INDEX_MAGIC);
    full.extend_from_slice(&INDEX_VERSION_V4.to_le_bytes());
    full.extend_from_slice(&1u32.to_le_bytes());
    full.extend_from_slice(&fnv1a_64(&body).to_le_bytes());
    full.extend_from_slice(&body);

    assert!(matches!(
        decode_index(&full),
        Err(KvError::NvmeCorruptIndex(_))
    ));
}

proptest! {
    #[test]
    fn decode_index_and_blob_never_panic_on_corrupt_bytes(
        bytes in prop::collection::vec(any::<u8>(), 0..512),
    ) {
        let _ = decode_index(&bytes);
        let _ = BlobHeader::decode(&bytes);
    }

    #[test]
    fn blob_header_roundtrips(
        state_bytes in any::<u64>(),
        aux_bytes in any::<u64>(),
        total_file_bytes in any::<u64>(),
        tokens in prop::collection::vec(any::<i32>(), 1..32),
    ) {
        let hash = PrefixHash::compute("fp", &tokens);
        let hdr = BlobHeader {
            state_bytes,
            aux_bytes,
            total_file_bytes,
            hash_bytes: hash.to_hex_bytes(),
        };
        let encoded = hdr.encode();
        let decoded = BlobHeader::decode(&encoded).unwrap();
        prop_assert_eq!(decoded, hdr);
    }
}
