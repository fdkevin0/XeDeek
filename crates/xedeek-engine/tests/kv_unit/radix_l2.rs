//! Unit and property tests for [`RadixPrefixIndex`].

use proptest::prelude::*;
use std::collections::HashMap;
use xedeek_engine::kv::{KvError, PrefixBlockKey, RadixPrefixIndex, KV_PAGE_TOKENS};

fn blk(start: i32) -> [i32; KV_PAGE_TOKENS] {
    core::array::from_fn(|i| start + i as i32)
}

#[test]
fn prefix_match_and_lru_eviction() {
    let mut idx = RadixPrefixIndex::new(3).unwrap();
    let seq_a: Vec<i32> = (100..228).collect();
    let b0: [i32; KV_PAGE_TOKENS] = seq_a[..64].try_into().unwrap();
    let b1: [i32; KV_PAGE_TOKENS] = seq_a[64..128].try_into().unwrap();
    let r0 = idx.insert_block(0, &b0).unwrap();
    let r1 = idx.insert_block(r0.self_hash, &b1).unwrap();
    assert!(r0.inserted_new && r1.inserted_new);
    assert_eq!((idx.cached_blocks(), idx.free_blocks()), (2, 1));

    let mut seq_b = seq_a.clone();
    seq_b[70] = 9999;
    let m_b = idx.match_prefix(&seq_b);
    assert_eq!(
        (m_b.matched_blocks, m_b.l2_page_ids),
        (1, vec![r0.l2_page_id])
    );

    let b1_div: [i32; KV_PAGE_TOKENS] = seq_b[64..128].try_into().unwrap();
    let r2 = idx.insert_block(m_b.last_hash, &b1_div).unwrap();
    let r3 = idx.insert_block(0, &blk(5000)).unwrap();
    assert!(r2.inserted_new && r3.inserted_new);
    assert_eq!((idx.cached_blocks(), r3.l2_page_id), (3, r1.l2_page_id));
    assert_eq!(idx.match_prefix(&seq_a).matched_blocks, 1);
}

#[test]
fn pin_protects_from_eviction_and_errors_when_all_pinned() {
    let mut idx = RadixPrefixIndex::new(2).unwrap();
    let (b0, b1, b2) = (blk(0), blk(100), blk(200));
    let r0 = idx.insert_block(0, &b0).unwrap();
    let r1 = idx.insert_block(0, &b1).unwrap();
    let k0 = PrefixBlockKey::new(0, b0);

    assert!(idx.pin(&k0));
    assert_eq!(idx.insert_block(0, &b2).unwrap().l2_page_id, r1.l2_page_id);
    assert_eq!(idx.match_prefix(&b0).l2_page_ids, vec![r0.l2_page_id]);
    assert_eq!(idx.match_prefix(&b1).matched_blocks, 0);

    assert!(idx.pin(&PrefixBlockKey::new(0, b2)));
    assert!(matches!(
        idx.insert_block(0, &blk(300)),
        Err(KvError::RadixAllPagesPinned)
    ));
    assert!(idx.unpin(&k0));
    assert!(idx.insert_block(0, &blk(300)).is_ok());
}

#[test]
fn zero_capacity_rejected() {
    assert!(matches!(
        RadixPrefixIndex::new(0),
        Err(KvError::RadixInvalidCapacity(0))
    ));
}

#[derive(Clone, Debug)]
enum Op {
    Insert(i32),
    Match(i32),
    Pin(i32),
    Unpin(i32),
}

fn verify_reference_trace(cap: usize, ops: Vec<Op>) -> Result<(), TestCaseError> {
    let mut idx = RadixPrefixIndex::new(cap).unwrap();
    let mut model: HashMap<i32, (usize, u64, u32)> = HashMap::new();
    let mut free: Vec<usize> = (0..cap).rev().collect();
    for (step, op) in ops.into_iter().enumerate() {
        let clock = step as u64 + 1;
        match op {
            Op::Insert(tag) => {
                let res = idx.insert_block(0, &blk(tag * 100));
                if let Some(e) = model.get_mut(&tag) {
                    let r = res.unwrap();
                    prop_assert!(!r.inserted_new && r.l2_page_id == e.0);
                    e.1 = clock;
                } else if let Some(page) = free.pop().or_else(|| {
                    let (&vt, &(vp, _, _)) = model
                        .iter()
                        .filter(|(_, (_, _, p))| *p == 0)
                        .min_by_key(|(_, (_, r, _))| *r)?;
                    model.remove(&vt);
                    Some(vp)
                }) {
                    let r = res.unwrap();
                    prop_assert!(r.inserted_new && r.l2_page_id == page);
                    model.insert(tag, (page, clock, 0));
                } else {
                    prop_assert!(matches!(res, Err(KvError::RadixAllPagesPinned)));
                }
            }
            Op::Match(tag) => {
                let res = idx.match_prefix(&blk(tag * 100));
                if let Some(e) = model.get_mut(&tag) {
                    e.1 = clock;
                    prop_assert!(res.matched_blocks == 1 && res.l2_page_ids == [e.0]);
                } else {
                    prop_assert_eq!(res.matched_blocks, 0);
                }
            }
            Op::Pin(tag) | Op::Unpin(tag) => {
                let is_pin = matches!(op, Op::Pin(_));
                let key = PrefixBlockKey::new(0, blk(tag * 100));
                let ok = if is_pin {
                    idx.pin(&key)
                } else {
                    idx.unpin(&key)
                };
                if let Some(e) = model.get_mut(&tag) {
                    e.2 = if is_pin {
                        e.2.saturating_add(1)
                    } else {
                        e.2.saturating_sub(1)
                    };
                    prop_assert!(ok);
                } else {
                    prop_assert!(!ok);
                }
            }
        }
        prop_assert_eq!(
            (idx.cached_blocks(), idx.free_blocks()),
            (model.len(), cap - model.len())
        );
    }
    Ok(())
}

proptest! {
    #[test]
    fn lru_and_open_addressing_match_reference_model(
        cap in 1usize..=8,
        ops in prop::collection::vec(
            prop_oneof![
                (0i32..20).prop_map(Op::Insert), (0i32..20).prop_map(Op::Match),
                (0i32..20).prop_map(Op::Pin), (0i32..20).prop_map(Op::Unpin),
            ],
            1..200,
        ),
    ) {
        verify_reference_trace(cap, ops)?;
    }
}
