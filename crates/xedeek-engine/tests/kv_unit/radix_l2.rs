//! Unit and property tests for [`RadixPrefixIndex`].

use proptest::prelude::*;
use std::collections::HashMap;
use xedeek_engine::kv::{KvError, PrefixBlockKey, RadixPrefixIndex, KV_PAGE_TOKENS};

fn make_block(start: i32) -> [i32; KV_PAGE_TOKENS] {
    core::array::from_fn(|i| start + i as i32)
}

fn make_seq(start: i32, count: usize) -> Vec<i32> {
    (0..count).map(|i| start + i as i32).collect()
}

#[test]
fn prefix_match_and_lru_eviction() {
    let mut idx = RadixPrefixIndex::new(3).unwrap();
    let seq_a = make_seq(100, 128);
    let b0: [i32; KV_PAGE_TOKENS] = seq_a[..64].try_into().unwrap();
    let b1: [i32; KV_PAGE_TOKENS] = seq_a[64..128].try_into().unwrap();

    let r0 = idx.insert_block(0, &b0).unwrap();
    let r1 = idx.insert_block(r0.self_hash, &b1).unwrap();
    assert!(r0.inserted_new);
    assert!(r1.inserted_new);
    assert_eq!(idx.cached_blocks(), 2);
    assert_eq!(idx.free_blocks(), 1);

    let mut seq_b = seq_a.clone();
    seq_b[70] = 9999;
    let m_b = idx.match_prefix(&seq_b);
    assert_eq!(m_b.matched_blocks, 1);
    assert_eq!(m_b.l2_page_ids, vec![r0.l2_page_id]);

    let b1_div: [i32; KV_PAGE_TOKENS] = seq_b[64..128].try_into().unwrap();
    let r2 = idx.insert_block(m_b.last_hash, &b1_div).unwrap();
    let r3 = idx.insert_block(0, &make_block(5000)).unwrap();
    assert!(r2.inserted_new);
    assert!(r3.inserted_new);
    assert_eq!(idx.cached_blocks(), 3);
    assert_eq!(r3.l2_page_id, r1.l2_page_id);

    let m_a = idx.match_prefix(&seq_a);
    assert_eq!(m_a.matched_blocks, 1);
}

#[test]
fn pin_protects_from_eviction_and_errors_when_all_pinned() {
    let mut idx = RadixPrefixIndex::new(2).unwrap();
    let b0 = make_block(0);
    let b1 = make_block(100);
    let b2 = make_block(200);

    let r0 = idx.insert_block(0, &b0).unwrap();
    let r1 = idx.insert_block(0, &b1).unwrap();
    let k0 = PrefixBlockKey::new(0, b0);

    assert!(idx.pin(&k0));
    let r2 = idx.insert_block(0, &b2).unwrap();
    assert_eq!(r2.l2_page_id, r1.l2_page_id);
    assert_eq!(idx.match_prefix(&b0).l2_page_ids, vec![r0.l2_page_id]);
    assert_eq!(idx.match_prefix(&b1).matched_blocks, 0);

    assert!(idx.pin(&PrefixBlockKey::new(0, b2)));
    assert!(matches!(
        idx.insert_block(0, &make_block(300)),
        Err(KvError::RadixAllPagesPinned)
    ));

    assert!(idx.unpin(&k0));
    assert!(idx.insert_block(0, &make_block(300)).is_ok());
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

proptest! {
    #[test]
    fn lru_and_open_addressing_match_reference_model(
        cap in 1usize..=8,
        ops in prop::collection::vec(
            prop_oneof![
                (0i32..20).prop_map(Op::Insert),
                (0i32..20).prop_map(Op::Match),
                (0i32..20).prop_map(Op::Pin),
                (0i32..20).prop_map(Op::Unpin),
            ],
            1..200,
        ),
    ) {
        let mut idx = RadixPrefixIndex::new(cap).unwrap();
        let mut model: HashMap<i32, (usize, u64, u32)> = HashMap::new();
        let mut free_pages: Vec<usize> = (0..cap).rev().collect();
        let mut clock = 0u64;

        for op in ops {
            clock += 1;
            match op {
                Op::Insert(tag) => {
                    let block = make_block(tag * 100);
                    let res = idx.insert_block(0, &block);
                    if let Some(entry) = model.get_mut(&tag) {
                        let r = res.unwrap();
                        prop_assert!(!r.inserted_new);
                        prop_assert_eq!(r.l2_page_id, entry.0);
                        entry.1 = clock;
                    } else if let Some(page) = free_pages.pop() {
                        let r = res.unwrap();
                        prop_assert!(r.inserted_new);
                        prop_assert_eq!(r.l2_page_id, page);
                        model.insert(tag, (page, clock, 0));
                    } else if let Some((&victim_tag, &(victim_page, _, _))) = model
                        .iter()
                        .filter(|(_, (_, _, pins))| *pins == 0)
                        .min_by_key(|(_, (_, rank, _))| *rank)
                    {
                        model.remove(&victim_tag);
                        model.insert(tag, (victim_page, clock, 0));
                        let r = res.unwrap();
                        prop_assert!(r.inserted_new);
                        prop_assert_eq!(r.l2_page_id, victim_page);
                    } else {
                        prop_assert!(matches!(res, Err(KvError::RadixAllPagesPinned)));
                    }
                }
                Op::Match(tag) => {
                    let block = make_block(tag * 100);
                    let res = idx.match_prefix(&block);
                    if let Some(entry) = model.get_mut(&tag) {
                        entry.1 = clock;
                        prop_assert_eq!(res.matched_blocks, 1);
                        prop_assert_eq!(res.l2_page_ids, vec![entry.0]);
                    } else {
                        prop_assert_eq!(res.matched_blocks, 0);
                    }
                }
                Op::Pin(tag) => {
                    let key = PrefixBlockKey::new(0, make_block(tag * 100));
                    let ok = idx.pin(&key);
                    if let Some(entry) = model.get_mut(&tag) {
                        entry.2 = entry.2.saturating_add(1);
                        prop_assert!(ok);
                    } else {
                        prop_assert!(!ok);
                    }
                }
                Op::Unpin(tag) => {
                    let key = PrefixBlockKey::new(0, make_block(tag * 100));
                    let ok = idx.unpin(&key);
                    if let Some(entry) = model.get_mut(&tag) {
                        entry.2 = entry.2.saturating_sub(1);
                        prop_assert!(ok);
                    } else {
                        prop_assert!(!ok);
                    }
                }
            }
            prop_assert_eq!(idx.cached_blocks(), model.len());
            prop_assert_eq!(idx.free_blocks(), cap - model.len());
        }
    }
}
