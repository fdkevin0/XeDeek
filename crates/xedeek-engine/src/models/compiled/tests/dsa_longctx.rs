//! Offline tests for WideResidual (`NemoChonk`) ultra-long-context DSA scaling:
//! tiled `d_idx_scores` + running top-K exactness, `O(1)` workspace/VRAM budgeting
//! (`64K`/`128K`/`256K` composed with `W4A16_G128`), and 9-layer `Q8_0` `ColdBlockPool` paging.

use xedeek_core::model_registry::WeightPrecision;
use xedeek_core::quant::kv_q4::KvQuantMode;

use crate::kv::cold_pool::{ColdBlockPool, ColdPoolConfig};
use crate::kv::paged::kv_page_byte_strides;
use crate::kv::KV_PAGE_TOKENS;
use crate::models::offline_harness::*;

use super::super::budget::{plan_nemochonk_memory_budget, plan_wide_res_vram_budget};
use super::super::loader::wide_res::estimate_dense_bytes;
use super::super::ops::dsa::{dsa_score_order_key, dsa_score_tile_tokens, TiledTopKMerger};
use super::super::*;
use super::nemochonk::{pattern_bytes, test_nano_scale_dims, CompiledWideResHarness};

fn untiled_dsa_topk_reference(
    scores: &[f32],
    q_len: usize,
    total_len: usize,
    pos_start: usize,
    topk: usize,
) -> Vec<i32> {
    let mut out = vec![-1i32; q_len * topk];
    for q in 0..q_len {
        let causal_len = pos_start + q + 1;
        let dst = &mut out[q * topk..(q + 1) * topk];
        if causal_len <= topk {
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = if i < causal_len { i as i32 } else { -1 };
            }
            continue;
        }
        let mut ranked: Vec<(u32, i32)> = (0..causal_len)
            .map(|k| (dsa_score_order_key(scores[q * total_len + k]), k as i32))
            .collect();
        ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (dst_id, &(_, tok_id)) in dst.iter_mut().zip(ranked.iter().take(topk)) {
            *dst_id = tok_id;
        }
        dst.sort_unstable();
    }
    out
}

fn synth_dsa_scores(q_len: usize, total_len: usize, pos_start: usize, seed: u32) -> Vec<f32> {
    let mut out = vec![-1e30f32; q_len * total_len];
    let mut s = seed.wrapping_mul(0x9E37_79B9) ^ 0x51A7_1337;
    for q in 0..q_len {
        let causal_len = pos_start + q + 1;
        for k in 0..causal_len.min(total_len) {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let bucket = (s >> 24) & 0x3F;
            out[q * total_len + k] = match bucket {
                0 => 0.0,
                1 => -0.0,
                2..=5 => 3.5,
                6..=9 => -2.25,
                _ => (((s >> 8) as i32 - (1 << 23)) as f32) * 1e-6,
            };
        }
    }
    out
}

fn check_tiled_vs_untiled_case(
    q_len: usize,
    pos_start: usize,
    topk: usize,
    tile_sizes: &[usize],
    seed: u32,
) {
    let total_len = pos_start + q_len;
    let full = synth_dsa_scores(q_len, total_len, pos_start, seed);
    let expected = untiled_dsa_topk_reference(&full, q_len, total_len, pos_start, topk);
    for &tile_cap in tile_sizes {
        let mut merger = TiledTopKMerger::new(q_len, pos_start, topk);
        let mut tile_start = 0usize;
        while tile_start < total_len {
            let tile_len = (total_len - tile_start).min(tile_cap);
            let mut tile_buf = Vec::with_capacity(q_len * tile_len);
            for q in 0..q_len {
                tile_buf.extend_from_slice(
                    &full[q * total_len + tile_start..q * total_len + tile_start + tile_len],
                );
            }
            merger.merge_tile(tile_start, tile_len, &tile_buf);
            tile_start += tile_len;
        }
        let mut got = vec![-99i32; q_len * topk];
        merger.finish_into(&mut got);
        assert_eq!(
            got, expected,
            "mismatch q_len={q_len} pos_start={pos_start} topk={topk} tile_cap={tile_cap}"
        );
    }
}

fn check_9layer_dsa_q8_cold_pool_roundtrip() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (num_dsa_layers, max_pages, vram_cap_pages) = (9usize, 2048usize, 256usize);
    let (pk, ps) = kv_page_byte_strides(KvQuantMode::Q8_0, 1, 256);
    assert_eq!((pk, ps), (64 * 256, 64 * 2));
    let mut pool = ColdBlockPool::new(
        &ColdPoolConfig {
            spill_root: dir.path().to_path_buf(),
            num_kv_layers: num_dsa_layers,
            max_pages,
            page_k_b: pk,
            page_s_b: ps,
            vram_cap_pages,
            write_ring_pages: 16,
            window_pages: 48,
        },
        false,
    )
    .expect("create 9-layer DSA ColdBlockPool");
    let sample_pages = [256usize, 512, 1023, 1536, 2047];
    let mut expected_pages = Vec::new();
    for layer in 0..num_dsa_layers {
        let mut layer_exp = Vec::new();
        for &lp in &sample_pages {
            let tag = ((layer * 37 + lp * 13) & 0xFF) as u8;
            let kp = pattern_bytes(pk, tag);
            let vp = pattern_bytes(pk, tag.wrapping_add(1));
            let ks = pattern_bytes(ps, tag.wrapping_add(2));
            let vs = pattern_bytes(ps, tag.wrapping_add(3));
            pool.spill_layer_pages(layer, &[lp], [&kp, &vp, &ks, &vs])
                .expect("spill DSA cold page");
            layer_exp.push((lp, kp, vp, ks, vs));
        }
        expected_pages.push(layer_exp);
    }
    let win = pool.window_pages();
    for (layer, layer_exp) in expected_pages.iter().enumerate() {
        let mut host = [
            vec![0u8; win * pk],
            vec![0u8; win * pk],
            vec![0u8; win * ps],
            vec![0u8; win * ps],
        ];
        let mut host_refs = {
            let [a, b, c, d] = &mut host;
            [
                a.as_mut_slice(),
                b.as_mut_slice(),
                c.as_mut_slice(),
                d.as_mut_slice(),
            ]
        };
        pool.ensure_layer_pages_resident(layer, &sample_pages, &mut host_refs)
            .expect("fetch spilled DSA pages");
        let raw_pos: Vec<i32> = [0, 127, 256 * 64 + 7, 1023 * 64 + 63, 2047 * 64 + 19]
            .into_iter()
            .collect();
        let mut remapped = vec![-1i32; raw_pos.len()];
        pool.remap_positions_for_decode(
            layer,
            &raw_pos,
            vram_cap_pages * KV_PAGE_TOKENS,
            &mut remapped,
        )
        .expect("remap cold positions");
        assert_eq!(remapped[0], 0);
        assert_eq!(remapped[1], 127);
        for &rm in &remapped[2..] {
            assert!(rm >= (vram_cap_pages * KV_PAGE_TOKENS) as i32);
        }
        for (lp, kp, vp, ks, vs) in layer_exp {
            let phys = pool.resident_slot_of(layer, *lp).expect("resident slot");
            assert_eq!(&host[0][phys * pk..(phys + 1) * pk], kp.as_slice());
            assert_eq!(&host[1][phys * pk..(phys + 1) * pk], vp.as_slice());
            assert_eq!(&host[2][phys * ps..(phys + 1) * ps], ks.as_slice());
            assert_eq!(&host[3][phys * ps..(phys + 1) * ps], vs.as_slice());
        }
    }
}

#[test]
fn dsa_tiled_topk_matches_full_untiled_reference_across_multitile_lengths() {
    check_tiled_vs_untiled_case(1, 500, 32, &[17, 64, 128, 256, 512], 101);
    check_tiled_vs_untiled_case(9, 310, 64, &[17, 64, 128, 256], 202);
    check_tiled_vs_untiled_case(12, 24, 32, &[7, 16, 64], 303);
    check_tiled_vs_untiled_case(8, 20, 64, &[5, 16], 404);
}

#[test]
fn dsa_idx_scores_workspace_strictly_o1_and_budget_fits_64k_128k_256k() {
    let (cfg, dims) = test_nano_scale_dims();
    let ws_16k = compiled_ws_spec_wide_res(&cfg, 16_384, 128, true);
    let ws_64k = compiled_ws_spec_wide_res(&cfg, 65_536, 128, true);
    let ws_128k = compiled_ws_spec_wide_res(&cfg, 131_072, 128, true);
    let ws_256k = compiled_ws_spec_wide_res(&cfg, 262_144, 128, true);
    let ws_1m = compiled_ws_spec_wide_res(&cfg, 1_048_576, 128, true);
    let expected_scores = 128 * DSA_SCORE_TILE_TOKENS * 4;
    assert_eq!(ws_16k.d_idx_scores, expected_scores);
    assert_eq!(ws_64k.d_idx_scores, expected_scores);
    assert_eq!(ws_128k.d_idx_scores, expected_scores);
    assert_eq!(ws_256k.d_idx_scores, expected_scores);
    assert_eq!(ws_1m.d_idx_scores, expected_scores);
    assert_eq!(dsa_score_tile_tokens(expected_scores, 1), 1_048_576);
    assert_eq!(dsa_score_tile_tokens(expected_scores, 4), 262_144);
    assert_eq!(dsa_score_tile_tokens(expected_scores, 128), 8_192);

    let b16 = plan_nemochonk_memory_budget(&cfg, 16_384, 128, true, KvQuantMode::Q8_0, None, None)
        .unwrap();
    let b64 = plan_nemochonk_memory_budget(&cfg, 65_536, 128, true, KvQuantMode::Q8_0, None, None)
        .unwrap();
    let b128 =
        plan_nemochonk_memory_budget(&cfg, 131_072, 128, true, KvQuantMode::Q8_0, None, None)
            .unwrap();
    let b256 =
        plan_nemochonk_memory_budget(&cfg, 262_144, 128, true, KvQuantMode::Q8_0, None, None)
            .unwrap();
    assert_eq!(b16.total_dsa_layers, 9);
    assert_eq!(b16.dsa_total_bytes_per_tok_all_layers, 9 * 772);
    assert!(!b16.uses_host_tier);
    assert!(b64.uses_host_tier);
    assert!(!b64.uses_nvme_tier);
    assert!(b128.uses_host_tier);
    assert!(b256.uses_nvme_tier);
    assert_eq!(b16.vram_dsa_kv_bytes, b64.vram_dsa_kv_bytes);
    assert_eq!(b64.vram_dsa_kv_bytes, b128.vram_dsa_kv_bytes);
    assert_eq!(b128.vram_dsa_kv_bytes, b256.vram_dsa_kv_bytes);
    assert_eq!(b16.vram_d_idx_scores_bytes, b256.vram_d_idx_scores_bytes);
    assert_eq!(b16.vram_workspace_bytes, b256.vram_workspace_bytes);
    assert!(b256.host_usm_kv_bytes < b128.host_usm_kv_bytes);
    assert!(b256.nvme_cold_kv_bytes > 0);
    // Verify exact 95B VRAM totals + W4A16_G128 composition stay within Arc A770 16 GiB (0 B GTT).
    let dense_q8 = estimate_dense_bytes(&cfg, &dims, WeightPrecision::Q8);
    let dense_w4 = estimate_dense_bytes(&cfg, &dims, WeightPrecision::W4);
    let lm_head_b = 131_072usize * 3072 + 131_072 * (3072 / 128) * 2;
    let a770_total = 16u64 * 1024 * 1024 * 1024;
    let opts = CompiledLoadOptions {
        vram_cap_bytes: Some(15_744 * 1024 * 1024),
        ..CompiledLoadOptions::default()
    };
    let slot_bytes = (dims.num_moe * dims.expert_lens().total_bytes()) as u64;
    let margin = 128u64 * 1024 * 1024;
    let (_, hot_q8_64k) = plan_wide_res_vram_budget(
        a770_total,
        (lm_head_b + dense_q8 + b64.vram_state_and_ws_bytes()) as u64 + margin,
        slot_bytes,
        dims.num_experts,
        &opts,
    );
    let (_, hot_w4_64k) = plan_wide_res_vram_budget(
        a770_total,
        (lm_head_b + dense_w4 + b64.vram_state_and_ws_bytes()) as u64 + margin,
        slot_bytes,
        dims.num_experts,
        &opts,
    );
    let (_, hot_w4_128k) = plan_wide_res_vram_budget(
        a770_total,
        (lm_head_b + dense_w4 + b128.vram_state_and_ws_bytes()) as u64 + margin,
        slot_bytes,
        dims.num_experts,
        &opts,
    );
    let (_, hot_w4_256k) = plan_wide_res_vram_budget(
        a770_total,
        (lm_head_b + dense_w4 + b256.vram_state_and_ws_bytes()) as u64 + margin,
        slot_bytes,
        dims.num_experts,
        &opts,
    );
    assert!(hot_w4_64k > hot_q8_64k);
    assert!(hot_w4_64k >= 35);
    assert!(hot_w4_128k >= 34);
    assert!(hot_w4_256k >= 31);
    assert!(b64.vram_dsa_total_bytes() < 230 * 1024 * 1024);
    assert!(b128.vram_dsa_total_bytes() < 370 * 1024 * 1024);
    assert!(b256.vram_dsa_total_bytes() < 660 * 1024 * 1024);
}

#[test]
fn dsa_q8_cold_block_paging_roundtrip_and_longctx_strict_hazard_check() {
    check_9layer_dsa_q8_cold_pool_roundtrip();
    let mut h = CompiledWideResHarness::open_with_ctx(131_072, 128, 512, 16, true);
    // Multi-tile prefill (`m = 128`, `pos = 20_000` -> `20_128 > 8_192` -> 3 tiled `dsa_indexer_scores` launches).
    h.env.sink.clear_launches();
    h.run(128, 20_000).unwrap();
    let tile_launches = h
        .env
        .sink
        .launches()
        .iter()
        .filter(|l| l.kernel_name.contains("dsa_indexer_scores"))
        .count();
    assert_eq!(tile_launches, 3);
    assert!(h
        .env
        .sink
        .launches()
        .iter()
        .any(|l| l.kernel_name.contains("gqa_sparse_decode_256")));
    // Single-tile long-context decode (`m = 1`, `pos = 65_536` and `131_000`) within 4 MiB `d_idx_scores`.
    check_run!(
        h.env,
        h.run(1, 65_536),
        "qknorm_prope_kvwrite dsa_indexer_scores dsa_radix_topk gqa_sparse_decode_256_split_s1",
        ""
    );
    check_run!(
        h.env,
        h.run(1, 131_000),
        "qknorm_prope_kvwrite dsa_indexer_scores dsa_radix_topk gqa_sparse_decode_256_split_s1",
        ""
    );
    assert_strict_boundaries!(h.env, h.ws_arena, h.ws.d_streams, h.run(128, 20_000), "");
}
