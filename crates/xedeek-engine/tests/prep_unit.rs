//! Unit tests for `xedeek-engine` host preparation modules.

use std::collections::BTreeMap;

use tempfile::TempDir;
use xedeek_core::quant::f32_to_f16_bits;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::quant::q8::Q8G128Spec;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_engine::policy::{dequantize_ple_w4a16_row, pack_ple_w4a16_row};
use xedeek_engine::{
    compute_auto_vram_cap_bytes, compute_real_ple_global_rows, estimate_vram_budget,
    gather_host_kv_tokens, plan_nonuniform_hot_caps, GdnStateLayout, HostSparseKvPlan,
    HostSparseKvSlotCache, KvPageLayout, KvSlotAllocator, PleCompressedFormat, PleMetaBlob,
    PleNgramWindow, PleTableBacking, RealPleCache, StateArenaPlan, VramBudgetParams, WeightQuant,
    KV_PAGE_TOKENS, REAL_PLE_CACHE_SETS,
};
use xedeek_hf::{
    write_safetensors, HfPleDtype, HfPleMeta, HfPleShardSpan, SafetensorsLoader,
    SafetensorsOutputTensor,
};

#[test]
fn budget_matches_cpp_r60_and_test_cases() {
    let cfg = ModelConfig::qwen38_flash_next();
    let vram_15gib = 15 * 1024 * 1024 * 1024;

    let est_w4 = estimate_vram_budget(
        &cfg,
        &VramBudgetParams {
            max_ctx: 4096,
            lm_head_quant: WeightQuant::W4A16G128,
            has_dynamic_hc: true,
            dhc_quant: WeightQuant::W4A16G128,
            dhc_lowrank: 320,
            dhc_up_k_pad: 384,
            real_ple_mode: true,
            ple_proj_quant: WeightQuant::W4A16G128,
            host_sparse_kv: false,
            effective_vram_cap_bytes: vram_15gib,
            gu_dtype: TensorDType::W4A16G128,
            dn_dtype: TensorDType::F16,
        },
    )
    .unwrap();

    let est_w3 = estimate_vram_budget(
        &cfg,
        &VramBudgetParams {
            gu_dtype: TensorDType::W3A16G64,
            dn_dtype: TensorDType::W3A16G64,
            ..VramBudgetParams::mixed_w3_gu_w4_dn(vram_15gib)
        },
    )
    .unwrap();

    let est_w3_256k = estimate_vram_budget(
        &cfg,
        &VramBudgetParams {
            max_ctx: 262_144,
            host_sparse_kv: true,
            gu_dtype: TensorDType::W3A16G64,
            dn_dtype: TensorDType::W3A16G64,
            ..VramBudgetParams::mixed_w3_gu_w4_dn(vram_15gib)
        },
    )
    .unwrap();

    let est_mixed =
        estimate_vram_budget(&cfg, &VramBudgetParams::mixed_w3_gu_w4_dn(vram_15gib)).unwrap();

    assert_eq!(est_w4.expert_slot_bytes_all_layers, 121_651_200);
    assert_eq!(est_w3.expert_slot_bytes_all_layers, 95_846_400);
    assert_eq!(est_mixed.expert_slot_bytes_all_layers, 104_448_000);
    assert!(est_w3.recommended_hot_cap > est_w4.recommended_hot_cap + 20);
    assert!(est_w3.recommended_hot_cap >= 130);
    assert!(est_mixed.recommended_hot_cap > est_w4.recommended_hot_cap);
    assert!(est_mixed.recommended_hot_cap <= est_w3.recommended_hot_cap);
    assert!(est_w3_256k.kv_vram_bytes > 190 * 1024 * 1024);
    assert!(est_w3_256k.kv_vram_bytes < 210 * 1024 * 1024);
    assert!(est_w3_256k.recommended_hot_cap >= 120);

    // R60 256K host-sparse-KV under ~14.64 GiB budget (15.38 GiB safe cap minus DFlash2 reserve).
    let cap_1464 = (14.64 * 1024.0 * 1024.0 * 1024.0) as usize;
    let est_r60_256k = estimate_vram_budget(
        &cfg,
        &VramBudgetParams {
            max_ctx: 262_144,
            host_sparse_kv: true,
            ..VramBudgetParams::mixed_w3_gu_w4_dn(cap_1464)
        },
    )
    .unwrap();
    let total_r60 = est_r60_256k.fixed_vram_bytes
        + est_r60_256k.recommended_hot_cap * est_r60_256k.expert_slot_bytes_all_layers;
    let total_gib = total_r60 as f64 / (1024.0 * 1024.0 * 1024.0);
    assert!(
        (14.50..=14.64).contains(&total_gib),
        "total_gib={total_gib}"
    );
    assert!((115..=121).contains(&est_r60_256k.recommended_hot_cap));

    let caps =
        plan_nonuniform_hot_caps(&cfg, est_r60_256k.recommended_hot_cap, true, None).unwrap();
    assert_eq!(caps.len(), 48);
    let sum: u32 = caps.iter().sum();
    assert_eq!(sum, 48 * est_r60_256k.recommended_hot_cap as u32);
    assert!(caps.iter().all(|&c| (64..=192).contains(&c)));
}

#[test]
fn qwen4_35b_a3b_budget_and_40l_caps() {
    let cfg = ModelConfig::qwen4_35b_a3b();
    cfg.validate().unwrap();
    let cap_15gib = 15 * 1024 * 1024 * 1024;

    let est_w4 = estimate_vram_budget(
        &cfg,
        &VramBudgetParams {
            max_ctx: 16_384,
            lm_head_quant: WeightQuant::W4A16G128,
            has_dynamic_hc: true,
            dhc_quant: WeightQuant::W4A16G128,
            dhc_lowrank: 256,
            dhc_up_k_pad: 256,
            real_ple_mode: true,
            ple_proj_quant: WeightQuant::W4A16G128,
            host_sparse_kv: false,
            effective_vram_cap_bytes: cap_15gib,
            gu_dtype: TensorDType::W4A16G128,
            dn_dtype: TensorDType::F16,
        },
    )
    .unwrap();
    assert!(
        est_w4.recommended_hot_cap >= 190,
        "hot_cap={}",
        est_w4.recommended_hot_cap
    );
    assert!(est_w4.recommended_hot_cap <= 256);

    let est_w3 = estimate_vram_budget(
        &cfg,
        &VramBudgetParams {
            max_ctx: 16_384,
            lm_head_quant: WeightQuant::W4A16G128,
            has_dynamic_hc: true,
            dhc_quant: WeightQuant::W4A16G128,
            dhc_lowrank: 256,
            dhc_up_k_pad: 256,
            real_ple_mode: true,
            ple_proj_quant: WeightQuant::W4A16G128,
            host_sparse_kv: false,
            effective_vram_cap_bytes: cap_15gib,
            gu_dtype: TensorDType::W3A16G64,
            dn_dtype: TensorDType::W3A16G64,
        },
    )
    .unwrap();
    assert_eq!(est_w3.recommended_hot_cap, 256);

    let caps = plan_nonuniform_hot_caps(&cfg, est_w4.recommended_hot_cap, true, None).unwrap();
    assert_eq!(caps.len(), 40);
    assert!(caps.iter().all(|&c| c == est_w4.recommended_hot_cap as u32));
}

#[test]
fn auto_vram_cap_respects_reserves() {
    let gib = 1024 * 1024 * 1024;
    let uncalibrated = compute_auto_vram_cap_bytes(16 * gib, 16 * gib, 900 * 1024 * 1024, 0, 0);
    assert_eq!(uncalibrated, 16 * gib - 900 * 1024 * 1024);

    let calibrated = compute_auto_vram_cap_bytes(
        16 * gib,
        16 * gib,
        900 * 1024 * 1024,
        15_744 * 1024 * 1024,
        512 * 1024 * 1024,
    );
    assert_eq!(calibrated, (15_744 - 512) * 1024 * 1024);
}

#[test]
fn ple_direct_hf_mmap_multishard_bf16_f16_fp8_and_cache() {
    let dir = TempDir::new().expect("tempdir");
    let ple_dim = 16usize;
    let shard0_vals: Vec<f32> = (0..4 * ple_dim)
        .map(|i| (i as f32) * 0.0625 - 1.0)
        .collect();
    let shard0_bf16: Vec<u8> = shard0_vals
        .iter()
        .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let shard1_f16: Vec<u8> = (0..4 * ple_dim)
        .map(|i| f32_to_f16_bits((i as f32) * 0.125 - 0.5))
        .flat_map(u16::to_le_bytes)
        .collect();

    let s0_path = dir.path().join("shard0.safetensors");
    let s1_path = dir.path().join("shard1.safetensors");
    let mut m0 = BTreeMap::new();
    m0.insert(
        "shard_0".to_owned(),
        SafetensorsOutputTensor {
            dtype: "BF16",
            shape: vec![4, ple_dim],
            data: &shard0_bf16,
        },
    );
    write_safetensors(&s0_path, &m0, None).expect("write shard0");

    let mut m1 = BTreeMap::new();
    m1.insert(
        "shard_1".to_owned(),
        SafetensorsOutputTensor {
            dtype: "F16",
            shape: vec![4, ple_dim],
            data: &shard1_f16,
        },
    );
    write_safetensors(&s1_path, &m1, None).expect("write shard1");

    let l0 = SafetensorsLoader::open_single_file(&s0_path).expect("open s0");
    let l1 = SafetensorsLoader::open_single_file(&s1_path).expect("open s1");
    let sp0 = l0.tensor_file_span("shard_0").expect("span 0");
    let sp1 = l1.tensor_file_span("shard_1").expect("span 1");

    let hf_ple = HfPleMeta {
        proj_dtype: TensorDType::W4A16G128,
        conv_k: 4,
        ple_dim,
        total_rows: 8,
        shards: vec![
            HfPleShardSpan {
                shard_index: 0,
                path: sp0.path,
                byte_offset: sp0.byte_offset,
                byte_len: sp0.byte_len,
                row_start: 0,
                row_count: 4,
                dtype: HfPleDtype::Bf16,
            },
            HfPleShardSpan {
                shard_index: 1,
                path: sp1.path,
                byte_offset: sp1.byte_offset,
                byte_len: sp1.byte_len,
                row_start: 4,
                row_count: 4,
                dtype: HfPleDtype::F16,
            },
        ],
        weight_scale: None,
        eos_token_id: 2,
    };

    let backing = PleTableBacking::open_direct_hf_mmap(&hf_ple).expect("open direct mmap");
    assert_eq!(backing.total_rows(), 8);
    assert_eq!(backing.mode_name(), "bf16-mmap");
    backing.advise_row_willneed(0);
    backing.advise_row_willneed(7);
    backing.advise_row_willneed(999);

    let mut cache = RealPleCache::new(ple_dim, backing.total_rows()).expect("cache");
    let row0 = cache.fetch_row_f16(&backing, 0).expect("row0").to_vec();
    let expected_row0: Vec<u16> = shard0_vals[..ple_dim]
        .iter()
        .map(|&v| f32_to_f16_bits(f32::from_bits(v.to_bits() & 0xFFFF_0000)))
        .collect();
    assert_eq!(row0, expected_row0);

    let row5 = cache.fetch_row_f16(&backing, 5).expect("row5").to_vec();
    let expected_row5: Vec<u16> = (ple_dim..2 * ple_dim)
        .map(|i| f32_to_f16_bits((i as f32) * 0.125 - 0.5))
        .collect();
    assert_eq!(row5, expected_row5);
    assert_eq!(cache.stats().lookups, 2);
    assert_eq!(cache.stats().hits, 0);

    let row5_hit = cache.fetch_row_f16(&backing, 5).expect("row5 hit").to_vec();
    assert_eq!(row5_hit, expected_row5);
    assert_eq!(cache.stats().lookups, 3);
    assert_eq!(cache.stats().hits, 1);
}

#[test]
fn ple_ngram_hash_and_in_ram_w4_cache_work() {
    let hc_h = 512usize;
    let n_heads = 4usize;
    let conv_k = 4usize;
    let meta = PleMetaBlob {
        ngram_size: 3,
        n_heads,
        hc_hidden: hc_h,
        conv_k,
        eos_token_id: 2,
        multipliers: vec![100_003, 100_019, 100_043],
        vocab_sizes: vec![17, 19, 23, 29],
        offsets: vec![0, 17, 36, 59],
        norm_key_w: vec![1.0; hc_h],
        norm_query_w: vec![1.0; hc_h],
        norm_conv_w: vec![1.0; hc_h],
        conv_w: vec![1.0; conv_k * hc_h],
    };

    let mut rows = [0u64; 4];
    compute_real_ple_global_rows(
        &meta,
        PleNgramWindow {
            tok_prev2: 10,
            tok_prev1: 20,
            tok_cur: 30,
            pos: 0,
        },
        &mut rows,
    )
    .unwrap();
    let mut rows_explicit_eos = [0u64; 4];
    compute_real_ple_global_rows(
        &meta,
        PleNgramWindow {
            tok_prev2: 2,
            tok_prev1: 2,
            tok_cur: 30,
            pos: 5,
        },
        &mut rows_explicit_eos,
    )
    .unwrap();
    assert_eq!(rows, rows_explicit_eos);

    let ple_dim = 160u32;
    let row_bytes = PleCompressedFormat::W4a16.row_bytes(ple_dim as usize);
    let total_rows = 88usize;
    let mut table = vec![0u8; total_rows * row_bytes];
    let src_row: Vec<f32> = (0..ple_dim).map(|i| (i as f32) * 0.01 - 0.5).collect();
    for r in 0..total_rows {
        let start = r * row_bytes;
        pack_ple_w4a16_row(
            &src_row,
            &mut table[start..start + row_bytes],
            ple_dim,
            ple_dim,
        )
        .unwrap();
    }

    let backing = PleTableBacking::from_ram_compressed(
        PleCompressedFormat::W4a16,
        ple_dim as usize,
        total_rows as u64,
        table,
    )
    .unwrap();
    assert_eq!(backing.mode_name(), "w4-ram");

    let mut cache = RealPleCache::new(ple_dim as usize, total_rows as u64).unwrap();
    let mut f16_out = vec![0u16; n_heads * (ple_dim as usize)];
    let win = PleNgramWindow {
        tok_prev2: 10,
        tok_prev1: 20,
        tok_cur: 30,
        pos: 2,
    };
    cache
        .stage_token_f16(&backing, &meta, win, &mut f16_out)
        .unwrap();
    assert_eq!(cache.stats().lookups, 4);
    assert_eq!(cache.stats().hits, 0);
    cache
        .stage_token_f16(&backing, &meta, win, &mut f16_out)
        .unwrap();
    assert_eq!(cache.stats().lookups, 8);
    assert_eq!(cache.stats().hits, 4);
}

#[test]
fn real_ple_cache_f16_hit_miss_parity_and_capacity() {
    assert_eq!(REAL_PLE_CACHE_SETS, 16_384);

    let ple_dim = 128usize;
    let row_bytes = PleCompressedFormat::W4a16.row_bytes(ple_dim);
    let n_rows = 4usize;
    let mut table = vec![0u8; n_rows * row_bytes];
    let src_row: Vec<f32> = (0..ple_dim).map(|i| (i as f32) * 0.02 - 1.2).collect();
    pack_ple_w4a16_row(
        &src_row,
        &mut table[row_bytes..2 * row_bytes],
        ple_dim as u32,
        ple_dim as u32,
    )
    .unwrap();

    let mut expected_f32 = vec![0.0f32; ple_dim];
    dequantize_ple_w4a16_row(
        &table[row_bytes..2 * row_bytes],
        &mut expected_f32,
        ple_dim as u32,
        ple_dim as u32,
    )
    .unwrap();
    let expected_f16: Vec<u16> = expected_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();

    let backing = PleTableBacking::from_ram_compressed(
        PleCompressedFormat::W4a16,
        ple_dim,
        n_rows as u64,
        table,
    )
    .unwrap();
    let mut cache = RealPleCache::new(ple_dim, n_rows as u64).unwrap();
    let miss_row = cache.fetch_row_f16(&backing, 1).unwrap().to_vec();
    assert_eq!(cache.stats().lookups, 1);
    assert_eq!(cache.stats().hits, 0);
    assert_eq!(miss_row, expected_f16);

    let hit_row = cache.fetch_row_f16(&backing, 1).unwrap().to_vec();
    assert_eq!(cache.stats().lookups, 2);
    assert_eq!(cache.stats().hits, 1);
    assert_eq!(hit_row, expected_f16);
}

#[test]
fn vram_budget_ple_proj_quant_q8_vs_w4_delta() {
    let cfg = ModelConfig::qwen4_35b_a3b();
    let cap = 15 * 1024 * 1024 * 1024;
    let base = VramBudgetParams {
        max_ctx: 16_384,
        lm_head_quant: WeightQuant::W4A16G128,
        has_dynamic_hc: true,
        dhc_quant: WeightQuant::W4A16G128,
        dhc_lowrank: 256,
        dhc_up_k_pad: 256,
        real_ple_mode: true,
        ple_proj_quant: WeightQuant::W4A16G128,
        host_sparse_kv: false,
        effective_vram_cap_bytes: cap,
        gu_dtype: TensorDType::W3A16G64,
        dn_dtype: TensorDType::W4A16G128,
    };

    let est_w4 = estimate_vram_budget(&cfg, &base).unwrap();
    let est_q8 = estimate_vram_budget(
        &cfg,
        &VramBudgetParams {
            ple_proj_quant: WeightQuant::Q8G128,
            ..base
        },
    )
    .unwrap();

    let h = cfg.hidden_size as usize;
    let expected_delta = (Q8G128Spec::total_weight_bytes(4 * h, h)
        - W4A16G128Spec::total_weight_bytes(4 * h, h))
        + (Q8G128Spec::total_weight_bytes(h, h) - W4A16G128Spec::total_weight_bytes(h, h));
    assert_eq!(
        est_q8.backbone_weights_bytes - est_w4.backbone_weights_bytes,
        expected_delta
    );
    assert_eq!(
        est_q8.fixed_vram_bytes - est_w4.fixed_vram_bytes,
        expected_delta
    );

    let est_no_ple_w4 = estimate_vram_budget(
        &cfg,
        &VramBudgetParams {
            real_ple_mode: false,
            ple_proj_quant: WeightQuant::W4A16G128,
            ..base
        },
    )
    .unwrap();
    let est_no_ple_q8 = estimate_vram_budget(
        &cfg,
        &VramBudgetParams {
            real_ple_mode: false,
            ple_proj_quant: WeightQuant::Q8G128,
            ..base
        },
    )
    .unwrap();
    assert_eq!(
        est_no_ple_w4.fixed_vram_bytes,
        est_no_ple_q8.fixed_vram_bytes
    );
}

#[test]
fn kv_paged_and_gdn_state_plans_match() {
    let cfg = ModelConfig::qwen38_flash_next();
    let sparse = HostSparseKvPlan::plan(&cfg, 262_144, true).unwrap();
    assert_eq!(sparse.vram_cap_tokens, 16_384);
    assert_eq!(sparse.slot_cache_begin, 2048);
    assert_eq!(sparse.slot_cache_cap, 14_336);
    assert!(sparse.vram_layout.total_vram_bytes > 190 * 1024 * 1024);
    assert!(sparse.vram_layout.total_vram_bytes < 210 * 1024 * 1024);

    let gdn = GdnStateLayout::from_config(&cfg).unwrap();
    assert_eq!(gdn.num_gdn_layers, 36);
    assert_eq!(
        gdn.conv_layer_byte_offset(35).unwrap(),
        35 * gdn.conv_layer_elems * 2
    );
    assert!(gdn.rec_layer_byte_offset(36).is_err());

    let state = StateArenaPlan::plan(&cfg, 4096, true).unwrap();
    assert!(state.gdn_conv_offset.is_some());
    assert!(state.gdn_rec_offset.is_some());
    assert!(state.ple_conv_hist_offset.is_some());
    assert_eq!(
        state
            .qsa_k_idx_offsets
            .iter()
            .filter(|o| o.is_some())
            .count(),
        12
    );

    let layout = KvPageLayout::plan(&cfg, 256, KvQuantMode::Q8_0).unwrap();
    assert_eq!(KvPageLayout::token_page_slot(65), (1, 1));
    assert_eq!(layout.data_byte_offset(1, 0, 1), (2 * 64 + 1) * 256);

    let mut alloc = KvSlotAllocator::new(4).unwrap();
    let slot_last = alloc.ensure_tokens(130).unwrap(); // 3 pages -> page 2, slot 1
    assert_eq!(slot_last, 129);
    assert_eq!(alloc.free_page_count(), 1);
    alloc.truncate_to_tokens(64);
    assert_eq!(alloc.free_page_count(), 3);
    assert_eq!(alloc.page_table().len(), 1);
}

#[test]
fn sparse_slot_cache_and_gather_match_r57_1() {
    let mut cache = HostSparseKvSlotCache::default();
    cache.ensure_initialized(24_000, 2048, 14_336);
    assert!(cache.initialized());
    assert_eq!(cache.slot_begin(), 2048);
    assert_eq!(cache.slot_cap(), 14_336);

    cache.begin_batch();
    for pos in 0..14_336 {
        let (_, miss) = cache.lookup_or_insert(pos).unwrap();
        assert!(miss);
    }
    assert_eq!(cache.stats().hits, 0);
    assert_eq!(cache.stats().misses, 14_336);
    assert_eq!(cache.slot_of(0), 2048);
    assert_eq!(cache.slot_of(14_335), 16_383);

    cache.begin_batch();
    let (sink_slot, sink_miss) = cache.lookup_or_insert(0).unwrap();
    assert!(!sink_miss);
    assert_eq!(sink_slot, 2048);
    assert!(cache.is_pinned_in_batch(0));

    for pos in 14_336..15_336 {
        let (_, miss) = cache.lookup_or_insert(pos).unwrap();
        assert!(miss);
    }
    assert_eq!(cache.stats().hits, 1);
    assert_eq!(cache.stats().misses, 15_336);
    assert_eq!(cache.stats().evictions, 1000);
    assert_eq!(cache.slot_of(0), 2048);
    assert_eq!(cache.slot_of(1), -1);
    assert_eq!(cache.slot_of(1000), -1);
    assert_eq!(cache.slot_of(1001), 2048 + 1001);
    assert_eq!(cache.slot_of(14_336), 2049);

    cache.invalidate_from(15_000);
    assert_eq!(cache.stats().invalidations, 336);
    assert_eq!(cache.max_cached_pos(), 14_999);
    assert!(cache.slot_of(14_999) >= 2048);
    assert_eq!(cache.slot_of(15_000), -1);

    // Test gather_host_kv_tokens across non-contiguous pages.
    let n_kv_heads = 2usize;
    let head_dim = 4usize;
    let src_pages = 3usize;
    let src_slots = src_pages * n_kv_heads * KV_PAGE_TOKENS;
    let mut src_k = vec![0u8; src_slots * head_dim];
    let mut src_v = vec![0u8; src_slots * head_dim];
    let mut src_ks = vec![0u16; src_slots];
    let mut src_vs = vec![0u16; src_slots];

    let pos_a = 5usize;
    let pos_b = 130usize; // page 2, slot 2
    for &(pos, tag) in &[(pos_a, 11u8), (pos_b, 77u8)] {
        let page = pos / KV_PAGE_TOKENS;
        let slot = pos % KV_PAGE_TOKENS;
        for h in 0..n_kv_heads {
            let s_off = (page * n_kv_heads + h) * KV_PAGE_TOKENS + slot;
            src_ks[s_off] = u16::from(tag) + (h as u16);
            src_vs[s_off] = u16::from(tag) + 100 + (h as u16);
            src_k[s_off * head_dim..(s_off + 1) * head_dim].fill(tag + h as u8);
            src_v[s_off * head_dim..(s_off + 1) * head_dim].fill(tag + 10 + h as u8);
        }
    }

    let dst_slots = n_kv_heads * KV_PAGE_TOKENS;
    let mut dst_k = vec![0u8; dst_slots * head_dim];
    let mut dst_v = vec![0u8; dst_slots * head_dim];
    let mut dst_ks = vec![0u16; dst_slots];
    let mut dst_vs = vec![0u16; dst_slots];

    gather_host_kv_tokens(
        &src_k,
        &src_ks,
        &src_v,
        &src_vs,
        &mut dst_k,
        &mut dst_ks,
        &mut dst_v,
        &mut dst_vs,
        &[pos_b as i32, pos_a as i32],
        n_kv_heads,
        head_dim,
    )
    .unwrap();

    // dst index 0 holds pos_b (tag 77), dst index 1 holds pos_a (tag 11)
    assert_eq!(dst_ks[0], 77);
    assert_eq!(dst_ks[KV_PAGE_TOKENS], 78);
    assert_eq!(&dst_k[0..head_dim], &[77; 4]);
    assert_eq!(dst_ks[1], 11);
    assert_eq!(&dst_v[head_dim..2 * head_dim], &[21; 4]);
}

#[test]
fn seed_identity_prefix_warms_vram_window_and_allows_clock_eviction() {
    let mut cache = HostSparseKvSlotCache::default();
    cache.ensure_initialized(24_000, 2048, 14_336);

    // Partial seed < slot_begin leaves cache empty.
    cache.seed_identity_prefix(1000);
    assert_eq!(cache.max_cached_pos(), -1);
    assert_eq!(cache.slot_of(0), -1);

    // Full 16K identity migration warms [2048..16384) with zero misses on hit.
    cache.seed_identity_prefix(16_384);
    assert_eq!(cache.max_cached_pos(), 16_383);
    assert_eq!(cache.slot_of(2047), -1);
    assert_eq!(cache.slot_of(2048), 2048);
    assert_eq!(cache.slot_of(16_383), 16_383);
    assert_eq!(cache.slot_of(16_384), -1);

    cache.begin_batch();
    let (s0, m0) = cache.lookup_or_insert(2048).unwrap();
    let (s1, m1) = cache.lookup_or_insert(16_383).unwrap();
    assert_eq!((s0, m0), (2048, false));
    assert_eq!((s1, m1), (16_383, false));
    assert!(cache.is_pinned_in_batch(2048));
    assert!(cache.is_pinned_in_batch(16_383));

    // Unpinned seeded slots can be evicted on miss after second-chance Clock sweep.
    let (ev_slot, ev_miss) = cache.lookup_or_insert(16_384).unwrap();
    assert!(ev_miss);
    assert!((2048..16_384).contains(&ev_slot));
    assert!(ev_slot != 2048 && ev_slot != 16_383);
    assert_eq!(cache.stats().hits, 2);
    assert_eq!(cache.stats().misses, 1);
    assert_eq!(cache.stats().evictions, 1);

    // Partial seed [2048..5000) leaves [5000..16384) unmapped.
    cache.seed_identity_prefix(5000);
    assert_eq!(cache.max_cached_pos(), 4999);
    assert_eq!(cache.slot_of(4999), 4999);
    assert_eq!(cache.slot_of(5000), -1);
}
