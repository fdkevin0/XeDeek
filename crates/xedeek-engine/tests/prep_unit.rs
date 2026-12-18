//! Unit tests for `xedeek-engine` host preparation modules.

use std::collections::BTreeMap;
use std::path::Path;

use tempfile::TempDir;
use xedeek_core::quant::f32_to_f16_bits;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::quant::q8::Q8G128Spec;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_engine::policy::dequantize_ple_w4a16_row;
use xedeek_engine::{
    compute_auto_vram_cap_bytes, compute_ple_global_rows, estimate_vram_budget,
    gather_host_kv_tokens, plan_nonuniform_hot_caps, GdnStateLayout, HostSparseKvPlan,
    HostSparseKvSlotCache, KvPageLayout, KvSlotAllocator, PleCache, PleCompressedFormat,
    PleMetaBlob, PleNgramWindow, PleTableBacking, StateArenaPlan, VramBudgetEstimate,
    VramBudgetParams, WeightQuant, KV_PAGE_TOKENS, PLE_CACHE_SETS,
};
use xedeek_hf::{
    write_safetensors, HfPleDtype, HfPleMeta, HfPleShardSpan, SafetensorsLoader,
    SafetensorsOutputTensor,
};

const GIB: usize = 1024 * 1024 * 1024;
const MIB: usize = 1024 * 1024;

fn est(cfg: &ModelConfig, p: VramBudgetParams) -> VramBudgetEstimate {
    estimate_vram_budget(cfg, &p).unwrap()
}

fn budget_p(
    cap: usize,
    ctx: usize,
    sparse: bool,
    gu: TensorDType,
    dn: TensorDType,
) -> VramBudgetParams {
    let mut p = VramBudgetParams::mixed_w3_gu_w4_dn(cap);
    (p.max_ctx, p.host_sparse_kv, p.gu_dtype, p.dn_dtype) = (ctx, sparse, gu, dn);
    p
}

fn qwen4_p(cap: usize, gu: TensorDType, dn: TensorDType) -> VramBudgetParams {
    let mut p = budget_p(cap, 16_384, false, gu, dn);
    (p.dhc_lowrank, p.dhc_up_k_pad) = (256, 256);
    p
}

fn write_shard(
    dir: &Path,
    idx: usize,
    dt_s: &'static str,
    dtype: HfPleDtype,
    dim: usize,
    row_start: u64,
    data: &[u8],
) -> HfPleShardSpan {
    let (path, name) = (dir.join(format!("s{idx}.safetensors")), format!("s{idx}"));
    let mut map = BTreeMap::new();
    map.insert(
        name.clone(),
        SafetensorsOutputTensor {
            dtype: dt_s,
            shape: vec![4, dim],
            data,
        },
    );
    write_safetensors(&path, &map, None).unwrap();
    let sp = SafetensorsLoader::open_single_file(&path)
        .unwrap()
        .tensor_file_span(&name)
        .unwrap();
    HfPleShardSpan {
        shard_index: idx,
        path: sp.path,
        byte_offset: sp.byte_offset,
        byte_len: sp.byte_len,
        row_start,
        row_count: 4,
        dtype,
    }
}

fn make_ple_meta() -> PleMetaBlob {
    PleMetaBlob {
        ngram_size: 3,
        n_heads: 4,
        hc_hidden: 512,
        conv_k: 4,
        eos_token_id: 2,
        multipliers: vec![100_003, 100_019, 100_043],
        vocab_sizes: vec![17, 19, 23, 29],
        offsets: vec![0, 17, 36, 59],
        norm_key_w: vec![1.0; 512],
        norm_query_w: vec![1.0; 512],
        norm_conv_w: vec![1.0; 512],
        conv_w: vec![1.0; 2048],
    }
}

fn insert_all_miss(cache: &mut HostSparseKvSlotCache, range: std::ops::Range<i32>) {
    for pos in range {
        assert!(cache.lookup_or_insert(pos).unwrap().1);
    }
}

fn tag_kv(sk: &mut [u8], sv: &mut [u8], sks: &mut [u16], svs: &mut [u16], entries: &[(usize, u8)]) {
    for &(pos, tag) in entries {
        let (pg, sl) = (pos / KV_PAGE_TOKENS, pos % KV_PAGE_TOKENS);
        for h in 0..2 {
            let o = (pg * 2 + h) * KV_PAGE_TOKENS + sl;
            (sks[o], svs[o]) = (u16::from(tag) + h as u16, u16::from(tag) + 100 + h as u16);
            sk[o * 4..(o + 1) * 4].fill(tag + h as u8);
            sv[o * 4..(o + 1) * 4].fill(tag + 10 + h as u8);
        }
    }
}

fn assert_ple_stats(c: &PleCache, lookups: u64, hits: u64) {
    assert_eq!((c.stats().lookups, c.stats().hits), (lookups, hits));
}

fn assert_gather_tokens() {
    let (ss, ds) = (6 * KV_PAGE_TOKENS, 2 * KV_PAGE_TOKENS);
    let (mut sk, mut sv) = (vec![0u8; ss * 4], vec![0u8; ss * 4]);
    let (mut dk, mut dv) = (vec![0u8; ds * 4], vec![0u8; ds * 4]);
    let (mut sks, mut svs) = (vec![0u16; ss], vec![0u16; ss]);
    let (mut dks, mut dvs) = (vec![0u16; ds], vec![0u16; ds]);
    tag_kv(&mut sk, &mut sv, &mut sks, &mut svs, &[(5, 11), (130, 77)]);
    gather_host_kv_tokens(
        &sk,
        &sks,
        &sv,
        &svs,
        &mut dk,
        &mut dks,
        &mut dv,
        &mut dvs,
        &[130, 5],
        2,
        4,
    )
    .unwrap();
    assert_eq!((dks[0], dks[KV_PAGE_TOKENS], dks[1]), (77, 78, 11));
    assert_eq!((&dk[0..4], &dv[4..8]), (&[77u8; 4][..], &[21u8; 4][..]));
}

fn new_slot_cache() -> HostSparseKvSlotCache {
    let mut cache = HostSparseKvSlotCache::default();
    cache.ensure_initialized(24_000, 2048, 14_336);
    cache
}

#[test]
fn budget_matches_cpp_r60_and_test_cases() {
    let cfg = ModelConfig::qwen38_flash_next();
    let (w4t, w3t, f16t) = (
        TensorDType::W4A16G128,
        TensorDType::W3A16G64,
        TensorDType::F16,
    );
    let w4 = est(&cfg, budget_p(15 * GIB, 4096, false, w4t, f16t));
    let w3 = est(&cfg, budget_p(15 * GIB, 4096, false, w3t, w3t));
    let w3_256k = est(&cfg, budget_p(15 * GIB, 262_144, true, w3t, w3t));
    let mixed = est(&cfg, VramBudgetParams::mixed_w3_gu_w4_dn(15 * GIB));

    assert_eq!(w4.expert_slot_bytes_all_layers, 121_651_200);
    assert_eq!(w3.expert_slot_bytes_all_layers, 95_846_400);
    assert_eq!(mixed.expert_slot_bytes_all_layers, 104_448_000);
    assert!(w3.recommended_hot_cap > w4.recommended_hot_cap + 20 && w3.recommended_hot_cap >= 130);
    assert!(mixed.recommended_hot_cap > w4.recommended_hot_cap);
    assert!(mixed.recommended_hot_cap <= w3.recommended_hot_cap);
    assert!((190 * MIB..210 * MIB).contains(&w3_256k.kv_vram_bytes));
    assert!(w3_256k.recommended_hot_cap >= 120);

    let cap_r60 = (14.64 * GIB as f64) as usize;
    let r60 = est(&cfg, budget_p(cap_r60, 262_144, true, w3t, w4t));
    let tot = r60.fixed_vram_bytes + r60.recommended_hot_cap * r60.expert_slot_bytes_all_layers;
    assert!((14.50..=14.64).contains(&(tot as f64 / GIB as f64)));
    assert!((115..=121).contains(&r60.recommended_hot_cap));

    let caps = plan_nonuniform_hot_caps(&cfg, r60.recommended_hot_cap, true, None).unwrap();
    assert_eq!(
        (caps.len(), caps.iter().sum::<u32>()),
        (48, 48 * r60.recommended_hot_cap as u32)
    );
    assert!(caps.iter().all(|&c| (64..=192).contains(&c)));
}

#[test]
fn qwen4_35b_a3b_budget_caps_and_ple_proj_delta() {
    let cfg = ModelConfig::qwen4_35b_a3b();
    cfg.validate().unwrap();
    let (w4t, w3t, f16t) = (
        TensorDType::W4A16G128,
        TensorDType::W3A16G64,
        TensorDType::F16,
    );
    let (w4, w3) = (
        est(&cfg, qwen4_p(15 * GIB, w4t, f16t)),
        est(&cfg, qwen4_p(15 * GIB, w3t, w3t)),
    );
    assert!((190..=256).contains(&w4.recommended_hot_cap) && w3.recommended_hot_cap == 256);
    let caps = plan_nonuniform_hot_caps(&cfg, w4.recommended_hot_cap, true, None).unwrap();
    assert!(caps.len() == 40 && caps.iter().all(|&c| c == w4.recommended_hot_cap as u32));

    let mut base = qwen4_p(15 * GIB, w3t, w4t);
    let p_w4 = est(&cfg, base);
    base.ple_proj_quant = WeightQuant::Q8G128;
    let p_q8 = est(&cfg, base);
    let (h, q8f, w4f) = (
        cfg.hidden_size as usize,
        Q8G128Spec::total_weight_bytes,
        W4A16G128Spec::total_weight_bytes,
    );
    let delta = (q8f(4 * h, h) - w4f(4 * h, h)) + (q8f(h, h) - w4f(h, h));
    assert_eq!(
        p_q8.backbone_weights_bytes - p_w4.backbone_weights_bytes,
        delta
    );
    assert_eq!(p_q8.fixed_vram_bytes - p_w4.fixed_vram_bytes, delta);
    base.ple_mode = false;
    let no_q8 = est(&cfg, base);
    base.ple_proj_quant = WeightQuant::W4A16G128;
    assert_eq!(est(&cfg, base).fixed_vram_bytes, no_q8.fixed_vram_bytes);

    assert_eq!(
        compute_auto_vram_cap_bytes(16 * GIB, 16 * GIB, 900 * MIB, 0, 0),
        16 * GIB - 900 * MIB
    );
    let c2 = compute_auto_vram_cap_bytes(16 * GIB, 16 * GIB, 900 * MIB, 15_744 * MIB, 512 * MIB);
    assert_eq!(c2, (15_744 - 512) * MIB);
}

#[test]
fn ple_direct_hf_mmap_multishard_bf16_f16_and_cache() {
    let (dir, dim) = (TempDir::new().unwrap(), 16usize);
    let s0_vals: Vec<f32> = (0..4 * dim).map(|i| (i as f32) * 0.0625 - 1.0).collect();
    let s0_b: Vec<u8> = s0_vals
        .iter()
        .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let s1_f16: Vec<u16> = (0..4 * dim)
        .map(|i| f32_to_f16_bits((i as f32) * 0.125 - 0.5))
        .collect();
    let s1_b: Vec<u8> = s1_f16.iter().flat_map(|&h| h.to_le_bytes()).collect();
    let shards = vec![
        write_shard(dir.path(), 0, "BF16", HfPleDtype::Bf16, dim, 0, &s0_b),
        write_shard(dir.path(), 1, "F16", HfPleDtype::F16, dim, 4, &s1_b),
    ];
    let hf_ple = HfPleMeta {
        proj_dtype: TensorDType::W4A16G128,
        conv_k: 4,
        ple_dim: dim,
        total_rows: 8,
        shards,
        weight_scale: None,
        eos_token_id: 2,
    };
    let b = PleTableBacking::open_direct_hf_mmap(&hf_ple).unwrap();
    assert_eq!((b.total_rows(), b.mode_name()), (8, "bf16-mmap"));
    b.advise_row_willneed(0);
    b.advise_row_willneed(7);
    b.advise_row_willneed(999);

    let mut cache = PleCache::new(dim, 8).unwrap();
    let exp0: Vec<u16> = s0_vals[..dim]
        .iter()
        .map(|&v| f32_to_f16_bits(f32::from_bits(v.to_bits() & 0xFFFF_0000)))
        .collect();
    assert_eq!(cache.fetch_row_f16(&b, 0).unwrap(), exp0.as_slice());
    assert_eq!(cache.fetch_row_f16(&b, 5).unwrap(), &s1_f16[dim..2 * dim]);
    assert_ple_stats(&cache, 2, 0);
    assert_eq!(cache.fetch_row_f16(&b, 5).unwrap(), &s1_f16[dim..2 * dim]);
    assert_ple_stats(&cache, 3, 1);
}

#[test]
fn ple_ngram_hash_and_in_ram_w4_cache_work() {
    assert_eq!(PLE_CACHE_SETS, 16_384);
    let meta = make_ple_meta();
    let (mut r0, mut r1) = ([0u64; 4], [0u64; 4]);
    let w0 = PleNgramWindow {
        tok_prev2: 10,
        tok_prev1: 20,
        tok_cur: 30,
        pos: 0,
    };
    let w1 = PleNgramWindow {
        tok_prev2: 2,
        tok_prev1: 2,
        tok_cur: 30,
        pos: 5,
    };
    compute_ple_global_rows(&meta, w0, &mut r0).unwrap();
    compute_ple_global_rows(&meta, w1, &mut r1).unwrap();
    assert_eq!(r0, r1);

    let mut row = vec![0u8; PleCompressedFormat::W4a16.row_bytes(160)];
    for (i, b) in row[..80].iter_mut().enumerate() {
        *b = ((i * 5 + 3) % 16) as u8 | ((((i * 7 + 1) % 16) as u8) << 4);
    }
    row[80..82].copy_from_slice(&f32_to_f16_bits(0.125).to_le_bytes());
    let mut exp_f32 = vec![0.0f32; 160];
    dequantize_ple_w4a16_row(&row, &mut exp_f32, 160, 160).unwrap();
    let exp_f16: Vec<u16> = exp_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();

    let b =
        PleTableBacking::from_ram_compressed(PleCompressedFormat::W4a16, 160, 88, row.repeat(88))
            .unwrap();
    assert_eq!(b.mode_name(), "w4-ram");
    let (mut cache, mut out) = (PleCache::new(160, 88).unwrap(), vec![0u16; 640]);
    assert_eq!(cache.fetch_row_f16(&b, 1).unwrap(), exp_f16.as_slice());
    assert_ple_stats(&cache, 1, 0);
    assert_eq!(cache.fetch_row_f16(&b, 1).unwrap(), exp_f16.as_slice());
    assert_ple_stats(&cache, 2, 1);

    cache.clear();
    let win = PleNgramWindow {
        tok_prev2: 10,
        tok_prev1: 20,
        tok_cur: 30,
        pos: 2,
    };
    cache.stage_token_f16(&b, &meta, win, &mut out).unwrap();
    assert_ple_stats(&cache, 6, 1);
    cache.stage_token_f16(&b, &meta, win, &mut out).unwrap();
    assert_ple_stats(&cache, 10, 5);
}

#[test]
fn kv_paged_and_gdn_state_plans_match() {
    let cfg = ModelConfig::qwen38_flash_next();
    let sp = HostSparseKvPlan::plan(&cfg, 262_144, true).unwrap();
    assert_eq!(
        (sp.vram_cap_tokens, sp.slot_cache_begin, sp.slot_cache_cap),
        (16_384, 2048, 14_336)
    );
    assert!((190 * MIB..210 * MIB).contains(&sp.vram_layout.total_vram_bytes));

    let gdn = GdnStateLayout::from_config(&cfg).unwrap();
    assert_eq!(gdn.num_gdn_layers, 36);
    assert_eq!(
        gdn.conv_layer_byte_offset(35).unwrap(),
        35 * gdn.conv_layer_elems * 2
    );
    assert!(gdn.rec_layer_byte_offset(36).is_err());

    let st = StateArenaPlan::plan(&cfg, 4096, true).unwrap();
    assert!(st.gdn_conv_offset.is_some() && st.gdn_rec_offset.is_some());
    assert!(st.ple_conv_hist_offset.is_some());
    assert_eq!(
        st.qsa_k_idx_offsets.iter().filter(|o| o.is_some()).count(),
        12
    );

    let lay = KvPageLayout::plan(&cfg, 256, KvQuantMode::Q8_0).unwrap();
    assert_eq!(KvPageLayout::token_page_slot(65), (1, 1));
    assert_eq!(lay.data_byte_offset(1, 0, 1), 129 * 256);

    let mut alloc = KvSlotAllocator::new(4).unwrap();
    assert_eq!(
        (alloc.ensure_tokens(130).unwrap(), alloc.free_page_count()),
        (129, 1)
    );
    alloc.truncate_to_tokens(64);
    assert_eq!((alloc.free_page_count(), alloc.page_table().len()), (3, 1));
}

#[test]
fn sparse_slot_cache_and_gather_match_r57_1() {
    let mut cache = new_slot_cache();
    assert!(cache.initialized() && cache.slot_begin() == 2048 && cache.slot_cap() == 14_336);

    cache.begin_batch();
    insert_all_miss(&mut cache, 0..14_336);
    assert_eq!(
        (
            cache.stats().hits,
            cache.stats().misses,
            cache.stats().evictions
        ),
        (0, 14_336, 0)
    );
    assert_eq!((cache.slot_of(0), cache.slot_of(14_335)), (2048, 16_383));

    cache.begin_batch();
    assert_eq!(cache.lookup_or_insert(0).unwrap(), (2048, false));
    assert!(cache.is_pinned_in_batch(0));
    insert_all_miss(&mut cache, 14_336..15_336);
    let st = cache.stats();
    assert_eq!((st.hits, st.misses, st.evictions), (1, 15_336, 1000));
    assert_eq!(
        (cache.slot_of(0), cache.slot_of(1), cache.slot_of(1000)),
        (2048, -1, -1)
    );
    assert_eq!((cache.slot_of(1001), cache.slot_of(14_336)), (3049, 2049));

    cache.invalidate_from(15_000);
    assert_eq!(
        (cache.stats().invalidations, cache.max_cached_pos()),
        (336, 14_999)
    );
    assert!(cache.slot_of(14_999) >= 2048 && cache.slot_of(15_000) == -1);
    assert_gather_tokens();
}

#[test]
fn seed_identity_prefix_warms_vram_window_and_allows_clock_eviction() {
    let mut cache = new_slot_cache();
    cache.seed_identity_prefix(1000);
    assert_eq!((cache.max_cached_pos(), cache.slot_of(0)), (-1, -1));

    cache.seed_identity_prefix(16_384);
    assert_eq!((cache.max_cached_pos(), cache.slot_of(2047)), (16_383, -1));
    assert_eq!(
        (
            cache.slot_of(2048),
            cache.slot_of(16_383),
            cache.slot_of(16_384)
        ),
        (2048, 16_383, -1)
    );

    cache.begin_batch();
    assert_eq!(cache.lookup_or_insert(2048).unwrap(), (2048, false));
    assert_eq!(cache.lookup_or_insert(16_383).unwrap(), (16_383, false));
    assert!(cache.is_pinned_in_batch(2048) && cache.is_pinned_in_batch(16_383));

    let (ev, miss) = cache.lookup_or_insert(16_384).unwrap();
    assert!(miss && (2048..16_384).contains(&ev) && ev != 2048 && ev != 16_383);
    let st = cache.stats();
    assert_eq!((st.hits, st.misses, st.evictions), (2, 1, 1));

    cache.seed_identity_prefix(5000);
    assert_eq!(
        (
            cache.max_cached_pos(),
            cache.slot_of(4999),
            cache.slot_of(5000)
        ),
        (4999, 4999, -1)
    );
}
