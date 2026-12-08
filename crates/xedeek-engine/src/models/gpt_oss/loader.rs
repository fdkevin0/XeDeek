//! Direct HuggingFace Safetensors 2-pass loader for 100%-VRAM-resident `GptOssMoe` (`MXFP4_G32`).

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::quant::mxfp4::Mxfp4G32Spec;
use xedeek_core::rope::build_rope_cos_sin_f16;
use xedeek_core::{ModelFamily, TensorDType};
use xedeek_hf::{
    inspect_hf_dir, load_fused_qkv_bias_f16, load_fused_qkv_q8_padded_k, load_linear,
    load_linear_q8_padded_k, load_mxfp4_experts_layer, load_norm_f32, load_tensor_f16_bytes,
    SafetensorsLoader,
};
use xedeek_l0::{
    ArenaAlloc, DeviceArena, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer,
};

use crate::causal_target::{
    upload_bytes_arena, upload_f32_arena, with_upload_ring, DevSlice, ZERO_ALLOC,
};
use crate::flash_next::moe_packs::{MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE};
use crate::flash_next::prefill::moe::resident_prefill_max_groups;
use crate::lm_head::{upload_packed_linear_arena, LmHeadDevice};
use crate::qwen3_dense::upload_buf;
use crate::EngineError;

use super::state::{
    GptOssLayer, GptOssLoadOptions, GptOssTarget, GptOssWorkspace, GPT_OSS_HEAD_DIM,
    GPT_OSS_KV_PAGE_TOKENS, GPT_OSS_PREFILL_CHUNK_M,
};

struct LayerWeightAllocs {
    input_ln: ArenaAlloc,
    post_ln: ArenaAlloc,
    qkv_w: ArenaAlloc,
    qkv_s: ArenaAlloc,
    qkv_bias: ArenaAlloc,
    o_w: ArenaAlloc,
    o_s: ArenaAlloc,
    o_bias: ArenaAlloc,
    sinks: ArenaAlloc,
    router_w: ArenaAlloc,
    router_bias: ArenaAlloc,
    gu_qw: ArenaAlloc,
    gu_sc: ArenaAlloc,
    gu_bias: ArenaAlloc,
    dn_qw: ArenaAlloc,
    dn_sc: ArenaAlloc,
    dn_bias: ArenaAlloc,
}

struct LayerKvAllocs {
    swa_window: i32,
    swa_ring_cap: i32,
    k_pages: ArenaAlloc,
    k_scales: ArenaAlloc,
    v_pages: ArenaAlloc,
    v_scales: ArenaAlloc,
}

impl GptOssTarget {
    /// Loads a `GptOssMoe` (`MXFP4_G32`) HuggingFace Safetensors directory 100% into VRAM.
    pub fn load(hf_dir: &Path, opts: &GptOssLoadOptions) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let model_name = hf_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("gpt-oss-20b")
            .to_string();

        let manifest = inspect_hf_dir(hf_dir)?;
        let loader = SafetensorsLoader::open(hf_dir)?;
        let mut cfg = manifest.config;
        cfg.validate()?;
        if cfg.family != ModelFamily::GptOssMoe || cfg.head_dim as usize != GPT_OSS_HEAD_DIM {
            return Err(EngineError::Runtime(format!(
                "GptOssRunner requires ModelFamily::GptOssMoe with head_dim={GPT_OSS_HEAD_DIM} (got {:?}, hd={})",
                cfg.family, cfg.head_dim
            )));
        }
        cfg.normalize_active_vocab();

        let n_layers = cfg.num_hidden_layers as usize;
        let hidden = cfg.hidden_size as usize;
        let inter = cfg.moe_intermediate_size as usize;
        let n_heads = cfg.num_attention_heads as usize;
        let n_kv = cfg.num_key_value_heads as usize;
        let q_dim = n_heads * GPT_OSS_HEAD_DIM;
        let kv_dim = n_kv * GPT_OSS_HEAD_DIM;
        let qkv_dim = q_dim + 2 * kv_dim;
        let num_experts = cfg.num_experts as usize;
        let top_k = cfg.num_experts_per_tok as usize;
        let pad_k = hidden.next_multiple_of(128);
        let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
        let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, GPT_OSS_PREFILL_CHUNK_M);

        let ctx = L0Context::new()?;
        let mut runtime = L0Runtime::new(ctx.clone());
        let catalog = KernelCatalog::load_units_from_dir(
            &ctx,
            &opts.kernels_dir,
            &[
                KernelUnit::NormsRope,
                KernelUnit::EmbedSample,
                KernelUnit::MoeW4a16,
                KernelUnit::Dflash2,
                KernelUnit::Mxfp4,
                KernelUnit::Gqa64Sink,
            ],
        )?;

        let layer_prefix = &manifest.layer_prefix;
        let model_prefix = layer_prefix.strip_suffix("layers.").unwrap_or("model.");

        // 1. Embeddings remain in Host RAM (0 B VRAM).
        let embed_key = format!("{model_prefix}embed_tokens.weight");
        let (_, embed_tokens_f16) = load_tensor_f16_bytes(&loader, &embed_key)?;

        // 2. LM head (`Q8_0` with K padded to 128-multiple) uploaded via `LmHeadDevice`.
        let lm_packed = if loader.has("lm_head.weight") {
            load_linear_q8_padded_k(&loader, "lm_head", pad_k)?
        } else {
            load_linear_q8_padded_k(&loader, &format!("{model_prefix}embed_tokens"), pad_k)?
        };
        let lm_head = {
            let list = runtime.compute()?;
            LmHeadDevice::load_from_packed(&ctx, list, &lm_packed, 1)?
        };
        drop(lm_packed);

        // 3. Pass 1: Reserve exact weight arena sizes for all 24 layers + final_norm.
        let mut weight_arena = DeviceArena::new();
        let final_norm_alloc = weight_arena.reserve(hidden * 4)?;

        let qkv_qw_bytes = qkv_dim * pad_k;
        let qkv_sc_bytes = qkv_dim * (pad_k / 128) * 2;
        let o_qw_bytes = hidden * q_dim;
        let o_sc_bytes = hidden * (q_dim / 128) * 2;
        let gu_qw_bytes = num_experts * Mxfp4G32Spec::qweight_u32_count(2 * inter, hidden) * 4;
        let gu_sc_bytes = num_experts * Mxfp4G32Spec::scale_u8_count(2 * inter, hidden);
        let gu_bias_bytes = num_experts * (2 * inter) * 2;
        let dn_qw_bytes = num_experts * Mxfp4G32Spec::qweight_u32_count(hidden, inter) * 4;
        let dn_sc_bytes = num_experts * Mxfp4G32Spec::scale_u8_count(hidden, inter);
        let dn_bias_bytes = num_experts * hidden * 2;

        let mut layer_w_allocs = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let lp = format!("{layer_prefix}{l}");
            let has_qkv_bias = loader.has(&format!("{lp}.self_attn.q_proj.bias"));
            let has_o_bias = loader.has(&format!("{lp}.self_attn.o_proj.bias"));
            let has_sinks = loader.has(&format!("{lp}.self_attn.sinks"));
            let has_router_bias = loader.has(&format!("{lp}.mlp.router.bias"));
            let has_gu_bias = loader.has(&format!("{lp}.mlp.experts.gate_up_proj_bias"));
            let has_dn_bias = loader.has(&format!("{lp}.mlp.experts.down_proj_bias"));

            layer_w_allocs.push(LayerWeightAllocs {
                input_ln: weight_arena.reserve(hidden * 4)?,
                post_ln: weight_arena.reserve(hidden * 4)?,
                qkv_w: weight_arena.reserve(qkv_qw_bytes)?,
                qkv_s: weight_arena.reserve(qkv_sc_bytes)?,
                qkv_bias: if has_qkv_bias {
                    weight_arena.reserve(qkv_dim * 2)?
                } else {
                    ZERO_ALLOC
                },
                o_w: weight_arena.reserve(o_qw_bytes)?,
                o_s: weight_arena.reserve(o_sc_bytes)?,
                o_bias: if has_o_bias {
                    weight_arena.reserve(hidden * 2)?
                } else {
                    ZERO_ALLOC
                },
                sinks: if has_sinks {
                    weight_arena.reserve(n_heads * 4)?
                } else {
                    ZERO_ALLOC
                },
                router_w: weight_arena.reserve(num_experts * hidden * 2)?,
                router_bias: if has_router_bias {
                    weight_arena.reserve(num_experts * 2)?
                } else {
                    ZERO_ALLOC
                },
                gu_qw: weight_arena.reserve(gu_qw_bytes)?,
                gu_sc: weight_arena.reserve(gu_sc_bytes)?,
                gu_bias: if has_gu_bias {
                    weight_arena.reserve(gu_bias_bytes)?
                } else {
                    ZERO_ALLOC
                },
                dn_qw: weight_arena.reserve(dn_qw_bytes)?,
                dn_sc: weight_arena.reserve(dn_sc_bytes)?,
                dn_bias: if has_dn_bias {
                    weight_arena.reserve(dn_bias_bytes)?
                } else {
                    ZERO_ALLOC
                },
            });
        }
        weight_arena.materialize(&ctx)?;

        // 4. KV cache arena (SWA layers use a ring sized `>= swa_window + max(prefill_chunk_m, 512)`
        //    so a prefill chunk never overwrites earlier tokens in the chunk AND multi-turn L1
        //    prefix reuse survives up to 512 generated tokens without losing SWA context;
        //    Full-Attn layers use `max_ctx` pages).
        let full_pages = max_ctx.div_ceil(GPT_OSS_KV_PAGE_TOKENS).max(1);
        let swa_window = cfg.swa_window_size as usize;
        let swa_pages = (swa_window + prefill_chunk_m.max(512))
            .div_ceil(GPT_OSS_KV_PAGE_TOKENS)
            .max(1);
        let swa_ring_cap = (swa_pages * GPT_OSS_KV_PAGE_TOKENS) as i32;

        let mut kv_arena = DeviceArena::new();
        let mut layer_kv_allocs = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let is_swa = cfg.is_swa_layer(l as u32);
            let pages = if is_swa { swa_pages } else { full_pages };
            let scale_elems = pages * n_kv * GPT_OSS_KV_PAGE_TOKENS;
            let data_bytes = scale_elems * GPT_OSS_HEAD_DIM;
            let scale_bytes = scale_elems * 2;
            layer_kv_allocs.push(LayerKvAllocs {
                swa_window: if is_swa { swa_window as i32 } else { 0 },
                swa_ring_cap: if is_swa { swa_ring_cap } else { 0 },
                k_pages: kv_arena.reserve(data_bytes)?,
                k_scales: kv_arena.reserve(scale_bytes)?,
                v_pages: kv_arena.reserve(data_bytes)?,
                v_scales: kv_arena.reserve(scale_bytes)?,
            });
        }
        kv_arena.materialize(&ctx)?;

        // 5. Pass 2: Stream-load & upload weights into `weight_arena`.
        let final_norm = DevSlice::from_alloc(&weight_arena, final_norm_alloc)?;
        let mut layers = Vec::with_capacity(n_layers);
        {
            let list = runtime.compute()?;
            with_upload_ring(&ctx, list, |ring, list| {
                let norm_w = load_norm_f32(&loader, &format!("{model_prefix}norm.weight"), false)?;
                upload_f32_arena(&mut weight_arena, list, ring, final_norm, &norm_w)?;

                for l in 0..n_layers {
                    let lp = format!("{layer_prefix}{l}");
                    let wa = &layer_w_allocs[l];
                    let ka = &layer_kv_allocs[l];

                    let input_ln = DevSlice::from_alloc(&weight_arena, wa.input_ln)?;
                    let post_ln = DevSlice::from_alloc(&weight_arena, wa.post_ln)?;
                    let in_ln_w =
                        load_norm_f32(&loader, &format!("{lp}.input_layernorm.weight"), false)?;
                    let post_ln_w = load_norm_f32(
                        &loader,
                        &format!("{lp}.post_attention_layernorm.weight"),
                        false,
                    )?;
                    upload_f32_arena(&mut weight_arena, list, ring, input_ln, &in_ln_w)?;
                    upload_f32_arena(&mut weight_arena, list, ring, post_ln, &post_ln_w)?;

                    let qkv_packed = load_fused_qkv_q8_padded_k(
                        &loader,
                        &format!("{lp}.self_attn.q_proj"),
                        &format!("{lp}.self_attn.k_proj"),
                        &format!("{lp}.self_attn.v_proj"),
                        pad_k,
                    )?;
                    let qkv_w_sl = DevSlice::from_alloc(&weight_arena, wa.qkv_w)?;
                    let qkv_s_sl = DevSlice::from_alloc(&weight_arena, wa.qkv_s)?;
                    let qkv = upload_packed_linear_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        &qkv_packed,
                        qkv_w_sl,
                        qkv_s_sl,
                    )?;
                    drop(qkv_packed);

                    let qkv_bias = if wa.qkv_bias.size > 0 {
                        let sl = DevSlice::from_alloc(&weight_arena, wa.qkv_bias)?;
                        if let Some(b) = load_fused_qkv_bias_f16(
                            &loader,
                            &format!("{lp}.self_attn.q_proj"),
                            &format!("{lp}.self_attn.k_proj"),
                            &format!("{lp}.self_attn.v_proj"),
                        )? {
                            upload_bytes_arena(&mut weight_arena, list, ring, sl, &b)?;
                        }
                        sl
                    } else {
                        DevSlice::null()
                    };

                    let o_packed = load_linear(
                        &loader,
                        &format!("{lp}.self_attn.o_proj"),
                        TensorDType::Q8_0,
                        (1, 1),
                    )?;
                    let o_w_sl = DevSlice::from_alloc(&weight_arena, wa.o_w)?;
                    let o_s_sl = DevSlice::from_alloc(&weight_arena, wa.o_s)?;
                    let o_proj = upload_packed_linear_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        &o_packed,
                        o_w_sl,
                        o_s_sl,
                    )?;
                    drop(o_packed);

                    let o_bias = if wa.o_bias.size > 0 {
                        let sl = DevSlice::from_alloc(&weight_arena, wa.o_bias)?;
                        let (_, b) =
                            load_tensor_f16_bytes(&loader, &format!("{lp}.self_attn.o_proj.bias"))?;
                        upload_bytes_arena(&mut weight_arena, list, ring, sl, &b)?;
                        sl
                    } else {
                        DevSlice::null()
                    };

                    let sinks = if wa.sinks.size > 0 {
                        let sl = DevSlice::from_alloc(&weight_arena, wa.sinks)?;
                        let (_, s_vals) = loader.load_f32(&format!("{lp}.self_attn.sinks"))?;
                        upload_f32_arena(&mut weight_arena, list, ring, sl, &s_vals)?;
                        sl
                    } else {
                        DevSlice::null()
                    };

                    let router_w = DevSlice::from_alloc(&weight_arena, wa.router_w)?;
                    let (_, rw_bytes) =
                        load_tensor_f16_bytes(&loader, &format!("{lp}.mlp.router.weight"))?;
                    upload_bytes_arena(&mut weight_arena, list, ring, router_w, &rw_bytes)?;

                    let router_bias = if wa.router_bias.size > 0 {
                        let sl = DevSlice::from_alloc(&weight_arena, wa.router_bias)?;
                        let (_, rb_bytes) =
                            load_tensor_f16_bytes(&loader, &format!("{lp}.mlp.router.bias"))?;
                        upload_bytes_arena(&mut weight_arena, list, ring, sl, &rb_bytes)?;
                        sl
                    } else {
                        DevSlice::null()
                    };

                    let experts = load_mxfp4_experts_layer(
                        &loader,
                        layer_prefix,
                        l,
                        num_experts,
                        inter,
                        hidden,
                    )?;
                    let experts_gu_qw = DevSlice::from_alloc(&weight_arena, wa.gu_qw)?;
                    let experts_gu_sc = DevSlice::from_alloc(&weight_arena, wa.gu_sc)?;
                    upload_bytes_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        experts_gu_qw,
                        cast_slice(&experts.gu_qw),
                    )?;
                    upload_bytes_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        experts_gu_sc,
                        &experts.gu_sc,
                    )?;
                    let experts_gu_bias = if wa.gu_bias.size > 0 {
                        let sl = DevSlice::from_alloc(&weight_arena, wa.gu_bias)?;
                        if let Some(ref b) = experts.gu_bias_f16 {
                            upload_bytes_arena(&mut weight_arena, list, ring, sl, b)?;
                        }
                        sl
                    } else {
                        DevSlice::null()
                    };

                    let experts_dn_qw = DevSlice::from_alloc(&weight_arena, wa.dn_qw)?;
                    let experts_dn_sc = DevSlice::from_alloc(&weight_arena, wa.dn_sc)?;
                    upload_bytes_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        experts_dn_qw,
                        cast_slice(&experts.dn_qw),
                    )?;
                    upload_bytes_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        experts_dn_sc,
                        &experts.dn_sc,
                    )?;
                    let experts_dn_bias = if wa.dn_bias.size > 0 {
                        let sl = DevSlice::from_alloc(&weight_arena, wa.dn_bias)?;
                        if let Some(ref b) = experts.dn_bias_f16 {
                            upload_bytes_arena(&mut weight_arena, list, ring, sl, b)?;
                        }
                        sl
                    } else {
                        DevSlice::null()
                    };
                    drop(experts);

                    layers.push(GptOssLayer {
                        input_ln,
                        post_ln,
                        qkv,
                        qkv_bias,
                        o_proj,
                        o_bias,
                        sinks,
                        router_w,
                        router_bias,
                        experts_gu_qw,
                        experts_gu_sc,
                        experts_gu_bias,
                        experts_dn_qw,
                        experts_dn_sc,
                        experts_dn_bias,
                        swa_window: ka.swa_window,
                        swa_ring_cap: ka.swa_ring_cap,
                        k_pages: DevSlice::from_alloc(&kv_arena, ka.k_pages)?,
                        k_scales: DevSlice::from_alloc(&kv_arena, ka.k_scales)?,
                        v_pages: DevSlice::from_alloc(&kv_arena, ka.v_pages)?,
                        v_scales: DevSlice::from_alloc(&kv_arena, ka.v_scales)?,
                    });
                }
                Ok(())
            })?;
        }

        // 6. YaRN RoPE FP16 tables + identity page/slot tables + zero-tailed m=1 pad buffer.
        let (rope_cos, rope_sin) =
            build_rope_cos_sin_f16(max_ctx, GPT_OSS_HEAD_DIM, cfg.rope_theta, cfg.rope_yarn);
        let page_table: Vec<i32> = (0..full_pages as i32).collect();
        let slot_table_identity: Vec<i16> = (0..num_experts as i16).collect();
        let zero_pad_m1 = vec![0u8; pad_k * 2];
        let (d_rope_cos, d_rope_sin, d_page_table, d_slot_table_identity, d_norm_pad_m1) = {
            let list = runtime.compute()?;
            let c = upload_buf(&ctx, list, cast_slice(&rope_cos))?;
            let s = upload_buf(&ctx, list, cast_slice(&rope_sin))?;
            let pt = upload_buf(&ctx, list, cast_slice(&page_table))?;
            let st = upload_buf(&ctx, list, cast_slice(&slot_table_identity))?;
            let zp = upload_buf(&ctx, list, &zero_pad_m1)?;
            (c, s, pt, st, zp)
        };

        let mut ws_arena = DeviceArena::new();
        let max_pairs = prefill_chunk_m * top_k;
        let max_groups = resident_prefill_max_groups(prefill_chunk_m, top_k, num_experts).max(1);
        let max_grp_entries = max_groups * PREFILL_META_GROUP_STRIDE;
        let a_residual = ws_arena.reserve(prefill_chunk_m * hidden * 2)?;
        let a_norm = ws_arena.reserve(prefill_chunk_m * hidden * 2)?;
        let a_norm_pad = ws_arena.reserve(prefill_chunk_m * pad_k * 2)?;
        let a_qkv = ws_arena.reserve(prefill_chunk_m * qkv_dim * 2)?;
        let a_q_rot = ws_arena.reserve(prefill_chunk_m * q_dim * 2)?;
        let a_attn_out = ws_arena.reserve(prefill_chunk_m * q_dim * 2)?;
        let a_router_ids = ws_arena.reserve(max_pairs * 4)?;
        let a_router_wts = ws_arena.reserve(max_pairs * 4)?;
        let a_moe_mid = ws_arena.reserve(max_pairs * inter * 2)?;
        let a_pair_out = ws_arena.reserve(max_pairs * hidden * 2)?;
        let a_grp_slots = ws_arena.reserve(max_groups * 4)?;
        let a_grp_cnt = ws_arena.reserve(max_groups * 4)?;
        let a_grp_tok_ids = ws_arena.reserve(max_grp_entries * 4)?;
        let a_grp_pair_ids = ws_arena.reserve(max_grp_entries * 4)?;
        let a_grp_wts = ws_arena.reserve(max_grp_entries * 4)?;
        let a_tok_cnt = ws_arena.reserve(prefill_chunk_m * 4)?;
        let a_tok_pair_ids = ws_arena.reserve(prefill_chunk_m * MAX_ROUTED_EXPERTS_CAP * 4)?;
        ws_arena.materialize(&ctx)?;

        let ws = GptOssWorkspace {
            d_rope_cos,
            d_rope_sin,
            d_page_table,
            d_slot_table_identity,
            d_norm_pad_m1,
            d_residual: DevSlice::from_alloc(&ws_arena, a_residual)?,
            d_norm: DevSlice::from_alloc(&ws_arena, a_norm)?,
            d_norm_pad: DevSlice::from_alloc(&ws_arena, a_norm_pad)?,
            d_qkv: DevSlice::from_alloc(&ws_arena, a_qkv)?,
            d_q_rot: DevSlice::from_alloc(&ws_arena, a_q_rot)?,
            d_attn_out: DevSlice::from_alloc(&ws_arena, a_attn_out)?,
            d_router_ids: DevSlice::from_alloc(&ws_arena, a_router_ids)?,
            d_router_wts: DevSlice::from_alloc(&ws_arena, a_router_wts)?,
            d_moe_mid: DevSlice::from_alloc(&ws_arena, a_moe_mid)?,
            d_pair_out: DevSlice::from_alloc(&ws_arena, a_pair_out)?,
            d_grp_slots: DevSlice::from_alloc(&ws_arena, a_grp_slots)?,
            d_grp_cnt: DevSlice::from_alloc(&ws_arena, a_grp_cnt)?,
            d_grp_tok_ids: DevSlice::from_alloc(&ws_arena, a_grp_tok_ids)?,
            d_grp_pair_ids: DevSlice::from_alloc(&ws_arena, a_grp_pair_ids)?,
            d_grp_wts: DevSlice::from_alloc(&ws_arena, a_grp_wts)?,
            d_tok_cnt: DevSlice::from_alloc(&ws_arena, a_tok_cnt)?,
            d_tok_pair_ids: DevSlice::from_alloc(&ws_arena, a_tok_pair_ids)?,
            h_embed_stage: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * hidden * 2)?,
        };

        let vram_used_bytes = (weight_arena.total_allocated_bytes()
            + kv_arena.total_allocated_bytes()
            + ws_arena.total_allocated_bytes()
            + ws.d_rope_cos.len()
            + ws.d_rope_sin.len()
            + ws.d_page_table.len()
            + ws.d_slot_table_identity.len()
            + ws.d_norm_pad_m1.len()) as u64
            + lm_head.vram_bytes();

        Ok(Self {
            model_name,
            cfg,
            runtime,
            catalog,
            embed_tokens_f16,
            max_ctx,
            prefill_chunk_m,
            pad_k,
            weight_arena,
            kv_arena,
            ws_arena,
            final_norm,
            lm_head,
            layers,
            ws,
            vram_used_bytes,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            swa_ring_cap: swa_ring_cap as usize,
            cached_tokens: Vec::new(),
            kv_high_water: 0,
        })
    }
}
