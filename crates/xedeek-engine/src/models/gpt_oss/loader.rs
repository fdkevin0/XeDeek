//! Direct [`CheckpointSource`] (HuggingFace Safetensors & GGUF) 2-pass loader for
//! 100%-VRAM-resident `GptOssMoe` (`MXFP4_G32`).

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::quant::mxfp4::Mxfp4G32Spec;
use xedeek_core::rope::build_rope_cos_sin_f16_with_freqs;
use xedeek_core::{ModelFamily, TensorDType};
use xedeek_hf::{inspect_model_path, CheckpointSource};
use xedeek_l0::{DeviceArena, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer};

use crate::arena_upload::run_two_pass;
use crate::causal_target::{upload_buf, DevSlice};
use crate::flash_next::moe_packs::{MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE};
use crate::flash_next::prefill::moe::resident_prefill_max_groups;
use crate::linear_dispatch::WeightQuant;
use crate::lm_head::LmHeadDevice;
use crate::workspace_layout::{define_arena_workspace, ArenaLayout, ArenaPlanner};
use crate::EngineError;

use super::state::{
    GptOssAttnWindow, GptOssLayer, GptOssLoadOptions, GptOssTarget, GptOssWorkspace,
    GPT_OSS_HEAD_DIM, GPT_OSS_KV_PAGE_TOKENS, GPT_OSS_PREFILL_CHUNK_M,
};

define_arena_workspace! {
    /// Per-layer paged Q8_0 KV cache slices inside `kv_arena`.
    struct GptOssKvLayerSlices {
        spec: GptOssKvLayerSpec,
        plan: GptOssKvLayerPlan,
        fields: {
            k_pages,
            k_scales,
            v_pages,
            v_scales,
        }
    }
}

define_arena_workspace! {
    /// Named GPU scratch slices for [`GptOssWorkspace`] (exact reservation order).
    struct GptOssWsSlices {
        spec: GptOssWsSpec,
        plan: GptOssWsPlan,
        fields: {
            d_residual,
            d_norm,
            d_norm_pad,
            d_qkv,
            d_q_rot,
            d_attn_out,
            d_router_ids,
            d_router_wts,
            d_moe_mid,
            d_pair_out,
            d_grp_slots,
            d_grp_cnt,
            d_grp_tok_ids,
            d_grp_pair_ids,
            d_grp_wts,
            d_tok_cnt,
            d_tok_pair_ids,
        }
    }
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

        let manifest = inspect_model_path(hf_dir)?;
        let source = CheckpointSource::open(hf_dir)?;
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
        let (_, embed_tokens_f16) = source.load_embed_tokens_f16()?;

        // 2. LM head (`Q8_0` with K padded to 128-multiple) uploaded via `LmHeadDevice`.
        let lm_packed = source.load_lm_head(
            cfg.tie_word_embeddings,
            TensorDType::Q8_0,
            (1, 1),
            Some(pad_k),
        )?;
        let active_vocab = (cfg.active_lm_head_vocab as usize).min(lm_packed.rows());
        let lm_head = {
            let list = runtime.compute()?;
            LmHeadDevice::load_from_packed_with_active_vocab(
                &ctx,
                list,
                &lm_packed,
                active_vocab,
                1,
            )?
        };
        drop(lm_packed);

        // 3. KV cache arena (SWA layers use a ring sized `>= swa_window + max(prefill_chunk_m, 512)`
        //    so a prefill chunk never overwrites earlier tokens in the chunk AND multi-turn L1
        //    prefix reuse survives up to 512 generated tokens without losing SWA context;
        //    Full-Attn layers use `max_ctx` pages).
        let full_pages = max_ctx.div_ceil(GPT_OSS_KV_PAGE_TOKENS).max(1);
        let swa_window = cfg.swa_window_size as usize;
        let swa_pages = (swa_window + prefill_chunk_m.max(512))
            .div_ceil(GPT_OSS_KV_PAGE_TOKENS)
            .max(1);
        let swa_ring_cap = (swa_pages * GPT_OSS_KV_PAGE_TOKENS) as i32;

        let (kv_arena, kv_layers) = {
            let mut planner = ArenaPlanner::default_arena();
            let mut plans = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                let pages = if cfg.is_swa_layer(l as u32) {
                    swa_pages
                } else {
                    full_pages
                };
                let scale_elems = pages * n_kv * GPT_OSS_KV_PAGE_TOKENS;
                let (data_b, scale_b) = (scale_elems * GPT_OSS_HEAD_DIM, scale_elems * 2);
                plans.push(
                    planner.reserve_layout::<GptOssKvLayerSlices>(GptOssKvLayerSpec {
                        k_pages: data_b,
                        k_scales: scale_b,
                        v_pages: data_b,
                        v_scales: scale_b,
                    })?,
                );
            }
            let materialized = planner.materialize(&ctx)?;
            let layers = materialized.resolve_vec::<GptOssKvLayerSlices>(plans)?;
            (materialized.into_arena(), layers)
        };

        // 4. Two-pass weight reserve & stream upload into `weight_arena`.
        let gu_qw_bytes = num_experts * Mxfp4G32Spec::qweight_u32_count(2 * inter, hidden) * 4;
        let gu_sc_bytes = num_experts * Mxfp4G32Spec::scale_u8_count(2 * inter, hidden);
        let gu_bias_bytes = num_experts * (2 * inter) * 2;
        let dn_qw_bytes = num_experts * Mxfp4G32Spec::qweight_u32_count(hidden, inter) * 4;
        let dn_sc_bytes = num_experts * Mxfp4G32Spec::scale_u8_count(hidden, inter);
        let dn_bias_bytes = num_experts * hidden * 2;

        let tp = {
            let list = runtime.compute()?;
            run_two_pass(&ctx, list, DeviceArena::new(), Some(&source), (1, 1), |p| {
                let final_norm = p.norm(&format!("{model_prefix}norm.weight"), false, hidden)?;
                let mut layers = Vec::with_capacity(n_layers);
                for (l, &kv) in kv_layers.iter().enumerate() {
                    let lp = format!("{layer_prefix}{l}");
                    let input_ln =
                        p.norm(&format!("{lp}.input_layernorm.weight"), false, hidden)?;
                    let post_ln = p.norm(
                        &format!("{lp}.post_attention_layernorm.weight"),
                        false,
                        hidden,
                    )?;
                    let (qp, kp, vp) = (
                        format!("{lp}.self_attn.q_proj"),
                        format!("{lp}.self_attn.k_proj"),
                        format!("{lp}.self_attn.v_proj"),
                    );
                    let qkv = p.custom_packed(WeightQuant::Q8G128, qkv_dim, pad_k, || {
                        Ok(source.load_fused_qkv_q8_padded_k(&qp, &kp, &vp, pad_k)?)
                    })?;
                    let has_qkv_b = source.has(&format!("{qp}.bias"))
                        || source.has(&format!("{kp}.bias"))
                        || source.has(&format!("{vp}.bias"));
                    let qkv_bias =
                        p.custom_bytes(if has_qkv_b { qkv_dim * 2 } else { 0 }, || {
                            Ok(source
                                .load_fused_qkv_bias_f16(&qp, &kp, &vp)?
                                .unwrap_or_default())
                        })?;
                    let o_key = format!("{lp}.self_attn.o_proj");
                    let o_proj = p.custom_packed(WeightQuant::Q8G128, hidden, q_dim, || {
                        Ok(source.load_linear_q8_padded_k(&o_key, q_dim)?)
                    })?;
                    let o_bias = p.f16_if(
                        source.has(&format!("{lp}.self_attn.o_proj.bias")),
                        &format!("{lp}.self_attn.o_proj.bias"),
                        hidden,
                    )?;
                    let sinks = p.f32_if(
                        source.has(&format!("{lp}.self_attn.sinks")),
                        &format!("{lp}.self_attn.sinks"),
                        n_heads,
                    )?;
                    let router_w =
                        p.f16(&format!("{lp}.mlp.router.weight"), num_experts * hidden)?;
                    let router_bias = p.f16_if(
                        source.has(&format!("{lp}.mlp.router.bias")),
                        &format!("{lp}.mlp.router.bias"),
                        num_experts,
                    )?;

                    let a_gu_qw = p.step_alloc(gu_qw_bytes)?;
                    let a_gu_sc = p.step_alloc(gu_sc_bytes)?;
                    let a_gu_b = p.step_alloc(
                        if source.has(&format!("{lp}.mlp.experts.gate_up_proj_bias")) {
                            gu_bias_bytes
                        } else {
                            0
                        },
                    )?;
                    let a_dn_qw = p.step_alloc(dn_qw_bytes)?;
                    let a_dn_sc = p.step_alloc(dn_sc_bytes)?;
                    let a_dn_b =
                        p.step_alloc(if source.has(&format!("{lp}.mlp.experts.down_proj_bias")) {
                            dn_bias_bytes
                        } else {
                            0
                        })?;
                    let (
                        experts_gu_qw,
                        experts_gu_sc,
                        experts_gu_bias,
                        experts_dn_qw,
                        experts_dn_sc,
                        experts_dn_bias,
                    ) = if p.is_upload() {
                        let ex = source.load_mxfp4_experts_layer(
                            layer_prefix,
                            l,
                            num_experts,
                            inter,
                            hidden,
                        )?;
                        (
                            p.upload_alloc(a_gu_qw, cast_slice(&ex.gu_qw))?,
                            p.upload_alloc(a_gu_sc, &ex.gu_sc)?,
                            ex.gu_bias_f16
                                .as_deref()
                                .map(|b| p.upload_alloc(a_gu_b, b))
                                .transpose()?
                                .unwrap_or_else(DevSlice::null),
                            p.upload_alloc(a_dn_qw, cast_slice(&ex.dn_qw))?,
                            p.upload_alloc(a_dn_sc, &ex.dn_sc)?,
                            ex.dn_bias_f16
                                .as_deref()
                                .map(|b| p.upload_alloc(a_dn_b, b))
                                .transpose()?
                                .unwrap_or_else(DevSlice::null),
                        )
                    } else {
                        (
                            DevSlice::null(),
                            DevSlice::null(),
                            DevSlice::null(),
                            DevSlice::null(),
                            DevSlice::null(),
                            DevSlice::null(),
                        )
                    };
                    let is_swa = cfg.is_swa_layer(l as u32);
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
                        window: if is_swa {
                            GptOssAttnWindow::Sliding {
                                window: swa_window as i32,
                                ring_cap: swa_ring_cap,
                            }
                        } else {
                            GptOssAttnWindow::Full
                        },
                        k_pages: kv.k_pages,
                        k_scales: kv.k_scales,
                        v_pages: kv.v_pages,
                        v_scales: kv.v_scales,
                    });
                }
                Ok((final_norm, layers))
            })?
        };
        let (weight_arena, (final_norm, layers)) = (tp.arena, tp.value);

        // 5. YaRN / Llama-3 / pre-baked rope_freqs RoPE FP16 tables + identity page/slot tables + zero-tailed m=1 pad buffer.
        let (rope_cos, rope_sin) = build_rope_cos_sin_f16_with_freqs(
            max_ctx,
            GPT_OSS_HEAD_DIM,
            cfg.rope_theta,
            cfg.rope_yarn,
            cfg.rope_llama3,
            cfg.rope_freqs.as_deref(),
        )?;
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

        let max_pairs = prefill_chunk_m * top_k;
        let max_groups = resident_prefill_max_groups(prefill_chunk_m, top_k, num_experts).max(1);
        let max_grp_entries = max_groups * PREFILL_META_GROUP_STRIDE;
        let (
            ws_arena,
            GptOssWsSlices {
                d_residual,
                d_norm,
                d_norm_pad,
                d_qkv,
                d_q_rot,
                d_attn_out,
                d_router_ids,
                d_router_wts,
                d_moe_mid,
                d_pair_out,
                d_grp_slots,
                d_grp_cnt,
                d_grp_tok_ids,
                d_grp_pair_ids,
                d_grp_wts,
                d_tok_cnt,
                d_tok_pair_ids,
            },
        ) = GptOssWsSlices::allocate(
            &ctx,
            DeviceArena::new(),
            GptOssWsSpec {
                d_residual: prefill_chunk_m * hidden * 2,
                d_norm: prefill_chunk_m * hidden * 2,
                d_norm_pad: prefill_chunk_m * pad_k * 2,
                d_qkv: prefill_chunk_m * qkv_dim * 2,
                d_q_rot: prefill_chunk_m * q_dim * 2,
                d_attn_out: prefill_chunk_m * q_dim * 2,
                d_router_ids: max_pairs * 4,
                d_router_wts: max_pairs * 4,
                d_moe_mid: max_pairs * inter * 2,
                d_pair_out: max_pairs * hidden * 2,
                d_grp_slots: max_groups * 4,
                d_grp_cnt: max_groups * 4,
                d_grp_tok_ids: max_grp_entries * 4,
                d_grp_pair_ids: max_grp_entries * 4,
                d_grp_wts: max_grp_entries * 4,
                d_tok_cnt: prefill_chunk_m * 4,
                d_tok_pair_ids: prefill_chunk_m * MAX_ROUTED_EXPERTS_CAP * 4,
            },
        )?;

        let ws = GptOssWorkspace {
            d_rope_cos,
            d_rope_sin,
            d_page_table,
            d_slot_table_identity,
            d_norm_pad_m1,
            d_residual,
            d_norm,
            d_norm_pad,
            d_qkv,
            d_q_rot,
            d_attn_out,
            d_router_ids,
            d_router_wts,
            d_moe_mid,
            d_pair_out,
            d_grp_slots,
            d_grp_cnt,
            d_grp_tok_ids,
            d_grp_pair_ids,
            d_grp_wts,
            d_tok_cnt,
            d_tok_pair_ids,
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
