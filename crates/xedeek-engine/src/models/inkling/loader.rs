//! Direct HuggingFace Safetensors 2-pass loader for real `Inkling-2-Mini`.

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use half::f16;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::TensorDType;
use xedeek_hf::quant_ext::quantize_pack_w4a16_g128_bf16;
use xedeek_hf::{
    f32_slice_to_f16_bits, inspect_model_path, load_inkling_experts_layer, load_inkling_f32,
    load_inkling_linear, loader_has_nvfp4, pack_f32_linear, CheckpointSource, PackedLinear,
    SafetensorsLoader,
};
use xedeek_l0::{DeviceArena, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer};

use crate::arena_upload::{run_two_pass, WeightPass};
use crate::causal_target::{DevSlice, ExpertQuant, MAX_VERIFY_M};
use crate::linear_dispatch::WeightQuant;
use crate::EngineError;

use super::state::{
    alloc_visits, alloc_workspace, InklingLayerWeights, InklingLoadOptions, InklingRunner,
    INKLING_BATCH_M, INKLING_UNPADDED_VOCAB,
};

impl InklingRunner {
    /// Loads a real `Inkling-2-Mini` HuggingFace Safetensors directory (and optional `DSpark` MTP
    /// drafter) 100% into VRAM.
    pub fn load(hf_dir: impl AsRef<Path>, opts: &InklingLoadOptions) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let hf_dir = hf_dir.as_ref();
        let model_name = hf_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("inkling-2-mini")
            .to_string();

        let manifest = inspect_model_path(hf_dir)?;
        let source = CheckpointSource::open(hf_dir)?;
        let loader = source.as_safetensors().ok_or_else(|| {
            EngineError::Runtime(
                "InklingRunner does not support GGUF checkpoints (Safetensors directory required)"
                    .into(),
            )
        })?;
        let mut cfg = manifest.config;
        cfg.validate()?;

        let llm_prefix = manifest
            .layer_prefix
            .strip_suffix(".layers.")
            .unwrap_or("model");
        if cfg.family != xedeek_core::ModelFamily::InklingLoopedMoe
            || !loader.has(&format!("{llm_prefix}.embed_norm.weight"))
        {
            return Err(EngineError::Runtime(
                "InklingRunner requires a real Inkling-2-Mini looped MoE HF directory".into(),
            ));
        }
        cfg.normalize_active_vocab();

        let ctx = L0Context::new()?;
        let mut runtime = L0Runtime::new(ctx.clone());
        let catalog = KernelCatalog::load_units_from_dir(
            &ctx,
            &opts.kernels_dir,
            &[
                KernelUnit::W4a16Gemv,
                KernelUnit::MoeW4a16,
                KernelUnit::NormsRope,
                KernelUnit::EmbedSample,
                KernelUnit::FlashAttn,
                KernelUnit::SwaAttn,
                KernelUnit::LoopOps,
                KernelUnit::Nvfp4,
            ],
        )?;
        let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
        let attnres_block_size = if cfg.attnres_block_size > 0 {
            cfg.attnres_block_size as usize
        } else {
            6
        };

        let embed_key = loader
            .find_first(&[
                &format!("{llm_prefix}.embed.weight"),
                &format!("{llm_prefix}.embed_tokens.weight"),
            ])
            .ok_or_else(|| {
                EngineError::Runtime("InklingRunner missing embed.weight in HF directory".into())
            })?
            .to_owned();
        let (_, emb_f32) = load_inkling_f32(loader, &embed_key)?;
        let emb_f16 = f32_slice_to_f16_bits(&emb_f32);
        drop(emb_f32);
        let emb_bytes: &[u8] = cast_slice(&emb_f16);
        let mut h_embed_tokens = PinnedHostBuffer::alloc_aligned(&ctx, emb_bytes.len())?;
        h_embed_tokens.write_bytes(emb_bytes)?;
        drop(emb_f16);

        let lm_candidates = [
            format!("{llm_prefix}.unembed.weight"),
            "lm_head.weight".to_owned(),
            embed_key,
        ];
        let lm_key = lm_candidates
            .iter()
            .find(|k| loader.has(k))
            .ok_or_else(|| {
                EngineError::Runtime("InklingRunner missing unembed/lm_head weight".into())
            })?
            .clone();
        let lm_prefix = lm_key.strip_suffix(".weight").unwrap_or(&lm_key);
        let lm_is_nvfp4 =
            loader_has_nvfp4(loader, lm_prefix) && cfg.active_lm_head_vocab == cfg.vocab_size;
        let lm_head_quant = if lm_is_nvfp4 {
            WeightQuant::Nvfp4G16
        } else {
            WeightQuant::W4A16G128
        };

        let (n_layers, hidden, kv_dim, num_experts, moe_inter, active_vocab) = (
            cfg.num_hidden_layers as usize,
            cfg.hidden_size as usize,
            cfg.kv_dim() as usize,
            cfg.num_experts as usize,
            cfg.moe_intermediate_size as usize,
            cfg.active_lm_head_vocab as usize,
        );
        let (loop_start, loop_end) = (cfg.loop_start_layer as usize, cfg.loop_end_layer as usize);

        let cp_q_key = format!("{llm_prefix}.middle_cycle_cross_pass_queries");
        let cp_kv_q_key = format!("{llm_prefix}.middle_cycle_cross_pass_kv_queries");
        let cp_q_n = tensor_numel(loader, &cp_q_key)?;
        let cp_kv_q_n = tensor_numel(loader, &cp_kv_q_key)?;
        let mut max_qrgs_rows = 0usize;
        let list = runtime.compute()?;

        // Declarative two-pass reserve + stream upload into `weight_arena`.
        let tp = run_two_pass(
            &ctx,
            list,
            DeviceArena::for_device(&ctx),
            Some(&source),
            (0, 0),
            |p| {
                let d_embed_norm = p.f32(&format!("{llm_prefix}.embed_norm.weight"), hidden)?;
                let d_output_query =
                    p.f32(&format!("{llm_prefix}.attn_res.output_query"), hidden)?;
                let d_cross_pass_q = p.f32(&cp_q_key, cp_q_n)?;
                let d_cross_pass_kv_q = p.f32(&cp_kv_q_key, cp_kv_q_n)?;
                let d_final_norm = p.f32(&format!("{llm_prefix}.norm.weight"), hidden)?;
                let lm_head = p.custom_packed(lm_head_quant, active_vocab, hidden, || {
                    load_inkling_lm_head(loader, &lm_key, lm_prefix, lm_is_nvfp4, active_vocab)
                })?;

                let mut layers = Vec::with_capacity(n_layers);
                for l in 0..n_layers {
                    let lp = format!("{llm_prefix}.layers.{l}");
                    let is_global =
                        attnres_block_size > 0 && (l + 1).is_multiple_of(attnres_block_size);
                    let has_controllers = l >= loop_start && l < loop_end;
                    let qrgs_rows = tensor_rows(loader, &format!("{lp}.attn.wq_du.weight"))?
                        + tensor_rows(loader, &format!("{lp}.attn.wr_du.weight"))?
                        + tensor_rows(loader, &format!("{lp}.attn.gate_attn.weight"))?
                        + align_up(
                            tensor_rows(loader, &format!("{lp}.attn.attn_sink_proj.weight"))?,
                            W4A16G128Spec::TILE_N,
                        );
                    max_qrgs_rows = max_qrgs_rows.max(qrgs_rows);

                    let exp_base = format!("{lp}.mlp.experts");
                    let exp_is_nvfp4 = loader.has(&format!("{exp_base}.w13_weight_scale_2"))
                        || (loader.has(&format!("{exp_base}.w13_weight_amax"))
                            && loader
                                .has(&format!("{exp_base}.w13_weight_outer_scale_denominator")))
                        || loader_has_nvfp4(loader, &format!("{exp_base}.0.gate_proj"));
                    let exp_dtype = if exp_is_nvfp4 {
                        TensorDType::Nvfp4G16
                    } else {
                        TensorDType::W4A16G128
                    };
                    let eq = ExpertQuant::from_tensor_dtype(exp_dtype)?;

                    let (_, _, rel_info) =
                        loader.tensor_info(&format!("{lp}.attn.rel_logits_proj.proj"))?;
                    let (rel_r, rel_c) = (
                        rel_info.shape.first().copied().unwrap_or(0),
                        rel_info.shape.get(1).copied().unwrap_or(0),
                    );
                    let (rel_buckets, d_rel_proj) = if rel_r == cfg.num_attention_heads as usize {
                        (rel_c as i32, 0)
                    } else {
                        (rel_c as i32, rel_r as i32)
                    };

                    let (attn_norm, k_in_norm, v_in_norm) = if is_global {
                        (
                            p.f32(&format!("{lp}.q_input_norm.weight"), hidden)?,
                            p.f32(&format!("{lp}.k_input_norm.weight"), hidden)?,
                            p.f32(&format!("{lp}.v_input_norm.weight"), hidden)?,
                        )
                    } else {
                        (
                            p.f32(&format!("{lp}.attn_norm.weight"), hidden)?,
                            DevSlice::null(),
                            DevSlice::null(),
                        )
                    };
                    let qkv = p.custom_packed(WeightQuant::W4A16G128, qrgs_rows, hidden, || {
                        load_fused_qrgs(loader, &lp, qrgs_rows)
                    })?;
                    let wk_k = format!("{lp}.attn.wk_dv");
                    let wk = p.custom_packed_probed(
                        &wk_k,
                        TensorDType::W4A16G128,
                        kv_dim,
                        hidden,
                        || Ok(load_inkling_linear(loader, &wk_k, TensorDType::W4A16G128)?),
                    )?;
                    let wv_k = format!("{lp}.attn.wv_dv");
                    let wv = p.custom_packed_probed(
                        &wv_k,
                        TensorDType::W4A16G128,
                        kv_dim,
                        hidden,
                        || Ok(load_inkling_linear(loader, &wv_k, TensorDType::W4A16G128)?),
                    )?;
                    let q_clip_k = format!("{lp}.attn.q_l2_clip.scale");
                    let q_clip_scale = p.f32(&q_clip_k, tensor_numel(loader, &q_clip_k)?)?;
                    let rel_clip_k = format!("{lp}.attn.rel_l2_clip.scale");
                    let rel_clip_scale = p.f32(&rel_clip_k, tensor_numel(loader, &rel_clip_k)?)?;
                    let rel_bias =
                        p.f16(&format!("{lp}.attn.rel_logits_proj.proj"), rel_r * rel_c)?;

                    let (k_sconv_w, v_sconv_w, k_sconv_proj, v_sconv_proj) = if is_global {
                        (
                            p.f32(&format!("{lp}.attn.k_sconv.static_w"), 4 * kv_dim)?,
                            p.f32(&format!("{lp}.attn.v_sconv.static_w"), 4 * kv_dim)?,
                            p.f16(&format!("{lp}.attn.k_sconv.weight_proj"), 32 * hidden)?,
                            p.f16(&format!("{lp}.attn.v_sconv.weight_proj"), 32 * hidden)?,
                        )
                    } else {
                        (
                            p.custom_f32s(4 * kv_dim, || {
                                Ok(flip_transpose_sconv4(
                                    &loader.load_f32(&format!("{lp}.attn.k_sconv.weight"))?.1,
                                    kv_dim,
                                ))
                            })?,
                            p.custom_f32s(4 * kv_dim, || {
                                Ok(flip_transpose_sconv4(
                                    &loader.load_f32(&format!("{lp}.attn.v_sconv.weight"))?.1,
                                    kv_dim,
                                ))
                            })?,
                            DevSlice::null(),
                            DevSlice::null(),
                        )
                    };
                    let sconv_w_static = p.custom_f32s(4 * hidden, || {
                        Ok(flip_transpose_sconv4(
                            &loader.load_f32(&format!("{lp}.attn_sconv.weight"))?.1,
                            hidden,
                        ))
                    })?;
                    let mlp_sconv_w = p.custom_f32s(4 * hidden, || {
                        Ok(flip_transpose_sconv4(
                            &loader.load_f32(&format!("{lp}.mlp_sconv.weight"))?.1,
                            hidden,
                        ))
                    })?;
                    let o_k = format!("{lp}.attn.wo_ud");
                    let o_proj = p.custom_packed_probed(
                        &o_k,
                        TensorDType::W4A16G128,
                        hidden,
                        cfg.q_dim() as usize,
                        || Ok(load_inkling_linear(loader, &o_k, TensorDType::W4A16G128)?),
                    )?;
                    let mlp_norm = p.f32(&format!("{lp}.mlp_norm.weight"), hidden)?;
                    let router_w = p.f16(&format!("{lp}.mlp.gate.weight"), num_experts * hidden)?;
                    let router_bias = p.f32(&format!("{lp}.mlp.gate.bias"), num_experts)?;

                    let a_gu_w = p.step_alloc(
                        num_experts * eq.qweight_u32_count(2 * moe_inter, hidden) * 4,
                    )?;
                    let a_gu_s =
                        p.step_alloc(num_experts * eq.scale_bytes(2 * moe_inter, hidden))?;
                    let a_gu_gs = p.step_alloc(if exp_is_nvfp4 { num_experts * 8 } else { 0 })?;
                    let a_dn_w =
                        p.step_alloc(num_experts * eq.qweight_u32_count(hidden, moe_inter) * 4)?;
                    let a_dn_s = p.step_alloc(num_experts * eq.scale_bytes(hidden, moe_inter))?;
                    let a_dn_gs = p.step_alloc(if exp_is_nvfp4 { num_experts * 4 } else { 0 })?;
                    let (
                        experts_gate_up_w,
                        experts_gate_up_s,
                        experts_gu_gs,
                        experts_down_w,
                        experts_down_s,
                        experts_dn_gs,
                    ) = if p.is_upload() {
                        let (gu_bank, dn_bank) = load_inkling_experts_layer(
                            loader,
                            &manifest.layer_prefix,
                            l,
                            num_experts,
                            moe_inter,
                            hidden,
                        )?;
                        (
                            p.upload_alloc(a_gu_w, gu_bank.qweight_bytes())?,
                            p.upload_alloc(a_gu_s, gu_bank.scale_bytes())?,
                            p.upload_alloc(a_gu_gs, cast_slice(gu_bank.global_scales()))?,
                            p.upload_alloc(a_dn_w, dn_bank.qweight_bytes())?,
                            p.upload_alloc(a_dn_s, dn_bank.scale_bytes())?,
                            p.upload_alloc(a_dn_gs, cast_slice(dn_bank.global_scales()))?,
                        )
                    } else {
                        Default::default()
                    };

                    let attnres_q = if l > 0 {
                        let k = format!("{llm_prefix}.attn_res.attn_queries.{}", l - 1);
                        p.f32(&k, tensor_numel(loader, &k)?)?
                    } else {
                        DevSlice::null()
                    };
                    let mq_k = format!("{llm_prefix}.attn_res.mlp_queries.{l}");
                    let mlp_query = p.f32(&mq_k, tensor_numel(loader, &mq_k)?)?;

                    let (ctrl_w_down, ctrl_w_up_forget, ctrl_w_up_gain) = if has_controllers {
                        load_controllers_pass(p, loader, &lp)?
                    } else {
                        (DevSlice::null(), DevSlice::null(), DevSlice::null())
                    };

                    layers.push(InklingLayerWeights {
                        attn_norm,
                        k_in_norm,
                        v_in_norm,
                        sconv_w_static,
                        k_sconv_w,
                        v_sconv_w,
                        k_sconv_proj,
                        v_sconv_proj,
                        mlp_sconv_w,
                        qkv,
                        wk,
                        wv,
                        q_clip_scale,
                        rel_clip_scale,
                        rel_bias,
                        rel_buckets,
                        d_rel_proj,
                        o_proj,
                        mlp_norm,
                        router_w,
                        router_bias,
                        experts_gu_quant: exp_dtype,
                        experts_dn_quant: exp_dtype,
                        experts_gate_up_w,
                        experts_gate_up_s,
                        experts_gu_gs,
                        experts_down_w,
                        experts_down_s,
                        experts_dn_gs,
                        attnres_q,
                        mlp_query,
                        ctrl_w_down,
                        ctrl_w_up_forget,
                        ctrl_w_up_gain,
                    });
                }
                Ok((
                    d_embed_norm,
                    d_output_query,
                    d_cross_pass_q,
                    d_cross_pass_kv_q,
                    d_final_norm,
                    lm_head,
                    layers,
                ))
            },
        )?;
        let weight_arena = tp.arena;
        let weight_vram_bytes = weight_arena.total_allocated_bytes() as u64;
        let (
            d_embed_norm,
            d_output_query,
            d_cross_pass_q,
            d_cross_pass_kv_q,
            d_final_norm,
            lm_head,
            layers,
        ) = tp.value;

        let (kv_arena, visits, kv_vram_bytes, num_local_visits) =
            alloc_visits(&ctx, &cfg, max_ctx)?;
        let (mut workspace_arena, ws, visits, workspace_vram_bytes) =
            alloc_workspace(&ctx, &cfg, visits, num_local_visits, max_qrgs_rows)?;
        {
            let id_slots: Vec<i16> = (0..num_experts as i16).collect();
            let id_bytes: &[u8] = cast_slice(&id_slots);
            let mut stg = PinnedHostBuffer::alloc_aligned(&ctx, id_bytes.len())?;
            stg.write_bytes(id_bytes)?;
            let list = runtime.compute()?;
            ws.d_slot_table_id.copy_h2d(
                &mut workspace_arena,
                list,
                &stg,
                0,
                id_bytes.len(),
                None,
                &[],
            )?;
            list.synchronize()?;
        }

        let mut runner = Self {
            model_name,
            hf_dir: hf_dir.to_path_buf(),
            h_io_buf: PinnedHostBuffer::alloc_aligned(
                &ctx,
                (INKLING_BATCH_M + MAX_VERIFY_M + 1) * 4,
            )?,
            h_logits_f32: PinnedHostBuffer::alloc_aligned(&ctx, active_vocab * 4)?,
            ctx,
            runtime,
            catalog,
            cfg,
            max_ctx,
            attnres_block_size,
            load_ms: 0.0,
            weight_vram_bytes,
            kv_vram_bytes,
            workspace_vram_bytes,
            weight_arena,
            kv_arena,
            workspace_arena,
            h_embed_tokens,
            d_embed_norm,
            d_output_query,
            d_cross_pass_q,
            d_cross_pass_kv_q,
            d_final_norm,
            lm_head,
            d_draft_vocab_map: DevSlice::null(),
            layers,
            visits,
            ws,
            num_local_visits,
            swa_snapshot_pos_start: -1,
            swa_snapshot_m: 0,
            moe_top_p: opts.moe_top_p.clamp(0.01, 1.0),
            moe_min_k: opts.moe_min_k.clamp(1, cfg.num_experts_per_tok as usize),
            moe_k_eff_calls: 0,
            dspark: None,
        };
        if let Some(dp) = &opts.dspark_mtp_path {
            runner.load_dspark_mtp(dp)?;
        }
        runner.reset_state()?;
        runner.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(runner)
    }
}

fn load_controllers_pass(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    lp: &str,
) -> Result<(DevSlice, DevSlice, DevSlice), EngineError> {
    let (mut wd, mut wuf, mut wug) = (0, 0, 0);
    for s in ["attn", "k", "v", "mlp"] {
        wd += tensor_numel(loader, &format!("{lp}.controllers.{s}.down_weight"))?;
        wuf += tensor_numel(loader, &format!("{lp}.controllers.{s}.forget_weight"))?;
        wug += tensor_numel(loader, &format!("{lp}.controllers.{s}.gain_weight"))?;
    }
    let (a_wd, a_wuf, a_wug) = (
        p.step_alloc(wd * 2)?,
        p.step_alloc(wuf * 2)?,
        p.step_alloc(wug * 2)?,
    );
    if !p.is_upload() {
        return Ok((DevSlice::null(), DevSlice::null(), DevSlice::null()));
    }
    let (mut c_wd, mut c_wuf, mut c_wug) = (Vec::new(), Vec::new(), Vec::new());
    for s in ["attn", "k", "v", "mlp"] {
        let (_, v) = loader.load_f32(&format!("{lp}.controllers.{s}.down_weight"))?;
        c_wd.extend(v.into_iter().map(|x| f16::from_f32(x).to_bits()));
        let (fsh, fv) = loader.load_f32(&format!("{lp}.controllers.{s}.forget_weight"))?;
        c_wuf.extend(
            transpose_2d(&fv, fsh[0], fsh[1])
                .into_iter()
                .map(|x| f16::from_f32(x).to_bits()),
        );
        let (gsh, gv) = loader.load_f32(&format!("{lp}.controllers.{s}.gain_weight"))?;
        c_wug.extend(
            transpose_2d(&gv, gsh[0], gsh[1])
                .into_iter()
                .map(|x| f16::from_f32(x).to_bits()),
        );
    }
    Ok((
        p.upload_alloc(a_wd, cast_slice(&c_wd))?,
        p.upload_alloc(a_wuf, cast_slice(&c_wuf))?,
        p.upload_alloc(a_wug, cast_slice(&c_wug))?,
    ))
}

fn load_inkling_lm_head(
    loader: &SafetensorsLoader,
    lm_key: &str,
    lm_prefix: &str,
    lm_is_nvfp4: bool,
    active_vocab: usize,
) -> Result<PackedLinear, EngineError> {
    if lm_is_nvfp4 {
        return Ok(load_inkling_linear(
            loader,
            lm_prefix,
            TensorDType::W4A16G128,
        )?);
    }
    let (_, _, lm_info) = loader.tensor_info(lm_key)?;
    if lm_info.dtype == "BF16" && lm_info.shape.len() == 2 {
        let (lm_rows_disk, lm_cols) = (lm_info.shape[0], lm_info.shape[1]);
        let (lm_rows, raw_bf16) = if active_vocab < lm_rows_disk {
            let keep = INKLING_UNPADDED_VOCAB.min(lm_rows_disk);
            let mut buf = vec![0u8; active_vocab * lm_cols * 2];
            loader.read_tensor_range(lm_key, 0, &mut buf[..keep * lm_cols * 2])?;
            (active_vocab, buf)
        } else {
            (lm_rows_disk, loader.load_raw_bytes(lm_key)?.1)
        };
        let (qw, sc) = quantize_pack_w4a16_g128_bf16(&raw_bf16, lm_rows, lm_cols)?;
        Ok(PackedLinear::W4a16 {
            rows: lm_rows,
            cols: lm_cols,
            qw,
            sc,
        })
    } else {
        let (lm_sh, mut lm_f32) = load_inkling_f32(loader, lm_key)?;
        let (mut lm_rows, lm_cols) = (lm_sh[0], lm_sh[1]);
        if active_vocab < lm_rows {
            let keep = INKLING_UNPADDED_VOCAB.min(lm_rows);
            lm_f32.truncate(keep * lm_cols);
            lm_f32.resize(active_vocab * lm_cols, 0.0);
            lm_rows = active_vocab;
        }
        Ok(pack_f32_linear(
            &lm_f32,
            lm_rows,
            lm_cols,
            TensorDType::W4A16G128,
        )?)
    }
}

fn load_fused_qrgs(
    loader: &SafetensorsLoader,
    p: &str,
    qrgs_rows: usize,
) -> Result<PackedLinear, EngineError> {
    let keys = [
        format!("{p}.attn.wq_du.weight"),
        format!("{p}.attn.wr_du.weight"),
        format!("{p}.attn.gate_attn.weight"),
        format!("{p}.attn.attn_sink_proj.weight"),
    ];
    let all_bf16 = keys.iter().all(|k| {
        loader
            .tensor_info(k)
            .is_ok_and(|(_, _, info)| info.dtype == "BF16")
    });
    if all_bf16 {
        let (wq_info, wq_b) = loader.load_raw_bytes(&keys[0])?;
        let (_, wr_b) = loader.load_raw_bytes(&keys[1])?;
        let (_, wg_b) = loader.load_raw_bytes(&keys[2])?;
        let (ws_info, ws_b) = loader.load_raw_bytes(&keys[3])?;
        let cols = wq_info.shape[1];
        let sink_padded = align_up(ws_info.shape[0], W4A16G128Spec::TILE_N);
        let mut raw = Vec::with_capacity(qrgs_rows * cols * 2);
        for slice in [&wq_b, &wr_b, &wg_b, &ws_b] {
            raw.extend_from_slice(slice);
        }
        raw.resize(raw.len() + (sink_padded - ws_info.shape[0]) * cols * 2, 0);
        let (qw, sc) = quantize_pack_w4a16_g128_bf16(&raw, qrgs_rows, cols)?;
        Ok(PackedLinear::W4a16 {
            rows: qrgs_rows,
            cols,
            qw,
            sc,
        })
    } else {
        let (wq_sh, wq) = load_inkling_f32(loader, &keys[0])?;
        let (_, wr) = load_inkling_f32(loader, &keys[1])?;
        let (_, wg) = load_inkling_f32(loader, &keys[2])?;
        let (ws_sh, mut wsink) = load_inkling_f32(loader, &keys[3])?;
        wsink.resize(align_up(ws_sh[0], W4A16G128Spec::TILE_N) * ws_sh[1], 0.0);
        let mut wqrgs = Vec::with_capacity(qrgs_rows * wq_sh[1]);
        for slice in [&wq, &wr, &wg, &wsink] {
            wqrgs.extend_from_slice(slice);
        }
        Ok(pack_f32_linear(
            &wqrgs,
            qrgs_rows,
            wq_sh[1],
            TensorDType::W4A16G128,
        )?)
    }
}

const fn align_up(n: usize, align: usize) -> usize {
    n.div_ceil(align) * align
}

fn tensor_numel(loader: &SafetensorsLoader, key: &str) -> Result<usize, EngineError> {
    Ok(loader.tensor_info(key)?.2.numel())
}

fn tensor_rows(loader: &SafetensorsLoader, key: &str) -> Result<usize, EngineError> {
    loader
        .tensor_info(key)?
        .2
        .shape
        .first()
        .copied()
        .ok_or_else(|| EngineError::Runtime(format!("tensor {key} has empty shape")))
}

fn flip_transpose_sconv4(raw: &[f32], channels: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 4 * channels];
    for c in 0..channels {
        for t in 0..4 {
            out[t * channels + c] = raw[c * 4 + (3 - t)];
        }
    }
    out
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = src[r * cols + c];
        }
    }
    out
}
