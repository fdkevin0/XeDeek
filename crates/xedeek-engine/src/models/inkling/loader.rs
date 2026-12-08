//! Direct HuggingFace Safetensors 2-pass loader for real `Inkling-2-Mini`.

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use half::f16;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::TensorDType;
use xedeek_hf::quant_ext::quantize_pack_w4a16_g128_bf16;
use xedeek_hf::{
    f32_slice_to_f16_bits, inspect_hf_dir, load_inkling_experts_layer, load_inkling_f32,
    load_inkling_linear, loader_has_nvfp4, pack_f32_linear, PackedLinear, SafetensorsLoader,
};
use xedeek_l0::{
    ArenaAlloc, DeviceArena, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer,
};

use crate::causal_target::{with_upload_ring, DevSlice, ExpertQuant, MAX_VERIFY_M, ZERO_ALLOC};
use crate::lm_head::WeightQuant;
use crate::models::loader::{reserve_if, ArenaUploader, LinearAlloc};
use crate::EngineError;

use super::state::{
    alloc_visits, alloc_workspace, InklingLayerWeights, InklingLoadOptions, InklingRunner,
    INKLING_BATCH_M, INKLING_UNPADDED_VOCAB,
};

struct InklingLayerAllocs {
    is_global: bool,
    has_controllers: bool,
    attn_norm: ArenaAlloc,
    k_in_norm: ArenaAlloc,
    v_in_norm: ArenaAlloc,
    sconv_w_static: ArenaAlloc,
    k_sconv_w: ArenaAlloc,
    v_sconv_w: ArenaAlloc,
    k_sconv_proj: ArenaAlloc,
    v_sconv_proj: ArenaAlloc,
    mlp_sconv_w: ArenaAlloc,
    qkv: LinearAlloc,
    qrgs_rows: usize,
    wk: LinearAlloc,
    wv: LinearAlloc,
    q_clip_scale: ArenaAlloc,
    rel_clip_scale: ArenaAlloc,
    rel_bias: ArenaAlloc,
    rel_buckets: i32,
    d_rel_proj: i32,
    o_proj: LinearAlloc,
    mlp_norm: ArenaAlloc,
    router_w: ArenaAlloc,
    router_bias: ArenaAlloc,
    experts_gu_quant: TensorDType,
    experts_dn_quant: TensorDType,
    experts_gu_w: ArenaAlloc,
    experts_gu_s: ArenaAlloc,
    experts_gu_gs: ArenaAlloc,
    experts_dn_w: ArenaAlloc,
    experts_dn_s: ArenaAlloc,
    experts_dn_gs: ArenaAlloc,
    attnres_q: ArenaAlloc,
    mlp_query: ArenaAlloc,
    ctrl_w_down: ArenaAlloc,
    ctrl_w_up_forget: ArenaAlloc,
    ctrl_w_up_gain: ArenaAlloc,
}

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

        let manifest = inspect_hf_dir(hf_dir)?;
        let loader = SafetensorsLoader::open(hf_dir)?;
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
        let (_, emb_f32) = load_inkling_f32(&loader, &embed_key)?;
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
            loader_has_nvfp4(&loader, lm_prefix) && cfg.active_lm_head_vocab == cfg.vocab_size;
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

        // Pass 1: metadata-only header shape & dtype probing to reserve exact DeviceArena sizes.
        let mut weight_arena = DeviceArena::for_device(&ctx);
        let cp_q_key = format!("{llm_prefix}.middle_cycle_cross_pass_queries");
        let cp_kv_q_key = format!("{llm_prefix}.middle_cycle_cross_pass_kv_queries");
        let a_embed_norm = weight_arena.reserve(hidden * 4)?;
        let a_output_query = weight_arena.reserve(hidden * 4)?;
        let a_cross_q = weight_arena.reserve(tensor_numel(&loader, &cp_q_key)? * 4)?;
        let a_cross_kv_q = weight_arena.reserve(tensor_numel(&loader, &cp_kv_q_key)? * 4)?;
        let a_final_norm = weight_arena.reserve(hidden * 4)?;
        let a_lm = LinearAlloc::reserve(&mut weight_arena, lm_head_quant, active_vocab, hidden)?;

        let mut layer_allocs = Vec::with_capacity(n_layers);
        let mut max_qrgs_rows = 0usize;
        for l in 0..n_layers {
            let p = format!("{llm_prefix}.layers.{l}");
            let is_global = attnres_block_size > 0 && (l + 1).is_multiple_of(attnres_block_size);
            let has_controllers = l >= loop_start && l < loop_end;
            let qrgs_rows = tensor_rows(&loader, &format!("{p}.attn.wq_du.weight"))?
                + tensor_rows(&loader, &format!("{p}.attn.wr_du.weight"))?
                + tensor_rows(&loader, &format!("{p}.attn.gate_attn.weight"))?
                + align_up(
                    tensor_rows(&loader, &format!("{p}.attn.attn_sink_proj.weight"))?,
                    W4A16G128Spec::TILE_N,
                );
            max_qrgs_rows = max_qrgs_rows.max(qrgs_rows);

            let exp_base = format!("{p}.mlp.experts");
            let exp_is_nvfp4 = loader.has(&format!("{exp_base}.w13_weight_scale_2"))
                || (loader.has(&format!("{exp_base}.w13_weight_amax"))
                    && loader.has(&format!("{exp_base}.w13_weight_outer_scale_denominator")))
                || loader_has_nvfp4(&loader, &format!("{exp_base}.0.gate_proj"));
            let exp_dtype = if exp_is_nvfp4 {
                TensorDType::Nvfp4G16
            } else {
                TensorDType::W4A16G128
            };
            let eq = ExpertQuant::from_tensor_dtype(exp_dtype)?;

            let (_, _, rel_info) = loader.tensor_info(&format!("{p}.attn.rel_logits_proj.proj"))?;
            let (rel_r, rel_c) = (
                rel_info.shape.first().copied().unwrap_or(0),
                rel_info.shape.get(1).copied().unwrap_or(0),
            );
            let (rel_buckets, d_rel_proj) = if rel_r == cfg.num_attention_heads as usize {
                (rel_c as i32, 0)
            } else {
                (rel_c as i32, rel_r as i32)
            };

            let (ctrl_w_down, ctrl_w_up_forget, ctrl_w_up_gain) = if has_controllers {
                let (mut wd, mut wuf, mut wug) = (0, 0, 0);
                for s in ["attn", "k", "v", "mlp"] {
                    wd += tensor_numel(&loader, &format!("{p}.controllers.{s}.down_weight"))?;
                    wuf += tensor_numel(&loader, &format!("{p}.controllers.{s}.forget_weight"))?;
                    wug += tensor_numel(&loader, &format!("{p}.controllers.{s}.gain_weight"))?;
                }
                (
                    weight_arena.reserve(wd * 2)?,
                    weight_arena.reserve(wuf * 2)?,
                    weight_arena.reserve(wug * 2)?,
                )
            } else {
                (ZERO_ALLOC, ZERO_ALLOC, ZERO_ALLOC)
            };

            let attnres_q = if l > 0 {
                let k = format!("{llm_prefix}.attn_res.attn_queries.{}", l - 1);
                weight_arena.reserve(tensor_numel(&loader, &k)? * 4)?
            } else {
                ZERO_ALLOC
            };
            let mlp_query = weight_arena.reserve(
                tensor_numel(&loader, &format!("{llm_prefix}.attn_res.mlp_queries.{l}"))? * 4,
            )?;

            layer_allocs.push(InklingLayerAllocs {
                is_global,
                has_controllers,
                attn_norm: weight_arena.reserve(hidden * 4)?,
                k_in_norm: reserve_if(&mut weight_arena, is_global, hidden * 4)?,
                v_in_norm: reserve_if(&mut weight_arena, is_global, hidden * 4)?,
                sconv_w_static: weight_arena.reserve(4 * hidden * 4)?,
                k_sconv_w: weight_arena.reserve(4 * kv_dim * 4)?,
                v_sconv_w: weight_arena.reserve(4 * kv_dim * 4)?,
                k_sconv_proj: reserve_if(&mut weight_arena, is_global, 32 * hidden * 2)?,
                v_sconv_proj: reserve_if(&mut weight_arena, is_global, 32 * hidden * 2)?,
                mlp_sconv_w: weight_arena.reserve(4 * hidden * 4)?,
                qkv: LinearAlloc::reserve(
                    &mut weight_arena,
                    WeightQuant::W4A16G128,
                    qrgs_rows,
                    hidden,
                )?,
                qrgs_rows,
                wk: LinearAlloc::reserve_probed(
                    &mut weight_arena,
                    &loader,
                    &format!("{p}.attn.wk_dv"),
                    TensorDType::W4A16G128,
                    kv_dim,
                    hidden,
                )?,
                wv: LinearAlloc::reserve_probed(
                    &mut weight_arena,
                    &loader,
                    &format!("{p}.attn.wv_dv"),
                    TensorDType::W4A16G128,
                    kv_dim,
                    hidden,
                )?,
                q_clip_scale: weight_arena
                    .reserve(tensor_numel(&loader, &format!("{p}.attn.q_l2_clip.scale"))? * 4)?,
                rel_clip_scale: weight_arena
                    .reserve(tensor_numel(&loader, &format!("{p}.attn.rel_l2_clip.scale"))? * 4)?,
                rel_bias: weight_arena.reserve(rel_r * rel_c * 2)?,
                rel_buckets,
                d_rel_proj,
                o_proj: LinearAlloc::reserve_probed(
                    &mut weight_arena,
                    &loader,
                    &format!("{p}.attn.wo_ud"),
                    TensorDType::W4A16G128,
                    hidden,
                    cfg.q_dim() as usize,
                )?,
                mlp_norm: weight_arena.reserve(hidden * 4)?,
                router_w: weight_arena.reserve(num_experts * hidden * 2)?,
                router_bias: weight_arena.reserve(num_experts * 4)?,
                experts_gu_quant: exp_dtype,
                experts_dn_quant: exp_dtype,
                experts_gu_w: weight_arena
                    .reserve(num_experts * eq.qweight_u32_count(2 * moe_inter, hidden) * 4)?,
                experts_gu_s: weight_arena
                    .reserve(num_experts * eq.scale_bytes(2 * moe_inter, hidden))?,
                experts_gu_gs: reserve_if(&mut weight_arena, exp_is_nvfp4, num_experts * 2 * 4)?,
                experts_dn_w: weight_arena
                    .reserve(num_experts * eq.qweight_u32_count(hidden, moe_inter) * 4)?,
                experts_dn_s: weight_arena
                    .reserve(num_experts * eq.scale_bytes(hidden, moe_inter))?,
                experts_dn_gs: reserve_if(&mut weight_arena, exp_is_nvfp4, num_experts * 4)?,
                attnres_q,
                mlp_query,
                ctrl_w_down,
                ctrl_w_up_forget,
                ctrl_w_up_gain,
            });
        }

        weight_arena.materialize(&ctx)?;
        let weight_vram_bytes = weight_arena.total_allocated_bytes() as u64;
        let list = runtime.compute()?;

        // Pass 2: stream global weights and per-layer weights into VRAM via staging ring.
        let mut layers = Vec::with_capacity(n_layers);
        let (
            d_embed_norm,
            d_output_query,
            d_cross_pass_q,
            d_cross_pass_kv_q,
            d_final_norm,
            lm_head,
        ) = with_upload_ring(&ctx, list, |ring, list| {
            let mut up = ArenaUploader::new(&mut weight_arena, list, ring, &loader, (0, 0));
            let d_embed_norm = up.f32(&format!("{llm_prefix}.embed_norm.weight"), a_embed_norm)?;
            let d_output_query = up.f32(
                &format!("{llm_prefix}.attn_res.output_query"),
                a_output_query,
            )?;
            let d_cross_pass_q = up.f32(&cp_q_key, a_cross_q)?;
            let d_cross_pass_kv_q = up.f32(&cp_kv_q_key, a_cross_kv_q)?;
            let d_final_norm = up.f32(&format!("{llm_prefix}.norm.weight"), a_final_norm)?;
            let lm_packed =
                load_inkling_lm_head(&loader, &lm_key, lm_prefix, lm_is_nvfp4, active_vocab)?;
            let lm_head = up.packed(a_lm, &lm_packed)?;
            drop(lm_packed);

            for (l, a) in layer_allocs.iter().enumerate() {
                let p = format!("{llm_prefix}.layers.{l}");
                let (attn_norm, k_in_norm, v_in_norm) = if a.is_global {
                    (
                        up.f32(&format!("{p}.q_input_norm.weight"), a.attn_norm)?,
                        up.f32(&format!("{p}.k_input_norm.weight"), a.k_in_norm)?,
                        up.f32(&format!("{p}.v_input_norm.weight"), a.v_in_norm)?,
                    )
                } else {
                    (
                        up.f32(&format!("{p}.attn_norm.weight"), a.attn_norm)?,
                        DevSlice::null(),
                        DevSlice::null(),
                    )
                };

                let qrgs_p = load_fused_qrgs(&loader, &p, a.qrgs_rows)?;
                let qkv = up.packed(a.qkv, &qrgs_p)?;
                drop(qrgs_p);
                let wk = up.packed(
                    a.wk,
                    &load_inkling_linear(
                        &loader,
                        &format!("{p}.attn.wk_dv"),
                        TensorDType::W4A16G128,
                    )?,
                )?;
                let wv = up.packed(
                    a.wv,
                    &load_inkling_linear(
                        &loader,
                        &format!("{p}.attn.wv_dv"),
                        TensorDType::W4A16G128,
                    )?,
                )?;
                let q_clip_scale = up.f32(&format!("{p}.attn.q_l2_clip.scale"), a.q_clip_scale)?;
                let rel_clip_scale =
                    up.f32(&format!("{p}.attn.rel_l2_clip.scale"), a.rel_clip_scale)?;
                let rel_bias = up.f16(&format!("{p}.attn.rel_logits_proj.proj"), a.rel_bias)?;

                let (k_sconv_w, v_sconv_w, k_sconv_proj, v_sconv_proj) = if a.is_global {
                    (
                        up.f32(&format!("{p}.attn.k_sconv.static_w"), a.k_sconv_w)?,
                        up.f32(&format!("{p}.attn.v_sconv.static_w"), a.v_sconv_w)?,
                        up.f16(&format!("{p}.attn.k_sconv.weight_proj"), a.k_sconv_proj)?,
                        up.f16(&format!("{p}.attn.v_sconv.weight_proj"), a.v_sconv_proj)?,
                    )
                } else {
                    let k_sw = flip_transpose_sconv4(
                        &loader.load_f32(&format!("{p}.attn.k_sconv.weight"))?.1,
                        kv_dim,
                    );
                    let v_sw = flip_transpose_sconv4(
                        &loader.load_f32(&format!("{p}.attn.v_sconv.weight"))?.1,
                        kv_dim,
                    );
                    (
                        up.bytes(a.k_sconv_w, cast_slice(&k_sw))?,
                        up.bytes(a.v_sconv_w, cast_slice(&v_sw))?,
                        DevSlice::null(),
                        DevSlice::null(),
                    )
                };
                let a_sw = flip_transpose_sconv4(
                    &loader.load_f32(&format!("{p}.attn_sconv.weight"))?.1,
                    hidden,
                );
                let sconv_w_static = up.bytes(a.sconv_w_static, cast_slice(&a_sw))?;
                let m_sw = flip_transpose_sconv4(
                    &loader.load_f32(&format!("{p}.mlp_sconv.weight"))?.1,
                    hidden,
                );
                let mlp_sconv_w = up.bytes(a.mlp_sconv_w, cast_slice(&m_sw))?;
                let o_proj = up.packed(
                    a.o_proj,
                    &load_inkling_linear(
                        &loader,
                        &format!("{p}.attn.wo_ud"),
                        TensorDType::W4A16G128,
                    )?,
                )?;
                let mlp_norm = up.f32(&format!("{p}.mlp_norm.weight"), a.mlp_norm)?;
                let router_w = up.f16(&format!("{p}.mlp.gate.weight"), a.router_w)?;
                let router_bias = up.f32(&format!("{p}.mlp.gate.bias"), a.router_bias)?;

                let (gu_bank, dn_bank) = load_inkling_experts_layer(
                    &loader,
                    &manifest.layer_prefix,
                    l,
                    num_experts,
                    moe_inter,
                    hidden,
                )?;
                let experts_gate_up_w = up.bytes(a.experts_gu_w, gu_bank.qweight_bytes())?;
                let experts_gate_up_s = up.bytes(a.experts_gu_s, gu_bank.scale_bytes())?;
                let experts_gu_gs =
                    up.bytes(a.experts_gu_gs, cast_slice(gu_bank.global_scales()))?;
                let experts_down_w = up.bytes(a.experts_dn_w, dn_bank.qweight_bytes())?;
                let experts_down_s = up.bytes(a.experts_dn_s, dn_bank.scale_bytes())?;
                let experts_dn_gs =
                    up.bytes(a.experts_dn_gs, cast_slice(dn_bank.global_scales()))?;
                drop((gu_bank, dn_bank));

                let attnres_q = up.f32(
                    &format!("{llm_prefix}.attn_res.attn_queries.{}", l.saturating_sub(1)),
                    a.attnres_q,
                )?;
                let mlp_query = up.f32(
                    &format!("{llm_prefix}.attn_res.mlp_queries.{l}"),
                    a.mlp_query,
                )?;

                let (ctrl_w_down, ctrl_w_up_forget, ctrl_w_up_gain) = if a.has_controllers {
                    upload_controllers(&mut up, &loader, &p, a)?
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
                    rel_buckets: a.rel_buckets,
                    d_rel_proj: a.d_rel_proj,
                    o_proj,
                    mlp_norm,
                    router_w,
                    router_bias,
                    experts_gu_quant: a.experts_gu_quant,
                    experts_dn_quant: a.experts_dn_quant,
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
            ))
        })?;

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

fn upload_controllers(
    up: &mut ArenaUploader<'_>,
    loader: &SafetensorsLoader,
    p: &str,
    a: &InklingLayerAllocs,
) -> Result<(DevSlice, DevSlice, DevSlice), EngineError> {
    let (mut c_wd, mut c_wuf, mut c_wug) = (Vec::new(), Vec::new(), Vec::new());
    for s in ["attn", "k", "v", "mlp"] {
        let (_, v) = loader.load_f32(&format!("{p}.controllers.{s}.down_weight"))?;
        c_wd.extend(v.into_iter().map(|x| f16::from_f32(x).to_bits()));
        let (fsh, fv) = loader.load_f32(&format!("{p}.controllers.{s}.forget_weight"))?;
        c_wuf.extend(
            transpose_2d(&fv, fsh[0], fsh[1])
                .into_iter()
                .map(|x| f16::from_f32(x).to_bits()),
        );
        let (gsh, gv) = loader.load_f32(&format!("{p}.controllers.{s}.gain_weight"))?;
        c_wug.extend(
            transpose_2d(&gv, gsh[0], gsh[1])
                .into_iter()
                .map(|x| f16::from_f32(x).to_bits()),
        );
    }
    Ok((
        up.bytes(a.ctrl_w_down, cast_slice(&c_wd))?,
        up.bytes(a.ctrl_w_up_forget, cast_slice(&c_wuf))?,
        up.bytes(a.ctrl_w_up_gain, cast_slice(&c_wug))?,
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
