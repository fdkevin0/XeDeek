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
    load_inkling_linear, load_tensor_f16_bytes, loader_has_nvfp4, pack_f32_linear,
    probe_linear_dtype, PackedLinear, SafetensorsLoader,
};
use xedeek_l0::{
    ArenaAlloc, DeviceArena, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer,
};

use crate::causal_target::{
    upload_bytes_arena, upload_f32_arena, with_upload_ring, DevSlice, ExpertQuant, MAX_VERIFY_M,
    ZERO_ALLOC,
};
use crate::lm_head::WeightQuant;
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
    qkv_w: ArenaAlloc,
    qkv_s: ArenaAlloc,
    qrgs_rows: usize,
    wk_quant: WeightQuant,
    wk_w: ArenaAlloc,
    wk_s: ArenaAlloc,
    wv_quant: WeightQuant,
    wv_w: ArenaAlloc,
    wv_s: ArenaAlloc,
    q_clip_scale: ArenaAlloc,
    rel_clip_scale: ArenaAlloc,
    rel_bias: ArenaAlloc,
    rel_buckets: i32,
    d_rel_proj: i32,
    o_quant: WeightQuant,
    o_w: ArenaAlloc,
    o_s: ArenaAlloc,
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
        let is_real_inkling2 = loader.has(&format!("{llm_prefix}.embed_norm.weight"));
        if cfg.family != xedeek_core::ModelFamily::InklingLoopedMoe || !is_real_inkling2 {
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
            embed_key.clone(),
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
        let w4 = WeightQuant::W4A16G128;

        // Pass 1: metadata-only header shape & dtype probing to reserve exact DeviceArena sizes.
        let mut weight_arena = DeviceArena::for_device(&ctx);
        let a_embed_norm = weight_arena.reserve(hidden * 4)?;
        let a_output_query = weight_arena.reserve(hidden * 4)?;
        let cp_q_key = format!("{llm_prefix}.middle_cycle_cross_pass_queries");
        let cp_kv_q_key = format!("{llm_prefix}.middle_cycle_cross_pass_kv_queries");
        let a_cross_q = weight_arena.reserve(tensor_numel(&loader, &cp_q_key)? * 4)?;
        let a_cross_kv_q = weight_arena.reserve(tensor_numel(&loader, &cp_kv_q_key)? * 4)?;
        let a_final_norm = weight_arena.reserve(hidden * 4)?;
        let a_lm_w = weight_arena.reserve(lm_head_quant.qweight_bytes(active_vocab, hidden))?;
        let a_lm_s = weight_arena.reserve(lm_head_quant.scale_bytes(active_vocab, hidden))?;

        let mut layer_allocs = Vec::with_capacity(n_layers);
        let mut max_qrgs_rows = 0usize;
        for l in 0..n_layers {
            let p = format!("{llm_prefix}.layers.{l}");
            let is_global = attnres_block_size > 0 && (l + 1).is_multiple_of(attnres_block_size);
            let has_controllers = l >= loop_start && l < loop_end;

            let wq_rows = tensor_rows(&loader, &format!("{p}.attn.wq_du.weight"))?;
            let wr_rows = tensor_rows(&loader, &format!("{p}.attn.wr_du.weight"))?;
            let wg_rows = tensor_rows(&loader, &format!("{p}.attn.gate_attn.weight"))?;
            let ws_rows = tensor_rows(&loader, &format!("{p}.attn.attn_sink_proj.weight"))?;
            let sink_padded = align_up(ws_rows, W4A16G128Spec::TILE_N);
            let qrgs_rows = wq_rows + wr_rows + wg_rows + sink_padded;
            max_qrgs_rows = max_qrgs_rows.max(qrgs_rows);

            let wk_quant = WeightQuant::from_tensor_dtype(probe_linear_dtype(
                &loader,
                &format!("{p}.attn.wk_dv"),
                TensorDType::W4A16G128,
            ))?;
            let wv_quant = WeightQuant::from_tensor_dtype(probe_linear_dtype(
                &loader,
                &format!("{p}.attn.wv_dv"),
                TensorDType::W4A16G128,
            ))?;
            let o_quant = WeightQuant::from_tensor_dtype(probe_linear_dtype(
                &loader,
                &format!("{p}.attn.wo_ud"),
                TensorDType::W4A16G128,
            ))?;
            let o_cols = cfg.q_dim() as usize;

            let exp_base = format!("{p}.mlp.experts");
            let exp_is_nvfp4 = loader.has(&format!("{exp_base}.w13_weight_scale_2"))
                || (loader.has(&format!("{exp_base}.w13_weight_amax"))
                    && loader.has(&format!("{exp_base}.w13_weight_outer_scale_denominator")))
                || loader_has_nvfp4(&loader, &format!("{exp_base}.0.gate_proj"));
            let experts_gu_quant = if exp_is_nvfp4 {
                TensorDType::Nvfp4G16
            } else {
                TensorDType::W4A16G128
            };
            let experts_dn_quant = experts_gu_quant;
            let gu_eq = ExpertQuant::from_tensor_dtype(experts_gu_quant)?;
            let dn_eq = ExpertQuant::from_tensor_dtype(experts_dn_quant)?;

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

            let q_clip_elems = tensor_numel(&loader, &format!("{p}.attn.q_l2_clip.scale"))?;
            let rel_clip_elems = tensor_numel(&loader, &format!("{p}.attn.rel_l2_clip.scale"))?;

            let (ctrl_w_down, ctrl_w_up_forget, ctrl_w_up_gain) = if has_controllers {
                let (mut wd_elems, mut wuf_elems, mut wug_elems) = (0usize, 0usize, 0usize);
                for s in ["attn", "k", "v", "mlp"] {
                    wd_elems += tensor_numel(&loader, &format!("{p}.controllers.{s}.down_weight"))?;
                    wuf_elems +=
                        tensor_numel(&loader, &format!("{p}.controllers.{s}.forget_weight"))?;
                    wug_elems +=
                        tensor_numel(&loader, &format!("{p}.controllers.{s}.gain_weight"))?;
                }
                (
                    weight_arena.reserve(wd_elems * 2)?,
                    weight_arena.reserve(wuf_elems * 2)?,
                    weight_arena.reserve(wug_elems * 2)?,
                )
            } else {
                (ZERO_ALLOC, ZERO_ALLOC, ZERO_ALLOC)
            };

            let attnres_q = if l > 0 {
                let aq_key = format!("{llm_prefix}.attn_res.attn_queries.{}", l - 1);
                weight_arena.reserve(tensor_numel(&loader, &aq_key)? * 4)?
            } else {
                ZERO_ALLOC
            };
            let mlp_q_key = format!("{llm_prefix}.attn_res.mlp_queries.{l}");
            let mlp_query = weight_arena.reserve(tensor_numel(&loader, &mlp_q_key)? * 4)?;

            layer_allocs.push(InklingLayerAllocs {
                is_global,
                has_controllers,
                attn_norm: weight_arena.reserve(hidden * 4)?,
                k_in_norm: if is_global {
                    weight_arena.reserve(hidden * 4)?
                } else {
                    ZERO_ALLOC
                },
                v_in_norm: if is_global {
                    weight_arena.reserve(hidden * 4)?
                } else {
                    ZERO_ALLOC
                },
                sconv_w_static: weight_arena.reserve(4 * hidden * 4)?,
                k_sconv_w: weight_arena.reserve(4 * kv_dim * 4)?,
                v_sconv_w: weight_arena.reserve(4 * kv_dim * 4)?,
                k_sconv_proj: if is_global {
                    weight_arena.reserve(32 * hidden * 2)?
                } else {
                    ZERO_ALLOC
                },
                v_sconv_proj: if is_global {
                    weight_arena.reserve(32 * hidden * 2)?
                } else {
                    ZERO_ALLOC
                },
                mlp_sconv_w: weight_arena.reserve(4 * hidden * 4)?,
                qkv_w: weight_arena.reserve(w4.qweight_bytes(qrgs_rows, hidden))?,
                qkv_s: weight_arena.reserve(w4.scale_bytes(qrgs_rows, hidden))?,
                qrgs_rows,
                wk_quant,
                wk_w: weight_arena.reserve(wk_quant.qweight_bytes(kv_dim, hidden))?,
                wk_s: weight_arena.reserve(wk_quant.scale_bytes(kv_dim, hidden))?,
                wv_quant,
                wv_w: weight_arena.reserve(wv_quant.qweight_bytes(kv_dim, hidden))?,
                wv_s: weight_arena.reserve(wv_quant.scale_bytes(kv_dim, hidden))?,
                q_clip_scale: weight_arena.reserve(q_clip_elems * 4)?,
                rel_clip_scale: weight_arena.reserve(rel_clip_elems * 4)?,
                rel_bias: weight_arena.reserve(rel_r * rel_c * 2)?,
                rel_buckets,
                d_rel_proj,
                o_quant,
                o_w: weight_arena.reserve(o_quant.qweight_bytes(hidden, o_cols))?,
                o_s: weight_arena.reserve(o_quant.scale_bytes(hidden, o_cols))?,
                mlp_norm: weight_arena.reserve(hidden * 4)?,
                router_w: weight_arena.reserve(num_experts * hidden * 2)?,
                router_bias: weight_arena.reserve(num_experts * 4)?,
                experts_gu_quant,
                experts_dn_quant,
                experts_gu_w: weight_arena
                    .reserve(num_experts * gu_eq.qweight_u32_count(2 * moe_inter, hidden) * 4)?,
                experts_gu_s: weight_arena
                    .reserve(num_experts * gu_eq.scale_bytes(2 * moe_inter, hidden))?,
                experts_gu_gs: if experts_gu_quant == TensorDType::Nvfp4G16 {
                    weight_arena.reserve(num_experts * 2 * 4)?
                } else {
                    ZERO_ALLOC
                },
                experts_dn_w: weight_arena
                    .reserve(num_experts * dn_eq.qweight_u32_count(hidden, moe_inter) * 4)?,
                experts_dn_s: weight_arena
                    .reserve(num_experts * dn_eq.scale_bytes(hidden, moe_inter))?,
                experts_dn_gs: if experts_dn_quant == TensorDType::Nvfp4G16 {
                    weight_arena.reserve(num_experts * 4)?
                } else {
                    ZERO_ALLOC
                },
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
        let d_embed_norm = DevSlice::from_alloc(&weight_arena, a_embed_norm)?;
        let d_output_query = DevSlice::from_alloc(&weight_arena, a_output_query)?;
        let d_cross_pass_q = DevSlice::from_alloc(&weight_arena, a_cross_q)?;
        let d_cross_pass_kv_q = DevSlice::from_alloc(&weight_arena, a_cross_kv_q)?;
        let d_final_norm = DevSlice::from_alloc(&weight_arena, a_final_norm)?;
        let d_lm_head_w = DevSlice::from_alloc(&weight_arena, a_lm_w)?;
        let d_lm_head_s = DevSlice::from_alloc(&weight_arena, a_lm_s)?;
        let mut layers = Vec::with_capacity(n_layers);

        let lm_head_gs = with_upload_ring(&ctx, list, |ring, list| {
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                d_embed_norm,
                &loader
                    .load_f32(&format!("{llm_prefix}.embed_norm.weight"))?
                    .1,
            )?;
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                d_output_query,
                &loader
                    .load_f32(&format!("{llm_prefix}.attn_res.output_query"))?
                    .1,
            )?;
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                d_cross_pass_q,
                &loader.load_f32(&cp_q_key)?.1,
            )?;
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                d_cross_pass_kv_q,
                &loader.load_f32(&cp_kv_q_key)?.1,
            )?;
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                d_final_norm,
                &loader.load_f32(&format!("{llm_prefix}.norm.weight"))?.1,
            )?;

            let lm_packed = if lm_is_nvfp4 {
                load_inkling_linear(&loader, lm_prefix, TensorDType::W4A16G128)?
            } else {
                let (_, _, lm_info) = loader.tensor_info(&lm_key)?;
                if lm_info.dtype == "BF16" && lm_info.shape.len() == 2 {
                    let lm_rows_disk = lm_info.shape[0];
                    let lm_cols = lm_info.shape[1];
                    let (lm_rows, raw_bf16) = if active_vocab < lm_rows_disk {
                        let keep = INKLING_UNPADDED_VOCAB.min(lm_rows_disk);
                        let keep_bytes = keep * lm_cols * 2;
                        let mut buf = vec![0u8; active_vocab * lm_cols * 2];
                        loader.read_tensor_range(&lm_key, 0, &mut buf[..keep_bytes])?;
                        (active_vocab, buf)
                    } else {
                        (lm_rows_disk, loader.load_raw_bytes(&lm_key)?.1)
                    };
                    let (qw, sc) = quantize_pack_w4a16_g128_bf16(&raw_bf16, lm_rows, lm_cols)?;
                    PackedLinear::W4a16 {
                        rows: lm_rows,
                        cols: lm_cols,
                        qw,
                        sc,
                    }
                } else {
                    let (lm_sh, mut lm_f32) = load_inkling_f32(&loader, &lm_key)?;
                    let mut lm_rows = lm_sh[0];
                    let lm_cols = lm_sh[1];
                    if active_vocab < lm_rows {
                        let keep = INKLING_UNPADDED_VOCAB.min(lm_rows);
                        lm_f32.truncate(keep * lm_cols);
                        lm_f32.resize(active_vocab * lm_cols, 0.0);
                        lm_rows = active_vocab;
                    }
                    pack_f32_linear(&lm_f32, lm_rows, lm_cols, TensorDType::W4A16G128)?
                }
            };
            upload_bytes_arena(
                &mut weight_arena,
                list,
                ring,
                d_lm_head_w,
                lm_packed.qweight_bytes(),
            )?;
            upload_bytes_arena(
                &mut weight_arena,
                list,
                ring,
                d_lm_head_s,
                lm_packed.scale_bytes(),
            )?;
            let lm_head_gs = lm_packed.global_scale();
            drop(lm_packed);

            for (l, a) in layer_allocs.iter().enumerate() {
                let p = format!("{llm_prefix}.layers.{l}");

                let (attn_norm, k_in_norm, v_in_norm) = if a.is_global {
                    let qn = DevSlice::from_alloc(&weight_arena, a.attn_norm)?;
                    let kn = DevSlice::from_alloc(&weight_arena, a.k_in_norm)?;
                    let vn = DevSlice::from_alloc(&weight_arena, a.v_in_norm)?;
                    upload_f32_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        qn,
                        &loader.load_f32(&format!("{p}.q_input_norm.weight"))?.1,
                    )?;
                    upload_f32_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        kn,
                        &loader.load_f32(&format!("{p}.k_input_norm.weight"))?.1,
                    )?;
                    upload_f32_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        vn,
                        &loader.load_f32(&format!("{p}.v_input_norm.weight"))?.1,
                    )?;
                    (qn, kn, vn)
                } else {
                    let an = DevSlice::from_alloc(&weight_arena, a.attn_norm)?;
                    upload_f32_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        an,
                        &loader.load_f32(&format!("{p}.attn_norm.weight"))?.1,
                    )?;
                    (an, DevSlice::null(), DevSlice::null())
                };

                // Fused QRGS: [wq_du, wr_du, gate_attn, attn_sink_proj(padded to TILE_N)]
                let wq_key = format!("{p}.attn.wq_du.weight");
                let wr_key = format!("{p}.attn.wr_du.weight");
                let wg_key = format!("{p}.attn.gate_attn.weight");
                let ws_key = format!("{p}.attn.attn_sink_proj.weight");
                let qrgs_p = if loader.tensor_info(&wq_key)?.2.dtype == "BF16"
                    && loader.tensor_info(&wr_key)?.2.dtype == "BF16"
                    && loader.tensor_info(&wg_key)?.2.dtype == "BF16"
                    && loader.tensor_info(&ws_key)?.2.dtype == "BF16"
                {
                    let (wq_info, wq_b) = loader.load_raw_bytes(&wq_key)?;
                    let (_, wr_b) = loader.load_raw_bytes(&wr_key)?;
                    let (_, wg_b) = loader.load_raw_bytes(&wg_key)?;
                    let (ws_info, ws_b) = loader.load_raw_bytes(&ws_key)?;
                    let cols = wq_info.shape[1];
                    let sink_padded = align_up(ws_info.shape[0], W4A16G128Spec::TILE_N);
                    let mut raw_qrgs = Vec::with_capacity(a.qrgs_rows * cols * 2);
                    raw_qrgs.extend_from_slice(&wq_b);
                    raw_qrgs.extend_from_slice(&wr_b);
                    raw_qrgs.extend_from_slice(&wg_b);
                    raw_qrgs.extend_from_slice(&ws_b);
                    raw_qrgs.resize(
                        raw_qrgs.len() + (sink_padded - ws_info.shape[0]) * cols * 2,
                        0,
                    );
                    let (qw, sc) = quantize_pack_w4a16_g128_bf16(&raw_qrgs, a.qrgs_rows, cols)?;
                    PackedLinear::W4a16 {
                        rows: a.qrgs_rows,
                        cols,
                        qw,
                        sc,
                    }
                } else {
                    let (wq_sh, wq) = load_inkling_f32(&loader, &wq_key)?;
                    let (_, wr) = load_inkling_f32(&loader, &wr_key)?;
                    let (_, wg_a) = load_inkling_f32(&loader, &wg_key)?;
                    let (ws_sh, mut wsink) = load_inkling_f32(&loader, &ws_key)?;
                    let sink_padded = align_up(ws_sh[0], W4A16G128Spec::TILE_N);
                    wsink.resize(sink_padded * ws_sh[1], 0.0);
                    let mut wqrgs = Vec::with_capacity(a.qrgs_rows * wq_sh[1]);
                    wqrgs.extend_from_slice(&wq);
                    wqrgs.extend_from_slice(&wr);
                    wqrgs.extend_from_slice(&wg_a);
                    wqrgs.extend_from_slice(&wsink);
                    drop((wq, wr, wg_a, wsink));
                    pack_f32_linear(&wqrgs, a.qrgs_rows, wq_sh[1], TensorDType::W4A16G128)?
                };
                let qkv_w = DevSlice::from_alloc(&weight_arena, a.qkv_w)?;
                let qkv_s = DevSlice::from_alloc(&weight_arena, a.qkv_s)?;
                upload_bytes_arena(&mut weight_arena, list, ring, qkv_w, qrgs_p.qweight_bytes())?;
                upload_bytes_arena(&mut weight_arena, list, ring, qkv_s, qrgs_p.scale_bytes())?;
                drop(qrgs_p);

                let wk_p = load_inkling_linear(
                    &loader,
                    &format!("{p}.attn.wk_dv"),
                    TensorDType::W4A16G128,
                )?;
                let wk_w = DevSlice::from_alloc(&weight_arena, a.wk_w)?;
                let wk_s = DevSlice::from_alloc(&weight_arena, a.wk_s)?;
                upload_bytes_arena(&mut weight_arena, list, ring, wk_w, wk_p.qweight_bytes())?;
                upload_bytes_arena(&mut weight_arena, list, ring, wk_s, wk_p.scale_bytes())?;
                let wk_gs = wk_p.global_scale();
                drop(wk_p);

                let wv_p = load_inkling_linear(
                    &loader,
                    &format!("{p}.attn.wv_dv"),
                    TensorDType::W4A16G128,
                )?;
                let wv_w = DevSlice::from_alloc(&weight_arena, a.wv_w)?;
                let wv_s = DevSlice::from_alloc(&weight_arena, a.wv_s)?;
                upload_bytes_arena(&mut weight_arena, list, ring, wv_w, wv_p.qweight_bytes())?;
                upload_bytes_arena(&mut weight_arena, list, ring, wv_s, wv_p.scale_bytes())?;
                let wv_gs = wv_p.global_scale();
                drop(wv_p);

                let q_clip_scale = DevSlice::from_alloc(&weight_arena, a.q_clip_scale)?;
                upload_f32_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    q_clip_scale,
                    &loader.load_f32(&format!("{p}.attn.q_l2_clip.scale"))?.1,
                )?;
                let rel_clip_scale = DevSlice::from_alloc(&weight_arena, a.rel_clip_scale)?;
                upload_f32_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    rel_clip_scale,
                    &loader.load_f32(&format!("{p}.attn.rel_l2_clip.scale"))?.1,
                )?;
                let rel_bias = DevSlice::from_alloc(&weight_arena, a.rel_bias)?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    rel_bias,
                    &load_tensor_f16_bytes(&loader, &format!("{p}.attn.rel_logits_proj.proj"))?.1,
                )?;

                // Short convolutions (newest-first [4, C])
                let (k_sconv_w, v_sconv_w, k_sconv_proj, v_sconv_proj) = if a.is_global {
                    let ksw = DevSlice::from_alloc(&weight_arena, a.k_sconv_w)?;
                    let vsw = DevSlice::from_alloc(&weight_arena, a.v_sconv_w)?;
                    let ksp = DevSlice::from_alloc(&weight_arena, a.k_sconv_proj)?;
                    let vsp = DevSlice::from_alloc(&weight_arena, a.v_sconv_proj)?;
                    upload_f32_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        ksw,
                        &loader.load_f32(&format!("{p}.attn.k_sconv.static_w"))?.1,
                    )?;
                    upload_f32_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        vsw,
                        &loader.load_f32(&format!("{p}.attn.v_sconv.static_w"))?.1,
                    )?;
                    upload_bytes_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        ksp,
                        &load_tensor_f16_bytes(&loader, &format!("{p}.attn.k_sconv.weight_proj"))?
                            .1,
                    )?;
                    upload_bytes_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        vsp,
                        &load_tensor_f16_bytes(&loader, &format!("{p}.attn.v_sconv.weight_proj"))?
                            .1,
                    )?;
                    (ksw, vsw, ksp, vsp)
                } else {
                    let ksw = DevSlice::from_alloc(&weight_arena, a.k_sconv_w)?;
                    let vsw = DevSlice::from_alloc(&weight_arena, a.v_sconv_w)?;
                    let k_sw = flip_transpose_sconv4(
                        &loader.load_f32(&format!("{p}.attn.k_sconv.weight"))?.1,
                        kv_dim,
                    );
                    let v_sw = flip_transpose_sconv4(
                        &loader.load_f32(&format!("{p}.attn.v_sconv.weight"))?.1,
                        kv_dim,
                    );
                    upload_f32_arena(&mut weight_arena, list, ring, ksw, &k_sw)?;
                    upload_f32_arena(&mut weight_arena, list, ring, vsw, &v_sw)?;
                    (ksw, vsw, DevSlice::null(), DevSlice::null())
                };

                let a_sw = flip_transpose_sconv4(
                    &loader.load_f32(&format!("{p}.attn_sconv.weight"))?.1,
                    hidden,
                );
                let sconv_w_static = DevSlice::from_alloc(&weight_arena, a.sconv_w_static)?;
                upload_f32_arena(&mut weight_arena, list, ring, sconv_w_static, &a_sw)?;

                let m_sw = flip_transpose_sconv4(
                    &loader.load_f32(&format!("{p}.mlp_sconv.weight"))?.1,
                    hidden,
                );
                let mlp_sconv_w = DevSlice::from_alloc(&weight_arena, a.mlp_sconv_w)?;
                upload_f32_arena(&mut weight_arena, list, ring, mlp_sconv_w, &m_sw)?;

                let o_p = load_inkling_linear(
                    &loader,
                    &format!("{p}.attn.wo_ud"),
                    TensorDType::W4A16G128,
                )?;
                let o_w = DevSlice::from_alloc(&weight_arena, a.o_w)?;
                let o_s = DevSlice::from_alloc(&weight_arena, a.o_s)?;
                upload_bytes_arena(&mut weight_arena, list, ring, o_w, o_p.qweight_bytes())?;
                upload_bytes_arena(&mut weight_arena, list, ring, o_s, o_p.scale_bytes())?;
                let o_gs = o_p.global_scale();
                drop(o_p);

                let mlp_norm = DevSlice::from_alloc(&weight_arena, a.mlp_norm)?;
                upload_f32_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    mlp_norm,
                    &loader.load_f32(&format!("{p}.mlp_norm.weight"))?.1,
                )?;

                let router_w = DevSlice::from_alloc(&weight_arena, a.router_w)?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    router_w,
                    &load_tensor_f16_bytes(&loader, &format!("{p}.mlp.gate.weight"))?.1,
                )?;
                let router_bias = DevSlice::from_alloc(&weight_arena, a.router_bias)?;
                upload_f32_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    router_bias,
                    &loader.load_f32(&format!("{p}.mlp.gate.bias"))?.1,
                )?;

                let (gu_bank, dn_bank) = load_inkling_experts_layer(
                    &loader,
                    &manifest.layer_prefix,
                    l,
                    num_experts,
                    moe_inter,
                    hidden,
                )?;
                let experts_gate_up_w = DevSlice::from_alloc(&weight_arena, a.experts_gu_w)?;
                let experts_gate_up_s = DevSlice::from_alloc(&weight_arena, a.experts_gu_s)?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    experts_gate_up_w,
                    gu_bank.qweight_bytes(),
                )?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    experts_gate_up_s,
                    gu_bank.scale_bytes(),
                )?;
                let experts_gu_gs = if a.experts_gu_gs == ZERO_ALLOC {
                    DevSlice::null()
                } else {
                    let ds = DevSlice::from_alloc(&weight_arena, a.experts_gu_gs)?;
                    upload_f32_arena(&mut weight_arena, list, ring, ds, gu_bank.global_scales())?;
                    ds
                };
                let experts_down_w = DevSlice::from_alloc(&weight_arena, a.experts_dn_w)?;
                let experts_down_s = DevSlice::from_alloc(&weight_arena, a.experts_dn_s)?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    experts_down_w,
                    dn_bank.qweight_bytes(),
                )?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    experts_down_s,
                    dn_bank.scale_bytes(),
                )?;
                let experts_dn_gs = if a.experts_dn_gs == ZERO_ALLOC {
                    DevSlice::null()
                } else {
                    let ds = DevSlice::from_alloc(&weight_arena, a.experts_dn_gs)?;
                    upload_f32_arena(&mut weight_arena, list, ring, ds, dn_bank.global_scales())?;
                    ds
                };
                drop((gu_bank, dn_bank));

                let attnres_q = if a.attnres_q == ZERO_ALLOC {
                    DevSlice::null()
                } else {
                    let ds = DevSlice::from_alloc(&weight_arena, a.attnres_q)?;
                    upload_f32_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        ds,
                        &loader
                            .load_f32(&format!("{llm_prefix}.attn_res.attn_queries.{}", l - 1))?
                            .1,
                    )?;
                    ds
                };
                let mlp_query = DevSlice::from_alloc(&weight_arena, a.mlp_query)?;
                upload_f32_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    mlp_query,
                    &loader
                        .load_f32(&format!("{llm_prefix}.attn_res.mlp_queries.{l}"))?
                        .1,
                )?;

                let (ctrl_w_down, ctrl_w_up_forget, ctrl_w_up_gain) = if a.has_controllers {
                    let mut c_wd = Vec::new();
                    let mut c_wuf = Vec::new();
                    let mut c_wug = Vec::new();
                    for s in ["attn", "k", "v", "mlp"] {
                        let (_, v) =
                            loader.load_f32(&format!("{p}.controllers.{s}.down_weight"))?;
                        c_wd.extend(v.into_iter().map(|x| f16::from_f32(x).to_bits()));

                        let (fsh, fv) =
                            loader.load_f32(&format!("{p}.controllers.{s}.forget_weight"))?;
                        let ft = transpose_2d(&fv, fsh[0], fsh[1]);
                        c_wuf.extend(ft.into_iter().map(|x| f16::from_f32(x).to_bits()));

                        let (gsh, gv) =
                            loader.load_f32(&format!("{p}.controllers.{s}.gain_weight"))?;
                        let gt = transpose_2d(&gv, gsh[0], gsh[1]);
                        c_wug.extend(gt.into_iter().map(|x| f16::from_f32(x).to_bits()));
                    }
                    let d_wd = DevSlice::from_alloc(&weight_arena, a.ctrl_w_down)?;
                    let d_wuf = DevSlice::from_alloc(&weight_arena, a.ctrl_w_up_forget)?;
                    let d_wug = DevSlice::from_alloc(&weight_arena, a.ctrl_w_up_gain)?;
                    upload_bytes_arena(&mut weight_arena, list, ring, d_wd, cast_slice(&c_wd))?;
                    upload_bytes_arena(&mut weight_arena, list, ring, d_wuf, cast_slice(&c_wuf))?;
                    upload_bytes_arena(&mut weight_arena, list, ring, d_wug, cast_slice(&c_wug))?;
                    (d_wd, d_wuf, d_wug)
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
                    qkv_quant: WeightQuant::W4A16G128,
                    qkv_w,
                    qkv_s,
                    qkv_gs: 1.0,
                    qrgs_rows: a.qrgs_rows as i32,
                    wk_quant: a.wk_quant,
                    wk_w,
                    wk_s,
                    wk_gs,
                    wv_quant: a.wv_quant,
                    wv_w,
                    wv_s,
                    wv_gs,
                    q_clip_scale,
                    rel_clip_scale,
                    rel_bias,
                    rel_buckets: a.rel_buckets,
                    d_rel_proj: a.d_rel_proj,
                    o_quant: a.o_quant,
                    o_w,
                    o_s,
                    o_gs,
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
            Ok(lm_head_gs)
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
            h_io_buf: PinnedHostBuffer::alloc_aligned(&ctx, 32)?,
            h_verify_io: PinnedHostBuffer::alloc_aligned(
                &ctx,
                (INKLING_BATCH_M + MAX_VERIFY_M) * 4,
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
            lm_head_quant,
            lm_head_gs,
            d_lm_head_w,
            d_lm_head_s,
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

const fn align_up(n: usize, align: usize) -> usize {
    n.div_ceil(align) * align
}

fn tensor_numel(loader: &SafetensorsLoader, key: &str) -> Result<usize, EngineError> {
    let (_, _, info) = loader.tensor_info(key)?;
    Ok(info.numel())
}

fn tensor_rows(loader: &SafetensorsLoader, key: &str) -> Result<usize, EngineError> {
    let (_, _, info) = loader.tensor_info(key)?;
    info.shape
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
