//! Looped `AttnRes` + `SConv4` + SWA/Global GQA + SparseMoE weight loader.

use bytemuck::cast_slice;
use half::f16;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::{MemoryClass, ModelConfig, TensorDType};
use xedeek_gpu::{DeviceArena, ImmediateList, KernelUnit, L0Context, PinnedHostBuffer};
use xedeek_model_io::quant_ext::quantize_pack_q8_g128_bf16;
use xedeek_model_io::{
    f32_slice_to_f16_bits, load_fused_w13_experts_layer, load_quantized_f32, load_quantized_linear,
    loader_has_fused_mxfp8_experts, loader_has_nvfp4, pack_f32_linear, CheckpointSource,
    PackedLinear, SafetensorsLoader,
};

use crate::arena_upload::{run_two_pass, WeightPass};
use crate::causal_target::{DevSlice, ExpertByteLens, ExpertQuant};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::moe::{
    load_routed_experts_pass, ExpertSeedPolicy, HotExpertSlices, RoutedExpertPassSpec,
};
use crate::EngineError;

use super::attnres_mxfp8::AttnResMxfp8Layer;
use super::{
    args, AttnResGlobals, AttnResLayerWeights, CompiledAttnWindow, CompiledLayerWeights,
    INKLING_UNPADDED_VOCAB,
};

pub(crate) const ATTNRES_KERNEL_UNITS: &[KernelUnit] = &[
    KernelUnit::W4a16Gemv,
    KernelUnit::MoeW4a16,
    KernelUnit::NormsRope,
    KernelUnit::EmbedSample,
    KernelUnit::FlashAttn,
    KernelUnit::SwaAttn,
    KernelUnit::LoopOps,
    KernelUnit::Nvfp4,
    KernelUnit::DenseQuant,
];

pub(crate) fn load_attnres_embed_host(
    ctx: &L0Context,
    ld: &SafetensorsLoader,
    pfx: &str,
) -> Result<(String, PinnedHostBuffer), EngineError> {
    let ks = [
        format!("{pfx}.embed.weight"),
        format!("{pfx}.embed_tokens.weight"),
    ];
    let key = ld
        .find_first(&[&ks[0], &ks[1]])
        .ok_or_else(|| EngineError::Runtime("AttnRes missing embed.weight".into()))?
        .to_owned();
    let f16s = f32_slice_to_f16_bits(&load_quantized_f32(ld, &key)?.1);
    let mut buf = PinnedHostBuffer::alloc_aligned(ctx, f16s.len() * 2)?;
    buf.write_bytes(cast_slice(&f16s))?;
    Ok((key, buf))
}

pub(crate) struct LoadedAttnRes {
    pub(crate) arena: DeviceArena,
    pub(crate) globals: AttnResGlobals,
    pub(crate) layers: Vec<CompiledLayerWeights>,
    pub(crate) ar_layers: Vec<AttnResLayerWeights>,
    pub(crate) mxfp8_layers: Vec<Option<AttnResMxfp8Layer>>,
    pub(crate) max_qrgs: usize,
}

struct ArLoad<'a> {
    ld: &'a SafetensorsLoader,
    cfg: &'a ModelConfig,
    llm: &'a str,
    lpfx: &'a str,
}

impl ArLoad<'_> {
    fn linear(
        &self,
        p: &mut WeightPass<'_>,
        lp: &str,
        sub: &str,
        r: usize,
        c: usize,
    ) -> Result<LinearWeight, EngineError> {
        let k = format!("{lp}.{sub}");
        p.custom_packed_probed(sub, TensorDType::Q8_0, r, c, || {
            Ok(load_quantized_linear(self.ld, &k, TensorDType::Q8_0)?)
        })
    }

    fn sc4(
        &self,
        p: &mut WeightPass<'_>,
        lp: &str,
        sub: &str,
        ch: usize,
    ) -> Result<DevSlice, EngineError> {
        let k = format!("{lp}.{sub}");
        p.custom_f32s(4 * ch, || {
            let v = self.ld.load_f32(&k)?.1;
            Ok((0..4 * ch)
                .map(|i| v[(i % ch) * 4 + (3 - i / ch)])
                .collect())
        })
    }

    fn f32a(&self, p: &mut WeightPass<'_>, rel: &str) -> Result<DevSlice, EngineError> {
        let k = p.key(rel);
        p.f32(rel, self.ld.tensor_info(&k)?.2.numel())
    }

    fn controllers(&self, p: &mut WeightPass<'_>, lp: &str) -> Result<[DevSlice; 3], EngineError> {
        let mut out = [DevSlice::null(); 3];
        for (dst, (suf, tr)) in out.iter_mut().zip([
            ("down_weight", false),
            ("forget_weight", true),
            ("gain_weight", true),
        ]) {
            let ks = ["attn", "k", "v", "mlp"].map(|s| format!("{lp}.controllers.{s}.{suf}"));
            let n = ks.iter().try_fold(0usize, |a, k| {
                Ok::<_, EngineError>(a + self.ld.tensor_info(k)?.2.numel())
            })?;
            let al = p.step_alloc(n * 2)?;
            if !p.is_upload() {
                continue;
            }
            let mut b = Vec::with_capacity(n);
            for k in &ks {
                let (sh, v) = self.ld.load_f32(k)?;
                let (rows, cols) = (sh[0], sh[1]);
                for idx in 0..v.len() {
                    let src = if tr {
                        (idx % rows) * cols + idx / rows
                    } else {
                        idx
                    };
                    b.push(f16::from_f32(v[src]).to_bits());
                }
            }
            *dst = p.upload_alloc(al, cast_slice(&b))?;
        }
        Ok(out)
    }

    fn layer(
        &self,
        p: &mut WeightPass<'_>,
        l: usize,
        win: CompiledAttnWindow,
        max_qrgs: &mut usize,
    ) -> Result<
        (
            CompiledLayerWeights,
            AttnResLayerWeights,
            Option<AttnResMxfp8Layer>,
        ),
        EngineError,
    > {
        let (lp, is_g, z) = (
            format!("{}.layers.{l}", self.llm),
            matches!(win, CompiledAttnWindow::Full),
            DevSlice::null(),
        );
        let (h, kvd, ne, inter) = (
            self.cfg.hidden_size as usize,
            self.cfg.kv_dim() as usize,
            self.cfg.moe.num_experts as usize,
            self.cfg.moe.moe_intermediate_size as usize,
        );
        let mut qrgs = 0usize;
        for (i, s) in ["wq_du", "wr_du", "gate_attn", "attn_sink_proj"]
            .into_iter()
            .enumerate()
        {
            let r = self
                .ld
                .tensor_info(&format!("{lp}.attn.{s}.weight"))?
                .2
                .shape[0];
            qrgs += if i == 3 {
                r.next_multiple_of(W4A16G128Spec::TILE_N)
            } else {
                r
            };
        }
        *max_qrgs = (*max_qrgs).max(qrgs);
        let rsh = &self
            .ld
            .tensor_info(&format!("{lp}.attn.rel_logits_proj.proj"))?
            .2
            .shape;
        let (rr, rc) = (rsh[0], rsh[1]);
        let d_rel = if rr == self.cfg.num_attention_heads as usize {
            0
        } else {
            rr as i32
        };
        let arq = if l > 0 {
            self.f32a(p, &format!("{}.attn_res.attn_queries.{}", self.llm, l - 1))?
        } else {
            z
        };
        let mq = self.f32a(p, &format!("{}.attn_res.mlp_queries.{l}", self.llm))?;
        let in_loop = (self.cfg.residual.loop_start_layer as usize
            ..self.cfg.residual.loop_end_layer as usize)
            .contains(&l);
        let ctrl = if in_loop {
            self.controllers(p, &lp)?
        } else {
            [z; 3]
        };
        p.with_prefix(&lp, |p| {
            let in_norms = if is_g { [p.f32("q_input_norm.weight", h)?, p.f32("k_input_norm.weight", h)?, p.f32("v_input_norm.weight", h)?] } else { [p.f32("attn_norm.weight", h)?, z, z] };
            let qkv = p.custom_packed(WeightQuant::Q8G128, qrgs, h, || load_fused_qrgs(self.ld, &lp, qrgs))?;
            let (wk, wv) = (self.linear(p, &lp, "attn.wk_dv", kvd, h)?, self.linear(p, &lp, "attn.wv_dv", kvd, h)?);
            let rel = [self.f32a(p, "attn.q_l2_clip.scale")?, self.f32a(p, "attn.rel_l2_clip.scale")?, p.f16("attn.rel_logits_proj.proj", rr * rc)?];
            let (kw, vw, kp, vp) = if is_g {
                (p.f32("attn.k_sconv.static_w", 4 * kvd)?, p.f32("attn.v_sconv.static_w", 4 * kvd)?, p.f16("attn.k_sconv.weight_proj", 32 * h)?, p.f16("attn.v_sconv.weight_proj", 32 * h)?)
            } else {
                (self.sc4(p, &lp, "attn.k_sconv.weight", kvd)?, self.sc4(p, &lp, "attn.v_sconv.weight", kvd)?, z, z)
            };
            let sconv = [self.sc4(p, &lp, "attn_sconv.weight", h)?, kw, vw, kp, vp, self.sc4(p, &lp, "mlp_sconv.weight", h)?];
            let o_proj = self.linear(p, &lp, "attn.wo_ud", h, self.cfg.q_dim() as usize)?;
            let (mlp_n, rw, rb) = (p.f32("mlp_norm.weight", h)?, p.f16("mlp.gate.weight", ne * h)?, p.f32("mlp.gate.bias", ne)?);
            let eb = format!("{lp}.mlp.experts");
            let is_mxfp8 = loader_has_fused_mxfp8_experts(self.ld, &eb);
            let (eq, ex, mxfp8_layer) = if is_mxfp8 {
                let bank = if p.is_upload() {
                    let (gu, dn) = load_fused_w13_experts_layer(self.ld, self.lpfx, l, ne, inter, h)?;
                    Some(AttnResMxfp8Layer::from_banks(gu, dn, h, inter)?)
                } else {
                    None
                };
                (ExpertQuant::W4A16G128, HotExpertSlices::default(), bank)
            } else {
                let nv = self.ld.has(&format!("{eb}.w13_weight_scale_2"))
                    || (self.ld.has(&format!("{eb}.w13_weight_amax")) && self.ld.has(&format!("{eb}.w13_weight_outer_scale_denominator")))
                    || loader_has_nvfp4(self.ld, &format!("{eb}.0.gate_proj"));
                let eq = if nv { ExpertQuant::Nvfp4G16 } else { ExpertQuant::W4A16G128 };
                let spec = RoutedExpertPassSpec::new(ne, h, ne, (eq, eq), ExpertByteLens::compute(eq, eq, h, inter));
                let ex = load_routed_experts_pass(p, &spec, ExpertSeedPolicy::Identity, None, || Ok(load_fused_w13_experts_layer(self.ld, self.lpfx, l, ne, inter, h)?))?.0;
                (eq, ex, None)
            };
            Ok((
                CompiledLayerWeights::gqa_moe(qkv, o_proj, (rw, rb), &(eq, ex), win),
                args!(AttnResLayerWeights; in_norms: in_norms, sconv: sconv, wk: wk, wv: wv, rel: rel, rel_dims: [rc as i32, d_rel], norms_q: [mlp_n, arq, mq], ctrl: ctrl),
                mxfp8_layer,
            ))
        })
    }
}

pub(crate) fn load_attnres_weights(
    ctx: &L0Context,
    list: &mut ImmediateList,
    source: &CheckpointSource,
    ld: &SafetensorsLoader,
    cfg: &ModelConfig,
    (llm, lpfx, embed_key): (&str, &str, String),
    windows: &[CompiledAttnWindow],
) -> Result<LoadedAttnRes, EngineError> {
    let lm_k = [
        format!("{llm}.unembed.weight"),
        "lm_head.weight".into(),
        embed_key,
    ]
    .into_iter()
    .find(|k| ld.has(k))
    .ok_or_else(|| EngineError::Runtime("AttnRes missing unembed/lm_head".into()))?;
    let lm_pfx = lm_k.strip_suffix(".weight").unwrap_or(&lm_k).to_owned();
    let lm_nv = loader_has_nvfp4(ld, &lm_pfx) && cfg.active_lm_head_vocab == cfg.vocab_size;
    let (h, av) = (cfg.hidden_size as usize, cfg.active_lm_head_vocab as usize);
    let lm_q = if lm_nv {
        WeightQuant::Nvfp4G16
    } else {
        WeightQuant::Q8G128
    };
    let loader = args!(ArLoad; ld: ld, cfg: cfg, llm: llm, lpfx: lpfx);
    let mut max_qrgs = 0usize;
    let tp = run_two_pass(
        ctx,
        list,
        // Keep dual-phase prefill+decode weights L3-cacheable (`PAT=0 WB + 2 MiB`) for prefill broadcast.
        DeviceArena::for_device_with_class(ctx, MemoryClass::L3ResidentState),
        Some(source),
        (0, 0),
        |p| {
            let globals = p.with_prefix(llm, |p| {
                let w = [
                    p.f32("embed_norm.weight", h)?,
                    p.f32("attn_res.output_query", h)?,
                    loader.f32a(p, "middle_cycle_cross_pass_queries")?,
                    loader.f32a(p, "middle_cycle_cross_pass_kv_queries")?,
                    p.f32("norm.weight", h)?,
                ];
                let lm_head =
                    p.custom_packed(lm_q, av, h, || load_lm_head(ld, &lm_k, &lm_pfx, lm_nv, av))?;
                Ok(args!(AttnResGlobals; w: w, lm_head: lm_head))
            })?;
            let (mut ls, mut ex, mut mx) = (
                Vec::with_capacity(windows.len()),
                Vec::with_capacity(windows.len()),
                Vec::with_capacity(windows.len()),
            );
            for (l, &win) in windows.iter().enumerate() {
                let (lw, ar, mxfp8_l) = loader.layer(p, l, win, &mut max_qrgs)?;
                ls.push(lw);
                ex.push(ar);
                mx.push(mxfp8_l);
            }
            Ok((globals, ls, ex, mx))
        },
    )?;
    Ok(
        args!(LoadedAttnRes; arena: tp.arena, globals: tp.value.0, layers: tp.value.1, ar_layers: tp.value.2, mxfp8_layers: tp.value.3, max_qrgs: max_qrgs),
    )
}

fn pack_bf16_q8(raw: &[u8], rows: usize, cols: usize) -> Result<PackedLinear, EngineError> {
    let (qw, sc) = quantize_pack_q8_g128_bf16(raw, rows, cols)?;
    Ok(PackedLinear::Q8 { rows, cols, qw, sc })
}

fn load_lm_head(
    ld: &SafetensorsLoader,
    key: &str,
    pfx: &str,
    nv: bool,
    av: usize,
) -> Result<PackedLinear, EngineError> {
    if nv {
        return Ok(load_quantized_linear(ld, pfx, TensorDType::Q8_0)?);
    }
    let info = &ld.tensor_info(key)?.2;
    if info.dtype == "BF16" && info.shape.len() == 2 {
        let (rd, cols) = (info.shape[0], info.shape[1]);
        let (rows, raw) = if av < rd {
            let mut b = vec![0u8; av * cols * 2];
            ld.read_tensor_range(key, 0, &mut b[..INKLING_UNPADDED_VOCAB.min(rd) * cols * 2])?;
            (av, b)
        } else {
            (rd, ld.load_raw_bytes(key)?.1)
        };
        return pack_bf16_q8(&raw, rows, cols);
    }
    let (sh, mut v) = load_quantized_f32(ld, key)?;
    let (mut rows, cols) = (sh[0], sh[1]);
    if av < rows {
        v.truncate(INKLING_UNPADDED_VOCAB.min(rows) * cols);
        v.resize(av * cols, 0.0);
        rows = av;
    }
    Ok(pack_f32_linear(&v, rows, cols, TensorDType::Q8_0)?)
}

fn load_fused_qrgs(
    ld: &SafetensorsLoader,
    lp: &str,
    rows: usize,
) -> Result<PackedLinear, EngineError> {
    let ks =
        ["wq_du", "wr_du", "gate_attn", "attn_sink_proj"].map(|s| format!("{lp}.attn.{s}.weight"));
    if ks
        .iter()
        .all(|k| ld.tensor_info(k).is_ok_and(|(_, _, i)| i.dtype == "BF16"))
    {
        let (mut raw, mut cols) = (Vec::new(), 0usize);
        for k in &ks {
            let (i, b) = ld.load_raw_bytes(k)?;
            cols = i.shape[1];
            raw.extend_from_slice(&b);
        }
        raw.resize(rows * cols * 2, 0);
        return pack_bf16_q8(&raw, rows, cols);
    }
    let (mut all, mut cols) = (Vec::new(), 0usize);
    for k in &ks {
        let (sh, v) = load_quantized_f32(ld, k)?;
        cols = sh[1];
        all.extend_from_slice(&v);
    }
    all.resize(rows * cols, 0.0);
    Ok(pack_f32_linear(&all, rows, cols, TensorDType::Q8_0)?)
}
