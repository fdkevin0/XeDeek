//! Offline unit & parity tests for Unified MLA (`GLM-4.7-Flash` `glm4_moe_lite` & `DeepSeek-V3`):
//! - HuggingFace `config.json` detection & manifest inspection
//! - `kv_b_proj` splitting (`W_uk_T` `Q8_0_G64` + in-place `W_uv`) and absorbed-vs-expanded attention parity
//! - `rope_interleave` even/odd pairing vs half-split parity
//! - `noaux_tc` router (`n_group=1` GLM-4.7-Flash and `n_group=8, topk_group=4` DeepSeek-V3)
//! - GLM-4 & DeepSeek-V3 chat template rendering + `<arg_key>`/`<arg_value>` tool call parsing

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use tempfile::TempDir;
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_core::{build_rope_cos_sin_f16, ModelFamily, TensorDType};
#[cfg(feature = "tokenizer")]
use xedeek_hf::tokenizer::{
    apply_chat_template, extract_tool_calls, BpeTokenizer, ChatMessage, ChatStreamParser,
    ChatTemplateStyle,
};
use xedeek_hf::{
    detect_model_family, inspect_hf_dir, load_mla_kv_b_proj, pack_w_uk_t_q8_g64, quant_ext,
    write_safetensors, PackedLinear, SafetensorsLoader, SafetensorsOutputTensor,
};

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn make_deterministic_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            (((i.wrapping_add(seed).wrapping_mul(2_654_435_761) >> 20) & 0xFF) as f32 / 128.0 - 1.0)
                * scale
        })
        .collect()
}

fn write_st(path: &Path, entries: &[(&str, &'static str, Vec<usize>, Vec<u8>)]) {
    let map: BTreeMap<_, _> = entries
        .iter()
        .map(|(name, dtype, shape, data)| {
            (
                (*name).to_owned(),
                SafetensorsOutputTensor {
                    dtype,
                    shape: shape.clone(),
                    data: data.as_slice(),
                },
            )
        })
        .collect();
    write_safetensors(path, &map, None).expect("write_safetensors");
}

fn write_mla_dir(cfg: &serde_json::Value, hidden: usize) -> TempDir {
    let dir = TempDir::new().expect("tempdir");
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(cfg).unwrap(),
    )
    .expect("write config");
    write_st(
        &dir.path().join("model.safetensors"),
        &[(
            "model.layers.0.input_layernorm.weight",
            "BF16",
            vec![hidden],
            f32_to_bf16_bytes(&vec![1.0f32; hidden]),
        )],
    );
    dir
}

fn expect_q8_linear(p: &PackedLinear) -> (&[u32], &[u16]) {
    match p {
        PackedLinear::Q8 { qw, sc, .. } => (qw.as_slice(), sc.as_slice()),
        other => panic!("expected PackedLinear::Q8, got {other:?}"),
    }
}

fn softmax_vec(scores: &[f32]) -> Vec<f32> {
    let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Clone, Copy)]
struct MlaDims {
    n_heads: usize,
    d_nope: usize,
    d_v: usize,
    kv_lora: usize,
    d_rope: usize,
    seq_len: usize,
}

fn eval_mla_absorbed_vs_expanded(
    w_kv_b: &[f32],
    w_uk_t_q8: &[i8],
    w_uk_t_sc: &[u16],
    kv_b_qw: &[u32],
    kv_b_sc: &[u16],
    dims: MlaDims,
) -> (f32, f32) {
    let MlaDims {
        n_heads,
        d_nope,
        d_v,
        kv_lora,
        d_rope,
        seq_len,
    } = dims;
    let q_nope = make_deterministic_vec(n_heads * d_nope, 17, 0.35);
    let q_pe = make_deterministic_vec(n_heads * d_rope, 53, 0.35);
    let c_kv_all = make_deterministic_vec(seq_len * kv_lora, 101, 0.30);
    let k_pe_all = make_deterministic_vec(seq_len * d_rope, 211, 0.30);
    let scale = 1.0f32 / ((d_nope + d_rope) as f32).sqrt();
    let num_g = d_nope / 64;

    // Quantize c_kv to Q8_0_G32 identically to launch_mla_rope_kv_write.
    let mut c_kv_deq = vec![0.0f32; seq_len * kv_lora];
    for (src, dst) in c_kv_all
        .as_chunks::<32>()
        .0
        .iter()
        .zip(c_kv_deq.as_chunks_mut::<32>().0.iter_mut())
    {
        let amax = src.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let sc = f16_bits_to_f32(f32_to_f16_bits(if amax > 1e-12 {
            amax / 127.0
        } else {
            0.0
        }));
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = ((s * inv).round_ties_even() as i32).clamp(-127, 127) as f32 * sc;
        }
    }

    let kv_b_full =
        quant_ext::unpack_q8_g128(kv_b_qw, kv_b_sc, n_heads * (d_nope + d_v), kv_lora).unwrap();
    let (mut naive_out, mut absorb_out) =
        (vec![0.0f32; n_heads * d_v], vec![0.0f32; n_heads * d_v]);

    for h in 0..n_heads {
        let qn = &q_nope[h * d_nope..(h + 1) * d_nope];
        let qp = &q_pe[h * d_rope..(h + 1) * d_rope];
        let h_row_base = h * (d_nope + d_v);

        // 1. Naive expanded reference using exact FP32 W_uk, W_uv, c_kv.
        let mut scores_ref = vec![0.0f32; seq_len];
        let mut v_expanded = vec![0.0f32; seq_len * d_v];
        for t in 0..seq_len {
            let ck = &c_kv_all[t * kv_lora..(t + 1) * kv_lora];
            let kp = &k_pe_all[t * d_rope..(t + 1) * d_rope];
            let nope_dot: f32 = (0..d_nope)
                .map(|d| {
                    qn[d]
                        * dot_slice(
                            &w_kv_b[(h_row_base + d) * kv_lora..(h_row_base + d + 1) * kv_lora],
                            ck,
                        )
                })
                .sum();
            scores_ref[t] = (nope_dot + dot_slice(qp, kp)) * scale;
            for vd in 0..d_v {
                let r = h_row_base + d_nope + vd;
                v_expanded[t * d_v + vd] = dot_slice(&w_kv_b[r * kv_lora..(r + 1) * kv_lora], ck);
            }
        }
        for (t, p) in softmax_vec(&scores_ref).into_iter().enumerate() {
            for vd in 0..d_v {
                naive_out[h * d_v + vd] += p * v_expanded[t * d_v + vd];
            }
        }

        // 2. Absorbed path: q_abs = W_uk_T(Q8_0_G64) @ q_nope -> scores -> o_latent -> W_uv(Q8_G128) @ o_latent.
        let q_abs: Vec<f32> = (0..kv_lora)
            .map(|r| {
                (0..num_g)
                    .map(|g| {
                        let sc = f16_bits_to_f32(w_uk_t_sc[(h * kv_lora + r) * num_g + g]);
                        let q_off = (h * kv_lora + r) * d_nope + g * 64;
                        let gacc: f32 = (0..64)
                            .map(|j| f32::from(w_uk_t_q8[q_off + j]) * qn[g * 64 + j])
                            .sum();
                        gacc * sc
                    })
                    .sum()
            })
            .collect();
        let scores_abs: Vec<f32> = (0..seq_len)
            .map(|t| {
                (dot_slice(&q_abs, &c_kv_deq[t * kv_lora..(t + 1) * kv_lora])
                    + dot_slice(qp, &k_pe_all[t * d_rope..(t + 1) * d_rope]))
                    * scale
            })
            .collect();
        let mut o_lat = vec![0.0f32; kv_lora];
        for (t, p) in softmax_vec(&scores_abs).into_iter().enumerate() {
            for (o, &c) in o_lat
                .iter_mut()
                .zip(&c_kv_deq[t * kv_lora..(t + 1) * kv_lora])
            {
                *o += p * c;
            }
        }
        let w_uv =
            &kv_b_full[(h_row_base + d_nope) * kv_lora..(h_row_base + d_nope + d_v) * kv_lora];
        for vd in 0..d_v {
            absorb_out[h * d_v + vd] = dot_slice(&w_uv[vd * kv_lora..(vd + 1) * kv_lora], &o_lat);
        }
    }

    let max_abs = naive_out
        .iter()
        .zip(&absorb_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let cos = dot_slice(&naive_out, &absorb_out)
        / (dot_slice(&naive_out, &naive_out).sqrt() * dot_slice(&absorb_out, &absorb_out).sqrt())
            .max(1e-12);
    (max_abs, cos)
}

fn apply_rope_ref(x: &[f32], cos_half: &[f32], sin_half: &[f32], interleave: bool) -> Vec<f32> {
    let half = x.len() / 2;
    let mut out = vec![0.0f32; x.len()];
    for i in 0..half {
        let (i0, i1) = if interleave {
            (2 * i, 2 * i + 1)
        } else {
            (i, i + half)
        };
        let (x0, x1) = (x[i0], x[i1]);
        out[i0] = x0 * cos_half[i] - x1 * sin_half[i];
        out[i1] = x0 * sin_half[i] + x1 * cos_half[i];
    }
    out
}

fn router_noaux_tc_ref(
    logits: &[f32],
    e_bias: &[f32],
    n_group: usize,
    topk_group: usize,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> (Vec<i32>, Vec<f32>) {
    let scores: Vec<f32> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
    let mut choice: Vec<f32> = scores.iter().zip(e_bias).map(|(s, b)| s + b).collect();

    if n_group > 1 && topk_group < n_group {
        let gsz = logits.len() / n_group;
        let mut g_ranked: Vec<(usize, f32)> = (0..n_group)
            .map(|g| {
                let mut gvals = choice[g * gsz..(g + 1) * gsz].to_vec();
                gvals.sort_by(|a, b| b.total_cmp(a));
                (g, gvals[0] + gvals[1])
            })
            .collect();
        g_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(g, _) in &g_ranked[topk_group..] {
            choice[g * gsz..(g + 1) * gsz].fill(f32::NEG_INFINITY);
        }
    }

    let mut ranked: Vec<(usize, f32)> = choice.into_iter().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let out_ids: Vec<i32> = ranked[..top_k].iter().map(|&(e, _)| e as i32).collect();
    let mut out_wts: Vec<f32> = ranked[..top_k].iter().map(|&(e, _)| scores[e]).collect();
    let scale = if norm_topk_prob {
        routed_scaling_factor / (out_wts.iter().sum::<f32>() + 1e-20)
    } else {
        routed_scaling_factor
    };
    for w in &mut out_wts {
        *w *= scale;
    }
    (out_ids, out_wts)
}

#[test]
fn detect_and_inspect_glm4_moe_lite_and_deepseek_v3_manifests() {
    let glm_cfg = serde_json::json!({
        "model_type": "glm4_moe_lite", "num_hidden_layers": 47, "hidden_size": 2048,
        "intermediate_size": 10240, "num_attention_heads": 20, "num_key_value_heads": 20,
        "vocab_size": 154880, "max_position_embeddings": 202752, "rms_norm_eps": 1e-5,
        "q_lora_rank": 768, "kv_lora_rank": 512, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64,
        "v_head_dim": 256, "n_routed_experts": 64, "num_experts_per_tok": 4,
        "moe_intermediate_size": 1536, "n_shared_experts": 1, "first_k_dense_replace": 1,
        "n_group": 1, "topk_group": 1, "routed_scaling_factor": 1.8, "norm_topk_prob": true,
        "rope_parameters": {"rope_theta": 1000000.0, "rope_interleave": true}
    });
    assert_eq!(detect_model_family(&glm_cfg).unwrap(), ModelFamily::MlaMoe);

    let dsv3_cfg = serde_json::json!({
        "model_type": "deepseek_v3", "num_hidden_layers": 61, "hidden_size": 7168,
        "intermediate_size": 18432, "num_attention_heads": 128, "num_key_value_heads": 128,
        "vocab_size": 129280, "max_position_embeddings": 163840, "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0, "q_lora_rank": 1536, "kv_lora_rank": 512,
        "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
        "n_routed_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 2048,
        "n_shared_experts": 1, "first_k_dense_replace": 3, "n_group": 8, "topk_group": 4,
        "routed_scaling_factor": 2.5, "norm_topk_prob": true,
        "rope_scaling": {"type": "yarn", "factor": 40.0, "original_max_position_embeddings": 4096, "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0}
    });
    assert_eq!(detect_model_family(&dsv3_cfg).unwrap(), ModelFamily::MlaMoe);

    let dir = write_mla_dir(&glm_cfg, 2048);
    let m = inspect_hf_dir(dir.path()).expect("inspect glm4_moe_lite");
    assert_eq!(m.family, ModelFamily::MlaMoe);
    assert_eq!((m.config.q_lora_rank, m.config.kv_lora_rank), (768, 512));
    assert_eq!((m.config.qk_nope_head_dim, m.config.v_head_dim), (192, 256));
    assert_eq!(
        (m.config.first_k_dense_replace, m.lm_head_dtype),
        (1, TensorDType::Q8_0)
    );
    assert!(m.config.rope_interleave && (m.config.routed_scaling_factor - 1.8).abs() < 1e-6);

    let dir2 = write_mla_dir(&dsv3_cfg, 7168);
    let m2 = inspect_hf_dir(dir2.path()).expect("inspect deepseek_v3");
    assert_eq!(m2.family, ModelFamily::MlaMoe);
    assert_eq!(
        (
            m2.config.first_k_dense_replace,
            m2.config.n_group,
            m2.config.topk_group
        ),
        (3, 8, 4)
    );
    assert!((m2.config.mscale_all_dim - 1.0).abs() < 1e-6 && m2.config.rope_yarn.is_some());
}

#[test]
fn mla_kv_b_proj_split_and_absorbed_attention_matches_expanded_reference() {
    let (n_heads, d_nope, d_v, kv_lora, d_rope) = (2, 192, 256, 512, 64);
    let rows = n_heads * (d_nope + d_v);
    let w_kv_b = make_deterministic_vec(rows * kv_lora, 7, 0.25);
    let dir = TempDir::new().expect("tempdir");
    write_st(
        &dir.path().join("model.safetensors"),
        &[(
            "model.layers.0.self_attn.kv_b_proj.weight",
            "BF16",
            vec![rows, kv_lora],
            f32_to_bf16_bytes(&w_kv_b),
        )],
    );
    let loader = SafetensorsLoader::open(dir.path()).expect("open loader");
    let packed = load_mla_kv_b_proj(
        &loader,
        "model.layers.0.self_attn.kv_b_proj",
        TensorDType::Q8_0,
        (128, 128),
        n_heads,
        d_nope,
        d_v,
        kv_lora,
    )
    .expect("load_mla_kv_b_proj");
    assert_eq!(packed.w_uk_t_q8.len(), n_heads * kv_lora * d_nope);
    assert_eq!(packed.w_uk_t_sc.len(), n_heads * kv_lora * (d_nope / 64));

    let (qw, sc) = expect_q8_linear(&packed.kv_b);
    let (max_abs, cos) = eval_mla_absorbed_vs_expanded(
        &w_kv_b,
        &packed.w_uk_t_q8,
        &packed.w_uk_t_sc,
        qw,
        sc,
        MlaDims {
            n_heads,
            d_nope,
            d_v,
            kv_lora,
            d_rope,
            seq_len: 8,
        },
    );
    assert!(cos > 0.9995, "absorbed vs expanded cosine {cos} too low");
    assert!(
        max_abs < 2e-2,
        "absorbed vs expanded max_abs {max_abs} exceeded tolerance"
    );
    assert!(pack_w_uk_t_q8_g64(&w_kv_b[..16], n_heads, d_nope, d_v, kv_lora).is_err());
}

#[test]
fn mla_rope_interleave_vs_half_split_parity() {
    let (cos_b, sin_b) = build_rope_cos_sin_f16(16, 64, 1_000_000.0, None);
    let pos = 5usize;
    let slice_f32 = |buf: &[u8]| -> Vec<f32> {
        bytemuck::cast_slice::<u8, u16>(buf)[pos * 32..(pos + 1) * 32]
            .iter()
            .map(|&h| f16_bits_to_f32(h))
            .collect()
    };
    let (cos_half, sin_half) = (slice_f32(&cos_b), slice_f32(&sin_b));

    let x = make_deterministic_vec(64, 31, 1.0);
    let y_inter = apply_rope_ref(&x, &cos_half, &sin_half, true);
    let y_half = apply_rope_ref(&x, &cos_half, &sin_half, false);

    assert!((y_inter[0] - (x[0] * cos_half[0] - x[1] * sin_half[0])).abs() < 1e-6);
    assert!((y_inter[1] - (x[0] * sin_half[0] + x[1] * cos_half[0])).abs() < 1e-6);
    assert!((y_half[0] - (x[0] * cos_half[0] - x[32] * sin_half[0])).abs() < 1e-6);
    assert!((y_half[32] - (x[0] * sin_half[0] + x[32] * cos_half[0])).abs() < 1e-6);

    let (norm_x, norm_i, norm_h) = (
        dot_slice(&x, &x),
        dot_slice(&y_inter, &y_inter),
        dot_slice(&y_half, &y_half),
    );
    assert!((norm_x - norm_i).abs() < 1e-2 && (norm_x - norm_h).abs() < 1e-2);
    assert!((y_inter[0] - y_half[0]).abs() > 1e-3);
}

#[test]
fn mla_noaux_tc_router_glm_and_deepseek_group_masking() {
    let (ids_g, wts_g) = router_noaux_tc_ref(
        &[0.2, -0.5, 1.5, 0.8, -1.2, 0.4, 2.0, -0.1],
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
        1,
        1,
        4,
        true,
        1.8,
    );
    assert_eq!(ids_g, vec![7, 6, 2, 3]);
    assert!((wts_g.iter().sum::<f32>() - 1.8).abs() < 1e-5 && wts_g[0] < wts_g[1]);

    let (ids_d, wts_d) = router_noaux_tc_ref(
        &[3.0, -5.0, 1.0, 1.0, 0.8, 0.8, -2.0, -2.0],
        &[0.0; 8],
        4,
        2,
        3,
        true,
        2.5,
    );
    assert_eq!(ids_d, vec![2, 3, 4]);
    assert!((wts_d.iter().sum::<f32>() - 2.5).abs() < 1e-5);
}

#[cfg(feature = "tokenizer")]
#[test]
fn glm4_and_deepseek_v3_chat_templates_and_arg_key_tool_parsing() {
    let msgs = vec![
        ChatMessage::new("system", "Be brief."),
        ChatMessage::new("user", "Check Tokyo weather."),
    ];
    let glm_prompt = apply_chat_template(&msgs, ChatTemplateStyle::Glm4, false);
    assert!(glm_prompt.starts_with("[gMASK]<sop><|system|>Be brief."));
    assert!(glm_prompt.contains("<|user|>Check Tokyo weather."));
    assert!(glm_prompt.ends_with("<|assistant|></think>"));
    assert!(
        apply_chat_template(&msgs, ChatTemplateStyle::Glm4, true).ends_with("<|assistant|><think>")
    );

    let msgs_with_tool = vec![
        ChatMessage::new("user", "Check Tokyo weather."),
        ChatMessage::new(
            "assistant",
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>",
        ),
        ChatMessage::new("tool", "{\"temp_c\": 18}"),
    ];
    assert!(
        apply_chat_template(&msgs_with_tool, ChatTemplateStyle::Glm4, false)
            .contains("<|observation|><tool_response>{\"temp_c\": 18}</tool_response>")
    );

    let ds_prompt = apply_chat_template(&msgs, ChatTemplateStyle::DeepSeekV3, true);
    assert!(
        ds_prompt.starts_with("<｜begin▁of▁sentence｜>Be brief.")
            && ds_prompt.contains("<｜User｜>Check Tokyo weather.")
            && ds_prompt.ends_with("<｜Assistant｜><think>\n")
    );

    let mut raw_glm_tool = "Let me check.\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>".to_owned();
    let calls = extract_tool_calls(&mut raw_glm_tool);
    assert_eq!(raw_glm_tool, "Let me check.");
    assert_eq!(calls.len(), 1);
    let parsed_args: serde_json::Value =
        serde_json::from_str(&calls[0].arguments).expect("valid JSON args");
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(parsed_args["city"], serde_json::json!("Tokyo"));
    assert_eq!(parsed_args["days"], serde_json::json!(3));

    let mut parser = ChatStreamParser::new(ChatTemplateStyle::Glm4, false, true);
    let out1 = parser.push("<think>Checking</think>");
    let out2 = parser.push("Let me check.\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>");
    let out3 = parser.flush();
    assert!(format!("{}{}{}", out1.reasoning, out2.reasoning, out3.reasoning).contains("Checking"));
    assert_eq!(
        out1.tool_calls.len() + out2.tool_calls.len() + out3.tool_calls.len(),
        1
    );
    assert_eq!(
        out2.tool_calls
            .first()
            .or_else(|| out3.tool_calls.first())
            .expect("stream tool call")
            .name,
        "get_weather"
    );
}

#[cfg(feature = "tokenizer")]
#[test]
fn glm4_multi_eos_token_ids_loaded_from_config_and_added_tokens() {
    let dir = TempDir::new().expect("tempdir");
    let tok_json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 10, "content": "[gMASK]", "special": true},
            {"id": 11, "content": "<sop>", "special": true},
            {"id": 12, "content": "<|endoftext|>", "special": true},
            {"id": 13, "content": "<|user|>", "special": true},
            {"id": 14, "content": "<|assistant|>", "special": true},
            {"id": 15, "content": "<|observation|>", "special": true}
        ],
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}
    });
    fs::write(
        dir.path().join("tokenizer.json"),
        serde_json::to_string(&tok_json).unwrap(),
    )
    .expect("write tokenizer.json");
    fs::write(
        dir.path().join("config.json"),
        r#"{"model_type": "glm4_moe_lite", "eos_token_id": [12, 13, 15]}"#,
    )
    .expect("write config.json");

    let tok = BpeTokenizer::from_file(dir.path().join("tokenizer.json")).expect("load tokenizer");
    assert_eq!(tok.chat_template_style(), ChatTemplateStyle::Glm4);
    assert_eq!(tok.eos_token_id(), 12);
    assert_eq!(tok.eos_token_ids(), &[12, 13, 15]);
}
