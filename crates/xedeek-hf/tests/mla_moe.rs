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
use xedeek_core::quant::q8::Q8G128Spec;
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_core::{build_rope_cos_sin_f16, ModelFamily, TensorDType};
#[cfg(feature = "tokenizer")]
use xedeek_hf::tokenizer::{
    apply_chat_template, extract_tool_calls, BpeTokenizer, ChatMessage, ChatStreamParser,
    ChatTemplateStyle,
};
use xedeek_hf::{
    detect_model_family, inspect_hf_dir, load_mla_kv_b_proj, pack_w_uk_t_q8_g64, write_safetensors,
    PackedLinear, SafetensorsLoader, SafetensorsOutputTensor,
};

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn make_deterministic_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i.wrapping_add(seed).wrapping_mul(2_654_435_761) >> 20) & 0xFF) as f32
                / 128.0
                - 1.0;
            x * scale
        })
        .collect()
}

fn write_st(path: &Path, entries: &[(&str, &'static str, Vec<usize>, Vec<u8>)]) {
    let mut map = BTreeMap::new();
    for (name, dtype, shape, data) in entries {
        map.insert(
            (*name).to_owned(),
            SafetensorsOutputTensor {
                dtype,
                shape: shape.clone(),
                data: data.as_slice(),
            },
        );
    }
    write_safetensors(path, &map, None).expect("write_safetensors");
}

fn dequant_w_uv_from_q8_kv_b(
    qw: &[u32],
    sc: &[u16],
    head: usize,
    d_nope: usize,
    d_v: usize,
    kv_lora: usize,
) -> Vec<f32> {
    let num_kg = kv_lora / Q8G128Spec::GROUP_SIZE;
    let row_base = head * (d_nope + d_v) + d_nope;
    let mut out = vec![0.0f32; d_v * kv_lora];
    for vr in 0..d_v {
        let global_r = row_base + vr;
        for kg in 0..num_kg {
            let s = f16_bits_to_f32(sc[Q8G128Spec::scale_index(global_r, kg, num_kg)]);
            for sub in 0..Q8G128Spec::SUBS_PER_GROUP {
                let word = qw[Q8G128Spec::qweight_index(global_r, kg, sub, num_kg)];
                let base = vr * kv_lora + kg * Q8G128Spec::GROUP_SIZE + sub * 4;
                for j in 0..4 {
                    let q = ((word >> (8 * j)) & 0xFF) as u8 as i8;
                    out[base + j] = f32::from(q) * s;
                }
            }
        }
    }
    out
}

fn eval_mla_absorbed_vs_expanded(
    w_kv_b: &[f32],
    w_uk_t_q8: &[i8],
    w_uk_t_sc: &[u16],
    kv_b_qw: &[u32],
    kv_b_sc: &[u16],
    n_heads: usize,
    d_nope: usize,
    d_v: usize,
    kv_lora: usize,
    d_rope: usize,
    seq_len: usize,
) -> (f32, f32) {
    let q_nope = make_deterministic_vec(n_heads * d_nope, 17, 0.35);
    let q_pe = make_deterministic_vec(n_heads * d_rope, 53, 0.35);
    let c_kv_all = make_deterministic_vec(seq_len * kv_lora, 101, 0.30);
    let k_pe_all = make_deterministic_vec(seq_len * d_rope, 211, 0.30);
    let scale = 1.0f32 / ((d_nope + d_rope) as f32).sqrt();
    let num_g = d_nope / 64;

    // Quantize c_kv to Q8_0_G32 identically to launch_mla_rope_kv_write.
    let mut c_kv_deq = vec![0.0f32; seq_len * kv_lora];
    for t in 0..seq_len {
        for g in 0..(kv_lora / 32) {
            let slice = &c_kv_all[t * kv_lora + g * 32..t * kv_lora + (g + 1) * 32];
            let amax = slice.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let sc_h = f32_to_f16_bits(if amax > 1e-12 { amax / 127.0 } else { 0.0 });
            let sc = f16_bits_to_f32(sc_h);
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            for j in 0..32 {
                let q = ((slice[j] * inv).round_ties_even() as i32).clamp(-127, 127);
                c_kv_deq[t * kv_lora + g * 32 + j] = (q as f32) * sc;
            }
        }
    }

    let mut naive_out = vec![0.0f32; n_heads * d_v];
    let mut absorb_out = vec![0.0f32; n_heads * d_v];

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
            let mut dot = 0.0f32;
            for d in 0..d_nope {
                let w_row = &w_kv_b[(h_row_base + d) * kv_lora..(h_row_base + d + 1) * kv_lora];
                let k_d: f32 = w_row.iter().zip(ck).map(|(w, c)| w * c).sum();
                dot += qn[d] * k_d;
            }
            for d in 0..d_rope {
                dot += qp[d] * kp[d];
            }
            scores_ref[t] = dot * scale;
            for vd in 0..d_v {
                let w_row = &w_kv_b[(h_row_base + d_nope + vd) * kv_lora
                    ..(h_row_base + d_nope + vd + 1) * kv_lora];
                v_expanded[t * d_v + vd] = w_row.iter().zip(ck).map(|(w, c)| w * c).sum();
            }
        }
        let max_r = scores_ref.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps_r: Vec<f32> = scores_ref.iter().map(|&s| (s - max_r).exp()).collect();
        let sum_r: f32 = exps_r.iter().sum();
        for t in 0..seq_len {
            let p = exps_r[t] / sum_r;
            for vd in 0..d_v {
                naive_out[h * d_v + vd] += p * v_expanded[t * d_v + vd];
            }
        }

        // 2. Absorbed path: q_abs = W_uk_T(Q8_0_G64) @ q_nope -> scores -> o_latent -> W_uv(Q8_G128) @ o_latent.
        let mut q_abs = vec![0.0f32; kv_lora];
        let q8_base = h * kv_lora * d_nope;
        let sc_base = h * kv_lora * num_g;
        for r in 0..kv_lora {
            let mut acc = 0.0f32;
            for g in 0..num_g {
                let sc = f16_bits_to_f32(w_uk_t_sc[sc_base + r * num_g + g]);
                let mut gacc = 0.0f32;
                for j in 0..64 {
                    gacc +=
                        f32::from(w_uk_t_q8[q8_base + r * d_nope + g * 64 + j]) * qn[g * 64 + j];
                }
                acc += gacc * sc;
            }
            q_abs[r] = acc;
        }
        let mut scores_abs = vec![0.0f32; seq_len];
        for t in 0..seq_len {
            let ck = &c_kv_deq[t * kv_lora..(t + 1) * kv_lora];
            let kp = &k_pe_all[t * d_rope..(t + 1) * d_rope];
            let mut dot: f32 = q_abs.iter().zip(ck).map(|(a, b)| a * b).sum();
            dot += qp.iter().zip(kp).map(|(a, b)| a * b).sum::<f32>();
            scores_abs[t] = dot * scale;
        }
        let max_a = scores_abs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps_a: Vec<f32> = scores_abs.iter().map(|&s| (s - max_a).exp()).collect();
        let sum_a: f32 = exps_a.iter().sum();
        let mut o_lat = vec![0.0f32; kv_lora];
        for t in 0..seq_len {
            let p = exps_a[t] / sum_a;
            let ck = &c_kv_deq[t * kv_lora..(t + 1) * kv_lora];
            for r in 0..kv_lora {
                o_lat[r] += p * ck[r];
            }
        }
        let w_uv = dequant_w_uv_from_q8_kv_b(kv_b_qw, kv_b_sc, h, d_nope, d_v, kv_lora);
        for vd in 0..d_v {
            absorb_out[h * d_v + vd] = w_uv[vd * kv_lora..(vd + 1) * kv_lora]
                .iter()
                .zip(&o_lat)
                .map(|(w, v)| w * v)
                .sum();
        }
    }

    let max_abs = naive_out
        .iter()
        .zip(&absorb_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let dot: f32 = naive_out.iter().zip(&absorb_out).map(|(a, b)| a * b).sum();
    let na = naive_out.iter().map(|v| v * v).sum::<f32>().sqrt();
    let nb = absorb_out.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos = dot / (na * nb).max(1e-12);
    (max_abs, cos)
}

fn apply_rope_ref(x: &[f32], cos_half: &[f32], sin_half: &[f32], interleave: bool) -> Vec<f32> {
    let half = x.len() / 2;
    let mut out = vec![0.0f32; x.len()];
    if interleave {
        for i in 0..half {
            let x0 = x[2 * i];
            let x1 = x[2 * i + 1];
            out[2 * i] = x0 * cos_half[i] - x1 * sin_half[i];
            out[2 * i + 1] = x0 * sin_half[i] + x1 * cos_half[i];
        }
    } else {
        for i in 0..half {
            let x0 = x[i];
            let x1 = x[i + half];
            out[i] = x0 * cos_half[i] - x1 * sin_half[i];
            out[i + half] = x0 * sin_half[i] + x1 * cos_half[i];
        }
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
    let n = logits.len();
    let scores: Vec<f32> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
    let mut choice: Vec<f32> = scores.iter().zip(e_bias).map(|(s, b)| s + b).collect();

    if n_group > 1 && topk_group < n_group {
        let gsz = n / n_group;
        let mut g_scores = vec![0.0f32; n_group];
        for g in 0..n_group {
            let mut m1 = f32::NEG_INFINITY;
            let mut m2 = f32::NEG_INFINITY;
            for j in 0..gsz {
                let v = choice[g * gsz + j];
                if v > m1 {
                    m2 = m1;
                    m1 = v;
                } else if v > m2 {
                    m2 = v;
                }
            }
            g_scores[g] = m1 + m2;
        }
        let mut g_keep = vec![false; n_group];
        for _ in 0..topk_group {
            let mut best = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for g in 0..n_group {
                if !g_keep[g] && g_scores[g] > best_v {
                    best_v = g_scores[g];
                    best = g;
                }
            }
            g_keep[best] = true;
        }
        for g in 0..n_group {
            if !g_keep[g] {
                for j in 0..gsz {
                    choice[g * gsz + j] = f32::NEG_INFINITY;
                }
            }
        }
    }

    let mut out_ids = Vec::with_capacity(top_k);
    let mut out_wts = Vec::with_capacity(top_k);
    for _ in 0..top_k {
        let mut best_e = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (e, &v) in choice.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_e = e;
            }
        }
        out_ids.push(best_e as i32);
        out_wts.push(scores[best_e]);
        choice[best_e] = f32::NEG_INFINITY;
    }

    if norm_topk_prob {
        let sum: f32 = out_wts.iter().sum::<f32>() + 1e-20;
        for w in &mut out_wts {
            *w = (*w / sum) * routed_scaling_factor;
        }
    } else {
        for w in &mut out_wts {
            *w *= routed_scaling_factor;
        }
    }
    (out_ids, out_wts)
}

#[test]
fn detect_and_inspect_glm4_moe_lite_and_deepseek_v3_manifests() {
    let glm_cfg: serde_json::Value = serde_json::json!({
        "model_type": "glm4_moe_lite",
        "num_hidden_layers": 47,
        "hidden_size": 2048,
        "intermediate_size": 10240,
        "num_attention_heads": 20,
        "num_key_value_heads": 20,
        "vocab_size": 154880,
        "max_position_embeddings": 202752,
        "rms_norm_eps": 1e-5,
        "q_lora_rank": 768,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "n_routed_experts": 64,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 1536,
        "n_shared_experts": 1,
        "first_k_dense_replace": 1,
        "n_group": 1,
        "topk_group": 1,
        "routed_scaling_factor": 1.8,
        "norm_topk_prob": true,
        "rope_parameters": {
            "rope_theta": 1000000.0,
            "rope_interleave": true
        }
    });
    assert_eq!(detect_model_family(&glm_cfg).unwrap(), ModelFamily::MlaMoe);

    let dsv3_cfg: serde_json::Value = serde_json::json!({
        "model_type": "deepseek_v3",
        "num_hidden_layers": 61,
        "hidden_size": 7168,
        "intermediate_size": 18432,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "vocab_size": 129280,
        "max_position_embeddings": 163840,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "first_k_dense_replace": 3,
        "n_group": 8,
        "topk_group": 4,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": true,
        "rope_scaling": {
            "type": "yarn",
            "factor": 40.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0
        }
    });
    assert_eq!(detect_model_family(&dsv3_cfg).unwrap(), ModelFamily::MlaMoe);

    let dir = TempDir::new().expect("tempdir");
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&glm_cfg).unwrap(),
    )
    .expect("write glm config");
    write_st(
        &dir.path().join("model.safetensors"),
        &[(
            "model.layers.0.input_layernorm.weight",
            "BF16",
            vec![2048],
            f32_to_bf16_bytes(&vec![1.0f32; 2048]),
        )],
    );
    let manifest = inspect_hf_dir(dir.path()).expect("inspect glm4_moe_lite");
    assert_eq!(manifest.family, ModelFamily::MlaMoe);
    assert_eq!(manifest.config.q_lora_rank, 768);
    assert_eq!(manifest.config.kv_lora_rank, 512);
    assert_eq!(manifest.config.qk_nope_head_dim, 192);
    assert_eq!(manifest.config.v_head_dim, 256);
    assert_eq!(manifest.config.first_k_dense_replace, 1);
    assert!(manifest.config.rope_interleave);
    assert!((manifest.config.routed_scaling_factor - 1.8).abs() < 1e-6);
    assert_eq!(manifest.lm_head_dtype, TensorDType::Q8_0);

    let dir2 = TempDir::new().expect("tempdir2");
    fs::write(
        dir2.path().join("config.json"),
        serde_json::to_string_pretty(&dsv3_cfg).unwrap(),
    )
    .expect("write dsv3 config");
    write_st(
        &dir2.path().join("model.safetensors"),
        &[(
            "model.layers.0.input_layernorm.weight",
            "BF16",
            vec![7168],
            f32_to_bf16_bytes(&vec![1.0f32; 7168]),
        )],
    );
    let m2 = inspect_hf_dir(dir2.path()).expect("inspect deepseek_v3");
    assert_eq!(m2.family, ModelFamily::MlaMoe);
    assert_eq!(m2.config.first_k_dense_replace, 3);
    assert_eq!(m2.config.n_group, 8);
    assert_eq!(m2.config.topk_group, 4);
    assert!((m2.config.mscale_all_dim - 1.0).abs() < 1e-6);
    assert!(m2.config.rope_yarn.is_some());
}

#[test]
fn mla_kv_b_proj_split_and_absorbed_attention_matches_expanded_reference() {
    let n_heads = 2usize;
    let d_nope = 192usize;
    let d_v = 256usize;
    let kv_lora = 512usize;
    let d_rope = 64usize;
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

    let (qw, sc) = match &packed.kv_b {
        PackedLinear::Q8 { qw, sc, .. } => (qw.as_slice(), sc.as_slice()),
        other => panic!("expected PackedLinear::Q8, got {other:?}"),
    };
    let (max_abs, cos) = eval_mla_absorbed_vs_expanded(
        &w_kv_b,
        &packed.w_uk_t_q8,
        &packed.w_uk_t_sc,
        qw,
        sc,
        n_heads,
        d_nope,
        d_v,
        kv_lora,
        d_rope,
        8,
    );
    assert!(cos > 0.9995, "absorbed vs expanded cosine {cos} too low");
    assert!(
        max_abs < 2e-2,
        "absorbed vs expanded max_abs {max_abs} exceeded tolerance"
    );

    // Direct shape validation on pack_w_uk_t_q8_g64.
    let bad = pack_w_uk_t_q8_g64(&w_kv_b[..16], n_heads, d_nope, d_v, kv_lora);
    assert!(bad.is_err());
}

#[test]
fn mla_rope_interleave_vs_half_split_parity() {
    let (cos_b, sin_b) = build_rope_cos_sin_f16(16, 64, 1_000_000.0, None);
    let pos = 5usize;
    let cos_u16: &[u16] = bytemuck::cast_slice(&cos_b);
    let sin_u16: &[u16] = bytemuck::cast_slice(&sin_b);
    let cos_half: Vec<f32> = cos_u16[pos * 32..(pos + 1) * 32]
        .iter()
        .map(|&h| f16_bits_to_f32(h))
        .collect();
    let sin_half: Vec<f32> = sin_u16[pos * 32..(pos + 1) * 32]
        .iter()
        .map(|&h| f16_bits_to_f32(h))
        .collect();

    let x = make_deterministic_vec(64, 31, 1.0);
    let y_inter = apply_rope_ref(&x, &cos_half, &sin_half, true);
    let y_half = apply_rope_ref(&x, &cos_half, &sin_half, false);

    // Check pair 0: interleaved rotates (x[0], x[1]), half-split rotates (x[0], x[32]).
    let exp_inter_0 = x[0] * cos_half[0] - x[1] * sin_half[0];
    let exp_inter_1 = x[0] * sin_half[0] + x[1] * cos_half[0];
    assert!((y_inter[0] - exp_inter_0).abs() < 1e-6);
    assert!((y_inter[1] - exp_inter_1).abs() < 1e-6);

    let exp_half_0 = x[0] * cos_half[0] - x[32] * sin_half[0];
    let exp_half_32 = x[0] * sin_half[0] + x[32] * cos_half[0];
    assert!((y_half[0] - exp_half_0).abs() < 1e-6);
    assert!((y_half[32] - exp_half_32).abs() < 1e-6);

    // Norm preservation for orthogonal 2D rotation in both layouts.
    let norm_x: f32 = x.iter().map(|v| v * v).sum();
    let norm_i: f32 = y_inter.iter().map(|v| v * v).sum();
    let norm_h: f32 = y_half.iter().map(|v| v * v).sum();
    assert!((norm_x - norm_i).abs() < 1e-2);
    assert!((norm_x - norm_h).abs() < 1e-2);
    assert!((y_inter[0] - y_half[0]).abs() > 1e-3);
}

#[test]
fn mla_noaux_tc_router_glm_and_deepseek_group_masking() {
    // 1. GLM-4.7-Flash (n_group=1, topk_group=1, top_k=4, routed_scaling_factor=1.8).
    // Bias promotes expert 7 into top-4, but its weight MUST come from unbiased sigmoid(logits[7]).
    let logits_glm = [0.2f32, -0.5, 1.5, 0.8, -1.2, 0.4, 2.0, -0.1];
    let bias_glm = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0];
    let (ids_g, wts_g) = router_noaux_tc_ref(&logits_glm, &bias_glm, 1, 1, 4, true, 1.8);
    assert_eq!(ids_g, vec![7, 6, 2, 3]);
    let w_sum_g: f32 = wts_g.iter().sum();
    assert!((w_sum_g - 1.8).abs() < 1e-5);
    // Unbiased sigmoid(logits[7]) < sigmoid(logits[6]) even though expert 7 ranked #1 via bias!
    assert!(wts_g[0] < wts_g[1]);

    // 2. DeepSeek-V3 style (n_group=4, topk_group=2, group_size=2, top_k=3, routed_scaling_factor=2.5).
    // Group 0: [3.0, -5.0] -> top2 sum ~ 0.959; Group 1: [1.0, 1.0] -> top2 sum ~ 1.462
    // Group 2: [0.8, 0.8] -> top2 sum ~ 1.380; Group 3: [-2.0, -2.0] -> top2 sum ~ 0.238
    // Top-2 groups are Group 1 (experts 2,3) and Group 2 (experts 4,5) -> expert 0 (logit 3.0) is MASKED OUT!
    let logits_ds = [3.0f32, -5.0, 1.0, 1.0, 0.8, 0.8, -2.0, -2.0];
    let bias_ds = [0.0f32; 8];
    let (ids_d, wts_d) = router_noaux_tc_ref(&logits_ds, &bias_ds, 4, 2, 3, true, 2.5);
    assert_eq!(ids_d, vec![2, 3, 4]);
    let w_sum_d: f32 = wts_d.iter().sum();
    assert!((w_sum_d - 2.5).abs() < 1e-5);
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

    let glm_think_prompt = apply_chat_template(&msgs, ChatTemplateStyle::Glm4, true);
    assert!(glm_think_prompt.ends_with("<|assistant|><think>"));

    let msgs_with_tool = vec![
        ChatMessage::new("user", "Check Tokyo weather."),
        ChatMessage::new(
            "assistant",
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>",
        ),
        ChatMessage::new("tool", "{\"temp_c\": 18}"),
    ];
    let glm_tool_prompt = apply_chat_template(&msgs_with_tool, ChatTemplateStyle::Glm4, false);
    assert!(
        glm_tool_prompt.contains("<|observation|><tool_response>{\"temp_c\": 18}</tool_response>")
    );

    let ds_prompt = apply_chat_template(&msgs, ChatTemplateStyle::DeepSeekV3, true);
    assert!(ds_prompt.starts_with("<｜begin▁of▁sentence｜>Be brief."));
    assert!(ds_prompt.contains("<｜User｜>Check Tokyo weather."));
    assert!(ds_prompt.ends_with("<｜Assistant｜><think>\n"));

    let mut raw_glm_tool =
        "Let me check.\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>".to_owned();
    let calls = extract_tool_calls(&mut raw_glm_tool);
    assert_eq!(raw_glm_tool, "Let me check.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    let parsed_args: serde_json::Value =
        serde_json::from_str(&calls[0].arguments).expect("valid JSON args");
    assert_eq!(parsed_args["city"], "Tokyo");
    assert_eq!(parsed_args["days"], 3);

    let mut parser = ChatStreamParser::new(ChatTemplateStyle::Glm4, false, true);
    let out1 = parser.push("<think>Checking</think>");
    let out2 = parser.push(
        "Let me check.\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>",
    );
    let out3 = parser.flush();
    let reasoning = format!("{}{}{}", out1.reasoning, out2.reasoning, out3.reasoning);
    assert!(reasoning.contains("Checking"));
    let total_calls = out1.tool_calls.len() + out2.tool_calls.len() + out3.tool_calls.len();
    assert_eq!(total_calls, 1);
    let first_call = out2
        .tool_calls
        .first()
        .or_else(|| out3.tool_calls.first())
        .expect("stream tool call");
    assert_eq!(first_call.name, "get_weather");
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
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1},
            "merges": []
        }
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
