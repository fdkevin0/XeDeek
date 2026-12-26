//! Flash-Next per-op GPU hardware timestamp profiling wrapper (`--profile-ops`).

use std::time::Instant;

use crate::flash_next::decode::{forward_single_token, SingleTokenDecodeOpts};
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, LoadedModel, TokenMixerDeviceWeights,
};
use crate::flash_next::prefill::prefill_tokens;
use crate::flash_next::runtime_ops::reset_states;
use crate::linear_dispatch::LinearWeight;
use crate::telemetry::op_profiler::{
    record_sample, run_op_profile_loop, OpClass, OpProfileReport, NUM_OP_CLASSES,
};
use crate::EngineError;

#[inline]
fn sbytes(slices: &[DevSlice]) -> u64 {
    slices
        .iter()
        .map(|s| u64::from(!s.is_null()) * s.alloc_bytes() as u64)
        .sum()
}

#[inline]
fn lw_bytes(lw: &LinearWeight) -> u64 {
    sbytes(&[lw.w, lw.s])
}

#[inline]
fn add_dhc(dhc: &DynamicHcDeviceWeights, b: &mut [u64; NUM_OP_CLASSES]) {
    if dhc.active {
        b[OpClass::DhcDown as usize] += sbytes(&[dhc.hc_norm, dhc.inject_w]) + lw_bytes(&dhc.down);
        b[OpClass::DhcUp as usize] += lw_bytes(&dhc.up);
    }
}

/// Computes exact per-token VRAM bytes read/written for each [`OpClass`] from loaded model geometry.
#[must_use]
pub fn compute_op_bytes_per_tok(model: &LoadedModel, pos: usize) -> [u64; NUM_OP_CLASSES] {
    use OpClass::{
        GdnAbConv, GdnOut, GdnQkvZ, GdnRecurrent, HcInject, LmHeadArgmax, MoeRouterPack, MoeW3Gu,
        MoeW4Dn, PleEmbed, QsaAll, SharedExpert,
    };
    let mut b = [0u64; NUM_OP_CLASSES];
    let (h, tk) = (
        u64::from(model.config.hidden_size),
        u64::from(model.config.num_experts_per_tok),
    );
    let (gu_b, dn_b) = (
        model.expert_lens.gu_bytes() as u64,
        model.expert_lens.dn_bytes() as u64,
    );

    for dl in model.layers.iter() {
        add_dhc(&dl.attn_hc.dhc, &mut b);
        add_dhc(&dl.mlp_hc.dhc, &mut b);
        let sh = dl.shared_expert();
        b[HcInject as usize] += (18 + 2 * u64::from(sh.is_some())) * h;
        match &dl.mixer {
            TokenMixerDeviceWeights::Gdn(gdn) => {
                b[GdnQkvZ as usize] += lw_bytes(&gdn.qkv);
                b[GdnAbConv as usize] += sbytes(&[gdn.a_w, gdn.b_w, gdn.conv_w]);
                b[GdnRecurrent as usize] += sbytes(&[gdn.a_log, gdn.dt_bias, gdn.norm_w]);
                b[GdnOut as usize] += lw_bytes(&gdn.out);
            }
            TokenMixerDeviceWeights::Qsa(qsa) => {
                b[QsaAll as usize] += sbytes(&[qsa.qkv_w, qsa.qkv_s, qsa.q_norm, qsa.k_norm])
                    + lw_bytes(&qsa.o_proj)
                    + u64::from(!qsa.gate_concat) * sbytes(&[qsa.gate_w, qsa.gate_s])
                    + u64::from(!qsa.idx_concat) * sbytes(&[qsa.idx_qk_w, qsa.idx_qk_s]);
            }
        }
        let sh_gate = sh.map_or(DevSlice::null(), |s| s.gate_w);
        b[MoeRouterPack as usize] += sbytes(&[dl.router_w, dl.router_bias, sh_gate]);
        b[MoeW3Gu as usize] += tk * gu_b;
        b[MoeW4Dn as usize] += tk * dn_b;
        if let Some(sh) = sh {
            b[SharedExpert as usize] += sbytes(&[sh.gu_w, sh.gu_s]) + lw_bytes(&sh.dn);
        }
    }

    b[GdnAbConv as usize] += 2 * sbytes(&[model.slots[0].gdn_conv_all]);
    b[GdnRecurrent as usize] += 2 * sbytes(&[model.slots[0].gdn_rec_all]);
    add_dhc(&model.final_dhc, &mut b);
    b[QsaAll as usize] +=
        ((pos + 1).min(model.step_bytes.qsa_budget) as u64) * model.step_bytes.kv_bytes_per_tok;
    if let Some(rp) = model.ple.as_deref() {
        b[PleEmbed as usize] += lw_bytes(&rp.key_proj)
            + lw_bytes(&rp.val_proj)
            + sbytes(&[rp.norm_key_w, rp.norm_query_w, rp.norm_conv_w, rp.conv_w]);
    }
    b[LmHeadArgmax as usize] +=
        lw_bytes(&model.lm_head) + 4 * u64::from(model.config.active_lm_head_vocab);
    b
}

fn prep_profile_prompt(
    model: &mut LoadedModel,
    prompt_ids: &[i32],
    caller: &str,
) -> Result<(i32, usize), EngineError> {
    if prompt_ids.is_empty() {
        return Err(EngineError::Runtime(format!(
            "{caller} requires non-empty prompt_ids"
        )));
    }
    reset_states(model)?;
    Ok((
        prefill_tokens(model, prompt_ids, 0, true, false)?.0,
        prompt_ids.len(),
    ))
}

/// Executes a calibrated per-op GPU hardware timestamp profile over `measure_steps` warm `M=1`
/// decode steps after prefilling `prompt_ids` and running `warmup_steps` unmeasured decode steps.
pub fn profile_decode_ops(
    model: &mut LoadedModel,
    prompt_ids: &[i32],
    warmup_steps: usize,
    measure_steps: usize,
    measured_d2d_bw_gb_s: f64,
) -> Result<OpProfileReport, EngineError> {
    let (s, mut state) = (
        measure_steps.max(1),
        prep_profile_prompt(model, prompt_ids, "profile_decode_ops")?,
    );
    run_op_profile_loop(
        model,
        &mut state,
        [warmup_steps, s, prompt_ids.len()],
        measured_d2d_bw_gb_s,
        |m| &mut m.runtime,
        |m, &(_, pos)| compute_op_bytes_per_tok(m, pos + s / 2),
        |m, (tok, pos), out| {
            let t0 = Instant::now();
            let (next, _) =
                forward_single_token(m, *tok, *pos, SingleTokenDecodeOpts::decode_no_eplb(false))?;
            record_sample(&mut m.runtime, t0, out)?;
            (*tok, *pos) = (next, *pos + 1);
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next::verify::target_verify::{commit_verify, verify_batch_argmax};
    use crate::flash_next::verify::verify_ws::VerifyWorkspace;

    fn profile_verify_m2_ops(
        model: &mut LoadedModel,
        vws: &mut VerifyWorkspace,
        prompt_ids: &[i32],
        warmup_steps: usize,
        measure_steps: usize,
        measured_d2d_bw_gb_s: f64,
    ) -> Result<OpProfileReport, EngineError> {
        let s = measure_steps.max(1);
        if !prompt_ids.is_empty() {
            vws.ensure_allocated(model)?;
        }
        let (mut state, mut draft, mut ids) = (
            prep_profile_prompt(model, prompt_ids, "profile_verify_m2_ops")?,
            None,
            [0i32; 2],
        );
        run_op_profile_loop(
            model,
            &mut state,
            [warmup_steps, s, prompt_ids.len()],
            measured_d2d_bw_gb_s,
            |m| &mut m.runtime,
            |m, &(_, pos)| compute_op_bytes_per_tok(m, pos + s),
            |m, (tok, pos), out| {
                let measured = out.is_some();
                let t0 = Instant::now();
                verify_batch_argmax(m, vws, &[*tok, draft.unwrap_or(*tok)], *pos, &mut ids)?;
                record_sample(&mut m.runtime, t0, out)?;
                commit_verify(m, vws, 2)?;
                if measured {
                    m.runtime.compute()?.synchronize()?;
                }
                (*tok, draft, *pos) = (ids[1], Some(ids[0]), *pos + 2);
                Ok(())
            },
        )
    }

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn profile_m1_vs_m2_op_classes() {
        use crate::flash_next::loader::load_flash_next_model;
        use crate::flash_next::model_types::FlashNextLoadOptions;
        use std::path::PathBuf;

        const PROMPT: [i32; 73] = [
            248045, 8678, 198, 2523, 513, 264, 22825, 34780, 2781, 261, 13, 6712, 678, 2923, 13909,
            28253, 31626, 4613, 220, 248068, 1076, 248069, 9212, 11, 1179, 2873, 25835, 279, 1534,
            7308, 1238, 220, 248069, 13, 248046, 198, 248045, 846, 198, 44712, 318, 18, 22, 348,
            220, 17, 24, 8, 471, 220, 16, 16, 23, 13, 6712, 678, 944, 303, 220, 248068, 1076,
            248069, 321, 2468, 279, 1534, 7308, 13, 248046, 198, 248045, 74455, 198,
        ];
        let dir = std::env::var_os("XEDEEK_TEST_MODEL_DIR")
            .map_or_else(|| PathBuf::from("models"), PathBuf::from);
        let opts = FlashNextLoadOptions {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 16384,
            vram_extra_reserve_bytes: 460 * 1024 * 1024,
            max_batch_size: 1,
            ..FlashNextLoadOptions::default()
        };
        let mut model = load_flash_next_model(dir.join("qwen4-35b-a3b"), &opts).expect("load");
        let m1 = profile_decode_ops(&mut model, &PROMPT, 8, 16, 434.0).expect("profile m1");
        let mut vws = VerifyWorkspace::new();
        let m2 = profile_verify_m2_ops(&mut model, &mut vws, &PROMPT, 8, 16, 434.0).expect("m2");

        reset_states(&mut model).expect("reset");
        let (mut cur, _) = prefill_tokens(&mut model, &PROMPT, 0, true, false).expect("prefill");
        let (mut pos, mut draft, mut ids) = (PROMPT.len(), cur, [0i32; 2]);
        let mut step_m2 = |n: usize| {
            for _ in 0..n {
                verify_batch_argmax(&mut model, &mut vws, &[cur, draft], pos, &mut ids)
                    .expect("m2");
                commit_verify(&mut model, &mut vws, 2).expect("commit");
                (cur, draft, pos) = (ids[1], ids[0], pos + 2);
            }
        };
        step_m2(8);
        let t0 = Instant::now();
        step_m2(16);
        let unprof_ms = (t0.elapsed().as_secs_f64() * 1000.0) / 16.0;
        eprintln!(
            "\nUnprofiled T_verify(M=2)+commit={unprof_ms:.3}ms | M1={:.3}ms vs M2={:.3}ms",
            m1.mean_step_wall_ms, m2.mean_step_wall_ms
        );
    }
}
