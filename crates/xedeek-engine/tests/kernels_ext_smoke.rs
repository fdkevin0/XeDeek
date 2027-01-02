//! Engine-unique live compiled-graph replay smoke test (`ModelPlan` + `CompiledProgram` +
//! `StateLayout` + `CommandListGraph` replay parity on Intel Arc A770).

#[path = "../../xedeek-gpu/tests/a770_live_zebin/harness.rs"]
mod harness;

use harness::{f16_vec, f32_vec, pod, quantize_pack_q8_g128, GpuTestCtx};
use xedeek_core::arch::{EngineRoute, ModelPlan};
use xedeek_core::rope::build_rope_cos_sin_f16;
use xedeek_core::{ModelConfig, ModelFamily};
use xedeek_engine::compiled::{CompiledProgram, FusedOp, LowerConfig, WsSlot};
use xedeek_engine::state::StateLayout;
use xedeek_gpu::{
    AttnKernels, CommandListGraph, CommandQueue, ComputeSink, DeviceBuffer, GqaFlashDecodeParams,
    KvQuantMode, MiscKernels, PinnedHostBuffer, QkvBiasRopeKvwrite64Params, TypedQ8LinearArgs,
    TypedResidual, W4a16Kernels,
};

struct GraphSmokeBufs {
    in_ab: [DeviceBuffer; 2],
    act: [DeviceBuffer; 6], // res, norm, qkv, q_rot, attn_out, mlp_out
    w: [DeviceBuffer; 8],   // norm_w, qkv_qw, qkv_sc, o_qw, o_sc, sinks, rope_cos, rope_sin
    pt: DeviceBuffer,
    kv: [DeviceBuffer; 4], // k_pages, k_scales, v_pages, v_scales
    h_stage: PinnedHostBuffer,
}

fn upload_dev_bytes(
    ctx: &xedeek_gpu::L0Context,
    list: &mut xedeek_gpu::ImmediateList,
    bytes: &[u8],
) -> DeviceBuffer {
    let mut d = DeviceBuffer::alloc_aligned(ctx, bytes.len().max(64)).unwrap();
    let mut h = PinnedHostBuffer::alloc_aligned(ctx, bytes.len().max(64)).unwrap();
    h.write_bytes(bytes).unwrap();
    list.copy_h2d(&mut d, &h, bytes.len(), None, &[]).unwrap();
    list.synchronize().unwrap();
    d
}

fn build_graph_smoke_program() -> (ModelConfig, ModelPlan, CompiledProgram) {
    let mut cfg = ModelConfig {
        family: ModelFamily::GptOssMoe,
        num_hidden_layers: 24,
        hidden_size: 256,
        intermediate_size: 256,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        vocab_size: 1024,
        active_lm_head_vocab: 1024,
        max_position_embeddings: 128,
        rms_norm_eps: 1e-5,
        ..Default::default()
    };
    (
        cfg.mixer.swa_window_size,
        cfg.mixer.global_attn_stride,
        cfg.mixer.attn_sinks,
    ) = (64, 2, true);
    (
        cfg.moe.num_experts,
        cfg.moe.num_experts_per_tok,
        cfg.moe.moe_intermediate_size,
        cfg.moe.swiglu_limit,
    ) = (8, 2, 256, 7.0);
    let plan = ModelPlan::from_config(&cfg).unwrap();
    assert_eq!(plan.route(), EngineRoute::Compiled);
    let program = CompiledProgram::compile(
        &plan,
        &LowerConfig {
            pad_k: 256,
            swa_ring_cap: 64,
            kv_quant: KvQuantMode::Q8_0,
            use_gpt_oss_swiglu: true,
        },
    )
    .unwrap();
    (cfg, plan, program)
}

fn alloc_graph_smoke_bufs(g: &mut GpuTestCtx, cfg: &ModelConfig) -> GraphSmokeBufs {
    let (ctx, list) = (&g.ctx, g.rt.compute().unwrap());
    let (qkv_qw, qkv_sc) = quantize_pack_q8_g128(&f32_vec(512 * 256, 101, 0.05, 0.0), 512, 256);
    let (o_qw, o_sc) = quantize_pack_q8_g128(&f32_vec(256 * 256, 202, 0.05, 0.0), 256, 256);
    let (rc, rs) = build_rope_cos_sin_f16(128, 64, cfg.rope_theta, None);
    let alloc = |n| DeviceBuffer::alloc_aligned(ctx, n).unwrap();
    let up = |l: &mut _, b: &[u8]| upload_dev_bytes(ctx, l, b);
    let mut kv = [
        alloc(128 * 128),
        alloc(128 * 4),
        alloc(128 * 128),
        alloc(128 * 4),
    ];
    for buf in &mut kv {
        list.fill_zero(buf, None, &[]).unwrap();
    }
    list.synchronize().unwrap();
    GraphSmokeBufs {
        in_ab: [
            up(list, bytemuck::cast_slice(&f16_vec(256, 11, 0.25))),
            up(list, bytemuck::cast_slice(&f16_vec(256, 29, 0.35))),
        ],
        act: [
            alloc(512),
            alloc(512),
            alloc(1024),
            alloc(512),
            alloc(512),
            alloc(512),
        ],
        w: [
            up(list, bytemuck::cast_slice(&[1.0f32; 256])),
            up(list, bytemuck::cast_slice(&qkv_qw)),
            up(list, bytemuck::cast_slice(&qkv_sc)),
            up(list, bytemuck::cast_slice(&o_qw)),
            up(list, bytemuck::cast_slice(&o_sc)),
            up(list, bytemuck::cast_slice(&[0.0f32; 4])),
            up(list, bytemuck::cast_slice(&rc)),
            up(list, bytemuck::cast_slice(&rs)),
        ],
        pt: up(list, bytemuck::cast_slice(&[0i32, 1])),
        kv,
        h_stage: PinnedHostBuffer::alloc_aligned(ctx, 512).unwrap(),
    }
}

fn emit_q8_lin<S: ComputeSink + ?Sized>(
    w4: W4a16Kernels<'_>,
    sink: &mut S,
    x: &DeviceBuffer,
    qw: &DeviceBuffer,
    sc: &DeviceBuffer,
    out: &mut DeviceBuffer,
    n: i32,
) {
    w4.q8_g128_linear_f16(
        sink,
        TypedQ8LinearArgs {
            x: x.as_typed_ref().unwrap(),
            qweight: qw.as_typed_ref().unwrap(),
            scales: sc.as_typed_ref().unwrap(),
            out: out.as_typed_mut().unwrap(),
            bias: None,
            residual: TypedResidual::None,
            m: 1,
            out_features: n,
            in_features: 256,
        },
        None,
        &[],
    )
    .unwrap();
}

fn emit_compiled_decode_step<S: ComputeSink + ?Sized>(
    catalog: &xedeek_gpu::KernelCatalog,
    ops: &[FusedOp],
    b: &mut GraphSmokeBufs,
    use_b: bool,
    pos: i32,
    sink: &mut S,
) {
    let (misc, w4, gqa) = (
        MiscKernels::new(catalog),
        W4a16Kernels::new(catalog),
        AttnKernels::new(catalog),
    );
    let mut first_norm = true;
    for &op in ops {
        match op {
            FusedOp::RmsNorm { dst, .. } => {
                let (x_src, y_dst) = if std::mem::take(&mut first_norm) {
                    (
                        &b.in_ab[usize::from(use_b)],
                        if dst == WsSlot::Norm {
                            &mut b.act[1]
                        } else {
                            &mut b.act[5]
                        },
                    )
                } else {
                    let (lo, hi) = b.act.split_at_mut(1);
                    (
                        &lo[0],
                        if dst == WsSlot::Norm {
                            &mut hi[0]
                        } else {
                            &mut hi[4]
                        },
                    )
                };
                misc.rmsnorm(
                    sink,
                    x_src.as_typed_ref::<u16>().unwrap(),
                    b.w[0].as_typed_ref().unwrap(),
                    y_dst.as_typed_mut::<u16>().unwrap(),
                    1,
                    256,
                    1e-5,
                    None,
                    &[],
                )
                .unwrap();
            }
            FusedOp::FusedQkvRopeKvWrite { swa_ring_cap, .. } => {
                let (lo, hi) = b.act.split_at_mut(2);
                emit_q8_lin(w4, sink, &lo[1], &b.w[1], &b.w[2], &mut hi[0], 512);
                let p = pod!(QkvBiasRopeKvwrite64Params; qkv = b.act[2].device_addr(), rope_cos = b.w[6].device_addr(), rope_sin = b.w[7].device_addr(), q_out = b.act[3].device_addr(), k_pages = b.kv[0].device_addr(), k_scales = b.kv[1].device_addr(), v_pages = b.kv[2].device_addr(), v_scales = b.kv[3].device_addr(), page_table = b.pt.device_addr(), pos_start = pos, n_heads = 4, n_kv = 2, swa_ring_cap = swa_ring_cap);
                gqa.qkv_bias_rope_kvwrite_64(sink, &p, 1, None, &[])
                    .unwrap();
            }
            FusedOp::GqaAttention {
                swa_window,
                swa_ring_cap,
                ..
            } => {
                let p = pod!(GqaFlashDecodeParams; q_rot = b.act[3].device_addr(), k_pages = b.kv[0].device_addr(), k_scales = b.kv[1].device_addr(), v_pages = b.kv[2].device_addr(), v_scales = b.kv[3].device_addr(), page_table = b.pt.device_addr(), sinks = b.w[5].device_addr(), attn_out = b.act[4].device_addr(), m = 1, pos_start_imm = pos, n_heads = 4, n_kv_heads = 2, q_dim = 4 * 64, swa_window = swa_window, swa_ring_cap = swa_ring_cap);
                gqa.gqa_flash_decoding(sink, &p, KvQuantMode::Q8_0, None, &[])
                    .unwrap();
            }
            FusedOp::OProjAddResidual { .. } | FusedOp::MoeBlock { .. } => {
                let src_idx = if matches!(op, FusedOp::OProjAddResidual { .. }) {
                    4
                } else {
                    1
                };
                let (lo, hi) = b.act.split_at_mut(5);
                emit_q8_lin(w4, sink, &lo[src_idx], &b.w[3], &b.w[4], &mut hi[0], 256);
                misc.residual_add_f16_inplace(
                    sink,
                    lo[0].as_typed_mut().unwrap(),
                    hi[0].as_typed_ref().unwrap(),
                    1,
                    256,
                    None,
                    &[],
                )
                .unwrap();
            }
            FusedOp::FusedFinalNormLmHead { .. } => {
                let (lo, hi) = b.act.split_at_mut(1);
                misc.rmsnorm(
                    sink,
                    lo[0].as_typed_ref().unwrap(),
                    b.w[0].as_typed_ref().unwrap(),
                    hi[0].as_typed_mut().unwrap(),
                    1,
                    256,
                    1e-5,
                    None,
                    &[],
                )
                .unwrap();
            }
            _ => {}
        }
    }
}

fn read_norm_u16(list: &mut xedeek_gpu::ImmediateList, b: &mut GraphSmokeBufs) -> Vec<u16> {
    list.copy_d2h(&mut b.h_stage, &b.act[1], 512, None, &[])
        .unwrap();
    list.synchronize().unwrap();
    bytemuck::cast_slice(&b.h_stage.as_bytes()[..512]).to_vec()
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn compiled_engine_graph_replay_smoke_live() {
    let mut g = GpuTestCtx::new();
    let (cfg, plan, program) = build_graph_smoke_program();
    let state_arena = StateLayout::from_model_plan(&plan, 128, 1)
        .unwrap()
        .materialize(&g.ctx)
        .unwrap();
    let mut b = alloc_graph_smoke_bufs(&mut g, &cfg);
    let ops = program.decode_ops();

    let run_direct = |g: &mut GpuTestCtx, b: &mut GraphSmokeBufs, use_b: bool| -> Vec<u16> {
        let list = g.rt.compute().unwrap();
        list.fill_zero(&mut b.act[0], None, &[]).unwrap();
        emit_compiled_decode_step(&g.catalog, ops, b, use_b, 8, list);
        list.synchronize().unwrap();
        read_norm_u16(list, b)
    };
    let (out_a, out_b) = (
        run_direct(&mut g, &mut b, false),
        run_direct(&mut g, &mut b, true),
    );
    assert_ne!(out_a, out_b, "distinct inputs must diverge");

    let mut graph = CommandListGraph::new_in_order(&g.ctx).unwrap();
    graph.fill_zero(&mut b.act[0], None, &[]).unwrap();
    emit_compiled_decode_step(&g.catalog, ops, &mut b, false, 8, &mut graph);
    graph.bind_arena_id(state_arena.arena_id());
    graph.bind_arena_id(b.act[0].arena_id());
    graph.close().unwrap();
    assert!(graph.launch_count() >= 120);
    graph
        .verify_arena_ids(&[state_arena.arena_id(), b.act[0].arena_id()])
        .unwrap();

    if graph.supports_immediate_replay() {
        let list = g.rt.compute().unwrap();
        graph.replay_on_immediate(list, None, &[]).unwrap();
        list.synchronize().unwrap();
    } else {
        let mut q = CommandQueue::new_compute(&g.ctx).unwrap();
        graph.replay_on_queue(&mut q).unwrap();
        q.synchronize().unwrap();
    }
    assert_eq!(read_norm_u16(g.rt.compute().unwrap(), &mut b), out_a);
    g.finish();
}
