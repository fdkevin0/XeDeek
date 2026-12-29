//! Live Arc A770 hardware spike & correctness test for Level Zero command-list graph replay.
//!
//! Benchmarks 350 back-to-back lightweight ESIMD kernel launches (matching a 1-token decode step):
//! 1. Baseline: 350 individual `ImmediateList` launches + synchronize
//! 2. Regular `IN_ORDER` `CommandListGraph` replayed on `CommandQueue` (`zeCommandQueueExecuteCommandLists`)
//! 3. Regular `IN_ORDER` `CommandListGraph` replayed on `ImmediateList` via
//!    `zeCommandListImmediateAppendCommandListsExp` (if supported by driver), both host-sync and bounded-spin event
//! 4. Record + close + reset overhead vs pure replay overhead
//! 5. Mutable command list argument update (`ZE_experimental_mutable_command_list`, if supported)
//! 6. Multi-replay correctness verification with host-updated USM buffer inputs without re-recording

use std::time::Instant;

use half::f16;
use xedeek_gpu::{
    CommandListGraph, CommandQueue, DeviceBuffer, EventPool, ImmediateList, L0Context, MiscKernels,
    MutableKernelArgUpdate, PinnedHostBuffer, QueueKind,
};

use crate::harness::{bytes_to_vec, slice_to_bytes, GpuTestCtx};

const LAUNCHES_PER_STEP: usize = 350;
const ELEMS: usize = 128;
const WARMUP_ITERS: usize = 5;
const MEASURE_ITERS: usize = 20;

fn median_mean_us(samples: &mut [f64]) -> (f64, f64) {
    samples.sort_unstable_by(f64::total_cmp);
    let median = samples[samples.len() / 2];
    let mean = samples.iter().sum::<f64>() / (samples.len() as f64);
    (median, mean)
}

fn fill_f16_host(buf: &mut PinnedHostBuffer, val: f32) {
    let bits = vec![f16::from_f32(val).to_bits(); ELEMS];
    buf.write_bytes(&slice_to_bytes(&bits))
        .expect("write f16 host");
}

fn assert_device_all_eq_f16(
    list: &mut ImmediateList,
    dev: &DeviceBuffer,
    stage: &mut PinnedHostBuffer,
    expected: f32,
    label: &str,
) {
    let bytes_len = ELEMS * 2;
    list.copy_d2h(stage, dev, bytes_len, None, &[])
        .expect("copy_d2h");
    list.synchronize().expect("sync d2h");
    let got: Vec<f16> = bytes_to_vec(&stage.as_bytes()[..bytes_len]);
    let want = f16::from_f32(expected);
    for (idx, &v) in got.iter().enumerate() {
        assert_eq!(
            v.to_bits(),
            want.to_bits(),
            "{label}: lane {idx} got {} (0x{:04x}) != expected {} (0x{:04x})",
            v.to_f32(),
            v.to_bits(),
            want.to_f32(),
            want.to_bits()
        );
    }
}

fn record_350_residual_adds(
    misc: MiscKernels<'_>,
    graph: &mut CommandListGraph,
    acc: &mut DeviceBuffer,
    addend: &DeviceBuffer,
) {
    for _ in 0..LAUNCHES_PER_STEP {
        misc.residual_add_f16_inplace(
            graph,
            acc.as_typed_mut::<u16>().expect("acc mut"),
            addend.as_typed_ref::<u16>().expect("addend ref"),
            1,
            ELEMS as i32,
            None,
            &[],
        )
        .expect("record residual_add_f16_inplace");
    }
    graph.bind_arena_id(acc.arena_id());
    graph.bind_arena_id(addend.arena_id());
}

fn print_driver_graph_extensions(ctx: &L0Context) {
    let info = ctx.device_info();
    let exts = ctx.driver_extensions().expect("driver_extensions");
    let caps = ctx.graph_capabilities().expect("graph_capabilities");
    eprintln!(
        "[A770 graph spike] device=`{}` driver_version=0x{:08x} total_extensions={}",
        info.name,
        info.driver_version,
        exts.len()
    );
    for ext in &exts {
        if ext.name.contains("command_list")
            || ext.name.contains("mutable")
            || ext.name.contains("graph")
            || ext.name.contains("immediate")
        {
            eprintln!("  ext: {} v{}.{}", ext.name, ext.major(), ext.minor());
        }
    }
    eprintln!(
        "[A770 graph spike] caps: immediate_append_exp={} (ver={:?}, fn={}) mutable_cmdlist_exp={} (ver={:?}, fn={}) mutable_cmdlist_ext_ver={:?}",
        caps.supports_immediate_append_exp(),
        caps.immediate_append_exp_version,
        caps.has_immediate_append_exp_fn,
        caps.supports_mutable_command_list_exp(),
        caps.mutable_command_list_exp_version,
        caps.has_mutable_cmdlist_exp_fns,
        caps.mutable_command_list_ext_version
    );
}

#[test]
#[ignore = "requires Intel Arc A770 GPU and compiled .zebin kernels"]
#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn a770_l0_command_list_graph_replay_spike() {
    let g = GpuTestCtx::new();
    let ctx = &g.ctx;
    print_driver_graph_extensions(ctx);
    let caps = ctx.graph_capabilities().expect("graph_capabilities");
    let misc = MiscKernels::new(&g.catalog);

    let byte_len = ELEMS * 2;
    let mut d_acc = DeviceBuffer::alloc_aligned(ctx, byte_len).expect("d_acc");
    let mut d_add_a = DeviceBuffer::alloc_aligned(ctx, byte_len).expect("d_add_a");
    let mut d_add_b = DeviceBuffer::alloc_aligned(ctx, byte_len).expect("d_add_b");
    let mut h_stage = PinnedHostBuffer::alloc_aligned(ctx, byte_len).expect("h_stage");
    let mut imm = ImmediateList::new(ctx, QueueKind::Compute).expect("imm");
    let mut queue = CommandQueue::new_compute(ctx).expect("queue");
    let ev_pool = EventPool::new(ctx, 4).expect("event pool");
    let ev_done = ev_pool.create_event().expect("ev_done");

    // 1/128 = 0.0078125 is exact in binary FP16: 350 * (1/128) = 2.734375 bit-exact!
    let step_a = 1.0f32 / 128.0;
    let step_b = 1.0f32 / 64.0;
    let step_c = -1.0f32 / 128.0;
    fill_f16_host(&mut h_stage, step_a);
    imm.copy_h2d(&mut d_add_a, &h_stage, byte_len, None, &[])
        .expect("upload add_a");
    fill_f16_host(&mut h_stage, step_b);
    imm.copy_h2d(&mut d_add_b, &h_stage, byte_len, None, &[])
        .expect("upload add_b");
    imm.fill_zero(&mut d_acc, None, &[]).expect("zero acc");
    imm.synchronize().expect("sync init");

    // 1. Baseline: 350 individual ImmediateList launches + host synchronize
    for _ in 0..WARMUP_ITERS {
        for _ in 0..LAUNCHES_PER_STEP {
            misc.residual_add_f16_inplace(
                &mut imm,
                d_acc.as_typed_mut::<u16>().expect("acc mut"),
                d_add_a.as_typed_ref::<u16>().expect("add_a ref"),
                1,
                ELEMS as i32,
                None,
                &[],
            )
            .expect("baseline launch");
        }
        imm.synchronize().expect("baseline sync");
    }
    let mut baseline_us = Vec::with_capacity(MEASURE_ITERS);
    for _ in 0..MEASURE_ITERS {
        let t0 = Instant::now();
        for _ in 0..LAUNCHES_PER_STEP {
            misc.residual_add_f16_inplace(
                &mut imm,
                d_acc.as_typed_mut::<u16>().expect("acc mut"),
                d_add_a.as_typed_ref::<u16>().expect("add_a ref"),
                1,
                ELEMS as i32,
                None,
                &[],
            )
            .expect("baseline launch");
        }
        imm.synchronize().expect("baseline sync");
        baseline_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let (base_med, base_mean) = median_mean_us(&mut baseline_us);

    // 2. Regular IN_ORDER CommandListGraph: record once, replay via CommandQueue
    let mut graph = CommandListGraph::new_in_order(ctx).expect("graph");
    let t_rec0 = Instant::now();
    record_350_residual_adds(misc, &mut graph, &mut d_acc, &d_add_a);
    graph.close().expect("graph close");
    let first_record_close_us = t_rec0.elapsed().as_secs_f64() * 1_000_000.0;
    assert_eq!(graph.launch_count(), LAUNCHES_PER_STEP);

    // Verify correctness across 3 replays with USM buffer content updated between replays (0 re-record!)
    for (idx, step_val) in [step_a, step_b, step_c].into_iter().enumerate() {
        fill_f16_host(&mut h_stage, step_val);
        imm.copy_h2d(&mut d_add_a, &h_stage, byte_len, None, &[])
            .expect("update USM add_a");
        imm.fill_zero(&mut d_acc, None, &[]).expect("zero acc");
        imm.synchronize().expect("sync prep");

        graph
            .verify_arena_ids(&[d_acc.arena_id(), d_add_a.arena_id()])
            .expect("arena ids valid");
        graph.replay_on_queue(&mut queue).expect("replay on queue");
        queue.synchronize().expect("sync queue");
        assert_device_all_eq_f16(
            &mut imm,
            &d_acc,
            &mut h_stage,
            step_val * (LAUNCHES_PER_STEP as f32),
            &format!("queue_replay_iter_{idx}"),
        );
    }

    // Benchmark pure CommandQueue replay (350 launches/step)
    for _ in 0..WARMUP_ITERS {
        graph.replay_on_queue(&mut queue).expect("warmup queue");
        queue.synchronize().expect("warmup queue sync");
    }
    let mut queue_replay_us = Vec::with_capacity(MEASURE_ITERS);
    for _ in 0..MEASURE_ITERS {
        let t0 = Instant::now();
        graph.replay_on_queue(&mut queue).expect("replay queue");
        queue.synchronize().expect("sync queue");
        queue_replay_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let (q_med, q_mean) = median_mean_us(&mut queue_replay_us);

    // 3. Regular IN_ORDER CommandListGraph -> ImmediateList via zeCommandListImmediateAppendCommandListsExp
    let mut imm_append_sync_stats: Option<(f64, f64)> = None;
    let mut imm_append_ev_stats: Option<(f64, f64)> = None;
    if caps.supports_immediate_append_exp() {
        fill_f16_host(&mut h_stage, step_b);
        imm.copy_h2d(&mut d_add_a, &h_stage, byte_len, None, &[])
            .expect("upload add_a for imm append");
        imm.fill_zero(&mut d_acc, None, &[]).expect("zero acc");
        imm.synchronize().expect("sync prep");
        ev_done.reset().expect("reset ev");
        graph
            .replay_on_immediate(&mut imm, Some(&ev_done), &[])
            .expect("replay on immediate");
        ev_done.wait().expect("wait ev_done");
        assert_device_all_eq_f16(
            &mut imm,
            &d_acc,
            &mut h_stage,
            step_b * (LAUNCHES_PER_STEP as f32),
            "immediate_append_exp_correctness",
        );

        for _ in 0..WARMUP_ITERS {
            graph
                .replay_on_immediate(&mut imm, None, &[])
                .expect("warmup imm append");
            imm.synchronize().expect("warmup imm sync");
        }
        let mut imm_sync_samples = Vec::with_capacity(MEASURE_ITERS);
        for _ in 0..MEASURE_ITERS {
            let t0 = Instant::now();
            graph
                .replay_on_immediate(&mut imm, None, &[])
                .expect("replay imm append");
            imm.synchronize().expect("imm sync");
            imm_sync_samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        }
        imm_append_sync_stats = Some(median_mean_us(&mut imm_sync_samples));

        let mut imm_ev_samples = Vec::with_capacity(MEASURE_ITERS);
        for _ in 0..MEASURE_ITERS {
            ev_done.reset().expect("reset ev");
            let t0 = Instant::now();
            graph
                .replay_on_immediate(&mut imm, Some(&ev_done), &[])
                .expect("replay imm append ev");
            ev_done.wait().expect("ev wait");
            imm_ev_samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        }
        imm_append_ev_stats = Some(median_mean_us(&mut imm_ev_samples));
    }

    // 4. Record + close + reset cycle cost vs pure replay
    let mut reset_record_close_us = Vec::with_capacity(MEASURE_ITERS);
    for _ in 0..MEASURE_ITERS {
        let t0 = Instant::now();
        graph.reset().expect("graph reset");
        record_350_residual_adds(misc, &mut graph, &mut d_acc, &d_add_a);
        graph.close().expect("graph close");
        reset_record_close_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let (rrc_med, rrc_mean) = median_mean_us(&mut reset_record_close_us);

    // 5. Mutable command list probe & update+close+replay cost (if supported)
    let mut mutable_update_stats: Option<(f64, f64, f64)> = None;
    if caps.supports_mutable_command_list_exp() {
        let mut mut_graph = CommandListGraph::new_mutable_in_order(ctx).expect("mutable graph");
        let mut cmd_ids = Vec::with_capacity(LAUNCHES_PER_STEP);
        for _ in 0..LAUNCHES_PER_STEP {
            let cid = mut_graph
                .next_mutable_arg_command_id()
                .expect("next_mutable_arg_command_id");
            cmd_ids.push(cid);
            misc.residual_add_f16_inplace(
                &mut mut_graph,
                d_acc.as_typed_mut::<u16>().expect("acc mut"),
                d_add_a.as_typed_ref::<u16>().expect("add_a ref"),
                1,
                ELEMS as i32,
                None,
                &[],
            )
            .expect("record mutable launch");
        }
        mut_graph.close().expect("close mutable graph");

        // Patch arg_index=2 (`addend` pointer in residual_add_f16: [chunks, acc, addend, acc_out])
        // on ALL 350 launches from d_add_a -> d_add_b, verify exact output, and measure update cost!
        fill_f16_host(&mut h_stage, step_a);
        imm.copy_h2d(&mut d_add_a, &h_stage, byte_len, None, &[])
            .expect("upload add_a");
        fill_f16_host(&mut h_stage, step_b);
        imm.copy_h2d(&mut d_add_b, &h_stage, byte_len, None, &[])
            .expect("upload add_b");

        let addr_b_bytes = d_add_b.device_addr().to_le_bytes();
        let addr_a_bytes = d_add_a.device_addr().to_le_bytes();
        let updates_all_b: Vec<MutableKernelArgUpdate<'_>> = cmd_ids
            .iter()
            .map(|&command_id| MutableKernelArgUpdate {
                command_id,
                arg_index: 2,
                value_bytes: &addr_b_bytes,
            })
            .collect();
        let updates_one_a = [MutableKernelArgUpdate {
            command_id: cmd_ids[0],
            arg_index: 2,
            value_bytes: &addr_a_bytes,
        }];

        imm.fill_zero(&mut d_acc, None, &[]).expect("zero acc");
        imm.synchronize().expect("sync zero");
        mut_graph
            .update_mutable_kernel_args(&updates_all_b)
            .expect("update mutable all -> add_b");
        mut_graph
            .replay_on_queue(&mut queue)
            .expect("replay mutable");
        queue.synchronize().expect("sync mutable");
        assert_device_all_eq_f16(
            &mut imm,
            &d_acc,
            &mut h_stage,
            step_b * (LAUNCHES_PER_STEP as f32),
            "mutable_all_350_patched_to_add_b",
        );

        let mut upd_1_us = Vec::with_capacity(MEASURE_ITERS);
        let mut upd_350_us = Vec::with_capacity(MEASURE_ITERS);
        let mut mut_rep_us = Vec::with_capacity(MEASURE_ITERS);
        for _ in 0..MEASURE_ITERS {
            let t0 = Instant::now();
            mut_graph
                .update_mutable_kernel_args(&updates_one_a)
                .expect("update 1 arg");
            upd_1_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);

            let t1 = Instant::now();
            mut_graph
                .update_mutable_kernel_args(&updates_all_b)
                .expect("update 350 args");
            upd_350_us.push(t1.elapsed().as_secs_f64() * 1_000_000.0);

            let t2 = Instant::now();
            mut_graph
                .replay_on_queue(&mut queue)
                .expect("replay mutable");
            queue.synchronize().expect("sync mutable");
            mut_rep_us.push(t2.elapsed().as_secs_f64() * 1_000_000.0);
        }
        mutable_update_stats = Some((
            median_mean_us(&mut upd_1_us).0,
            median_mean_us(&mut upd_350_us).0,
            median_mean_us(&mut mut_rep_us).0,
        ));
    }

    eprintln!("=== Arc A770 350-Launch Command-List Graph Spike Results ===");
    eprintln!(
        "  Baseline ImmediateList (350 launches + sync): median={base_med:.1} us ({:.2} us/launch), mean={base_mean:.1} us",
        base_med / (LAUNCHES_PER_STEP as f64)
    );
    eprintln!(
        "  Regular IN_ORDER CommandQueue replay:         median={q_med:.1} us ({:.2} us/launch), mean={q_mean:.1} us  [speedup vs baseline: {:.2}x]",
        q_med / (LAUNCHES_PER_STEP as f64),
        base_med / q_med
    );
    if let Some((med, mean)) = imm_append_sync_stats {
        eprintln!(
            "  ImmediateAppendExp + imm.synchronize():       median={med:.1} us ({:.2} us/launch), mean={mean:.1} us  [speedup vs baseline: {:.2}x]",
            med / (LAUNCHES_PER_STEP as f64),
            base_med / med
        );
    }
    if let Some((med, mean)) = imm_append_ev_stats {
        eprintln!(
            "  ImmediateAppendExp + Event::wait() (spin):    median={med:.1} us ({:.2} us/launch), mean={mean:.1} us  [speedup vs baseline: {:.2}x]",
            med / (LAUNCHES_PER_STEP as f64),
            base_med / med
        );
    }
    eprintln!("  First record+close (350 launches):            {first_record_close_us:.1} us");
    eprintln!(
        "  Reset+record+close (350 launches):            median={rrc_med:.1} us, mean={rrc_mean:.1} us"
    );
    if let Some((u1, u350, mrep)) = mutable_update_stats {
        eprintln!(
            "  MutableCmdListExp: update_1_arg+close={u1:.1} us, update_350_args+close={u350:.1} us, replay+sync={mrep:.1} us"
        );
    }
    g.finish();
}
