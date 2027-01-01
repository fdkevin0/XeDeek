//! Unit and property tests for [`HeterogeneousMakespanPlanner`].

use proptest::prelude::*;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha20Rng;
use xedeek_engine::policy::{
    BranchReadyUs, CostCurve, DeviceTopologyProfile, ExpertStorage, ExpertWork,
    HeterogeneousMakespanPlanner, Placement, StageCalibration, TopologyMemory,
};

const BYTES: usize = StageCalibration::REFERENCE_BYTES;

fn work_item(expert_id: u32, routed_tokens: i32, storage: ExpertStorage) -> ExpertWork {
    ExpertWork {
        expert_id,
        routed_tokens,
        packed_bytes: BYTES,
        storage,
    }
}

fn plan_ok(
    p: &DeviceTopologyProfile,
    work: &[ExpertWork],
    ready: BranchReadyUs,
) -> (f64, Vec<Placement>) {
    let mut out = vec![Placement::Cpu; work.len()];
    let us = HeterogeneousMakespanPlanner::plan(p, work, ready, &mut out).unwrap();
    (us, out)
}

fn assert_near(got: f64, want: f64) {
    assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
}

fn zipf_layer(tokens: usize, layer: u64) -> Vec<ExpertWork> {
    let mut cdf = [0.0f64; 512];
    let mut sum = 0.0;
    for (rank, slot) in cdf.iter_mut().enumerate() {
        sum += ((rank as f64) + 4.0).powf(-1.05);
        *slot = sum;
    }
    let stratum = sum / 10.0;
    let mut work: Vec<ExpertWork> = (0..512)
        .map(|rank| {
            let cache_rank = rank / 128 * 128 + (rank * 37 + (layer as usize) * 17) % 128;
            let st = if cache_rank < 121 {
                ExpertStorage::GpuResident
            } else {
                ExpertStorage::MappedHost
            };
            work_item(rank as u32, 0, st)
        })
        .collect();
    let mut rng = ChaCha20Rng::seed_from_u64(56_000 + layer);
    for _ in 0..tokens {
        let phase = rng.random::<f64>();
        for k in 0..10 {
            let idx = cdf
                .partition_point(|&v| v < (f64::from(k) + phase) * stratum)
                .min(511);
            work[idx].routed_tokens += 1;
        }
    }
    work.retain(|e| e.routed_tokens > 0);
    work
}

fn slice_eight(layer: &[ExpertWork], seed: u64) -> [ExpertWork; 8] {
    let mut rng = ChaCha20Rng::seed_from_u64(6_256 + seed);
    let edge = |i: usize| i + i * i * (layer.len() - 8) / 64;
    core::array::from_fn(|i| layer[edge(i) + rng.random_range(0..(edge(i + 1) - edge(i)))])
}

fn single_wave_us(work: &[ExpertWork; 8], gpu_mask: u32, ready: BranchReadyUs) -> f64 {
    let (mut cpu, mut hot, mut cold, mut uploads) = (0.0, 0.0, 0.0, 0u32);
    for (i, item) in work.iter().enumerate() {
        let gpu = (gpu_mask >> i) & 1;
        let upload = gpu * u32::from(item.storage == ExpertStorage::MappedHost);
        let visits = f64::from(item.routed_tokens - 1);
        let warmup = -32.0 * (-visits / 32.0).exp_m1();
        let (read_cpu, cpu_visit) = ((BYTES as f64) / 58_130.0, 9.83 / 2.4);
        cpu += f64::from(1 - gpu)
            * (read_cpu + cpu_visit * visits + (read_cpu / 8.0 - cpu_visit) * warmup);
        let kernel = (BYTES as f64) / 368_300.0 + (9.83 / 28.0) * (visits + warmup);
        hot += f64::from(gpu - upload) * kernel;
        cold += f64::from(upload) * kernel;
        uploads += upload;
    }
    let staged = f64::from(uploads) * (2.0 * (BYTES as f64) / 64_000.0);
    let dma_end = if uploads > 0 {
        ready.copy.max(staged) + f64::from(uploads) * ((BYTES as f64) / 22_950.0)
    } else {
        0.0
    };
    let cpu_part = if cpu > 0.0 { ready.cpu + cpu } else { 0.0 };
    let gpu_part = if gpu_mask != 0 {
        (ready.gpu + hot).max(dma_end) + cold
    } else {
        0.0
    };
    cpu_part.max(gpu_part)
}

fn check_a770_replay(profile: &DeviceTopologyProfile, tokens: usize) {
    let (mut regrets, mut errors) = (Vec::with_capacity(32), Vec::with_capacity(32));
    for seed in 0u64..32 {
        let layer = zipf_layer(tokens, seed);
        let ready = BranchReadyUs {
            cpu: ((seed * 17) % 44) as f64,
            gpu: ((seed * 13) % 31) as f64,
            copy: ((seed * 7) % 18) as f64,
        };
        let (full_us, _) = plan_ok(profile, &layer, ready);
        let cpu_us = layer
            .iter()
            .map(|e| profile.costs.cpu_kernel.eval(f64::from(e.routed_tokens)))
            .sum::<f64>()
            + ready.cpu;
        assert!(full_us <= cpu_us + 1e-6);

        let work = slice_eight(&layer, seed);
        let (predicted, placements) = plan_ok(profile, &work, ready);
        let selected = placements
            .iter()
            .enumerate()
            .fold(0u32, |m, (i, &p)| m | (u32::from(p == Placement::Gpu) << i));
        let selected_us = single_wave_us(&work, selected, ready);
        let optimal = (0u32..256)
            .map(|mask| single_wave_us(&work, mask, ready))
            .fold(f64::INFINITY, f64::min);
        regrets.push(selected_us / optimal - 1.0);
        errors.push((predicted - selected_us).abs() / selected_us);
    }
    regrets.sort_by(f64::total_cmp);
    errors.sort_by(f64::total_cmp);
    assert!(
        regrets[30] <= 0.05,
        "tokens={tokens} p95 regret={}",
        regrets[30]
    );
    assert!(
        errors[30] <= 0.10,
        "tokens={tokens} p95 error={}",
        errors[30]
    );
}

fn test_dedicated_profile() -> DeviceTopologyProfile {
    let mut profile = DeviceTopologyProfile::from_hardware_profile(
        None,
        None,
        StageCalibration::REFERENCE_BYTES,
        8,
        true,
    );
    profile.costs = StageCalibration {
        cpu_kernel: CostCurve {
            intercept: 32.4,
            slope: 4.6,
            knee: 32.0,
            tail_slope: 4.0,
        },
        gpu_kernel: CostCurve {
            intercept: 5.2,
            slope: 0.7,
            knee: 32.0,
            tail_slope: 0.35,
        },
        h2d: CostCurve::linear(95.0),
        mmap_stage: CostCurve::linear(70.0),
        cpu_dma_overlap: CostCurve::linear(0.03),
        gpu_dma_overlap: CostCurve::linear(0.02),
        shared_bytes_per_us: 0.0,
    };
    profile
}

#[test]
fn replay_against_every_placement_of_eight_zipf_groups() {
    let profile = test_dedicated_profile();
    check_a770_replay(&profile, 1);
    check_a770_replay(&profile, 6);
    check_a770_replay(&profile, 512);
    check_a770_replay(&profile, 4096);
}

#[test]
fn streaming_banks_pinned_strix_halo_h100_and_prefill_profiles() {
    let mut profile = test_dedicated_profile();
    profile.costs.gpu_kernel = CostCurve {
        intercept: 1.0,
        slope: 0.0,
        knee: 1.0,
        tail_slope: 0.0,
    };
    profile.costs.h2d = CostCurve {
        intercept: 0.0,
        slope: 1.0,
        knee: 1.0,
        tail_slope: 1.0,
    };
    profile.costs.mmap_stage = profile.costs.h2d;
    (profile.costs.cpu_dma_overlap, profile.costs.gpu_dma_overlap) =
        (CostCurve::default(), CostCurve::default());
    let work: [ExpertWork; 24] =
        core::array::from_fn(|i| work_item(i as u32, 1, ExpertStorage::MappedHost));
    let (us, out) = plan_ok(
        &profile,
        &work,
        BranchReadyUs {
            cpu: 1000.0,
            gpu: 0.0,
            copy: 0.0,
        },
    );
    assert_near(us, 48.0);
    assert_eq!(out.iter().filter(|&&p| p == Placement::Gpu).count(), 24);

    let mut dedicated = test_dedicated_profile();
    let mut one = [work_item(0, 1, ExpertStorage::PinnedHost)];
    let ready = BranchReadyUs {
        cpu: 1000.0,
        gpu: 20.0,
        copy: 7.0,
    };
    let (pin_us, pin_out) = plan_ok(&dedicated, &one, ready);
    assert_near(pin_us, 107.9);
    assert_eq!(pin_out[0], Placement::Gpu);
    one[0].storage = ExpertStorage::MappedHost;
    assert_near(plan_ok(&dedicated, &one, ready).0, 170.9);
    dedicated.usable_device_bytes = BYTES - 1;
    let (cpu_us, cpu_out) = plan_ok(&dedicated, &one, ready);
    assert_near(cpu_us, 1037.0);
    assert_eq!(cpu_out[0], Placement::Cpu);

    let mut shared = test_dedicated_profile();
    shared.memory = TopologyMemory::Shared;
    shared.costs = StageCalibration {
        cpu_kernel: CostCurve {
            intercept: 15.0,
            slope: 0.0,
            knee: 1.0,
            tail_slope: 0.0,
        },
        gpu_kernel: CostCurve {
            intercept: 10.0,
            slope: 0.0,
            knee: 1.0,
            tail_slope: 0.0,
        },
        h2d: CostCurve::linear(20.0),
        mmap_stage: CostCurve::linear(25.0),
        cpu_dma_overlap: CostCurve::linear(0.0),
        gpu_dma_overlap: CostCurve::linear(0.0),
        shared_bytes_per_us: 256_000.0,
    };
    let shared_work: [ExpertWork; 4] =
        core::array::from_fn(|i| work_item(i as u32, 1, ExpertStorage::Shared));
    let (shared_us, shared_out) = plan_ok(&shared, &shared_work, BranchReadyUs::default());
    assert_near(shared_us, 34.0);
    assert!(shared_out.contains(&Placement::Gpu) && shared_out.contains(&Placement::Cpu));

    let mut all_vram = test_dedicated_profile();
    (
        all_vram.usable_device_bytes,
        all_vram.staging_banks,
        all_vram.resident_host_mirror,
    ) = (0, 0, false);
    all_vram.costs.gpu_kernel = CostCurve {
        intercept: 0.95,
        slope: 0.05,
        knee: 32.0,
        tail_slope: 0.025,
    };
    let vram_work = [
        work_item(1, 1, ExpertStorage::GpuResident),
        work_item(2, 32, ExpertStorage::GpuResident),
        work_item(3, 512, ExpertStorage::GpuResident),
    ];
    let (vram_base, _) = plan_ok(&all_vram, &vram_work, BranchReadyUs::default());
    let (vram_delayed, vram_out) = plan_ok(
        &all_vram,
        &vram_work,
        BranchReadyUs {
            cpu: 0.0,
            gpu: 17.0,
            copy: 1e6,
        },
    );
    assert_near(vram_delayed, vram_base + 17.0);
    assert!(vram_out.iter().all(|&p| p == Placement::Gpu));
}

proptest! {
    #[test]
    fn planner_always_returns_finite_makespan_bounded_by_all_cpu(
        routed in prop::collection::vec(0i32..256, 1..20),
        ready_cpu in 0.0f64..500.0,
        ready_gpu in 0.0f64..500.0,
        ready_copy in 0.0f64..500.0,
    ) {
        let profile = test_dedicated_profile();
        let work: Vec<ExpertWork> = routed
            .iter()
            .enumerate()
            .map(|(i, &t)| work_item(i as u32, t, [ExpertStorage::GpuResident, ExpertStorage::MappedHost][i % 2]))
            .collect();
        let (makespan, _) = plan_ok(&profile, &work, BranchReadyUs { cpu: ready_cpu, gpu: ready_gpu, copy: ready_copy });
        prop_assert!(makespan.is_finite() && makespan >= 0.0);
        let active_cpu: f64 = work.iter().filter(|e| e.routed_tokens > 0).map(|e| profile.costs.cpu_kernel.eval(f64::from(e.routed_tokens))).sum();
        prop_assert!(active_cpu == 0.0 || makespan <= ready_cpu + active_cpu + 1e-6);
    }
}
