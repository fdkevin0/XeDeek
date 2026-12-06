//! Unit and property tests for [`HeterogeneousMakespanPlanner`].

use proptest::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use xedeek_engine::policy::{
    BranchReadyUs, DeviceTopologyProfile, ExpertStorage, ExpertWork, HeterogeneousMakespanPlanner,
    Placement, StageCalibration,
};

const BYTES: usize = StageCalibration::REFERENCE_BYTES;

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
            let storage = if cache_rank < 121 {
                ExpertStorage::GpuResident
            } else {
                ExpertStorage::MappedHost
            };
            ExpertWork {
                expert_id: rank as u32,
                routed_tokens: 0,
                packed_bytes: BYTES,
                storage,
            }
        })
        .collect();

    let mut rng = ChaCha20Rng::seed_from_u64(56_000 + layer);
    for _ in 0..tokens {
        let phase = rng.random::<f64>();
        for k in 0..10 {
            let target = (f64::from(k) + phase) * stratum;
            let idx = cdf.partition_point(|&v| v < target).min(511);
            work[idx].routed_tokens += 1;
        }
    }
    work.retain(|e| e.routed_tokens > 0);
    work
}

fn slice_eight(layer: &[ExpertWork], seed: u64) -> [ExpertWork; 8] {
    let mut rng = ChaCha20Rng::seed_from_u64(6_256 + seed);
    let edge = |i: usize| i + i * i * (layer.len() - 8) / 64;
    core::array::from_fn(|i| {
        let lo = edge(i);
        let hi = edge(i + 1);
        layer[lo + rng.random_range(0..(hi - lo))]
    })
}

fn single_wave_us(work: &[ExpertWork; 8], gpu_mask: u32, ready: BranchReadyUs) -> f64 {
    let (mut cpu, mut hot, mut cold) = (0.0, 0.0, 0.0);
    let mut uploads = 0u32;
    for (i, item) in work.iter().enumerate() {
        let gpu = (gpu_mask >> i) & 1;
        let upload = gpu * u32::from(item.storage == ExpertStorage::MappedHost);
        let visits = f64::from(item.routed_tokens - 1);
        let warmup = -32.0 * (-visits / 32.0).exp_m1();
        let read_cpu = (BYTES as f64) / 58_130.0;
        let cpu_visit = 9.83 / 2.4;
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
    let gpu_end = (ready.gpu + hot).max(dma_end) + cold;
    let cpu_part = if cpu > 0.0 { ready.cpu + cpu } else { 0.0 };
    let gpu_part = if gpu_mask != 0 { gpu_end } else { 0.0 };
    cpu_part.max(gpu_part)
}

#[test]
fn a770_replay_against_every_placement_of_eight_zipf_groups() {
    let profile = DeviceTopologyProfile::a770_7500f();
    for tokens in [1usize, 6, 512, 4096] {
        let mut regrets = Vec::with_capacity(32);
        let mut errors = Vec::with_capacity(32);
        for seed in 0u64..32 {
            let layer = zipf_layer(tokens, seed);
            let ready = BranchReadyUs {
                cpu: ((seed * 17) % 44) as f64,
                gpu: ((seed * 13) % 31) as f64,
                copy: ((seed * 7) % 18) as f64,
            };
            let mut full = vec![Placement::Cpu; layer.len()];
            let full_us =
                HeterogeneousMakespanPlanner::plan(&profile, &layer, ready, &mut full).unwrap();
            let cpu_us: f64 = layer
                .iter()
                .map(|e| profile.costs.cpu_kernel.eval(f64::from(e.routed_tokens)))
                .sum::<f64>()
                + ready.cpu;
            assert!(full_us <= cpu_us + 1e-6);

            let work = slice_eight(&layer, seed);
            let mut placements = [Placement::Cpu; 8];
            let predicted =
                HeterogeneousMakespanPlanner::plan(&profile, &work, ready, &mut placements)
                    .unwrap();
            let mut selected = 0u32;
            for (i, &p) in placements.iter().enumerate() {
                if p == Placement::Gpu {
                    selected |= 1 << i;
                }
            }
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
}

#[test]
fn streaming_banks_pinned_strix_halo_h100_and_prefill_profiles() {
    let mut profile = DeviceTopologyProfile::a770_7500f();
    profile.costs.gpu_kernel = xedeek_engine::policy::CostCurve {
        intercept: 1.0,
        slope: 0.0,
        knee: 1.0,
        tail_slope: 0.0,
    };
    profile.costs.h2d = xedeek_engine::policy::CostCurve {
        intercept: 0.0,
        slope: 1.0,
        knee: 1.0,
        tail_slope: 1.0,
    };
    profile.costs.mmap_stage = profile.costs.h2d;
    profile.costs.cpu_dma_overlap = xedeek_engine::policy::CostCurve::default();
    profile.costs.gpu_dma_overlap = xedeek_engine::policy::CostCurve::default();
    let work: [ExpertWork; 24] = core::array::from_fn(|i| ExpertWork {
        expert_id: i as u32,
        routed_tokens: 1,
        packed_bytes: BYTES,
        storage: ExpertStorage::MappedHost,
    });
    let mut out = [Placement::Cpu; 24];
    let us = HeterogeneousMakespanPlanner::plan(
        &profile,
        &work,
        BranchReadyUs {
            cpu: 1000.0,
            gpu: 0.0,
            copy: 0.0,
        },
        &mut out,
    )
    .unwrap();
    assert!((us - 48.0).abs() < 1e-6);
    assert_eq!(out.iter().filter(|&&p| p == Placement::Gpu).count(), 24);

    // Pinned host bypasses mmap staging and respects usable_device_bytes.
    let mut a770 = DeviceTopologyProfile::a770_7500f();
    let mut one = [ExpertWork {
        expert_id: 0,
        routed_tokens: 1,
        packed_bytes: BYTES,
        storage: ExpertStorage::PinnedHost,
    }];
    let mut one_out = [Placement::Cpu];
    let ready = BranchReadyUs {
        cpu: 1000.0,
        gpu: 20.0,
        copy: 7.0,
    };
    assert!(
        (HeterogeneousMakespanPlanner::plan(&a770, &one, ready, &mut one_out).unwrap() - 107.9)
            .abs()
            < 1e-6
    );
    assert_eq!(one_out[0], Placement::Gpu);
    one[0].storage = ExpertStorage::MappedHost;
    assert!(
        (HeterogeneousMakespanPlanner::plan(&a770, &one, ready, &mut one_out).unwrap() - 170.9)
            .abs()
            < 1e-6
    );
    a770.usable_device_bytes = BYTES - 1;
    assert!(
        (HeterogeneousMakespanPlanner::plan(&a770, &one, ready, &mut one_out).unwrap() - 1037.0)
            .abs()
            < 1e-6
    );
    assert_eq!(one_out[0], Placement::Cpu);

    // Unified/shared memory topology (constructs directly without preset).
    let mut shared = DeviceTopologyProfile::a770_7500f();
    shared.memory = xedeek_engine::policy::TopologyMemory::Shared;
    shared.costs = xedeek_engine::policy::StageCalibration {
        cpu_kernel: xedeek_engine::policy::CostCurve {
            intercept: 15.0,
            slope: 0.0,
            knee: 1.0,
            tail_slope: 0.0,
        },
        gpu_kernel: xedeek_engine::policy::CostCurve {
            intercept: 10.0,
            slope: 0.0,
            knee: 1.0,
            tail_slope: 0.0,
        },
        h2d: xedeek_engine::policy::CostCurve::linear(20.0),
        mmap_stage: xedeek_engine::policy::CostCurve::linear(25.0),
        cpu_dma_overlap: xedeek_engine::policy::CostCurve::linear(0.0),
        gpu_dma_overlap: xedeek_engine::policy::CostCurve::linear(0.0),
        shared_bytes_per_us: 256_000.0,
    };
    let shared_work = [
        ExpertWork {
            expert_id: 0,
            routed_tokens: 1,
            packed_bytes: BYTES,
            storage: ExpertStorage::Shared,
        },
        ExpertWork {
            expert_id: 1,
            routed_tokens: 1,
            packed_bytes: BYTES,
            storage: ExpertStorage::Shared,
        },
        ExpertWork {
            expert_id: 2,
            routed_tokens: 1,
            packed_bytes: BYTES,
            storage: ExpertStorage::Shared,
        },
        ExpertWork {
            expert_id: 3,
            routed_tokens: 1,
            packed_bytes: BYTES,
            storage: ExpertStorage::Shared,
        },
    ];
    let mut shared_out = [Placement::Cpu; 4];
    let shared_us = HeterogeneousMakespanPlanner::plan(
        &shared,
        &shared_work,
        BranchReadyUs::default(),
        &mut shared_out,
    )
    .unwrap();
    assert!((shared_us - 34.0).abs() < 1e-6);
    assert!(shared_out.contains(&Placement::Gpu) && shared_out.contains(&Placement::Cpu));

    // All-VRAM GPU-resident topology.
    let mut all_vram = DeviceTopologyProfile::a770_7500f();
    all_vram.usable_device_bytes = 0;
    all_vram.staging_banks = 0;
    all_vram.resident_host_mirror = false;
    all_vram.costs.gpu_kernel = xedeek_engine::policy::CostCurve {
        intercept: 0.95,
        slope: 0.05,
        knee: 32.0,
        tail_slope: 0.025,
    };
    let vram_work = [
        ExpertWork {
            expert_id: 1,
            routed_tokens: 1,
            packed_bytes: BYTES,
            storage: ExpertStorage::GpuResident,
        },
        ExpertWork {
            expert_id: 2,
            routed_tokens: 32,
            packed_bytes: BYTES,
            storage: ExpertStorage::GpuResident,
        },
        ExpertWork {
            expert_id: 3,
            routed_tokens: 512,
            packed_bytes: BYTES,
            storage: ExpertStorage::GpuResident,
        },
    ];
    let mut vram_out = [Placement::Cpu; 3];
    let vram_base = HeterogeneousMakespanPlanner::plan(
        &all_vram,
        &vram_work,
        BranchReadyUs::default(),
        &mut vram_out,
    )
    .unwrap();
    let vram_delayed = HeterogeneousMakespanPlanner::plan(
        &all_vram,
        &vram_work,
        BranchReadyUs {
            cpu: 0.0,
            gpu: 17.0,
            copy: 1e6,
        },
        &mut vram_out,
    )
    .unwrap();
    assert!((vram_delayed - (vram_base + 17.0)).abs() < 1e-6);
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
        let profile = DeviceTopologyProfile::a770_7500f();
        let work: Vec<ExpertWork> = routed
            .iter()
            .enumerate()
            .map(|(i, &toks)| ExpertWork {
                expert_id: i as u32,
                routed_tokens: toks,
                packed_bytes: BYTES,
                storage: if i % 2 == 0 { ExpertStorage::GpuResident } else { ExpertStorage::MappedHost },
            })
            .collect();
        let mut out = vec![Placement::Cpu; work.len()];
        let ready = BranchReadyUs { cpu: ready_cpu, gpu: ready_gpu, copy: ready_copy };
        let makespan = HeterogeneousMakespanPlanner::plan(&profile, &work, ready, &mut out).unwrap();
        prop_assert!(makespan.is_finite() && makespan >= 0.0);
        let active_cpu: f64 = work
            .iter()
            .filter(|e| e.routed_tokens > 0)
            .map(|e| profile.costs.cpu_kernel.eval(f64::from(e.routed_tokens)))
            .sum();
        if active_cpu > 0.0 {
            prop_assert!(makespan <= ready_cpu + active_cpu + 1e-6);
        }
    }
}
