//! Auto-derived hardware memory budgets and greedy/proportional layer water-filling.

use crate::policy::error::PolicyError;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

/// Parses Linux sysfs cache size strings such as `"32768K"`, `"96M"`, `"1G"`, or plain bytes.
#[must_use]
pub fn parse_sysfs_cache_size_bytes(text: &str) -> u64 {
    let trimmed = text.trim_start();
    let digit_end = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    let Ok(val) = trimmed[..digit_end].parse::<u64>() else {
        return 0;
    };
    let mult = match trimmed.as_bytes().get(digit_end) {
        Some(b'K' | b'k') => 1024,
        Some(b'M' | b'm') => MIB,
        Some(b'G' | b'g') => GIB,
        _ => 1,
    };
    val.saturating_mul(mult)
}

/// Auto-derives L3 cold-expert prefetch budget from LLC size and per-expert bytes:
/// `clamp(floor(0.5 * l3_bytes / expert_total_bytes), 2, 16)`, fallback `7`.
#[must_use]
pub fn compute_l3_prefetch_experts(l3_bytes: u64, expert_total_bytes: usize) -> u32 {
    if l3_bytes == 0 || expert_total_bytes == 0 {
        return 7;
    }
    ((l3_bytes / 2) / (expert_total_bytes as u64)).clamp(2, 16) as u32
}

/// Auto-derives `(ple_evict_floor, madv_collapse_floor)` in bytes from `total_ram_bytes`.
#[must_use]
pub fn compute_mem_derived_floors(total_ram_bytes: u64) -> (u64, u64) {
    if total_ram_bytes == 0 {
        return (8 * GIB, 10 * GIB);
    }
    let ple_floor = ((0.12 * (total_ram_bytes as f64)) as u64).max(4 * GIB);
    (ple_floor, ple_floor + 2 * GIB)
}

/// Auto-derives default L2 RAM prefix cache cap:
/// `clamp(0.15 * (total_ram - cold_pool - evict_floor), 512 MiB, 8 GiB)`.
#[must_use]
pub fn compute_auto_l2_prefix_cache_bytes(
    total_ram_bytes: u64,
    cold_pool_bytes: u64,
    evict_floor_bytes: u64,
) -> usize {
    if total_ram_bytes == 0 {
        return GIB as usize;
    }
    let headroom =
        total_ram_bytes.saturating_sub(cold_pool_bytes.saturating_add(evict_floor_bytes));
    ((0.15 * (headroom as f64)) as u64).clamp(512 * MIB, 8 * GIB) as usize
}

/// Exact greedy marginal-hit water-filling across layers from `[num_layers, num_experts]`
/// empirical hit counts.
///
/// Returns an empty `Vec` if inputs are invalid or any layer's total hit count is below
/// `min_hits_per_layer`.
#[must_use]
pub fn compute_greedy_waterfill_caps(
    counts: &[u64],
    num_layers: usize,
    num_experts: usize,
    total_slots: u64,
    min_cap: u32,
    max_cap: u32,
    min_hits_per_layer: u64,
) -> Vec<u32> {
    if num_layers == 0
        || num_experts == 0
        || min_cap > max_cap
        || (max_cap as usize) > num_experts
        || counts.len() < num_layers * num_experts
    {
        return Vec::new();
    }
    let mut sorted = Vec::with_capacity(num_layers * num_experts);
    for l in 0..num_layers {
        let row = &counts[l * num_experts..(l + 1) * num_experts];
        if row.iter().copied().sum::<u64>() < min_hits_per_layer {
            return Vec::new();
        }
        let start = sorted.len();
        sorted.extend_from_slice(row);
        sorted[start..start + num_experts].sort_unstable_by(|a, b| b.cmp(a));
    }

    let lo_total = (num_layers as u64) * u64::from(min_cap);
    let target = total_slots.clamp(lo_total, (num_layers as u64) * u64::from(max_cap));
    let mut caps = vec![min_cap; num_layers];
    for _ in 0..(target - lo_total) {
        let best_l = (0..num_layers)
            .filter(|&l| caps[l] < max_cap)
            .max_by(|&a, &b| {
                sorted[a * num_experts + caps[a] as usize]
                    .cmp(&sorted[b * num_experts + caps[b] as usize])
                    .then_with(|| caps[b].cmp(&caps[a]))
                    .then_with(|| b.cmp(&a))
            });
        let Some(l) = best_l else {
            break;
        };
        caps[l] += 1;
    }
    caps
}

/// Distributes `total_slots` proportionally to `weights` within `[min_cap, max_cap]`,
/// preserving exact `sum == clamp(total_slots, N * min_cap, N * max_cap)`.
pub fn compute_nonuniform_layer_caps(
    weights: &[f32],
    total_slots: u64,
    min_cap: u32,
    max_cap: u32,
) -> Result<Vec<u32>, PolicyError> {
    let n = weights.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if min_cap > max_cap {
        return Err(PolicyError::InvalidArgument(
            "compute_nonuniform_layer_caps: min_cap > max_cap",
        ));
    }
    let target = total_slots.clamp(
        (n as u64) * u64::from(min_cap),
        (n as u64) * u64::from(max_cap),
    );
    let (mut caps, mut fixed, mut ideal) = (vec![0u32; n], vec![false; n], vec![0.0f64; n]);

    loop {
        let (mut fixed_sum, mut rem_w, mut unfixed) = (0u64, 0.0f64, 0usize);
        for i in 0..n {
            if fixed[i] {
                fixed_sum += u64::from(caps[i]);
            } else {
                rem_w += f64::from(weights[i]).max(1e-6);
                unfixed += 1;
            }
        }
        if unfixed == 0 {
            break;
        }
        let rem_slots = target.saturating_sub(fixed_sum) as f64;
        let mut clamped_any = false;
        for i in 0..n {
            if fixed[i] {
                continue;
            }
            let val = rem_slots * (f64::from(weights[i]).max(1e-6) / rem_w);
            ideal[i] = val;
            if val <= f64::from(min_cap) || val >= f64::from(max_cap) {
                caps[i] = if val <= f64::from(min_cap) {
                    min_cap
                } else {
                    max_cap
                };
                fixed[i] = true;
                clamped_any = true;
            }
        }
        if !clamped_any {
            break;
        }
    }

    let (mut frac, mut cur_sum) = (vec![0.0f64; n], 0u64);
    for i in 0..n {
        if !fixed[i] {
            let fl = ideal[i]
                .floor()
                .clamp(f64::from(min_cap), f64::from(max_cap)) as u32;
            caps[i] = fl;
            frac[i] = ideal[i] - f64::from(fl);
        }
        cur_sum += u64::from(caps[i]);
    }

    if cur_sum != target {
        let grow = cur_sum < target;
        let mut order: Vec<usize> = (0..n)
            .filter(|&i| {
                if grow {
                    caps[i] < max_cap
                } else {
                    caps[i] > min_cap
                }
            })
            .collect();
        order.sort_by(|&a, &b| {
            if grow {
                frac[b].total_cmp(&frac[a]).then_with(|| a.cmp(&b))
            } else {
                frac[a].total_cmp(&frac[b]).then_with(|| b.cmp(&a))
            }
        });
        let mut idx = 0usize;
        while cur_sum != target && !order.is_empty() {
            let l = order[idx % order.len()];
            if grow && caps[l] < max_cap {
                caps[l] += 1;
                cur_sum += 1;
            } else if !grow && caps[l] > min_cap {
                caps[l] -= 1;
                cur_sum -= 1;
            }
            idx += 1;
        }
    }
    Ok(caps)
}
