//! Shared split-K policies, gate resolution, validation helpers, and kernel facade macros for `ops/*`.

use xedeek_core::AttnGateType;

use crate::catalog::ComputeSink;
use crate::ensure_l0_arg;
use crate::error::{L0Error, L0Result};
use crate::pack::pod_abi::{
    MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeM1DownAccumParams, MoeM1GateUpParams,
};

/// Reject synthetic offline device buffer views when targeting a live hardware [`ComputeSink`].
#[inline]
pub(crate) fn check_sink_synthetic<S: ComputeSink + ?Sized>(
    sink: &S,
    any_synthetic: bool,
) -> L0Result<()> {
    ensure_l0_arg!(
        !any_synthetic || sink.accepts_synthetic_buffers(),
        "cannot dispatch synthetic device buffer on a live Level Zero compute sink"
    );
    Ok(())
}

pub(crate) fn check_non_null_ptrs(op: &str, ptrs: &[u64]) -> L0Result<()> {
    ensure_l0_arg!(ptrs.iter().all(|&p| p != 0), "{op}: null required ptr");
    Ok(())
}

/// Clamps a power-of-two split-K factor down by repeated halving until `sk <= limit` or `sk <= 1`.
#[inline]
#[must_use]
pub(crate) const fn clamp_split_k_pow2(mut sk: i32, limit: i32) -> i32 {
    while sk > 1 && limit < sk {
        sk /= 2;
    }
    sk
}

/// Shared split-K selection heuristics matching the compiled ESIMD kernel instantiations.
pub(crate) struct SplitKPolicy;

impl SplitKPolicy {
    /// W4A16_G128 linear split-K (`1 | 2 | 4 | 8 | 16`).
    #[inline]
    pub(crate) fn linear_w4a16(n: i32, k: i32) -> i32 {
        Self::linear_tiled(n, k, k / 128, 96, 16)
    }

    /// NVFP4_G16 linear split-K (`1 | 2 | 4 | 8 | 16`, capped by `max_sk`).
    #[inline]
    pub(crate) fn linear_nvfp4(n: i32, k: i32, max_sk: i32) -> i32 {
        Self::linear_tiled(n, k, k / 64, 192, max_sk)
    }

    /// W4A16_G32_ASYM linear split-K (`1 | 2 | 4 | 8 | 16`, capped by `max_sk`).
    #[inline]
    pub(crate) fn linear_w4a16_g32_asym(n: i32, k: i32, max_sk: i32) -> i32 {
        Self::linear_tiled(n, k, k / 32, 384, max_sk)
    }

    #[inline]
    fn linear_tiled(n: i32, k: i32, num_k: i32, mid_k_thresh: i32, max_sk: i32) -> i32 {
        let num_n_tiles = n / 16;
        let desired = if num_n_tiles >= 4096 {
            1
        } else if num_n_tiles <= 128 && num_k >= 16 {
            16
        } else if num_n_tiles >= 256 && num_k >= mid_k_thresh {
            4
        } else if n >= 12288 && k <= 8192 {
            16
        } else {
            8
        };
        clamp_split_k_pow2(desired.min(max_sk), num_k)
    }

    /// Q8_0_G128 linear / gate-up split-K (`1 | 2 | 4 | 8`).
    #[inline]
    pub(crate) const fn q8(num_k_groups: i32) -> i32 {
        if num_k_groups >= 16 {
            8
        } else if num_k_groups >= 8 {
            4
        } else if num_k_groups >= 2 {
            2
        } else {
            1
        }
    }

    /// MoE split-K with optional caller override (`<= 0` selects largest dividing power-of-2 up to `max_auto`).
    #[inline]
    pub(crate) const fn moe(num_kg: i32, requested: i32, max_auto: i32, max_clamp: i32) -> i32 {
        let sk = if requested <= 0 {
            if max_auto >= 8 && (num_kg % 8) == 0 {
                8
            } else if max_auto >= 4 && (num_kg % 4) == 0 {
                4
            } else if max_auto >= 2 && (num_kg % 2) == 0 {
                2
            } else {
                1
            }
        } else if requested > max_clamp {
            max_clamp
        } else {
            requested
        };
        clamp_split_k_pow2(sk, num_kg)
    }

    /// NVFP4 MoE gate-up split-K (`1 | 4 | 8`).
    #[inline]
    pub(crate) const fn moe_gu_nvfp4(num_kb: i32, requested: i32) -> i32 {
        let mut sk = if requested <= 0 {
            if (num_kb % 8) == 0 {
                8
            } else if (num_kb % 4) == 0 {
                4
            } else {
                1
            }
        } else if requested >= 8 {
            8
        } else if requested >= 4 {
            4
        } else {
            1
        };
        while sk > 1 && num_kb < sk {
            sk = if sk == 8 { 4 } else { 1 };
        }
        sk
    }

    /// Attention window split-KV (`1 | 4 | 8 | 16`).
    #[inline]
    pub(crate) const fn attn_window_sk(win_len: i32) -> i32 {
        if win_len >= 1024 {
            16
        } else if win_len >= 256 {
            8
        } else if win_len >= 64 {
            4
        } else {
            1
        }
    }
}

/// Resolve optional output-gate pointer + `AttnGateType` into `(has_gate, gate_idx)`.
#[inline]
pub(crate) const fn resolve_gate(gate_ptr: Option<u64>, gate_type: AttnGateType) -> (bool, usize) {
    let has_gate = gate_ptr.is_some() && !matches!(gate_type, AttnGateType::None);
    let idx = if has_gate { gate_type as usize } else { 0 };
    (has_gate, idx)
}

/// Ceiling division for positive `i32` tile counts.
#[inline]
pub(crate) const fn ceil_div(n: i32, d: i32) -> i32 {
    (n + d - 1) / d
}

/// Standard GEMV SLM tiles-per-workgroup heuristic (`sk <= 2 ? 32/sk : 16/sk`).
#[inline]
pub(crate) const fn wg_tiles_slm(sk: i32) -> i32 {
    if sk <= 2 {
        32 / sk
    } else {
        16 / sk
    }
}

/// Convert a 64-bit work-group count to `u32`, returning an `InvalidArgument` error on overflow.
#[inline]
pub(crate) fn check_grid_u32(name: &str, v: u64) -> L0Result<u32> {
    u32::try_from(v).map_err(|_| L0Error::InvalidArgument(format!("{name} grid overflow")))
}

/// Validate `M = 1` active-expert MoE dimensions (`num_active > 0`, `out_dim % 16 == 0`, `in_dim % in_align == 0`).
#[inline]
pub(crate) fn check_moe_dims(
    name: &str,
    num_active: i32,
    out_dim: i32,
    in_dim: i32,
    in_align: i32,
) -> L0Result<()> {
    ensure_l0_arg!(
        num_active > 0
            && out_dim > 0
            && (out_dim % 16) == 0
            && in_dim > 0
            && (in_dim % in_align) == 0,
        "{name} invalid dims: num_active={num_active}, out={out_dim}, in={in_dim}"
    );
    Ok(())
}

/// Validate grouped multi-token MoE dimensions (`num_groups > 0`, `group_stride > 0`, aligned `out_dim`/`in_dim`).
#[inline]
pub(crate) fn check_moe_grouped_dims(
    name: &str,
    num_groups: i32,
    group_stride: i32,
    out_dim: i32,
    in_dim: i32,
    in_align: i32,
) -> L0Result<()> {
    ensure_l0_arg!(
        num_groups > 0
            && group_stride > 0
            && out_dim > 0
            && (out_dim % 16) == 0
            && in_dim > 0
            && (in_dim % in_align) == 0,
        "{name} invalid dims: num_groups={num_groups}, group_stride={group_stride}, out={out_dim}, in={in_dim}"
    );
    Ok(())
}

/// Validate standard GQA dimensions (`m > 0`, `n_heads > 0`, `n_kv > 0`, `n_heads % n_kv == 0`).
#[inline]
pub(crate) fn check_gqa_dims(name: &str, m: i32, n_heads: i32, n_kv: i32) -> L0Result<()> {
    ensure_l0_arg!(
        m > 0 && n_heads > 0 && n_kv > 0 && (n_heads % n_kv) == 0,
        "{name} invalid dims: m={m}, n_heads={n_heads}, n_kv={n_kv}"
    );
    Ok(())
}

/// Finalize derived stride/tile fields on [`MoeM1GateUpParams`].
#[expect(clippy::too_many_arguments, reason = "internal MoE POD builder")]
#[inline]
pub(crate) fn finalize_moe_m1_gu(
    p: &MoeM1GateUpParams,
    num_active: i32,
    qw_stride: u64,
    sc_stride: u64,
    num_kg: i32,
    padded_kg: i32,
    zero_gs: bool,
    zero_bias: bool,
    softcap: Option<bool>,
) -> MoeM1GateUpParams {
    let num_tiles = p.inter / 16;
    let (act_p0, act_p1) = if softcap == Some(false) {
        (0.0, 0.0)
    } else {
        (p.act_p0, p.act_p1)
    };
    MoeM1GateUpParams {
        experts_global_scales: if zero_gs { 0 } else { p.experts_global_scales },
        experts_bias: if zero_bias { 0 } else { p.experts_bias },
        expert_bias_stride: if zero_bias { 0 } else { p.expert_bias_stride },
        expert_qw_stride: qw_stride,
        expert_sc_stride: sc_stride,
        num_tiles,
        total_tiles: num_active * num_tiles,
        num_k_groups: num_kg,
        padded_k_groups: padded_kg,
        act_p0,
        act_p1,
        pad: 0,
        ..*p
    }
}

/// Finalize derived stride/tile fields on [`MoeM1DownAccumParams`].
#[inline]
pub(crate) fn finalize_moe_m1_dn(
    p: &MoeM1DownAccumParams,
    qw_stride: u64,
    sc_stride: u64,
    num_kg: i32,
    padded_kg: i32,
    zero_gs: bool,
    zero_bias: bool,
) -> MoeM1DownAccumParams {
    MoeM1DownAccumParams {
        experts_global_scales: if zero_gs { 0 } else { p.experts_global_scales },
        experts_bias: if zero_bias { 0 } else { p.experts_bias },
        expert_qw_stride: qw_stride,
        expert_sc_stride: sc_stride,
        num_k_groups: num_kg,
        padded_k_groups: padded_kg,
        num_n_tiles: p.hidden / 16,
        ..*p
    }
}

/// Finalize derived stride/tile fields on [`MoeGroupedGateUpParams`].
#[expect(clippy::too_many_arguments, reason = "internal MoE POD builder")]
#[inline]
pub(crate) fn finalize_moe_grp_gu(
    p: &MoeGroupedGateUpParams,
    qw_stride: u64,
    sc_stride: u64,
    wgs_per_group: i32,
    k_merge: i32,
    num_kg: i32,
    padded_kg: i32,
    zero_gs: bool,
    zero_bias: bool,
    softcap: Option<bool>,
) -> MoeGroupedGateUpParams {
    let (act_p0, act_p1) = if softcap == Some(false) {
        (0.0, 0.0)
    } else {
        (p.act_p0, p.act_p1)
    };
    MoeGroupedGateUpParams {
        experts_global_scales: if zero_gs { 0 } else { p.experts_global_scales },
        experts_bias: if zero_bias { 0 } else { p.experts_bias },
        expert_bias_stride: if zero_bias { 0 } else { p.expert_bias_stride },
        expert_qw_stride: qw_stride,
        expert_sc_stride: sc_stride,
        wgs_per_group,
        m_chunks: 1,
        k_merge,
        num_tiles: p.inter / 16,
        num_k_groups: num_kg,
        padded_k_groups: padded_kg,
        act_p0,
        act_p1,
        ..*p
    }
}

/// Finalize derived stride/tile fields on [`MoeGroupedDownStage1Params`].
#[expect(clippy::too_many_arguments, reason = "internal MoE POD builder")]
#[inline]
pub(crate) fn finalize_moe_grp_dn(
    p: &MoeGroupedDownStage1Params,
    qw_stride: u64,
    sc_stride: u64,
    wgs_per_group: i32,
    k_merge: i32,
    num_kg: i32,
    padded_kg: i32,
    zero_gs: bool,
    zero_bias: bool,
) -> MoeGroupedDownStage1Params {
    MoeGroupedDownStage1Params {
        experts_global_scales: if zero_gs { 0 } else { p.experts_global_scales },
        experts_bias: if zero_bias { 0 } else { p.experts_bias },
        expert_qw_stride: qw_stride,
        expert_sc_stride: sc_stride,
        wgs_per_group,
        m_chunks: 1,
        k_merge,
        num_n_tiles: p.hidden / 16,
        num_k_groups: num_kg,
        padded_k_groups: padded_kg,
        ..*p
    }
}

#[macro_export]
#[doc(hidden)]
macro_rules! define_kernel_facade {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Clone, Copy)]
        pub struct $name<'a>(pub(crate) &'a $crate::catalog::KernelCatalog);

        impl<'a> $name<'a> {
            /// Borrow the kernel facade over `catalog`.
            #[inline]
            pub const fn new(catalog: &'a $crate::catalog::KernelCatalog) -> Self {
                Self(catalog)
            }
        }
    };
}

/// Compactly defines `#[derive(Debug, Clone, Copy)]` public argument structs with per-field docs.
#[macro_export]
#[doc(hidden)]
macro_rules! define_args {
    (
        $(
            $(#[$meta:meta])*
            pub struct $name:ident {
                $($fdoc:literal $field:ident : $ty:ty),* $(,)?
            }
        )*
    ) => {
        $(
            $(#[$meta])*
            #[derive(Debug, Clone, Copy)]
            pub struct $name {
                $(
                    #[doc = $fdoc]
                    pub $field: $ty,
                )*
            }
        )*
    };
}

/// Resolves a kernel from [`crate::KernelCatalog`] (via `hot: HotKernel` or `esimd(unit, pats)`),
/// packs [`crate::LaunchArgs`] via [`crate::launch_args!`], enforces synthetic-buffer safety once,
/// and submits a 1D/2D/3D launch to a [`crate::ComputeSink`].
///
/// Crate-internal so raw kernel dispatch remains encapsulated inside `xedeek-l0`.
macro_rules! dispatch_kernel {
    (@submit $sink:expr, $k:expr, 1d($l:expr, $g:expr), $args:expr) => {{
        $crate::ops_common::check_sink_synthetic($sink, $args.has_synthetic())?;
        $sink.exec_1d($k, ($l) as u32, ($g) as u32, &$args)
    }};
    (@submit $sink:expr, $k:expr, 2d($l:expr, $g:expr), $args:expr) => {{
        $crate::ops_common::check_sink_synthetic($sink, $args.has_synthetic())?;
        $sink.exec_2d($k, $l, $g, &$args)
    }};
    (@submit $sink:expr, $k:expr, 1d($l:expr, $g:expr), $args:expr, $sig:expr, $wait:expr) => {{
        $crate::ops_common::check_sink_synthetic($sink, $args.has_synthetic())?;
        $sink.launch_1d($k, $l, $g, &$args, $sig, $wait)
    }};
    (@submit $sink:expr, $k:expr, 2d($l:expr, $g:expr), $args:expr, $sig:expr, $wait:expr) => {{
        $crate::ops_common::check_sink_synthetic($sink, $args.has_synthetic())?;
        $sink.launch_2d($k, $l, $g, &$args, $sig, $wait)
    }};
    (@submit $sink:expr, $k:expr, 3d($l:expr, $g:expr), $args:expr, $sig:expr, $wait:expr) => {{
        $crate::ops_common::check_sink_synthetic($sink, $args.has_synthetic())?;
        $sink.launch_kernel($k, $l, $g, &$args, $sig, $wait)
    }};
    ($cat:expr, $sink:expr, hot: $key:expr, $dim:tt($l:expr, $g:expr), [$($args:tt)*] $(, $sig:expr, $wait:expr)?) => {{
        let __k = $cat.hot_kernel($key)?;
        let __a = $crate::launch_args![$($args)*];
        $crate::dispatch_kernel!(@submit $sink, __k, $dim($l, $g), __a $(, $sig, $wait)?)
    }};
    ($cat:expr, $sink:expr, esimd($unit:expr, $pats:expr), $dim:tt($l:expr, $g:expr), [$($args:tt)*] $(, $sig:expr, $wait:expr)?) => {{
        let __k = $cat.esimd_kernel($unit, $pats)?;
        let __a = $crate::launch_args![$($args)*];
        $crate::dispatch_kernel!(@submit $sink, __k, $dim($l, $g), __a $(, $sig, $wait)?)
    }};
}
pub(crate) use dispatch_kernel;

/// Concise single-kernel POD parameter dispatch macro with optional non-null pointer guard.
///
/// Wraps `check_non_null_ptrs` + `dispatch_kernel!(..., [pod_struct: $pod], ...)` so simple
/// POD launchers avoid repetitive boilerplate while retaining full `PodAccess` hazard tracking.
macro_rules! dispatch_pod {
    ($cat:expr, $sink:expr, non_null($op:expr): [$($ptr:expr),* $(,)?], $($rest:tt)+) => {{
        $crate::ops_common::check_non_null_ptrs($op, &[$($ptr),*])?;
        $crate::dispatch_pod!($cat, $sink, $($rest)+)
    }};
    ($cat:expr, $sink:expr, hot: $key:expr, $dim:tt($l:expr, $g:expr), $pod:expr $(, $sig:expr, $wait:expr)?) => {
        $crate::dispatch_kernel!($cat, $sink, hot: $key, $dim($l, $g), [pod_struct: $pod] $(, $sig, $wait)?)
    };
    ($cat:expr, $sink:expr, esimd($unit:expr, $pats:expr), $dim:tt($l:expr, $g:expr), $pod:expr $(, $sig:expr, $wait:expr)?) => {
        $crate::dispatch_kernel!($cat, $sink, esimd($unit, $pats), $dim($l, $g), [pod_struct: $pod] $(, $sig, $wait)?)
    };
}
pub(crate) use dispatch_pod;
