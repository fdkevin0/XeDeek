//! Native `W4A16_G32_ASYM` (`5.00 bpw`) dense linear and fused gate+up SwiGLU kernel launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hazard::bytes_2d_i32;
use crate::hot_kernels::HotKernel;
use crate::ops_common::{ceil_div, clamp_split_k_pow2, wg_tiles_slm, SplitKPolicy};
use crate::pack::pod_abi::{FusedGateUpSiluPrefillSlmParams, W4a16G32AsymLinearParams};
use crate::{define_kernel_facade, dispatch_kernel, dispatch_pod, ensure_l0_arg};

define_kernel_facade!(
    /// Zero-cost borrowed facade for `W4A16_G32_ASYM` dense linear and fused gate+up SwiGLU kernels.
    W4a16G32AsymKernels
);

#[inline]
const fn padded_k_groups(k: i32) -> i32 {
    ceil_div(k, 64) * 2
}

impl W4a16G32AsymKernels<'_> {
    /// Launch unified `W4A16_G32_ASYM` linear projection `Y[m, n] = X[m, k] * W^T + residual_add`.
    #[expect(clippy::too_many_arguments, reason = "hot 8-arg linear kernel")]
    pub fn w4a16_g32_asym_linear<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scale_min: u64,
        y: u64,
        m: i32,
        n: i32,
        k: i32,
        residual_add: Option<u64>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_w4a16_g32_asym_dims("w4a16_g32_asym_linear", m, n, k)?;
        let (num_n_tiles, active_kg, padded_kg) = (n / 16, k / 32, padded_k_groups(k));
        let (xb, yb) = (bytes_2d_i32(m, k, 2), bytes_2d_i32(m, n, 2));
        if m == 1 {
            let sk = SplitKPolicy::linear_w4a16_g32_asym(n, k, 16);
            let sk_idx = HotKernel::w4a16_sk_idx(sk).unwrap_or(0);
            let wg_tiles = wg_tiles_slm(sk);
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::W4a16G32AsymGemvSlm { sk_idx },
                1d((wg_tiles * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
                [
                    i32: active_kg, i32: padded_kg, i32: num_n_tiles, r_ptr: (x, xb), r_ptr: qweight,
                    r_ptr: scale_min, r_opt: (residual_add, yb), w_ptr: (y, yb),
                ],
                signal, wait
            );
        }
        if m <= 8 {
            let sk = SplitKPolicy::linear_w4a16_g32_asym(n, k, 8);
            let sk_idx = HotKernel::q8_linear_sk_idx(sk).unwrap_or(0);
            let wg_tiles = 16 / sk;
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::W4a16G32AsymDpasVerify { m_idx: (m - 2) as usize, sk_idx },
                1d((wg_tiles * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
                [
                    i32: active_kg, i32: padded_kg, i32: num_n_tiles, r_ptr: (x, xb), i32: k,
                    r_ptr: qweight, r_ptr: scale_min, r_opt: (residual_add, yb), i32: n, w_ptr: (y, yb),
                ],
                signal, wait
            );
        }
        let mut params = W4a16G32AsymLinearParams {
            x,
            qweight,
            scale_min,
            residual_add: residual_add.unwrap_or(0),
            y,
            m,
            n,
            k,
            num_n_tiles,
            active_kg,
            padded_kg,
            num_m_wgs: 0,
            num_n_wgs: 0,
        };
        if m >= 32 {
            let (num_m_wgs, num_n_wgs) = (ceil_div(m, 128), ceil_div(num_n_tiles, 8));
            params.num_m_wgs = num_m_wgs;
            params.num_n_wgs = num_n_wgs;
            return dispatch_pod!(
                self.0, sink, hot: HotKernel::W4a16G32AsymDpasPrefillSlm,
                1d(32, (num_m_wgs * num_n_wgs) as u32), &params, signal, wait
            );
        }
        dispatch_pod!(
            self.0, sink, hot: HotKernel::W4a16G32AsymDpasPrefillSmall,
            2d((16, 1), (ceil_div(num_n_tiles, 16) as u32, ceil_div(m, 8) as u32)), &params, signal, wait
        )
    }

    /// Launch fused tile-interleaved (`2*nt = gate, 2*nt+1 = up`) `W4A16_G32_ASYM` Gate + Up + SwiGLU.
    #[expect(clippy::too_many_arguments, reason = "hot 8-arg fused gate+up kernel")]
    pub fn w4a16_g32_asym_fused_gate_up_silu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        qw_interleaved: u64,
        sm_interleaved: u64,
        out_mid: u64,
        m: i32,
        inter: i32,
        hidden: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_w4a16_g32_asym_dims("w4a16_g32_asym_fused_gate_up_silu", m, inter, hidden)?;
        let (num_tiles, active_kg, padded_kg) = (inter / 16, hidden / 32, padded_k_groups(hidden));
        let (xb, ob) = (bytes_2d_i32(m, hidden, 2), bytes_2d_i32(m, inter, 2));
        if m == 1 {
            let desired = if inter <= 512 && active_kg >= 16 {
                16
            } else {
                8
            };
            let sk = clamp_split_k_pow2(desired, active_kg);
            let sk_idx = HotKernel::silu_m1_sk_idx(sk).unwrap_or(0);
            let wg_tiles = if sk <= 4 { 32 / sk } else { 16 / sk };
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::W4a16G32AsymGateUpSiluM1 { sk_idx },
                1d((wg_tiles * sk) as u32, ceil_div(num_tiles, wg_tiles) as u32),
                [
                    i32: active_kg, i32: padded_kg, i32: num_tiles, r_ptr: (x, xb),
                    r_ptr: qw_interleaved, r_ptr: sm_interleaved, w_ptr: (out_mid, ob),
                ],
                signal, wait
            );
        }
        if m <= 8 {
            let sk = clamp_split_k_pow2(8, active_kg);
            let sk_idx = HotKernel::q8_linear_sk_idx(sk).unwrap_or(0);
            let wg_tiles = 16 / sk;
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::W4a16G32AsymGateUpSiluVerify { m_idx: (m - 2) as usize, sk_idx },
                1d((wg_tiles * sk) as u32, ceil_div(num_tiles, wg_tiles) as u32),
                [
                    i32: active_kg, i32: padded_kg, i32: num_tiles, r_ptr: (x, xb), i32: hidden,
                    r_ptr: qw_interleaved, r_ptr: sm_interleaved, i32: inter, w_ptr: (out_mid, ob),
                ],
                signal, wait
            );
        }
        if m >= 32 {
            let (num_m_wgs, num_n_wgs) = (ceil_div(m, 64), ceil_div(num_tiles, 4));
            let params = FusedGateUpSiluPrefillSlmParams {
                x,
                qw_interleaved,
                sc_interleaved: sm_interleaved,
                out_mid,
                m,
                inter,
                hidden,
                num_tiles,
                num_k_groups: active_kg,
                padded_k_groups: padded_kg,
                num_m_wgs,
                num_n_wgs,
            };
            return dispatch_pod!(
                self.0, sink, hot: HotKernel::W4a16G32AsymGateUpSiluPrefillSlm,
                1d(16, (num_m_wgs * num_n_wgs) as u32), &params, signal, wait
            );
        }
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::W4a16G32AsymGateUpSiluPrefillSmall,
            2d((16, 1), (ceil_div(num_tiles, 16) as u32, ceil_div(m, 8) as u32)),
            [
                i32: num_tiles, i32: m, i32: active_kg, i32: padded_kg, i32: hidden, r_ptr: (x, xb),
                r_ptr: qw_interleaved, r_ptr: sm_interleaved, i32: inter, w_ptr: (out_mid, ob),
            ],
            signal, wait
        )
    }
}

fn validate_w4a16_g32_asym_dims(name: &str, m: i32, n: i32, k: i32) -> L0Result<()> {
    ensure_l0_arg!(
        m > 0 && n > 0 && (n % 16) == 0 && k > 0 && (k % 32) == 0,
        "{name} requires m>0, n>0 (n%16==0), k>0 (k%32==0); got m={m}, n={n}, k={k}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_k_groups_and_dim_validation() {
        assert_eq!(padded_k_groups(32), 2);
        assert_eq!(padded_k_groups(64), 2);
        assert_eq!(padded_k_groups(96), 4);
        assert_eq!(padded_k_groups(2880), 90);
        assert!(validate_w4a16_g32_asym_dims("test", 1, 16, 32).is_ok());
        assert!(validate_w4a16_g32_asym_dims("test", 1, 16, 96).is_ok());
        assert!(validate_w4a16_g32_asym_dims("test", 1, 15, 64).is_err());
        assert!(validate_w4a16_g32_asym_dims("test", 1, 16, 48).is_err());
    }
}
