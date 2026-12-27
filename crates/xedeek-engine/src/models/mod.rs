//! Model-family inference runners and shared causal/MoE/NVMe/loader primitives.

pub(crate) mod causal;
pub mod cpu_ref;
#[cfg(test)]
pub(crate) mod offline_harness;

pub mod compiled;
pub mod inkling;
pub mod mla_moe;
pub mod nemochonk;
pub mod paged_causal;

/// Generates standard [`crate::causal_target::CausalTarget`] forwarding methods inside an `impl` block.
macro_rules! causal_target_methods {
    () => {};
    (load_ms($s:ident => $body:expr); $($rest:tt)*) => {
        fn load_ms(&$s) -> f64 { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (enter_idle($s:ident => $body:expr); $($rest:tt)*) => {
        fn enter_idle(&mut $s) -> Result<(), $crate::EngineError> { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (reset_state($s:ident => $body:expr); $($rest:tt)*) => {
        fn reset_state(&mut $s) -> Result<(), $crate::EngineError> { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (prefill($s:ident, $ids:ident, $pos:ident, $cl:ident, $wl:ident => $body:expr); $($rest:tt)*) => {
        fn prefill(
            &mut $s,
            $ids: &[i32],
            $pos: usize,
            $cl: bool,
            $wl: bool,
        ) -> Result<(i32, Option<Vec<f32>>), $crate::EngineError> { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (decode_one($s:ident, $tok:ident, $pos:ident, $wl:ident => $body:expr); $($rest:tt)*) => {
        fn decode_one(
            &mut $s,
            $tok: i32,
            $pos: usize,
            $wl: bool,
        ) -> Result<(i32, Option<Vec<f32>>), $crate::EngineError> { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (verify_batch_topk64($s:ident, $t:ident, $p:ident, $a:ident, $c:ident, $v:ident, $i:ident => $body:expr); $($rest:tt)*) => {
        fn verify_batch_topk64(
            &mut $s,
            $t: &[i32],
            $p: usize,
            $a: &[u32],
            $c: bool,
            $v: &mut [f32],
            $i: &mut [i32],
        ) -> Result<u64, $crate::EngineError> { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (commit_verify($s:ident, $n:ident => $body:expr); $($rest:tt)*) => {
        fn commit_verify(&mut $s, $n: usize) -> Result<(), $crate::EngineError> { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (max_batch_size($s:ident => $body:expr); $($rest:tt)*) => {
        fn max_batch_size(&$s) -> usize { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (can_fit_slot($s:ident, $slot:ident, $n:ident => $body:expr); $($rest:tt)*) => {
        fn can_fit_slot(&$s, $slot: usize, $n: usize) -> bool { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (reset_slot($s:ident, $slot:ident => $body:expr); $($rest:tt)*) => {
        fn reset_slot(&mut $s, $slot: usize) -> Result<(), $crate::EngineError> { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (slot0_prefix_forward; $($rest:tt)*) => {
        fn try_restore_prefix(
            &mut self,
            prompt_ids: &[i32],
            max_restore_tokens: usize,
            need_logits: bool,
        ) -> Result<$crate::causal_target::PrefixRestore, $crate::EngineError> {
            self.try_restore_prefix_slot(0, prompt_ids, max_restore_tokens, need_logits)
        }
        fn save_prefix_checkpoint(&mut self, tokens: &[i32]) -> Result<(), $crate::EngineError> {
            self.save_prefix_checkpoint_slot(0, tokens)
        }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (clear_prefix_cache($s:ident => $body:expr); $($rest:tt)*) => {
        fn clear_prefix_cache(&mut $s) { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (try_restore_prefix_slot($s:ident, $slot:ident, $ids:ident, $max_t:ident, $nl:ident => $body:expr); $($rest:tt)*) => {
        fn try_restore_prefix_slot(
            &mut $s,
            $slot: usize,
            $ids: &[i32],
            $max_t: usize,
            $nl: bool,
        ) -> Result<$crate::causal_target::PrefixRestore, $crate::EngineError> { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (save_prefix_checkpoint_slot($s:ident, $slot:ident, $ids:ident => $body:expr); $($rest:tt)*) => {
        fn save_prefix_checkpoint_slot(
            &mut $s,
            $slot: usize,
            $ids: &[i32],
        ) -> Result<(), $crate::EngineError> { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (prefill_chunk_slot($s:ident, $slot:ident, $ids:ident, $pos:ident, $cl:ident, $wl:ident => $body:expr); $($rest:tt)*) => {
        fn prefill_chunk_slot(
            &mut $s,
            $slot: usize,
            $ids: &[i32],
            $pos: usize,
            $cl: bool,
            $wl: bool,
        ) -> Result<(i32, Option<Vec<f32>>), $crate::EngineError> { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (decode_batch_topk64($s:ident, $sl:ident, $t:ident, $p:ident, $v:ident, $i:ident => $body:expr); $($rest:tt)*) => {
        fn decode_batch_topk64(
            &mut $s,
            $sl: &[usize],
            $t: &[i32],
            $p: &[usize],
            $v: &mut [f32],
            $i: &mut [i32],
        ) -> Result<(), $crate::EngineError> { $body }
        $crate::models::causal_target_methods! { $($rest)* }
    };
    (profile_decode_ops($s:ident => $rt:ident, $bytes:expr); $($rest:tt)*) => {
        fn profile_decode_ops(
            &mut $s,
            prompt_ids: &[i32],
            warmup_steps: usize,
            measure_steps: usize,
            measured_d2d_bw_gb_s: f64,
        ) -> Result<Option<$crate::telemetry::op_profiler::OpProfileReport>, $crate::EngineError> {
            $crate::causal_target::profile_causal_target_ops(
                $s,
                prompt_ids,
                warmup_steps,
                measure_steps,
                measured_d2d_bw_gb_s,
                |t| &mut t.$rt,
                $bytes,
            )
            .map(Some)
        }
        $crate::models::causal_target_methods! { $($rest)* }
    };
}
pub(crate) use causal_target_methods;
