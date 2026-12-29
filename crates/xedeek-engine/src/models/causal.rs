//! Shared causal execution boilerplate: chunked prefill loop and L1 token tracking.

pub(crate) use crate::causal_target::rmsnorm_f16_typed;
use crate::EngineError;

/// Updates contiguous L1 resident token prefix history after executing `[pos_start..pos_start+m)`.
pub(crate) fn update_l1_cached_tokens(cached: &mut Vec<i32>, pos_start: usize, tokens: &[i32]) {
    if pos_start <= cached.len() {
        cached.truncate(pos_start);
        cached.extend_from_slice(tokens);
    } else {
        cached.clear();
    }
}

/// Runs a chunked prefill loop across `tokens` in `chunk_m`-bounded chunks, forwarding
/// `compute_last` and `want_logits` only on the final chunk.
pub(crate) fn run_prefill_chunks(
    label: &str,
    tokens: &[i32],
    pos_start: usize,
    bounds: (usize, usize),
    compute_last: bool,
    want_logits: bool,
    mut run_chunk: impl FnMut(&[i32], usize, bool, bool) -> Result<(i32, Option<Vec<f32>>), EngineError>,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let (max_ctx, chunk_m) = bounds;
    if tokens.is_empty() || pos_start + tokens.len() > max_ctx {
        return Err(EngineError::Runtime(format!(
            "{label}::prefill invalid len={} pos={pos_start} max_ctx={max_ctx}",
            tokens.len()
        )));
    }
    let (mut out, mut off) = ((0i32, None), 0usize);
    while off < tokens.len() {
        let take = (tokens.len() - off).min(chunk_m);
        let is_last = off + take == tokens.len();
        out = run_chunk(
            &tokens[off..off + take],
            pos_start + off,
            compute_last && is_last,
            want_logits && is_last,
        )?;
        off += take;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::causal_target::DevSlice;
    use xedeek_gpu::{DeviceArena, KernelCatalog, RecordingComputeSink};

    #[test]
    fn rmsnorm_f16_typed_enforces_arena_id_and_disjoint_workspace_borrows() {
        let cat = KernelCatalog::mock_all();
        let mut sink = RecordingComputeSink::strict();

        let mut ws = DeviceArena::new();
        let x_alloc = ws.reserve(2 * 256 * 2).unwrap();
        let out_alloc = ws.reserve(2 * 256 * 2).unwrap();
        ws.materialize_synthetic(0x1000_0000).unwrap();
        sink.register_range("ws", 0x1000_0000, ws.total_reserved_bytes() as u64)
            .unwrap();

        let mut weights = DeviceArena::new();
        let w_alloc = weights.reserve(256 * 4).unwrap();
        weights.materialize_synthetic(0x2000_0000).unwrap();
        sink.register_range("w", 0x2000_0000, weights.total_reserved_bytes() as u64)
            .unwrap();

        let x = DevSlice::from_alloc(&ws, x_alloc).unwrap();
        let out = DevSlice::from_alloc(&ws, out_alloc).unwrap();
        let w = DevSlice::from_alloc(&weights, w_alloc).unwrap();
        assert_eq!(x.arena_id(), Some(ws.arena_id()));
        assert_eq!(w.arena_id(), Some(weights.arena_id()));

        // Valid disjoint workspace + weight arena launch succeeds.
        rmsnorm_f16_typed(&cat, &mut sink, &mut ws, &weights, x, w, out, 2, 256, 1e-6).unwrap();
        assert_eq!(sink.launch_count(), 1);

        // Aliased x == out inside ws_arena is rejected by ArenaAccess.
        assert!(
            rmsnorm_f16_typed(&cat, &mut sink, &mut ws, &weights, x, w, x, 2, 256, 1e-6).is_err()
        );

        // Cross-arena handle (weight slice passed as workspace x) is rejected via ArenaId.
        assert!(
            rmsnorm_f16_typed(&cat, &mut sink, &mut ws, &weights, w, w, out, 2, 256, 1e-6).is_err()
        );

        // Null DevSlice (no ArenaId) is rejected.
        assert!(rmsnorm_f16_typed(
            &cat,
            &mut sink,
            &mut ws,
            &weights,
            DevSlice::null(),
            w,
            out,
            2,
            256,
            1e-6
        )
        .is_err());

        // Stale DevSlice after ws.reset() is rejected via rotated ArenaId.
        ws.reset().unwrap();
        let _ = ws.reserve(2 * 256 * 2).unwrap();
        ws.materialize_synthetic(0x3000_0000).unwrap();
        assert!(
            rmsnorm_f16_typed(&cat, &mut sink, &mut ws, &weights, x, w, out, 2, 256, 1e-6).is_err()
        );
        assert_eq!(sink.launch_count(), 1);
    }

    #[test]
    fn dev_slice_checked_offset_and_addr_enforce_bounds_and_arena_id() {
        let mut arena_a = DeviceArena::new();
        let alloc_a = arena_a.reserve(512).unwrap();
        arena_a.materialize_synthetic(0x1000_0000).unwrap();

        let mut arena_b = DeviceArena::new();
        let _ = arena_b.reserve(512).unwrap();
        arena_b.materialize_synthetic(0x2000_0000).unwrap();

        let sl = DevSlice::from_alloc(&arena_a, alloc_a).unwrap();
        assert_eq!(sl.checked_addr(&arena_a, 512).unwrap(), sl.addr());
        let sub = sl.checked_offset_bytes(256).unwrap();
        assert_eq!(sub.inner_off(), 256);
        assert_eq!(sub.checked_addr(&arena_a, 256).unwrap(), sl.addr() + 256);

        // Null slice rejected by both checked_offset_bytes and checked_addr.
        assert!(DevSlice::null().checked_offset_bytes(0).is_err());
        assert!(DevSlice::null().checked_addr(&arena_a, 1).is_err());

        // Out-of-bounds offset and length rejected.
        assert!(sl.checked_offset_bytes(513).is_err());
        assert!(sub.checked_addr(&arena_a, 257).is_err());

        // Wrong ArenaId rejected.
        assert!(sl.checked_addr(&arena_b, 64).is_err());

        // Stale slice after reset() rejected via rotated ArenaId.
        arena_a.reset().unwrap();
        let _ = arena_a.reserve(512).unwrap();
        arena_a.materialize_synthetic(0x3000_0000).unwrap();
        assert!(sl.checked_addr(&arena_a, 64).is_err());
    }
}
