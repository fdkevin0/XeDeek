#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

namespace xedeek::esimd_lsc {

namespace esimd = sycl::ext::intel::esimd;

// ---------------------------------------------------------------------------
// Canonical ESIMD LSC alignment and L1/L2 cache-hint property sets.
// Single source of truth replacing per-kernel ad-hoc `esimd::properties`.
// ---------------------------------------------------------------------------

// Alignment-only property sets (default cache policy / SLM / 8B OWORD guard).
inline constexpr esimd::properties kAlign4{esimd::alignment<4>};
inline constexpr esimd::properties kAlign8{esimd::alignment<8>};
inline constexpr esimd::properties kAlign16{esimd::alignment<16>};
inline constexpr esimd::properties kAlign32{esimd::alignment<32>};

// Cached loads: L1 cached, L2 cached.
inline constexpr esimd::properties kLoadCached4{
    esimd::alignment<4>,
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>,
};
inline constexpr esimd::properties kLoadCached8{
    esimd::alignment<8>,
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>,
};
inline constexpr esimd::properties kLoadCached16{
    esimd::alignment<16>,
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>,
};
inline constexpr esimd::properties kLoadCached32{
    esimd::alignment<32>,
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>,
};
inline constexpr esimd::properties kLoadCached64{
    esimd::alignment<64>,
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>,
};

// Streaming loads: L1 streaming, L2 cached.
inline constexpr esimd::properties kLoadStream4{
    esimd::alignment<4>,
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>,
};
inline constexpr esimd::properties kLoadStream16{
    esimd::alignment<16>,
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>,
};
inline constexpr esimd::properties kLoadStream32{
    esimd::alignment<32>,
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>,
};
inline constexpr esimd::properties kLoadStream64{
    esimd::alignment<64>,
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::cached>,
};

// Uncached streaming loads: L1 streaming, L2 uncached.
inline constexpr esimd::properties kLoadUncached32{
    esimd::alignment<32>,
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
};
inline constexpr esimd::properties kLoadUncached64{
    esimd::alignment<64>,
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
};

// Streaming stores: L1 streaming, L2 write_back.
inline constexpr esimd::properties kStoreStream8{
    esimd::alignment<8>,
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::write_back>,
};
inline constexpr esimd::properties kStoreStream16{
    esimd::alignment<16>,
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::write_back>,
};
inline constexpr esimd::properties kStoreStream32{
    esimd::alignment<32>,
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::write_back>,
};
inline constexpr esimd::properties kStoreStream64{
    esimd::alignment<64>,
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::write_back>,
};

// Write-back stores: L1 write_back, L2 write_back.
inline constexpr esimd::properties kStoreWb4{
    esimd::alignment<4>,
    esimd::cache_hint_L1<esimd::cache_hint::write_back>,
    esimd::cache_hint_L2<esimd::cache_hint::write_back>,
};
inline constexpr esimd::properties kStoreWb32{
    esimd::alignment<32>,
    esimd::cache_hint_L1<esimd::cache_hint::write_back>,
    esimd::cache_hint_L2<esimd::cache_hint::write_back>,
};

// Uncached-L2 streaming stores: L1 streaming, L2 uncached (direct coherent PCIe D2H SYSMEM writes).
// Uses L1 streaming rather than L1 uncached because DG2 IGC `-LSCFenceWA` injects a per-thread
// tile-scoped `send.ugm` fence at EOT for L1-bypassing (`uc`/`wt`) stores (~+89 us/iter stall),
// while `st.uc` still bypasses L3 completely with zero EOT tile fences.
inline constexpr esimd::properties kStoreUncached4{
    esimd::alignment<4>,
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
};
inline constexpr esimd::properties kStoreUncached16{
    esimd::alignment<16>,
    esimd::cache_hint_L1<esimd::cache_hint::streaming>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
};

// Compact SYCL 1D/2D `nd_range` constructors (preserves caller lambda kernel names).
inline sycl::nd_range<1> nd_range_1d(size_t num_wgs, size_t local) {
  return sycl::nd_range<1>(sycl::range<1>(num_wgs * local), sycl::range<1>(local));
}

inline sycl::nd_range<2> nd_range_2d(size_t g0, size_t g1, size_t l0, size_t l1) {
  return sycl::nd_range<2>(sycl::range<2>(g0, g1), sycl::range<2>(l0, l1));
}

}  // namespace xedeek::esimd_lsc
