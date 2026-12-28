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

// Uncached stores: L1 uncached, L2 uncached (direct coherent PCIe D2H SYSMEM writes).
inline constexpr esimd::properties kStoreUncached4{
    esimd::alignment<4>,
    esimd::cache_hint_L1<esimd::cache_hint::uncached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
};
inline constexpr esimd::properties kStoreUncached16{
    esimd::alignment<16>,
    esimd::cache_hint_L1<esimd::cache_hint::uncached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
};

}  // namespace xedeek::esimd_lsc
