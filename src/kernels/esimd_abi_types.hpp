#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace xedeek {

// Standalone device-kernel ABI types decoupled from legacy `src/common/` headers.
// Preserves exact C++ type identities and `_ZTS...` mangled `.ze_info` symbols.

enum class KvQuantMode : uint32_t {
  kQ8_0 = 0,
  kQ4_0 = 1,
};

enum class AttnGateType : uint32_t {
  kNone = 0,
  kSwish = 1,
  kSigmoid = 2,
};

struct W4A16G128Spec {
  static constexpr int kGroupSize = 128;
  static constexpr int kPackPerU32 = 8;
  static constexpr int kSubsPerGroup = kGroupSize / kPackPerU32;
  static constexpr int kTileN = 16;
  static constexpr int kZeroOffset = 8;

  [[nodiscard]] static constexpr size_t qweight_u32_count(int n, int k) noexcept {
    return static_cast<size_t>(n) * static_cast<size_t>(k) / kPackPerU32;
  }

  [[nodiscard]] static constexpr size_t scale_f16_count(int n, int k) noexcept {
    return static_cast<size_t>(n) * static_cast<size_t>(k / kGroupSize);
  }
};

struct W3A16G64Spec {
  static constexpr int kGroupSize = 64;
  static constexpr int kTileN = 16;
  static constexpr int kLo2SubsPerGroup = 4;
  static constexpr int kHi1SubsPerGroup = 2;
  static constexpr int kLo2U32PerGroup = 64;
  static constexpr int kHi1U32PerGroup = 32;
  static constexpr int kU32PerTileGroup = 96;
  static constexpr int kZeroOffset = 4;
  static constexpr int kQMin = -4;
  static constexpr int kQMax = 3;
  static constexpr float kZeroPoint = 4.0f;

  [[nodiscard]] static constexpr size_t qweights_u32_count(int n, int k) noexcept {
    return static_cast<size_t>(n / kTileN) * static_cast<size_t>(k / kGroupSize) *
           static_cast<size_t>(kU32PerTileGroup);
  }

  [[nodiscard]] static constexpr size_t scales_f16_count(int n, int k) noexcept {
    return static_cast<size_t>(n) * static_cast<size_t>(k / kGroupSize);
  }
};

struct Q8G128Spec {
  static constexpr int kGroupSize = 128;
  static constexpr int kPackPerU32 = 4;
  static constexpr int kSubsPerGroup = kGroupSize / kPackPerU32;
  static constexpr int kTileN = 16;
};

struct Nvfp4G16Spec {
  static constexpr int kGroupSize = 16;
  static constexpr int kKBlock = 64;
  static constexpr int kGroupsPerKBlock = kKBlock / kGroupSize;
  static constexpr int kPackPerU32 = 8;
  static constexpr int kSubsPerGroup = kGroupSize / kPackPerU32;
  static constexpr int kSubsPerKBlock = kKBlock / kPackPerU32;
  static constexpr int kTileN = 16;

  [[nodiscard]] static constexpr size_t qweight_u32_count(int n, int k) noexcept {
    return static_cast<size_t>(n) * static_cast<size_t>(k) / kPackPerU32;
  }

  [[nodiscard]] static constexpr size_t scale_u8_count(int n, int k) noexcept {
    return static_cast<size_t>(n) * static_cast<size_t>(k / kGroupSize);
  }
};

struct Mxfp4G32Spec {
  static constexpr int kGroupSize = 32;
  static constexpr int kKBlock = 64;
  static constexpr int kGroupsPerKBlock = kKBlock / kGroupSize;
  static constexpr int kPackPerU32 = 8;
  static constexpr int kSubsPerGroup = kGroupSize / kPackPerU32;
  static constexpr int kSubsPerKBlock = kKBlock / kPackPerU32;
  static constexpr int kTileN = 16;

  [[nodiscard]] static constexpr size_t qweight_u32_count(int n, int k) noexcept {
    return static_cast<size_t>(n) * static_cast<size_t>(k) / kPackPerU32;
  }

  [[nodiscard]] static constexpr size_t scale_u8_count(int n, int k) noexcept {
    return static_cast<size_t>(n) * static_cast<size_t>(k / kGroupSize);
  }
};

struct W4A16G32AsymSpec {
  static constexpr int kGroupSize = 32;
  static constexpr int kKBlock = 64;
  static constexpr int kGroupsPerKBlock = kKBlock / kGroupSize;
  static constexpr int kPackPerU32 = 8;
  static constexpr int kTileN = 16;
  static constexpr int kSubsPerGroup = kGroupSize / kPackPerU32;
  static constexpr int kSubsPerKBlock = kKBlock / kPackPerU32;
  static constexpr int kU32PerTileGroup = 64;
  static constexpr int kU32PerTileKBlock = 128;
  static constexpr int kScaleMinF16PerTileGroup = 32;
  static constexpr int kScaleMinF16PerTileKBlock = 64;

  [[nodiscard]] static constexpr size_t num_k_blocks(int k) noexcept {
    return static_cast<size_t>((k + kKBlock - 1) / kKBlock);
  }

  [[nodiscard]] static constexpr size_t padded_k_groups(int k) noexcept {
    return num_k_blocks(k) * static_cast<size_t>(kGroupsPerKBlock);
  }

  [[nodiscard]] static constexpr size_t qweight_tile_u32_stride(int k) noexcept {
    return num_k_blocks(k) * static_cast<size_t>(kU32PerTileKBlock);
  }

  [[nodiscard]] static constexpr size_t scale_min_tile_f16_stride(int k) noexcept {
    return padded_k_groups(k) * static_cast<size_t>(kScaleMinF16PerTileGroup);
  }

  [[nodiscard]] static constexpr size_t qweight_u32_count(int n, int k) noexcept {
    return static_cast<size_t>(n / kTileN) * qweight_tile_u32_stride(k);
  }

  [[nodiscard]] static constexpr size_t scale_min_f16_count(int n, int k) noexcept {
    return static_cast<size_t>(n / kTileN) * scale_min_tile_f16_stride(k);
  }
};

// ---------------------------------------------------------------------------
// Host-device POD ABI structs shared with Rust (`xedeek-l0`, `xedeek-engine`).
// All padding fields are explicit and layouts are enforced via static_assert.
// ---------------------------------------------------------------------------

// 40-byte by-value 3-way planar split output descriptor for W4A16_G128 linear kernels.
struct PlanarSplit3 {
  void* y0 = nullptr;
  void* y1 = nullptr;
  void* y2 = nullptr;
  int32_t n0 = 0;
  int32_t n1 = 0;
  int32_t n2 = 0;
  uint32_t pad = 0;
};

static_assert(std::is_trivially_copyable_v<PlanarSplit3>);
static_assert(sizeof(PlanarSplit3) == 40);
static_assert(alignof(PlanarSplit3) == 8);
static_assert(offsetof(PlanarSplit3, y0) == 0);
static_assert(offsetof(PlanarSplit3, y1) == 8);
static_assert(offsetof(PlanarSplit3, y2) == 16);
static_assert(offsetof(PlanarSplit3, n0) == 24);
static_assert(offsetof(PlanarSplit3, n1) == 28);
static_assert(offsetof(PlanarSplit3, n2) == 32);
static_assert(offsetof(PlanarSplit3, pad) == 36);

// 13,860-byte device-side POD metadata for M=1..8 grouped hot-expert MoE dispatch.
struct DeviceHotBatchMeta {
  static constexpr int kMaxM = 8;
  static constexpr int kMaxTopK = 16;
  static constexpr int kMaxGroups = kMaxM * kMaxTopK;  // 128
  int32_t group_slots[kMaxGroups];
  int32_t group_tok_cnt[kMaxGroups];
  int32_t group_tok_ids[kMaxGroups * kMaxM];
  int32_t group_pair_ids[kMaxGroups * kMaxM];
  float group_tok_wts[kMaxGroups * kMaxM];
  int32_t tok_hot_cnt[kMaxM];
  int32_t tok_hot_pair_ids[kMaxM * kMaxTopK];
  int32_t num_groups;
};

static_assert(std::is_trivially_copyable_v<DeviceHotBatchMeta>);
static_assert(sizeof(DeviceHotBatchMeta) == 13860);
static_assert(alignof(DeviceHotBatchMeta) == 4);
static_assert(offsetof(DeviceHotBatchMeta, group_slots) == 0);
static_assert(offsetof(DeviceHotBatchMeta, group_tok_cnt) == 512);
static_assert(offsetof(DeviceHotBatchMeta, group_tok_ids) == 1024);
static_assert(offsetof(DeviceHotBatchMeta, group_pair_ids) == 5120);
static_assert(offsetof(DeviceHotBatchMeta, group_tok_wts) == 9216);
static_assert(offsetof(DeviceHotBatchMeta, tok_hot_cnt) == 13312);
static_assert(offsetof(DeviceHotBatchMeta, tok_hot_pair_ids) == 13344);
static_assert(offsetof(DeviceHotBatchMeta, num_groups) == 13856);

// 24-byte per-layer device pointer table entry for fused multi-layer GDN replay.
struct GdnReplayLayerPtrs {
  const float* conv_w = nullptr;   // [4, channels] FP32
  const float* a_log = nullptr;    // [num_v_heads] FP32
  const float* dt_bias = nullptr;  // [num_v_heads] FP32
};

static_assert(std::is_trivially_copyable_v<GdnReplayLayerPtrs>);
static_assert(sizeof(GdnReplayLayerPtrs) == 24);
static_assert(alignof(GdnReplayLayerPtrs) == 8);
static_assert(offsetof(GdnReplayLayerPtrs, conv_w) == 0);
static_assert(offsetof(GdnReplayLayerPtrs, a_log) == 8);
static_assert(offsetof(GdnReplayLayerPtrs, dt_bias) == 16);

// 16-byte device step buffer for QSA graph-captured indexer & sparse gather attention.
struct QsaStepBuffer {
  int32_t pos = 0;    // Current token position (0-based)
  int32_t n_kv = 0;   // Total KV tokens available (pos + 1)
  int32_t n_bid = 0;  // Compressed indexer blocks: ceil(n_kv / compress)
  int32_t width = 0;  // Selected sparse KV token count written by indexer (<= budget)
};

static_assert(std::is_trivially_copyable_v<QsaStepBuffer>);
static_assert(sizeof(QsaStepBuffer) == 16);
static_assert(alignof(QsaStepBuffer) == 4);
static_assert(offsetof(QsaStepBuffer, pos) == 0);
static_assert(offsetof(QsaStepBuffer, n_kv) == 4);
static_assert(offsetof(QsaStepBuffer, n_bid) == 8);
static_assert(offsetof(QsaStepBuffer, width) == 12);

}  // namespace xedeek
