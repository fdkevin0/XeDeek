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
  kK8V4 = 2,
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

struct Mxfp8G32Spec {
  static constexpr int kGroupSize = 32;
  static constexpr int kKBlock = 32;
  static constexpr int kPackPerU32 = 4;
  static constexpr int kTileN = 16;
  static constexpr int kSubsPerGroup = kGroupSize / kPackPerU32;
  static constexpr int kU32PerTileGroup = 128;
  static constexpr int kScaleU8PerTileGroup = 16;
};

struct Q6KSpec {
  static constexpr int kGroupSize = 256;
  static constexpr int kKBlock = 256;
  static constexpr int kTileN = 16;
  static constexpr int kSubgroupsPerBlock = 16;
  static constexpr int kU32PerSubgroup = 48;
  static constexpr int kU32PerTileGroup = 768;
  static constexpr int kScaleU8PerTileGroup = 288;
};

struct Q5KSpec {
  static constexpr int kGroupSize = 256;
  static constexpr int kKBlock = 256;
  static constexpr int kTileN = 16;
  static constexpr int kSubblocksPerBlock = 8;
  static constexpr int kU32PerSubblock = 80;
  static constexpr int kU32PerTileGroup = 640;
  static constexpr int kScaleU8PerTileGroup = 320;
};

// Anchor one or more kernel launcher functions without repeating cast boilerplate.
template <typename... Fns>
inline void anchor_fns(void (**&out)(), Fns... fns) noexcept {
  ((*out++ = reinterpret_cast<void (*)()>(fns)), ...);
}

// Invoke `f(std::integral_constant<int, V>{})` for each compile-time integer constant `V`.
template <int... Vs, typename F>
inline void for_each_c(F&& f) {
  (f(std::integral_constant<int, Vs>{}), ...);
}

}  // namespace xedeek

#include "kernels/esimd_pod_abi_gen.hpp"
