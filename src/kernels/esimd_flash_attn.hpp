#pragma once

#include <cstdint>
#include <string_view>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"

namespace xedeek::kernels {

sycl::event launch_gqa_flash_decoding(sycl::queue& q, const sycl::half* q_rot,
                                      const int8_t* k_pages, const sycl::half* k_scales,
                                      const int8_t* v_pages, const sycl::half* v_scales,
                                      const int32_t* page_table, sycl::half* attn_out, int m,
                                      int pos_start_imm, const int32_t* pos_start_dev, int n_heads,
                                      int n_kv_heads, int kv_cap = 0,
                                      KvQuantMode kv_quant = KvQuantMode::kQ8_0);

struct PrefillAttentionArgs {
  const sycl::half* q_rot;
  const int8_t* k_pages;
  const sycl::half* k_scales;
  const int8_t* v_pages;
  const sycl::half* v_scales;
  const int32_t* page_table;
  sycl::half* attn_out;
  int m;
  int pos_start;
  int n_heads;
  int n_kv_heads;
  KvQuantMode kv_quant = KvQuantMode::kQ8_0;
};

class PrefillAttentionBackend {
 public:
  virtual ~PrefillAttentionBackend() = default;
  virtual std::string_view name() const = 0;
  virtual sycl::event forward(sycl::queue& q, const PrefillAttentionArgs& args) = 0;
};

class EsimdPagedPrefillAttention final : public PrefillAttentionBackend {
 public:
  std::string_view name() const override { return "esimd_paged_prefill"; }
  sycl::event forward(sycl::queue& q, const PrefillAttentionArgs& args) override;
};

class EsimdXmxPrefillAttention final : public PrefillAttentionBackend {
 public:
  std::string_view name() const override { return "esimd_xmx_prefill"; }
  sycl::event forward(sycl::queue& q, const PrefillAttentionArgs& args) override;
};

}  // namespace xedeek::kernels
