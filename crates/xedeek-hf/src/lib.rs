//! Pure safe-Rust streaming HuggingFace Safetensors loader, lossless pre-quantized tile repacker,
//! and optional Hub downloader (`hub` feature) for XeDeek.
//!
//! Enforces `#![forbid(unsafe_code)]`, performs zero disk caching, and parallelizes weight
//! repacking/quantization across CPU cores via `rayon`.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]
#![warn(
    missing_docs,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools
)]

pub mod config_parse;
pub mod error;
#[path = "quant/fused_w13.rs"]
mod fused_w13;
pub mod gguf;
#[cfg(feature = "hub")]
pub mod hf;
pub mod load;
pub mod mflashkv;
#[path = "quant/mxfp4.rs"]
pub mod mxfp4;
pub use config_parse::precision;
#[path = "quant/prequant.rs"]
pub mod prequant;
#[path = "quant/quant_ext.rs"]
pub mod quant_ext;
pub mod safetensors;
pub mod source;
#[cfg(feature = "tokenizer")]
pub mod tokenizer;
#[cfg(feature = "vision")]
pub mod vision;
pub mod vocab;

pub use config_parse::draft_parse::should_offload_qwen4_mtp_experts;
pub use config_parse::sniffer;
pub use config_parse::{
    compute_hf_dir_fingerprint, detect_draft_family, detect_model_family, dir_has_embedded_mtp,
    dir_has_vision_weights, estimate_draft_vram_reserve_bytes, has_available_draft, inspect_hf_dir,
    inspect_hf_draft_dir, load_qwen4_mtp_manifest_and_vocab, resolve_tokenizer_path, HfDirManifest,
    HfDraftFamily, HfDynamicHcMeta, HfPleDtype, HfPleMeta, HfPleShardSpan, PleRamQuant,
    EXPECTED_MTP_TENSORS,
};
pub use error::HfError;
pub use fused_w13::{load_fused_w13_experts_layer, load_quantized_f32, load_quantized_linear};
pub use gguf::{
    compute_gguf_fingerprint, has_gguf_extension, is_gguf_model_path, is_mmproj_filename,
    parse_split_gguf_name, resolve_gguf_shards, GgmlType, GgufArray, GgufLoader, GgufTensorInfo,
    GgufValue, SplitGgufName,
};
#[cfg(feature = "hub")]
pub use hf::{
    select_gguf_repo_files, HfClient, RepoDownloadOptions, RepoDownloadProgress, RepoFileEntry,
    RepoProgressCallback,
};
pub use load::{
    concat_packed_linears, extract_pruned_lm_head_from_hf, f32_slice_to_f16_bits,
    load_conv1d_tap_major_f32, load_deinterleaved_q_gate, load_dynamic_hc, load_fused_gate_up,
    load_fused_qkv, load_linear, load_mla_kv_b_proj, load_moe_experts_layer, load_norm_f32,
    load_ple_meta, load_pruned_draft_lm_head_for_dirs, load_pruned_draft_vocab_map,
    load_tensor_f16_bytes, pack_f32_linear, pack_ple_ram_table, pack_w_uk_t_q8_g64,
    probe_expert_dtypes, probe_gate_up_dtype, probe_linear_dtype, probe_qkv_dtype,
    require_packed_experts, DynamicHcPacked, MlaKvBProjPacked, PackedExpertBank, PackedLinear,
    PleMetaPacked, PrunedDraftLmHead,
};
pub use mflashkv::{MFlashKvOverlay, MFlashKvOverlayLayer, MFLASHKV_LOOKAHEAD_LAYERS};
pub use mxfp4::{
    load_fused_qkv_bias_f16, load_fused_qkv_q8_padded_k, load_linear_q8_padded_k,
    load_mxfp4_experts_layer, load_nemochonk_mxfp4_experts_layer, PackedNemoChonkMxfp4Experts,
};
pub use prequant::{loader_has_nvfp4, loader_has_prequant, MoeQuantMode};
pub use quant_ext::{dequantize_ple_q8_row, fp8_e4m3fn_lut};
pub use safetensors::{write_safetensors, SafetensorsLoader, SafetensorsOutputTensor};
pub use source::{inspect_gguf, inspect_model_path, is_supported_model_path, CheckpointSource};
pub use vocab::{build_byte_level_vocab, byte_level_char, load_split_bpe_pruned_vocab_map};
