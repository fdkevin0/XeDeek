//! Pure safe-Rust streaming HuggingFace Safetensors loader, lossless pre-quantized tile repacker,
//! and optional Hub downloader (`hub` feature) for XeDeek.
//!
//! Enforces `#![forbid(unsafe_code)]`, performs zero disk caching, and parallelizes weight
//! repacking/quantization across CPU cores via `rayon`.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]
#![warn(missing_docs)]

pub mod config_parse;
mod draft_parse;
pub mod error;
#[cfg(feature = "hub")]
pub mod hf;
pub mod inkling;
pub mod load;
mod manifest;
pub mod mxfp4;
pub mod prequant;
pub mod quant_ext;
pub mod safetensors;
#[cfg(feature = "tokenizer")]
pub mod tokenizer;
#[cfg(feature = "vision")]
pub mod vision;
pub mod vocab;

pub use config_parse::{
    compute_hf_dir_fingerprint, detect_draft_family, detect_model_family, dir_has_dspark_mtp,
    dir_has_embedded_mtp, dir_has_vision_weights, estimate_draft_vram_reserve_bytes,
    has_available_draft, inspect_hf_dir, inspect_hf_draft_dir, load_qwen4_mtp_manifest_and_vocab,
    parse_fp8_block_size, parse_qwen4_mtp_config, resolve_tokenizer_path, HfDirManifest,
    HfDraftFamily, HfDynamicHcMeta, HfPleDtype, HfPleMeta, HfPleShardSpan, PleRamQuant,
    Qwen4MtpManifest, EXPECTED_MTP_TENSORS, VISUAL_PREFIX,
};
pub use draft_parse::should_offload_qwen4_mtp_experts;
pub use error::HfError;
#[cfg(feature = "hub")]
pub use hf::{
    resolve_hf_endpoint, resolve_local_model_dir, resolve_repo_base_url, validate_http_url,
    HfClient, RepoDownloadOptions, RepoDownloadProgress, RepoDownloadReport, RepoFileEntry,
    RepoProgressCallback, DEFAULT_HF_ENDPOINT, DEFAULT_REPO_INCLUDE_PATTERNS,
    MODELSCOPE_API_BASE_URL, MODELSCOPE_BASE_URL,
};
pub use inkling::{
    extract_inkling_pruned_lm_head, load_dspark_mtp_weights, load_inkling_experts_layer,
    load_inkling_f32, load_inkling_linear, DsparkLayerPacked, DsparkMtpPacked,
};
pub use load::{
    concat_packed_linears, extract_pruned_lm_head_from_hf, f32_slice_to_f16_bits,
    load_conv1d_tap_major_f32, load_deinterleaved_q_gate, load_dynamic_hc, load_fused_gate_up,
    load_fused_qkv, load_linear, load_mla_kv_b_proj, load_moe_experts_layer, load_norm_f32,
    load_ple_meta, load_ple_proj, load_pruned_draft_lm_head_for_dirs, load_pruned_draft_vocab_map,
    load_tensor_f16_bytes, pack_f32_linear, pack_ple_ram_table, pack_w_uk_t_q8_g64,
    probe_expert_dtypes, probe_gate_up_dtype, probe_linear_dtype, probe_qkv_dtype, DynamicHcPacked,
    MlaKvBProjPacked, PackedExpertBank, PackedLinear, PleMetaPacked, PleProjPacked,
    PrunedDraftLmHead,
};
pub use mxfp4::{
    load_fused_qkv_bias_f16, load_fused_qkv_q8_padded_k, load_linear_q8_padded_k,
    load_mxfp4_experts_layer, PackedMxfp4Experts,
};
pub use prequant::{
    concat_nvfp4_rows, concat_w4a16_rows, deinterleave_nvfp4_q_gate, deinterleave_w4a16_q_gate,
    detect_prequant_format, infer_prequant_moe_mode, load_linear_as_w4a16, load_nvfp4_matrix,
    load_prequant_matrix, loader_has_nvfp4, loader_has_prequant, validate_autoround_object,
    ConcatNvfp4Rows, LinearQuantPolicy, MoeQuantMode, PackedMatrix, PackedNvfp4Matrix,
    PackedW4Matrix, PreQuantFormat,
};
pub use quant_ext::{dequantize_ple_q8_row, fp8_e4m3fn_lut};
pub use safetensors::{
    decode_safetensors_f32, decode_safetensors_to_f16_bytes_checked,
    parse_safetensors_header_bytes, read_safetensors_header, validate_safe_rel_path,
    write_safetensors, SafetensorInfo, SafetensorsHeader, SafetensorsLoader,
    SafetensorsOutputTensor, TensorFileSpan, EXTRA_TENSORS_FILENAME, MTP_TENSORS_FILENAME,
};
pub use vocab::{
    build_bpe_char_to_byte, build_pruned_vocab_map, build_split_bpe_pruned_vocab_map,
    decode_bpe_token, is_cjk_text, load_split_bpe_pruned_vocab_map, VocabPruneStats,
    VocabPruneStrategy,
};
