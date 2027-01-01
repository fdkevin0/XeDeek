//! Pure safe-Rust streaming HuggingFace Safetensors loader, lossless pre-quantized tile repacker,
//! and optional Hub downloader (`hub` feature) for XeDeek.
//!
//! Enforces `#![forbid(unsafe_code)]`, performs zero disk caching, and parallelizes weight
//! repacking/quantization across CPU cores via `rayon`.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

pub mod config_parse;
pub mod error;
#[path = "quant/fused_w13.rs"]
mod fused_w13;
pub mod gguf;
#[cfg(feature = "hub")]
pub mod hf;
pub mod hf_cache;
#[path = "load/facade.rs"]
pub mod load;
#[path = "load/extras.rs"]
mod load_extras;
#[path = "load/linear.rs"]
mod load_linear;
#[path = "load/moe.rs"]
mod load_moe;
#[path = "load/probe.rs"]
mod load_probe;
#[path = "load/tensor.rs"]
mod load_tensor;
#[path = "load/types.rs"]
mod load_types;
#[path = "quant/mone.rs"]
pub mod mone;
#[path = "quant/mxfp4.rs"]
pub mod mxfp4;
#[path = "quant/prequant.rs"]
pub mod prequant;
#[path = "quant/quant_ext.rs"]
pub mod quant_ext;
pub mod safetensors;
pub mod source;
pub mod vocab;

pub use config_parse::draft_parse::{
    load_pruned_draft_vocab_map, should_offload_embedded_mtp_experts,
};
pub use config_parse::sniffer;
pub use config_parse::{
    compute_hf_dir_fingerprint, detect_draft_family, detect_model_family, dir_has_embedded_mtp,
    dir_has_vision_weights, estimate_draft_vram_reserve_bytes, has_available_draft, inspect_hf_dir,
    inspect_hf_draft_dir, load_embedded_mtp_manifest_and_vocab, resolve_tokenizer_path,
    EmbeddedMtpManifest, HfDirManifest, HfDraftFamily, HfDynamicHcMeta, HfPleDtype, HfPleMeta,
    HfPleScaleSpan, HfPleShardSpan, PleRamQuant, EXPECTED_MTP_TENSORS,
};
pub use error::HfError;
pub use fused_w13::{
    load_fused_w13_experts_layer, load_quantized_f32, load_quantized_linear,
    loader_has_fused_mxfp8_experts,
};
pub use gguf::{
    compute_gguf_fingerprint, has_gguf_extension, is_external_ple_filename, is_gguf_model_path,
    is_mmproj_filename, parse_split_gguf_name, resolve_gguf_shards, GgmlType, GgufArray,
    GgufLoader, GgufTensorInfo, GgufValue, SplitGgufName,
};
#[cfg(feature = "hub")]
pub use hf::{
    build_native_tls_config, HfClient, HfRepoFile, HfRepoManifest, RepoDownloadOptions,
    RepoDownloadProgress, RepoDownloadReport, RepoProgressCallback,
};
pub use hf_cache::{
    discover_cached_hf_model, hf_repo_cache_dir, is_complete_safetensors_snapshot,
    link_snapshot_file, read_hf_ref, relative_blob_target, resolve_cached_snapshot_dir,
    sanitize_blob_id, sanitize_commit_hash, select_companion_external_ple_file,
    select_gguf_repo_files, sha256_file, validate_repo_id, write_hf_ref, CachedHfModel,
    RepoFileEntry, DEFAULT_HF_REVISION,
};
pub use load::{
    concat_packed_linears, f32_slice_to_f16_bits, load_conv1d_tap_major_f32,
    load_deinterleaved_q_gate, load_dynamic_hc, load_fused_gate_up, load_fused_qkv, load_linear,
    load_mla_kv_b_proj, load_moe_experts_layer, load_moe_experts_layer_with_mone, load_norm_f32,
    load_ple_meta, load_tensor_f16_bytes, pack_f32_linear, pack_w_uk_t_q8_g64, probe_expert_dtypes,
    probe_gate_up_dtype, probe_linear_dtype, probe_qkv_dtype, require_packed_experts,
    require_packed_experts_from, require_packed_experts_with_mone, DynamicHcPacked,
    MlaKvBProjPacked, PackedExpertBank, PackedLinear, PleMetaPacked,
};
pub use mone::{
    load_mone_novices_f32, load_mone_retained_map, parse_mone_retained_experts_json, MoneLayerMap,
    MoneRetainedMap, MONE_RETAINED_EXPERTS_FILE,
};
pub use mxfp4::{
    load_fused_qkv_bias_f16, load_mxfp4_experts_layer, load_nemochonk_mxfp4_experts_layer,
    PackedNemoChonkMxfp4Experts,
};
pub use prequant::{
    loader_has_fp8_per_channel, loader_has_mxfp8, loader_has_nvfp4, loader_has_prequant,
    MoeQuantMode,
};
pub use quant_ext::{dequantize_ple_q8_row, fp8_e4m3fn_lut};
pub use safetensors::{write_safetensors, SafetensorsLoader, SafetensorsOutputTensor};
pub use source::{
    extract_pruned_lm_head_from_hf, inspect_gguf, inspect_model_path, is_supported_model_path,
    load_pruned_draft_lm_head_for_dirs, pack_ple_ram_table, CheckpointSource, PrunedDraftLmHead,
};
pub use vocab::{byte_level_char, load_split_bpe_pruned_vocab_map};
