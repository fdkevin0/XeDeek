//! Unified lossless pre-quantized Safetensors detection, validation, and bit-repacking.
//!
//! Supports Intel AutoRound (`auto-round`), symmetric GPTQ (`gptq`), Neural Magic / vLLM
//! `compressed-tensors` (`pack-quantized`, `nvfp4-pack-quantized`, `float-quantized`,
//! `mixed-precision`), and NVIDIA ModelOpt (`NVFP4`, `W4A16_NVFP4`, `MXFP8`, `FP8`,
//! `MIXED_PRECISION`).

use std::collections::BTreeMap;

use half::f16;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Map, Value};
use xedeek_core::quant::mxfp8::{
    pack_fp8_e4m3_deinterleaved_q_gate, pack_fp8_e4m3_from_raw,
    pack_mxfp8_g32_deinterleaved_q_gate, pack_mxfp8_g32_from_raw, Mxfp8G32Spec,
};
use xedeek_core::quant::nvfp4::{repack_row_major_nvfp4_g16, Nvfp4G16Spec};
use xedeek_core::quant::w3a16::W3A16G64Spec;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::quant::w4a16_g32_asym::W4A16G32AsymSpec;
use xedeek_core::TensorDType;

use crate::quant_ext::{
    repack_autoround_w3a16_g64, repack_autoround_w4a16_g128, repack_compressed_tensors_w4a16_g128,
};
use crate::safetensors::{decode_safetensors_f32, SafetensorInfo, SafetensorsLoader};
use crate::HfError;

/// Routed MoE expert quantization mode for Safetensors and GGUF checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoeQuantMode {
    /// Both gate/up and down projections in `W4A16_G128`.
    #[default]
    W4a16G128,
    /// Both gate/up and down projections in `W4A16_G32_ASYM` (`5.00 bpw`, GGUF `Q4_K`/`IQ4_XS`/...).
    W4a16G32Asym,
    /// Both gate/up and down projections in `W3A16_G64`.
    W3a16G64,
    /// Mixed: `W3A16_G64` gate/up + `W4A16_G128` down.
    W3GuW4Dn,
}

impl MoeQuantMode {
    /// Target on-disk dtype for routed MoE gate/up projections.
    #[must_use]
    pub const fn gate_up_dtype(self) -> TensorDType {
        match self {
            Self::W4a16G128 => TensorDType::W4A16G128,
            Self::W4a16G32Asym => TensorDType::W4A16G32Asym,
            Self::W3a16G64 | Self::W3GuW4Dn => TensorDType::W3A16G64,
        }
    }

    /// Group size for routed MoE gate/up projections.
    #[must_use]
    pub const fn gate_up_group_size(self) -> usize {
        match self {
            Self::W4a16G128 => W4A16G128Spec::GROUP_SIZE,
            Self::W4a16G32Asym => W4A16G32AsymSpec::GROUP_SIZE,
            Self::W3a16G64 | Self::W3GuW4Dn => W3A16G64Spec::GROUP_SIZE,
        }
    }

    /// Target on-disk dtype for routed MoE down projections.
    #[must_use]
    pub const fn down_dtype(self) -> TensorDType {
        match self {
            Self::W4a16G128 | Self::W3GuW4Dn => TensorDType::W4A16G128,
            Self::W4a16G32Asym => TensorDType::W4A16G32Asym,
            Self::W3a16G64 => TensorDType::W3A16G64,
        }
    }

    /// Group size for routed MoE down projections.
    #[must_use]
    pub const fn down_group_size(self) -> usize {
        match self {
            Self::W4a16G128 | Self::W3GuW4Dn => W4A16G128Spec::GROUP_SIZE,
            Self::W4a16G32Asym => W4A16G32AsymSpec::GROUP_SIZE,
            Self::W3a16G64 => W3A16G64Spec::GROUP_SIZE,
        }
    }
}

/// Detected pre-quantized HuggingFace checkpoint format from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreQuantFormat {
    /// Floating-point (`BF16`/`F16`/`F32`) or FP8/MXFP8/NVFP4 source (quantize on conversion).
    None,
    /// Intel AutoRound (`auto-round`), supporting W4 (`g=128`), W3 (`g=64`), or mixed `W3GuW4Dn`.
    AutoRound,
    /// Symmetric GPTQ (`gptq`, `bits=4, group_size=128, sym=true, desc_act=false`).
    GptqSym,
    /// Neural Magic / vLLM `compressed-tensors` (`pack-quantized`, `bits=4, g=128, sym=true`).
    CompressedTensorsW4,
}

/// Canonical packed `NVFP4_G16` matrix (`[rows, cols]`) with its `F32` `weight_scale_2`.
#[derive(Debug, Clone)]
pub struct PackedNvfp4Matrix {
    /// Output rows (`N`).
    pub rows: usize,
    /// Input columns (`K`).
    pub cols: usize,
    /// Packed tiled `NVFP4_G16` nibble words.
    pub qw: Vec<u32>,
    /// FP8 E4M3FN group-16 scales.
    pub sc: Vec<u8>,
    /// Per-tensor FP32 global scale (`weight_scale_2`).
    pub global_scale: f32,
}

/// Canonical packed `FP8_E4M3` matrix (`[rows, cols]`) with per-channel FP32 scales `[rows]`.
#[derive(Debug, Clone)]
pub struct PackedFp8Matrix {
    /// Output rows (`N`).
    pub rows: usize,
    /// Input columns (`K`).
    pub cols: usize,
    /// Packed tiled `FP8_E4M3` `u32` words (`[N/16, K/32, 8, 16]`).
    pub qw: Vec<u32>,
    /// Per-output-channel FP32 scales (`[N]`; per-tensor scalar broadcast across rows).
    pub sc: Vec<f32>,
}

/// Canonical packed `W4A16_G128` or `W3A16_G64` matrix (`[rows, cols]`).
#[derive(Debug, Clone)]
pub struct PackedMatrix {
    /// Output rows (`N`).
    pub rows: usize,
    /// Input columns (`K`).
    pub cols: usize,
    /// Packed tiled weight words.
    pub qw: Vec<u32>,
    /// FP16 group scales.
    pub sc: Vec<u16>,
}

#[derive(Deserialize, Default)]
struct RawQuantConfig {
    #[serde(default)]
    quant_method: String,
    #[serde(default)]
    quant_algo: String,
    #[serde(default)]
    bits: Option<u64>,
    #[serde(default)]
    group_size: Option<u64>,
    #[serde(default)]
    sym: Option<bool>,
    #[serde(default)]
    desc_act: Option<bool>,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    extra_config: BTreeMap<String, Value>,
    #[serde(default)]
    config_groups: BTreeMap<String, Value>,
    #[serde(default)]
    quantized_layers: BTreeMap<String, Value>,
}

#[derive(Deserialize, Default)]
struct RawModelOptLayerConfig {
    #[serde(default)]
    quant_algo: String,
    #[serde(default)]
    group_size: Option<u64>,
}

#[derive(Deserialize, Default)]
struct RawArLayerConfig {
    #[serde(default)]
    bits: Option<u64>,
    #[serde(default)]
    group_size: Option<u64>,
    #[serde(default)]
    sym: Option<bool>,
}

#[derive(Deserialize, Default)]
struct RawCtGroup {
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    weights: Option<RawCtWeights>,
}

#[derive(Deserialize, Default)]
struct RawCtWeights {
    #[serde(default)]
    num_bits: Option<u64>,
    #[serde(default)]
    group_size: Option<u64>,
    #[serde(default)]
    symmetric: Option<bool>,
    #[serde(default, rename = "type")]
    weight_type: Option<String>,
    #[serde(default)]
    strategy: Option<String>,
}

fn parse_quant_config(hf_cfg: &Value) -> Option<RawQuantConfig> {
    let val = hf_cfg.get("quantization_config").or_else(|| {
        hf_cfg
            .get("text_config")
            .and_then(|tc| tc.get("quantization_config"))
    })?;
    val.is_object()
        .then(|| serde_json::from_value(val.clone()).ok())
        .flatten()
}

/// Detects and validates `quantization_config` in a HuggingFace `config.json`.
pub fn detect_prequant_format(hf_cfg: &Value) -> Result<PreQuantFormat, HfError> {
    let Some(qcfg) = parse_quant_config(hf_cfg) else {
        return Ok(PreQuantFormat::None);
    };
    match qcfg.quant_method.as_str() {
        "" if qcfg.bits.is_some() => {
            validate_autoround_cfg(&qcfg)?;
            Ok(PreQuantFormat::AutoRound)
        }
        "" | "fp8" | "mxfp8" | "nvfp4" | "mxfp4" | "fbgemm_fp8" | "finegrained_fp8" => {
            Ok(PreQuantFormat::None)
        }
        "modelopt" => {
            validate_modelopt_cfg(&qcfg)?;
            Ok(PreQuantFormat::None)
        }
        "auto-round" => {
            validate_autoround_cfg(&qcfg)?;
            Ok(PreQuantFormat::AutoRound)
        }
        "gptq" => {
            validate_gptq_cfg(&qcfg)?;
            Ok(PreQuantFormat::GptqSym)
        }
        "compressed-tensors" => validate_compressed_tensors_cfg(&qcfg),
        other => Err(HfError::InvalidInput(format!(
            "unsupported quantization_config.quant_method {other:?}; supported: auto-round, gptq, compressed-tensors"
        ))),
    }
}

fn validate_modelopt_algo(scope: &str, algo: &str, group_size: Option<u64>) -> Result<(), HfError> {
    let upper = algo.to_ascii_uppercase();
    match upper.as_str() {
        "NVFP4" | "W4A16_NVFP4" => {
            if group_size.is_some_and(|g| g != Nvfp4G16Spec::GROUP_SIZE as u64) {
                return Err(HfError::InvalidInput(format!(
                    "unsupported modelopt {scope} {upper} group_size={group_size:?} (expected 16)"
                )));
            }
            Ok(())
        }
        "MXFP8" => {
            if group_size.is_some_and(|g| g != 32) {
                return Err(HfError::InvalidInput(format!(
                    "unsupported modelopt {scope} MXFP8 group_size={group_size:?} (expected 32)"
                )));
            }
            Ok(())
        }
        "FP8" => Ok(()),
        _ => Err(HfError::InvalidInput(format!(
            "unsupported modelopt {scope} quant_algo {upper:?}; supported: NVFP4, W4A16_NVFP4, MXFP8, FP8"
        ))),
    }
}

fn validate_modelopt_cfg(qcfg: &RawQuantConfig) -> Result<(), HfError> {
    let algo = qcfg.quant_algo.to_ascii_uppercase();
    if algo == "MIXED_PRECISION" {
        if qcfg.quantized_layers.is_empty() && qcfg.config_groups.is_empty() {
            return Err(HfError::InvalidInput(
                "modelopt MIXED_PRECISION requires non-empty quantized_layers or config_groups"
                    .into(),
            ));
        }
        for (layer_name, entry) in &qcfg.quantized_layers {
            let layer: RawModelOptLayerConfig =
                serde_json::from_value(entry.clone()).map_err(|e| {
                    HfError::InvalidInput(format!(
                        "invalid modelopt quantized_layers[{layer_name:?}]: {e}"
                    ))
                })?;
            validate_modelopt_algo(layer_name, &layer.quant_algo, layer.group_size)?;
        }
        return Ok(());
    }
    if matches!(algo.as_str(), "NVFP4" | "W4A16_NVFP4" | "MXFP8" | "FP8") {
        return validate_modelopt_algo("quantization_config", &algo, qcfg.group_size);
    }
    Err(HfError::InvalidInput(format!(
        "unsupported modelopt quant_algo {algo:?}; supported: NVFP4, W4A16_NVFP4, MXFP8, FP8, MIXED_PRECISION"
    )))
}

/// Validates an AutoRound `quantization_config` object (W4A16-G128, W3A16-G64, or mixed `W3GuW4Dn`).
pub fn validate_autoround_object(qcfg: &Map<String, Value>) -> Result<(), HfError> {
    let parsed: RawQuantConfig = serde_json::from_value(Value::Object(qcfg.clone()))?;
    validate_autoround_cfg(&parsed)
}

fn validate_autoround_cfg(qcfg: &RawQuantConfig) -> Result<(), HfError> {
    let (bits, group_size, sym) = (
        qcfg.bits.unwrap_or(0),
        qcfg.group_size.unwrap_or(0),
        qcfg.sym.unwrap_or(false),
    );
    validate_ar_tuple("quantization_config", bits, group_size, sym)?;
    if qcfg.desc_act == Some(true) {
        return Err(HfError::InvalidInput(
            "AutoRound desc_act=true is unsupported; export with desc_act=false".into(),
        ));
    }
    for (layer_name, entry) in &qcfg.extra_config {
        let Ok(layer) = serde_json::from_value::<RawArLayerConfig>(entry.clone()) else {
            continue;
        };
        let lb = layer.bits.unwrap_or(bits);
        if matches!(lb, 16 | 32) {
            continue;
        }
        validate_ar_tuple(
            layer_name,
            lb,
            layer.group_size.unwrap_or(group_size),
            layer.sym.unwrap_or(sym),
        )?;
    }
    Ok(())
}

fn validate_ar_tuple(scope: &str, bits: u64, group_size: u64, sym: bool) -> Result<(), HfError> {
    let ok = (bits == 4 && group_size == W4A16G128Spec::GROUP_SIZE as u64)
        || (bits == 3 && group_size == W3A16G64Spec::GROUP_SIZE as u64);
    if !sym || !ok {
        return Err(HfError::InvalidInput(format!(
            "unsupported AutoRound {scope}: bits={bits}, group_size={group_size}, sym={sym} (expected sym=true with 4/128 or 3/64)"
        )));
    }
    Ok(())
}

fn validate_gptq_cfg(qcfg: &RawQuantConfig) -> Result<(), HfError> {
    if qcfg.desc_act == Some(true) {
        return Err(HfError::InvalidInput(
            "GPTQ desc_act=true is unsupported for lossless repack (requires desc_act=false)"
                .into(),
        ));
    }
    let (bits, gs, sym) = (
        qcfg.bits.unwrap_or(0),
        qcfg.group_size.unwrap_or(0),
        qcfg.sym.unwrap_or(false),
    );
    if bits != 4 || gs != W4A16G128Spec::GROUP_SIZE as u64 || !sym {
        return Err(HfError::InvalidInput(format!(
            "unsupported GPTQ quantization_config: bits={bits}, group_size={gs}, sym={sym} (expected 4/128/sym=true)"
        )));
    }
    Ok(())
}

fn validate_compressed_tensors_cfg(qcfg: &RawQuantConfig) -> Result<PreQuantFormat, HfError> {
    if let Some(fmt) = qcfg.format.as_deref() {
        if !matches!(
            fmt,
            "pack-quantized" | "mixed-precision" | "nvfp4-pack-quantized" | "float-quantized"
        ) {
            return Err(HfError::InvalidInput(format!(
                "unsupported compressed-tensors format {fmt:?} (expected pack-quantized, mixed-precision, nvfp4-pack-quantized, or float-quantized)"
            )));
        }
    }
    if qcfg.config_groups.is_empty() {
        return Err(HfError::InvalidInput(
            "compressed-tensors quantization_config missing non-empty config_groups".into(),
        ));
    }
    let mut validated_any = false;
    let mut has_int4_pack = false;
    let top_fmt = qcfg.format.as_deref();
    for (gname, group_val) in &qcfg.config_groups {
        let Ok(group) = serde_json::from_value::<RawCtGroup>(group_val.clone()) else {
            continue;
        };
        let eff_fmt = group.format.as_deref().or(top_fmt);
        if let Some(gfmt) = eff_fmt {
            if !matches!(
                gfmt,
                "pack-quantized" | "nvfp4-pack-quantized" | "float-quantized" | "mixed-precision"
            ) {
                return Err(HfError::InvalidInput(format!(
                    "unsupported compressed-tensors group {gname:?} format {gfmt:?}"
                )));
            }
        }
        let Some(w) = group.weights else {
            continue;
        };
        validated_any = true;
        let (num_bits, gs, sym, wtype, strategy) = (
            w.num_bits.unwrap_or(0),
            w.group_size.unwrap_or(0),
            w.symmetric.unwrap_or(false),
            w.weight_type.as_deref().unwrap_or("int"),
            w.strategy.as_deref(),
        );
        let ok_int4 = wtype == "int"
            && num_bits == 4
            && gs == W4A16G128Spec::GROUP_SIZE as u64
            && sym
            && eff_fmt.is_none_or(|f| matches!(f, "pack-quantized" | "mixed-precision"));
        let ok_nvfp4 = wtype == "float"
            && num_bits == 4
            && gs == Nvfp4G16Spec::GROUP_SIZE as u64
            && sym
            && eff_fmt.is_none_or(|f| matches!(f, "nvfp4-pack-quantized" | "mixed-precision"));
        let ok_fp8 = wtype == "float"
            && num_bits == 8
            && sym
            && eff_fmt.is_none_or(|f| matches!(f, "float-quantized" | "mixed-precision"))
            && strategy.is_none_or(|s| matches!(s, "channel" | "tensor" | "block"));
        if ok_int4 {
            has_int4_pack = true;
        } else if !ok_nvfp4 && !ok_fp8 {
            return Err(HfError::InvalidInput(format!(
                "unsupported compressed-tensors group {gname:?}: format={eff_fmt:?}, type={wtype:?}, num_bits={num_bits}, group_size={gs}, symmetric={sym}, strategy={strategy:?}"
            )));
        }
    }
    if !validated_any {
        return Err(HfError::InvalidInput(
            "compressed-tensors config_groups contained no weights specification".into(),
        ));
    }
    Ok(if has_int4_pack {
        PreQuantFormat::CompressedTensorsW4
    } else {
        PreQuantFormat::None
    })
}

/// Infers the routed-MoE [`MoeQuantMode`] from `config.json["quantization_config"]` when present.
#[must_use]
pub fn infer_prequant_moe_mode(hf_cfg: &Value) -> Option<MoeQuantMode> {
    let qcfg = parse_quant_config(hf_cfg)?;
    let (mut gu_bits, mut dn_bits) = (None, None);
    for (name, val) in &qcfg.extra_config {
        let Some(bits) = serde_json::from_value::<RawArLayerConfig>(val.clone())
            .ok()
            .and_then(|l| l.bits)
            .filter(|&b| b == 3 || b == 4)
        else {
            continue;
        };
        if !name.contains("mtp") && name.contains("experts") {
            if name.contains("gate_proj")
                || name.contains("up_proj")
                || name.contains("gate_up_proj")
            {
                gu_bits = Some(bits);
            } else if name.contains("down_proj") {
                dn_bits = Some(bits);
            }
        }
    }
    match (gu_bits.or(qcfg.bits)?, dn_bits.or(qcfg.bits)?) {
        (3, 4) => Some(MoeQuantMode::W3GuW4Dn),
        (3, 3) => Some(MoeQuantMode::W3a16G64),
        (4, 4) => Some(MoeQuantMode::W4a16G128),
        _ => None,
    }
}

/// Returns `true` if `loader` contains INT4/INT3 pre-quantized tensors for `prefix`
/// (`qweight`, or `weight_packed` without `weight_global_scale` which marks `compressed-tensors` NVFP4).
#[must_use]
pub fn loader_has_prequant(loader: &SafetensorsLoader, prefix: &str) -> bool {
    loader.has(&format!("{prefix}.qweight"))
        || (loader.has(&format!("{prefix}.weight_packed"))
            && !loader.has(&format!("{prefix}.weight_global_scale")))
}

fn load_autoround_prequant_matrix(
    loader: &SafetensorsLoader,
    prefix: &str,
    qw_name: &str,
    target_dtype: TensorDType,
) -> Result<PackedMatrix, HfError> {
    let (qw_info, qw_in) = loader.load_u32_words(qw_name)?;
    let (sc_info, sc_in) = load_scales_f16_direct(loader, &format!("{prefix}.scales"))?;
    let qz_name = format!("{prefix}.qzeros");
    let qz_in = loader
        .has(&qz_name)
        .then(|| loader.load_u32_words(&qz_name).map(|(_, v)| v))
        .transpose()?;
    if qw_info.shape.len() != 2 || sc_info.shape.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "pre-quantized {prefix} expects 2D qweight/scales, got {:?}/{:?}",
            qw_info.shape, sc_info.shape
        )));
    }
    let n = qw_info.shape[1];
    let (k, qw, sc) = match target_dtype {
        TensorDType::W4A16G128 => {
            let k = qw_info.shape[0] * W4A16G128Spec::PACK_PER_U32;
            let expected_groups = k / W4A16G128Spec::GROUP_SIZE;
            if sc_info.shape != [expected_groups, n] {
                return Err(HfError::InvalidShape(format!(
                    "4-bit {prefix} scales shape {:?} != [{expected_groups}, {n}]",
                    sc_info.shape
                )));
            }
            let (qw, sc) = repack_autoround_w4a16_g128(&qw_in, &sc_in, qz_in.as_deref(), k, n)?;
            (k, qw, sc)
        }
        TensorDType::W3A16G64 => {
            if !qw_info.shape[0].is_multiple_of(3) {
                return Err(HfError::InvalidShape(format!(
                    "AutoRound 3-bit {prefix} qweight.shape[0] ({}) not divisible by 3",
                    qw_info.shape[0]
                )));
            }
            let k = (qw_info.shape[0] / 3) * 32;
            let expected_groups = k / W3A16G64Spec::GROUP_SIZE;
            if sc_info.shape != [expected_groups, n] {
                return Err(HfError::InvalidShape(format!(
                    "3-bit {prefix} scales shape {:?} != [{expected_groups}, {n}]",
                    sc_info.shape
                )));
            }
            let (qw, sc) = repack_autoround_w3a16_g64(&qw_in, &sc_in, qz_in.as_deref(), k, n)?;
            (k, qw, sc)
        }
        other => {
            return Err(HfError::UnsupportedDtype(format!(
                "unsupported pre-quantized repack target dtype {other:?} for {prefix}"
            )));
        }
    };
    Ok(PackedMatrix {
        rows: n,
        cols: k,
        qw,
        sc,
    })
}

fn load_compressed_tensors_prequant_matrix(
    loader: &SafetensorsLoader,
    prefix: &str,
    wp_name: &str,
    target_dtype: TensorDType,
) -> Result<PackedMatrix, HfError> {
    if target_dtype != TensorDType::W4A16G128 {
        return Err(HfError::UnsupportedDtype(format!(
            "compressed-tensors {prefix} only supports W4A16_G128 repack, requested {target_dtype:?}"
        )));
    }
    let wzp_name = format!("{prefix}.weight_zero_point");
    if loader.has(&wzp_name) {
        return Err(HfError::InvalidInput(format!(
            "compressed-tensors {wzp_name} has weight_zero_point; only symmetric=true supported"
        )));
    }
    let (wp_info, wp_in) = loader.load_u32_words(wp_name)?;
    let (ws_info, ws_in) = load_scales_f16_direct(loader, &format!("{prefix}.weight_scale"))?;
    if wp_info.shape.len() != 2 || ws_info.shape.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "compressed-tensors {prefix} expects 2D weight_packed/weight_scale"
        )));
    }
    let (n, k) = (
        wp_info.shape[0],
        wp_info.shape[1] * W4A16G128Spec::PACK_PER_U32,
    );
    let wsh_name = format!("{prefix}.weight_shape");
    if loader.has(&wsh_name) {
        let (_, vals) = loader.load_i64(&wsh_name)?;
        if vals.len() != 2 || vals[0] != n as i64 || vals[1] != k as i64 {
            return Err(HfError::InvalidShape(format!(
                "compressed-tensors {prefix} weight_shape {vals:?} != [{n}, {k}]"
            )));
        }
    }
    if ws_info.shape != [n, k / W4A16G128Spec::GROUP_SIZE] {
        return Err(HfError::InvalidShape(format!(
            "compressed-tensors {prefix} weight_scale shape {:?} != [{n}, {}]",
            ws_info.shape,
            k / W4A16G128Spec::GROUP_SIZE
        )));
    }
    let (qw, sc) = repack_compressed_tensors_w4a16_g128(&wp_in, &ws_in, n, k)?;
    Ok(PackedMatrix {
        rows: n,
        cols: k,
        qw,
        sc,
    })
}

/// Loads one pre-quantized linear projection (`qweight` / `weight_packed`) losslessly into
/// `target_dtype` (`W4A16G128` or `W3A16G64`).
pub fn load_prequant_matrix(
    loader: &SafetensorsLoader,
    prefix: &str,
    target_dtype: TensorDType,
) -> Result<PackedMatrix, HfError> {
    let qw_name = format!("{prefix}.qweight");
    if loader.has(&qw_name) {
        return load_autoround_prequant_matrix(loader, prefix, &qw_name, target_dtype);
    }

    let wp_name = format!("{prefix}.weight_packed");
    if loader.has(&wp_name) {
        return load_compressed_tensors_prequant_matrix(loader, prefix, &wp_name, target_dtype);
    }

    Err(HfError::MissingAsset(format!(
        "missing pre-quantized tensors for prefix {prefix}"
    )))
}

fn load_scales_f16_direct(
    loader: &SafetensorsLoader,
    name: &str,
) -> Result<(SafetensorInfo, Vec<u16>), HfError> {
    let (_, _, info) = loader.tensor_info(name)?;
    match info.dtype.as_str() {
        "F16" => loader.load_u16_words(name),
        "BF16" => {
            let (info, mut words) = loader.load_u16_words(name)?;
            for w in &mut words {
                *w = f16::from_f32(half::bf16::from_bits(*w).to_f32()).to_bits();
            }
            Ok((info, words))
        }
        "F32" => {
            let (info, raw) = loader.load_raw_bytes(name)?;
            if !raw.len().is_multiple_of(4) {
                return Err(HfError::InvalidShape(format!(
                    "F32 byte length {} not divisible by 4 for {name}",
                    raw.len()
                )));
            }
            let vals = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f16::from_f32(f32::from_le_bytes(b)).to_bits())
                .collect();
            Ok((info, vals))
        }
        other => Err(HfError::UnsupportedDtype(format!(
            "unsupported pre-quantized scale dtype {other:?} for {name}"
        ))),
    }
}

type SplitTiled<S> = (Vec<u32>, Vec<S>, Vec<u32>, Vec<S>);

#[derive(Clone, Copy)]
struct TiledQGateLayout {
    rows: usize,
    n_heads: usize,
    head_dim: usize,
    tile_n: usize,
    qw_head_block: usize,
    sc_head_block: usize,
}

fn deinterleave_tiled_q_gate<S: Copy>(
    label: &str,
    qw: &[u32],
    sc: &[S],
    layout: TiledQGateLayout,
) -> Result<SplitTiled<S>, HfError> {
    let expected_rows = layout.n_heads * 2 * layout.head_dim;
    if layout.rows != expected_rows || !layout.head_dim.is_multiple_of(layout.tile_n) {
        return Err(HfError::InvalidShape(format!(
            "{label} invalid dims: rows={} expected={expected_rows} head_dim={}",
            layout.rows, layout.head_dim
        )));
    }
    let (mut q_qw, mut g_qw) = (
        Vec::with_capacity(layout.n_heads * layout.qw_head_block),
        Vec::with_capacity(layout.n_heads * layout.qw_head_block),
    );
    let (mut q_sc, mut g_sc) = (
        Vec::with_capacity(layout.n_heads * layout.sc_head_block),
        Vec::with_capacity(layout.n_heads * layout.sc_head_block),
    );
    for h in 0..layout.n_heads {
        let qb = h * 2 * layout.qw_head_block;
        q_qw.extend_from_slice(&qw[qb..qb + layout.qw_head_block]);
        g_qw.extend_from_slice(&qw[qb + layout.qw_head_block..qb + 2 * layout.qw_head_block]);
        let sb = h * 2 * layout.sc_head_block;
        q_sc.extend_from_slice(&sc[sb..sb + layout.sc_head_block]);
        g_sc.extend_from_slice(&sc[sb + layout.sc_head_block..sb + 2 * layout.sc_head_block]);
    }
    Ok((q_qw, q_sc, g_qw, g_sc))
}

/// Splits a packed `W4A16_G128` Qwen3.8 `q_proj` (`[n_heads, 2, head_dim, hidden]`) into
/// separate `(Q, ATTN_OUT_GATE)` packed matrices without dequantizing.
pub fn deinterleave_w4a16_q_gate(
    packed: &PackedMatrix,
    n_heads: usize,
    head_dim: usize,
) -> Result<(PackedMatrix, PackedMatrix), HfError> {
    let (q_qw, q_sc, g_qw, g_sc) = deinterleave_tiled_q_gate(
        "deinterleave_w4a16_q_gate",
        &packed.qw,
        &packed.sc,
        TiledQGateLayout {
            rows: packed.rows,
            n_heads,
            head_dim,
            tile_n: W4A16G128Spec::TILE_N,
            qw_head_block: W4A16G128Spec::qweight_u32_count(head_dim, packed.cols),
            sc_head_block: W4A16G128Spec::scale_f16_count(head_dim, packed.cols),
        },
    )?;
    let q_rows = n_heads * head_dim;
    Ok((
        PackedMatrix {
            rows: q_rows,
            cols: packed.cols,
            qw: q_qw,
            sc: q_sc,
        },
        PackedMatrix {
            rows: q_rows,
            cols: packed.cols,
            qw: g_qw,
            sc: g_sc,
        },
    ))
}

/// Returns `true` if `loader` contains an NVFP4 triplet for `prefix`:
/// - NVIDIA ModelOpt: `weight` + `weight_scale` + `weight_scale_2` (multiplicative global scale)
/// - `compressed-tensors` `nvfp4-pack-quantized`: `weight_packed` + `weight_scale` +
///   `weight_global_scale` (reciprocal global scale `1 / weight_global_scale`)
#[must_use]
pub fn loader_has_nvfp4(loader: &SafetensorsLoader, prefix: &str) -> bool {
    let has_ws = loader.has(&format!("{prefix}.weight_scale"));
    if !has_ws {
        return false;
    }
    (loader.has(&format!("{prefix}.weight")) && loader.has(&format!("{prefix}.weight_scale_2")))
        || (loader.has(&format!("{prefix}.weight_packed"))
            && loader.has(&format!("{prefix}.weight_global_scale")))
}

/// Returns `true` if `loader` contains an OCP `MXFP8` pair (`F8_E4M3` 2D weight + `U8` UE8M0
/// block-32 `weight_scale`, without `weight_scale_2` / `weight_global_scale`) for `prefix`.
#[must_use]
pub fn loader_has_mxfp8(loader: &SafetensorsLoader, prefix: &str) -> bool {
    let (w_key, s_key) = (format!("{prefix}.weight"), format!("{prefix}.weight_scale"));
    if !loader.has(&w_key)
        || !loader.has(&s_key)
        || loader.has(&format!("{prefix}.weight_scale_2"))
        || loader.has(&format!("{prefix}.weight_global_scale"))
    {
        return false;
    }
    let (Ok((_, _, wi)), Ok((_, _, si))) = (loader.tensor_info(&w_key), loader.tensor_info(&s_key))
    else {
        return false;
    };
    wi.dtype == "F8_E4M3"
        && si.dtype == "U8"
        && wi.shape.len() == 2
        && si.shape.len() == 2
        && wi.shape[0] == si.shape[0]
        && wi.shape[1] > 0
        && wi.shape[1] == si.shape[1].saturating_mul(32)
}

fn find_fp8_per_channel_scale_key(loader: &SafetensorsLoader, prefix: &str) -> Option<String> {
    [".weight_scale", ".weight_scale_inv"]
        .into_iter()
        .map(|s| format!("{prefix}{s}"))
        .find(|k| loader.has(k))
}

/// Returns `true` if `loader` contains a native `FP8_E4M3` 2D linear projection with per-channel
/// (`[N]` or `[N, 1]`) or per-tensor (`[]`, `[1]`, `[1, 1]`) float scales (`BF16`/`F16`/`F32`)
/// whose shape satisfies `N % 16 == 0` and `K % 32 == 0`.
#[must_use]
pub fn loader_has_fp8_per_channel(loader: &SafetensorsLoader, prefix: &str) -> bool {
    let w_key = format!("{prefix}.weight");
    if !loader.has(&w_key)
        || loader.has(&format!("{prefix}.weight_scale_2"))
        || loader.has(&format!("{prefix}.weight_global_scale"))
        || loader_has_mxfp8(loader, prefix)
    {
        return false;
    }
    let Some(s_key) = find_fp8_per_channel_scale_key(loader, prefix) else {
        return false;
    };
    let (Ok((_, _, wi)), Ok((_, _, si))) = (loader.tensor_info(&w_key), loader.tensor_info(&s_key))
    else {
        return false;
    };
    if wi.dtype != "F8_E4M3"
        || !matches!(si.dtype.as_str(), "F32" | "BF16" | "F16")
        || wi.shape.len() != 2
    {
        return false;
    }
    let (rows, cols) = (wi.shape[0], wi.shape[1]);
    if rows == 0
        || cols == 0
        || !rows.is_multiple_of(Mxfp8G32Spec::TILE_N)
        || !cols.is_multiple_of(Mxfp8G32Spec::GROUP_SIZE)
    {
        return false;
    }
    matches!(si.shape.as_slice(), [] | [1] | [1, 1])
        || si.shape.as_slice() == [rows]
        || si.shape.as_slice() == [rows, 1]
}

/// Loads a native `FP8_E4M3` projection (per-channel or per-tensor float scales) into tiled `FP8_E4M3`.
pub fn load_fp8_per_channel_matrix(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<PackedFp8Matrix, HfError> {
    let w_key = format!("{prefix}.weight");
    let s_key = find_fp8_per_channel_scale_key(loader, prefix).ok_or_else(|| {
        HfError::MissingAsset(format!("FP8_E4M3 {prefix} missing weight_scale tensor"))
    })?;
    let (w_info, w_raw) = loader.load_raw_bytes(&w_key)?;
    if w_info.dtype != "F8_E4M3" || w_info.shape.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "FP8_E4M3 {w_key} expected 2D F8_E4M3 tensor, got {} {:?}",
            w_info.dtype, w_info.shape
        )));
    }
    let (rows, cols) = (w_info.shape[0], w_info.shape[1]);
    let (_, scales) = loader.load_f32(&s_key)?;
    let (qw, sc) = pack_fp8_e4m3_from_raw(&w_raw, &scales, rows, cols)?;
    Ok(PackedFp8Matrix { rows, cols, qw, sc })
}

/// Loads one NVIDIA ModelOpt or `compressed-tensors` `nvfp4-pack-quantized` projection from
/// [`SafetensorsLoader`] into tiled `NVFP4_G16`.
///
/// Scale convention:
/// - ModelOpt (`weight_scale_2`): multiplicative `w = w_fp4 * weight_scale * weight_scale_2`.
/// - `compressed-tensors` (`weight_global_scale`): reciprocal `w = w_fp4 * weight_scale / weight_global_scale`.
pub fn load_nvfp4_matrix(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<PackedNvfp4Matrix, HfError> {
    let is_ct = loader.has(&format!("{prefix}.weight_packed"))
        && loader.has(&format!("{prefix}.weight_global_scale"));
    let w_name = if is_ct {
        format!("{prefix}.weight_packed")
    } else {
        format!("{prefix}.weight")
    };
    let (w_info, w_u8) = loader.load_raw_bytes(&w_name)?;
    if !matches!(w_info.dtype.as_str(), "U8" | "F4" | "E2M1") {
        return Err(HfError::UnsupportedDtype(format!(
            "NVFP4 {w_name} expected U8/F4/E2M1 weight, got {:?}",
            w_info.dtype
        )));
    }
    let s_name = format!("{prefix}.weight_scale");
    let (s_info, s_u8) = loader.load_raw_bytes(&s_name)?;
    if !matches!(s_info.dtype.as_str(), "F8_E4M3" | "U8") {
        return Err(HfError::UnsupportedDtype(format!(
            "NVFP4 {s_name} expected F8_E4M3/U8 weight_scale, got {:?}",
            s_info.dtype
        )));
    }
    let gs_name = if is_ct {
        format!("{prefix}.weight_global_scale")
    } else {
        format!("{prefix}.weight_scale_2")
    };
    let (gs_info, gs_raw) = loader.load_raw_bytes(&gs_name)?;
    let raw_gs = decode_safetensors_f32(&gs_raw, &gs_info.dtype, 1, &gs_name)?[0];
    let global_scale = if is_ct {
        if !raw_gs.is_finite() || raw_gs == 0.0 {
            return Err(HfError::InvalidInput(format!(
                "invalid compressed-tensors NVFP4 weight_global_scale ({raw_gs}) for {gs_name}"
            )));
        }
        1.0 / raw_gs
    } else {
        raw_gs
    };
    if !global_scale.is_finite() {
        return Err(HfError::InvalidInput(format!(
            "non-finite NVFP4 global scale ({global_scale}) for {gs_name}"
        )));
    }
    if w_info.shape.len() != 2 || s_info.shape.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "NVFP4 {prefix} expects 2D weight/weight_scale, got {:?}/{:?}",
            w_info.shape, s_info.shape
        )));
    }
    let (rows, cols) = (w_info.shape[0], w_info.shape[1] * 2);
    if s_info.shape != [rows, cols / Nvfp4G16Spec::GROUP_SIZE] {
        return Err(HfError::InvalidShape(format!(
            "NVFP4 {prefix} weight_scale shape {:?} != [{rows}, {}]",
            s_info.shape,
            cols / Nvfp4G16Spec::GROUP_SIZE
        )));
    }
    let (qw, sc) = repack_row_major_nvfp4_g16(&w_u8, &s_u8, rows, cols)?;
    Ok(PackedNvfp4Matrix {
        rows,
        cols,
        qw,
        sc,
        global_scale,
    })
}

/// Splits a packed `NVFP4_G16` Qwen3.8 `q_proj` (`[n_heads, 2, head_dim, hidden]`) into
/// separate `(Q, ATTN_OUT_GATE)` packed matrices without dequantizing.
pub fn deinterleave_nvfp4_q_gate(
    packed: &PackedNvfp4Matrix,
    n_heads: usize,
    head_dim: usize,
) -> Result<(PackedNvfp4Matrix, PackedNvfp4Matrix), HfError> {
    let (q_qw, q_sc, g_qw, g_sc) = deinterleave_tiled_q_gate(
        "deinterleave_nvfp4_q_gate",
        &packed.qw,
        &packed.sc,
        TiledQGateLayout {
            rows: packed.rows,
            n_heads,
            head_dim,
            tile_n: Nvfp4G16Spec::TILE_N,
            qw_head_block: Nvfp4G16Spec::qweight_u32_count(head_dim, packed.cols),
            sc_head_block: Nvfp4G16Spec::scale_u8_count(head_dim, packed.cols),
        },
    )?;
    let q_rows = n_heads * head_dim;
    Ok((
        PackedNvfp4Matrix {
            rows: q_rows,
            cols: packed.cols,
            qw: q_qw,
            sc: q_sc,
            global_scale: packed.global_scale,
        },
        PackedNvfp4Matrix {
            rows: q_rows,
            cols: packed.cols,
            qw: g_qw,
            sc: g_sc,
            global_scale: packed.global_scale,
        },
    ))
}

pub(crate) enum PackedFp8Kind {
    Mxfp8 {
        rows: usize,
        cols: usize,
        qw: Vec<u32>,
        sc: Vec<u8>,
    },
    Fp8E4M3 {
        rows: usize,
        cols: usize,
        qw: Vec<u32>,
        sc: Vec<f32>,
    },
}

pub(crate) fn load_deinterleaved_fp8_q_gate_raw(
    loader: &SafetensorsLoader,
    prefix: &str,
    n_heads: usize,
    head_dim: usize,
    expected_hidden: Option<usize>,
    is_mxfp8: bool,
) -> Result<(PackedFp8Kind, PackedFp8Kind), HfError> {
    let (w_sh, w_raw) = loader.load_u8(&format!("{prefix}.weight"))?;
    let q_dim = n_heads * head_dim;
    if w_sh.len() != 2 || w_sh[0] != 2 * q_dim || expected_hidden.is_some_and(|h| w_sh[1] != h) {
        return Err(HfError::InvalidShape(format!(
            "q_proj {prefix} shape {w_sh:?} expected [{}, {:?}]",
            2 * q_dim,
            expected_hidden
        )));
    }
    let hidden = w_sh[1];
    if is_mxfp8 {
        let (_, s_raw) = loader.load_u8(&format!("{prefix}.weight_scale"))?;
        let ((q_qw, q_sc), (g_qw, g_sc)) =
            pack_mxfp8_g32_deinterleaved_q_gate(&w_raw, &s_raw, n_heads, head_dim, hidden)?;
        Ok((
            PackedFp8Kind::Mxfp8 {
                rows: q_dim,
                cols: hidden,
                qw: q_qw,
                sc: q_sc,
            },
            PackedFp8Kind::Mxfp8 {
                rows: q_dim,
                cols: hidden,
                qw: g_qw,
                sc: g_sc,
            },
        ))
    } else {
        let s_key = find_fp8_per_channel_scale_key(loader, prefix).ok_or_else(|| {
            HfError::MissingAsset(format!("FP8_E4M3 {prefix} missing weight_scale"))
        })?;
        let (_, scales) = loader.load_f32(&s_key)?;
        let ((q_qw, q_sc), (g_qw, g_sc)) =
            pack_fp8_e4m3_deinterleaved_q_gate(&w_raw, &scales, n_heads, head_dim, hidden)?;
        Ok((
            PackedFp8Kind::Fp8E4M3 {
                rows: q_dim,
                cols: hidden,
                qw: q_qw,
                sc: q_sc,
            },
            PackedFp8Kind::Fp8E4M3 {
                rows: q_dim,
                cols: hidden,
                qw: g_qw,
                sc: g_sc,
            },
        ))
    }
}

pub(crate) fn extract_pruned_fp8_lm_head_raw(
    loader: &SafetensorsLoader,
    w_key: &str,
    prefix: &str,
    row_ids: &[u32],
    is_mxfp8: bool,
) -> Result<PackedFp8Kind, HfError> {
    let (_, _, info) = loader.tensor_info(w_key)?;
    let (total_rows, cols) = (info.shape[0], info.shape[1]);
    let mut gathered_w = vec![0u8; row_ids.len() * cols];
    if is_mxfp8 {
        let scale_cols = cols / 32;
        let s_key = format!("{prefix}.weight_scale");
        let mut gathered_s = vec![0u8; row_ids.len() * scale_cols];
        gathered_w
            .par_chunks_mut(cols)
            .zip(gathered_s.par_chunks_mut(scale_cols))
            .zip(row_ids.par_iter())
            .try_for_each(|((dw, ds), &rid)| {
                let r = rid as usize;
                if r >= total_rows {
                    return Err(HfError::InvalidInput(format!(
                        "row_id {rid} out of bounds for {w_key} total_rows={total_rows}"
                    )));
                }
                loader.read_tensor_range(w_key, (r * cols) as u64, dw)?;
                loader.read_tensor_range(&s_key, (r * scale_cols) as u64, ds)
            })?;
        let (qw, sc) = pack_mxfp8_g32_from_raw(&gathered_w, &gathered_s, row_ids.len(), cols)?;
        Ok(PackedFp8Kind::Mxfp8 {
            rows: row_ids.len(),
            cols,
            qw,
            sc,
        })
    } else {
        let s_key = find_fp8_per_channel_scale_key(loader, prefix).ok_or_else(|| {
            HfError::MissingAsset(format!("FP8_E4M3 {prefix} missing weight_scale"))
        })?;
        let (_, all_scales) = loader.load_f32(&s_key)?;
        let mut gathered_s = vec![0.0f32; row_ids.len()];
        gathered_w
            .par_chunks_mut(cols)
            .zip(gathered_s.par_iter_mut())
            .zip(row_ids.par_iter())
            .try_for_each(|((dw, ds), &rid)| {
                let r = rid as usize;
                if r >= total_rows {
                    return Err(HfError::InvalidInput(format!(
                        "row_id {rid} out of bounds for {w_key} total_rows={total_rows}"
                    )));
                }
                *ds = if all_scales.len() == 1 {
                    all_scales[0]
                } else {
                    all_scales[r]
                };
                loader.read_tensor_range(w_key, (r * cols) as u64, dw)
            })?;
        let (qw, sc) = pack_fp8_e4m3_from_raw(&gathered_w, &gathered_s, row_ids.len(), cols)?;
        Ok(PackedFp8Kind::Fp8E4M3 {
            rows: row_ids.len(),
            cols,
            qw,
            sc,
        })
    }
}
