//! Unified lossless pre-quantized Safetensors detection, validation, and bit-repacking.
//!
//! Supports Intel AutoRound (`auto-round`), symmetric GPTQ (`gptq`), Neural Magic / vLLM
//! `compressed-tensors` (`pack-quantized`), and NVIDIA ModelOpt `NVFP4_G16`.

use half::f16;
use serde_json::{Map, Value};
use xedeek_core::quant::nvfp4::{repack_row_major_nvfp4_g16, Nvfp4G16Spec};
use xedeek_core::quant::w3a16::W3A16G64Spec;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::TensorDType;

use crate::quant_ext::{
    quantize_pack_w4a16_g128, repack_autoround_w3a16_g64, repack_autoround_w4a16_g128,
    repack_compressed_tensors_w4a16_g128,
};
use crate::safetensors::{decode_safetensors_f32, SafetensorInfo, SafetensorsLoader};
use crate::HfError;

/// Linear quantization policy (`Auto` = `Q8_0` for BF16/FP8 sources, `W4A16_G128` for AutoRound).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LinearQuantPolicy {
    /// `Q8_0` for BF16/FP8 sources, `W4A16_G128` for pre-quantized sources.
    #[default]
    Auto,
    /// Force `Q8_0`.
    Q8,
    /// Force `W4A16_G128`.
    W4,
}

impl LinearQuantPolicy {
    /// Resolves whether to pack a float projection as `Q8_0` (`true`) or `W4A16_G128` (`false`).
    #[must_use]
    pub const fn resolve_use_q8(self, is_prequant: bool) -> bool {
        match self {
            Self::Q8 => true,
            Self::W4 => false,
            Self::Auto => !is_prequant,
        }
    }
}

/// Routed MoE expert quantization mode for Qwen3.8/Qwen4 Flash-Next conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoeQuantMode {
    /// Both gate/up and down projections in `W4A16_G128`.
    #[default]
    W4a16G128,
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
            Self::W3a16G64 | Self::W3GuW4Dn => TensorDType::W3A16G64,
        }
    }

    /// Group size for routed MoE gate/up projections.
    #[must_use]
    pub const fn gate_up_group_size(self) -> usize {
        match self {
            Self::W4a16G128 => W4A16G128Spec::GROUP_SIZE,
            Self::W3a16G64 | Self::W3GuW4Dn => W3A16G64Spec::GROUP_SIZE,
        }
    }

    /// Target on-disk dtype for routed MoE down projections.
    #[must_use]
    pub const fn down_dtype(self) -> TensorDType {
        match self {
            Self::W4a16G128 | Self::W3GuW4Dn => TensorDType::W4A16G128,
            Self::W3a16G64 => TensorDType::W3A16G64,
        }
    }

    /// Group size for routed MoE down projections.
    #[must_use]
    pub const fn down_group_size(self) -> usize {
        match self {
            Self::W4a16G128 | Self::W3GuW4Dn => W4A16G128Spec::GROUP_SIZE,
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

/// Canonical packed `W4A16_G128` matrix (`[rows, cols]`).
#[derive(Debug, Clone)]
pub struct PackedW4Matrix {
    /// Output rows (`N`).
    pub rows: usize,
    /// Input columns (`K`).
    pub cols: usize,
    /// Packed tiled `W4A16_G128` weight words.
    pub qw: Vec<u32>,
    /// FP16 group-128 scales.
    pub sc: Vec<u16>,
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

/// Result of row-concatenating multiple packed `NVFP4_G16` matrices (`Q || K || V`).
#[derive(Debug, Clone)]
pub struct ConcatNvfp4Rows {
    /// Combined output rows (`N`).
    pub rows: usize,
    /// Shared input width (`K`).
    pub cols: usize,
    /// Packed tiled `NVFP4_G16` nibble words.
    pub qw: Vec<u32>,
    /// FP8 E4M3FN group-16 scales.
    pub sc: Vec<u8>,
    /// Per-part FP32 global scales (one per input matrix).
    pub global_scales: Vec<f32>,
}

fn extract_quant_config(hf_cfg: &Value) -> Option<&Map<String, Value>> {
    hf_cfg
        .get("quantization_config")
        .or_else(|| {
            hf_cfg
                .get("text_config")
                .and_then(|tc| tc.get("quantization_config"))
        })
        .and_then(Value::as_object)
}

/// Detects and validates `quantization_config` in a HuggingFace `config.json`.
pub fn detect_prequant_format(hf_cfg: &Value) -> Result<PreQuantFormat, HfError> {
    let Some(qcfg) = extract_quant_config(hf_cfg) else {
        return Ok(PreQuantFormat::None);
    };
    let method = qcfg
        .get("quant_method")
        .and_then(Value::as_str)
        .unwrap_or("");
    match method {
        "" if qcfg.contains_key("bits") => {
            validate_autoround_object(qcfg)?;
            Ok(PreQuantFormat::AutoRound)
        }
        "" | "fp8" | "mxfp8" | "nvfp4" | "mxfp4" | "fbgemm_fp8" | "finegrained_fp8" => {
            Ok(PreQuantFormat::None)
        }
        "modelopt" => {
            let algo = qcfg
                .get("quant_algo")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_uppercase();
            if matches!(algo.as_str(), "NVFP4" | "MXFP8" | "FP8") {
                Ok(PreQuantFormat::None)
            } else {
                Err(HfError::InvalidInput(format!(
                    "unsupported modelopt quant_algo {algo:?}; supported: NVFP4, MXFP8, FP8"
                )))
            }
        }
        "auto-round" => {
            validate_autoround_object(qcfg)?;
            Ok(PreQuantFormat::AutoRound)
        }
        "gptq" => {
            validate_gptq_object(qcfg)?;
            Ok(PreQuantFormat::GptqSym)
        }
        "compressed-tensors" => {
            validate_compressed_tensors_object(qcfg)?;
            Ok(PreQuantFormat::CompressedTensorsW4)
        }
        other => Err(HfError::InvalidInput(format!(
            "unsupported quantization_config.quant_method {other:?}; supported: auto-round, gptq, compressed-tensors"
        ))),
    }
}

/// Validates an AutoRound `quantization_config` object (W4A16-G128, W3A16-G64, or mixed `W3GuW4Dn`).
pub fn validate_autoround_object(qcfg: &Map<String, Value>) -> Result<(), HfError> {
    let bits = qcfg.get("bits").and_then(Value::as_u64).unwrap_or(0);
    let group_size = qcfg.get("group_size").and_then(Value::as_u64).unwrap_or(0);
    let sym = qcfg.get("sym").and_then(Value::as_bool).unwrap_or(false);
    validate_ar_tuple("quantization_config", bits, group_size, sym)?;
    if qcfg.get("desc_act").and_then(Value::as_bool) == Some(true) {
        return Err(HfError::InvalidInput(
            "AutoRound desc_act=true is unsupported; export with desc_act=false".into(),
        ));
    }
    if let Some(extra) = qcfg.get("extra_config").and_then(Value::as_object) {
        for (layer_name, entry) in extra {
            let Some(obj) = entry.as_object() else {
                continue;
            };
            let lb = obj.get("bits").and_then(Value::as_u64).unwrap_or(bits);
            if matches!(lb, 16 | 32) {
                continue;
            }
            let lgs = obj
                .get("group_size")
                .and_then(Value::as_u64)
                .unwrap_or(group_size);
            let lsym = obj.get("sym").and_then(Value::as_bool).unwrap_or(sym);
            validate_ar_tuple(layer_name, lb, lgs, lsym)?;
        }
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

fn validate_gptq_object(qcfg: &Map<String, Value>) -> Result<(), HfError> {
    if qcfg.get("desc_act").and_then(Value::as_bool) == Some(true) {
        return Err(HfError::InvalidInput(
            "GPTQ desc_act=true is unsupported for lossless repack (requires desc_act=false)"
                .into(),
        ));
    }
    let bits = qcfg.get("bits").and_then(Value::as_u64).unwrap_or(0);
    let gs = qcfg.get("group_size").and_then(Value::as_u64).unwrap_or(0);
    let sym = qcfg.get("sym").and_then(Value::as_bool).unwrap_or(false);
    if bits != 4 || gs != W4A16G128Spec::GROUP_SIZE as u64 || !sym {
        return Err(HfError::InvalidInput(format!(
            "unsupported GPTQ quantization_config: bits={bits}, group_size={gs}, sym={sym} (expected 4/128/sym=true)"
        )));
    }
    Ok(())
}

fn validate_compressed_tensors_object(qcfg: &Map<String, Value>) -> Result<(), HfError> {
    if let Some(fmt) = qcfg
        .get("format")
        .and_then(Value::as_str)
        .filter(|&f| f != "pack-quantized")
    {
        return Err(HfError::InvalidInput(format!(
            "unsupported compressed-tensors format {fmt:?} (expected \"pack-quantized\")"
        )));
    }
    let groups = qcfg
        .get("config_groups")
        .and_then(Value::as_object)
        .filter(|g| !g.is_empty())
        .ok_or_else(|| {
            HfError::InvalidInput(
                "compressed-tensors quantization_config missing non-empty config_groups".into(),
            )
        })?;
    let mut validated_any = false;
    for (gname, group_val) in groups {
        let Some(gobj) = group_val.as_object() else {
            continue;
        };
        if let Some(gfmt) = gobj
            .get("format")
            .and_then(Value::as_str)
            .filter(|&f| f != "pack-quantized")
        {
            return Err(HfError::InvalidInput(format!(
                "unsupported compressed-tensors group {gname:?} format {gfmt:?}"
            )));
        }
        let Some(w) = gobj.get("weights").and_then(Value::as_object) else {
            continue;
        };
        validated_any = true;
        let num_bits = w.get("num_bits").and_then(Value::as_u64).unwrap_or(0);
        let gs = w.get("group_size").and_then(Value::as_u64).unwrap_or(0);
        let sym = w.get("symmetric").and_then(Value::as_bool).unwrap_or(false);
        let wtype = w.get("type").and_then(Value::as_str).unwrap_or("int");
        if num_bits != 4 || gs != W4A16G128Spec::GROUP_SIZE as u64 || !sym || wtype != "int" {
            return Err(HfError::InvalidInput(format!(
                "unsupported compressed-tensors group {gname:?}: type={wtype:?}, num_bits={num_bits}, group_size={gs}, symmetric={sym}"
            )));
        }
    }
    if !validated_any {
        return Err(HfError::InvalidInput(
            "compressed-tensors config_groups contained no weights specification".into(),
        ));
    }
    Ok(())
}

/// Infers the routed-MoE [`MoeQuantMode`] from `config.json["quantization_config"]` when present.
#[must_use]
pub fn infer_prequant_moe_mode(hf_cfg: &Value) -> Option<MoeQuantMode> {
    let qcfg = extract_quant_config(hf_cfg)?;
    let default_bits = qcfg.get("bits").and_then(Value::as_u64);
    let (mut gu_bits, mut dn_bits) = (None, None);
    if let Some(extra) = qcfg.get("extra_config").and_then(Value::as_object) {
        for (name, val) in extra {
            let Some(bits) = val
                .get("bits")
                .and_then(Value::as_u64)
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
    }
    match (gu_bits.or(default_bits)?, dn_bits.or(default_bits)?) {
        (3, 4) => Some(MoeQuantMode::W3GuW4Dn),
        (3, 3) => Some(MoeQuantMode::W3a16G64),
        (4, 4) => Some(MoeQuantMode::W4a16G128),
        _ => None,
    }
}

/// Returns `true` if `loader` contains pre-quantized tensors for `prefix` (`qweight` or `weight_packed`).
#[must_use]
pub fn loader_has_prequant(loader: &SafetensorsLoader, prefix: &str) -> bool {
    loader.has(&format!("{prefix}.qweight")) || loader.has(&format!("{prefix}.weight_packed"))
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
        let (qw_info, qw_in) = loader.load_u32_words(&qw_name)?;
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
        return Ok(PackedMatrix {
            rows: n,
            cols: k,
            qw,
            sc,
        });
    }

    let wp_name = format!("{prefix}.weight_packed");
    if loader.has(&wp_name) {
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
        let (wp_info, wp_in) = loader.load_u32_words(&wp_name)?;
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
        return Ok(PackedMatrix {
            rows: n,
            cols: k,
            qw,
            sc,
        });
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

/// Loads one linear projection from [`SafetensorsLoader`] as canonical `W4A16_G128`.
pub fn load_linear_as_w4a16(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<PackedW4Matrix, HfError> {
    if loader_has_prequant(loader, prefix) {
        let m = load_prequant_matrix(loader, prefix, TensorDType::W4A16G128)?;
        return Ok(PackedW4Matrix {
            rows: m.rows,
            cols: m.cols,
            qw: m.qw,
            sc: m.sc,
        });
    }
    let weight_name = format!("{prefix}.weight");
    let (shape, w) = loader.load_f32(&weight_name)?;
    if shape.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "expected 2D weight for {weight_name}, got {shape:?}"
        )));
    }
    let (qw, sc) = quantize_pack_w4a16_g128(&w, shape[0], shape[1])?;
    Ok(PackedW4Matrix {
        rows: shape[0],
        cols: shape[1],
        qw,
        sc,
    })
}

fn concat_tiled_parts<T, S: Copy>(
    label: &str,
    parts: &[&T],
    dims: impl Fn(&T) -> (usize, usize),
    slices: impl Fn(&T) -> (&[u32], &[S]),
) -> Result<(usize, usize, Vec<u32>, Vec<S>), HfError> {
    let Some(first) = parts.first() else {
        return Err(HfError::InvalidShape(format!(
            "{label} requires at least one matrix"
        )));
    };
    let cols = dims(first).1;
    let (mut rows, mut qw_len, mut sc_len) = (0, 0, 0);
    for p in parts {
        let (r, c) = dims(p);
        if c != cols {
            return Err(HfError::InvalidShape(format!(
                "{label} column mismatch: expected {cols}, got {c}"
            )));
        }
        let (q, s) = slices(p);
        rows += r;
        qw_len += q.len();
        sc_len += s.len();
    }
    let (mut qw, mut sc) = (Vec::with_capacity(qw_len), Vec::with_capacity(sc_len));
    for p in parts {
        let (q, s) = slices(p);
        qw.extend_from_slice(q);
        sc.extend_from_slice(s);
    }
    Ok((rows, cols, qw, sc))
}

type SplitTiled<S> = (Vec<u32>, Vec<S>, Vec<u32>, Vec<S>);

fn deinterleave_tiled_q_gate<S: Copy>(
    label: &str,
    rows: usize,
    qw: &[u32],
    sc: &[S],
    n_heads: usize,
    head_dim: usize,
    tile_n: usize,
    qw_head_block: usize,
    sc_head_block: usize,
) -> Result<SplitTiled<S>, HfError> {
    let expected_rows = n_heads * 2 * head_dim;
    if rows != expected_rows || !head_dim.is_multiple_of(tile_n) {
        return Err(HfError::InvalidShape(format!(
            "{label} invalid dims: rows={rows} expected={expected_rows} head_dim={head_dim}"
        )));
    }
    let (mut q_qw, mut g_qw) = (
        Vec::with_capacity(n_heads * qw_head_block),
        Vec::with_capacity(n_heads * qw_head_block),
    );
    let (mut q_sc, mut g_sc) = (
        Vec::with_capacity(n_heads * sc_head_block),
        Vec::with_capacity(n_heads * sc_head_block),
    );
    for h in 0..n_heads {
        let qb = h * 2 * qw_head_block;
        q_qw.extend_from_slice(&qw[qb..qb + qw_head_block]);
        g_qw.extend_from_slice(&qw[qb + qw_head_block..qb + 2 * qw_head_block]);
        let sb = h * 2 * sc_head_block;
        q_sc.extend_from_slice(&sc[sb..sb + sc_head_block]);
        g_sc.extend_from_slice(&sc[sb + sc_head_block..sb + 2 * sc_head_block]);
    }
    Ok((q_qw, q_sc, g_qw, g_sc))
}

/// Concatenates packed `W4A16_G128` matrices along output rows (e.g. `Q || K || V`).
pub fn concat_w4a16_rows(parts: &[&PackedW4Matrix]) -> Result<PackedW4Matrix, HfError> {
    let (rows, cols, qw, sc) = concat_tiled_parts(
        "concat_w4a16_rows",
        parts,
        |p| (p.rows, p.cols),
        |p| (&p.qw, &p.sc),
    )?;
    Ok(PackedW4Matrix { rows, cols, qw, sc })
}

/// Splits a packed `W4A16_G128` Qwen3.8 `q_proj` (`[n_heads, 2, head_dim, hidden]`) into
/// separate `(Q, ATTN_OUT_GATE)` packed matrices without dequantizing.
pub fn deinterleave_w4a16_q_gate(
    packed: &PackedW4Matrix,
    n_heads: usize,
    head_dim: usize,
) -> Result<(PackedW4Matrix, PackedW4Matrix), HfError> {
    let (q_qw, q_sc, g_qw, g_sc) = deinterleave_tiled_q_gate(
        "deinterleave_w4a16_q_gate",
        packed.rows,
        &packed.qw,
        &packed.sc,
        n_heads,
        head_dim,
        W4A16G128Spec::TILE_N,
        W4A16G128Spec::qweight_u32_count(head_dim, packed.cols),
        W4A16G128Spec::scale_f16_count(head_dim, packed.cols),
    )?;
    let q_rows = n_heads * head_dim;
    Ok((
        PackedW4Matrix {
            rows: q_rows,
            cols: packed.cols,
            qw: q_qw,
            sc: q_sc,
        },
        PackedW4Matrix {
            rows: q_rows,
            cols: packed.cols,
            qw: g_qw,
            sc: g_sc,
        },
    ))
}

/// Returns `true` if `loader` contains an NVIDIA ModelOpt NVFP4 triplet for `prefix`.
#[must_use]
pub fn loader_has_nvfp4(loader: &SafetensorsLoader, prefix: &str) -> bool {
    loader.has(&format!("{prefix}.weight"))
        && loader.has(&format!("{prefix}.weight_scale"))
        && loader.has(&format!("{prefix}.weight_scale_2"))
}

/// Loads one NVIDIA ModelOpt NVFP4 projection from [`SafetensorsLoader`] into tiled `NVFP4_G16`.
pub fn load_nvfp4_matrix(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<PackedNvfp4Matrix, HfError> {
    let w_name = format!("{prefix}.weight");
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
    let gs_name = format!("{prefix}.weight_scale_2");
    let (gs_info, gs_raw) = loader.load_raw_bytes(&gs_name)?;
    let global_scale = decode_safetensors_f32(&gs_raw, &gs_info.dtype, 1, &gs_name)?[0];
    if !global_scale.is_finite() {
        return Err(HfError::InvalidInput(format!(
            "non-finite NVFP4 weight_scale_2 ({global_scale}) for {gs_name}"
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

/// Concatenates packed `NVFP4_G16` matrices along output rows (e.g. `Q || K || V`).
pub fn concat_nvfp4_rows(parts: &[&PackedNvfp4Matrix]) -> Result<ConcatNvfp4Rows, HfError> {
    let (rows, cols, qw, sc) = concat_tiled_parts(
        "concat_nvfp4_rows",
        parts,
        |p| (p.rows, p.cols),
        |p| (&p.qw, &p.sc),
    )?;
    Ok(ConcatNvfp4Rows {
        rows,
        cols,
        qw,
        sc,
        global_scales: parts.iter().map(|p| p.global_scale).collect(),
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
        packed.rows,
        &packed.qw,
        &packed.sc,
        n_heads,
        head_dim,
        Nvfp4G16Spec::TILE_N,
        Nvfp4G16Spec::qweight_u32_count(head_dim, packed.cols),
        Nvfp4G16Spec::scale_u8_count(head_dim, packed.cols),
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
