//! Unified lossless pre-quantized Safetensors detection, validation, and bit-repacking.
//!
//! Supports three standard HuggingFace pre-quantized Safetensors formats with zero
//! dequantization/requantization loss:
//! - **Intel AutoRound (`auto-round`)**: `W4A16_G128` (`bits=4, group_size=128, sym=true`),
//!   `W3A16_G64` (`bits=3, group_size=64, sym=true`), and mixed `W3GuW4Dn` checkpoints
//!   (`extra_config` with 3-bit `gate_proj`/`up_proj`, 4-bit `down_proj`, and BF16 dense layers).
//! - **GPTQ symmetric (`gptq`)**: `bits=4, group_size=128, sym=true, desc_act=false`.
//! - **Neural Magic / vLLM `compressed-tensors` (`pack-quantized`)**:
//!   `num_bits=4, group_size=128, symmetric=true, type="int"`.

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
use crate::safetensors::SafetensorsLoader;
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

/// Detects and validates `quantization_config` in a HuggingFace `config.json`.
///
/// Returns [`PreQuantFormat::None`] when no `quantization_config` is present or when the
/// checkpoint uses a float-block format (`fp8`, `mxfp8`, `nvfp4`, `fbgemm_fp8`) that is decoded
/// to float before packing.
///
/// # Errors
///
/// Returns [`HfError::InvalidInput`] if a pre-quantized `auto-round`, `gptq`, or
/// `compressed-tensors` config violates XeDeek's symmetric lossless invariants (e.g. `sym=false`,
/// `desc_act=true`, or unsupported `(bits, group_size)`).
pub fn detect_prequant_format(hf_cfg: &Value) -> Result<PreQuantFormat, HfError> {
    let Some(qcfg) = extract_quant_config(hf_cfg) else {
        return Ok(PreQuantFormat::None);
    };
    let method = qcfg
        .get("quant_method")
        .and_then(Value::as_str)
        .unwrap_or("");

    match method {
        "" => {
            // Synthetic or legacy configs omitting `quant_method`: check for AutoRound/GPTQ keys.
            if qcfg.contains_key("bits") {
                validate_autoround_object(qcfg)?;
                Ok(PreQuantFormat::AutoRound)
            } else {
                Ok(PreQuantFormat::None)
            }
        }
        "fp8" | "mxfp8" | "nvfp4" | "mxfp4" | "fbgemm_fp8" | "finegrained_fp8" => {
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
                    "unsupported modelopt quant_algo {algo:?}; supported float-block algorithms: NVFP4, MXFP8, FP8"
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
            "unsupported quantization_config.quant_method {other:?}; supported lossless formats: auto-round, gptq (sym, desc_act=false), compressed-tensors (pack-quantized int4 g128 sym)"
        ))),
    }
}

/// Validates an AutoRound `quantization_config` object (supporting uniform W4A16-G128,
/// uniform W3A16-G64, and mixed `W3GuW4Dn` with BF16 protected layers in `extra_config`).
///
/// # Errors
///
/// Returns [`HfError::InvalidInput`] if any quantized layer violates symmetric `(4, 128)` or
/// `(3, 64)` invariants.
pub fn validate_autoround_object(qcfg: &Map<String, Value>) -> Result<(), HfError> {
    let bits = qcfg.get("bits").and_then(Value::as_u64).unwrap_or(0);
    let group_size = qcfg.get("group_size").and_then(Value::as_u64).unwrap_or(0);
    let sym = qcfg.get("sym").and_then(Value::as_bool).unwrap_or(false);
    validate_ar_tuple("quantization_config", bits, group_size, sym)?;

    if let Some(desc_act) = qcfg.get("desc_act").and_then(Value::as_bool) {
        if desc_act {
            return Err(HfError::InvalidInput(
                "AutoRound desc_act=true is unsupported; export with desc_act=false".into(),
            ));
        }
    }

    if let Some(extra) = qcfg.get("extra_config").and_then(Value::as_object) {
        for (layer_name, entry) in extra {
            let Some(obj) = entry.as_object() else {
                continue;
            };
            let lb = obj.get("bits").and_then(Value::as_u64).unwrap_or(bits);
            if lb == 16 || lb == 32 {
                // Unquantized BF16/F16/F32 protected layer.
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
    let valid_pair = (bits == 4 && group_size == W4A16G128Spec::GROUP_SIZE as u64)
        || (bits == 3 && group_size == W3A16G64Spec::GROUP_SIZE as u64);
    if !sym || !valid_pair {
        return Err(HfError::InvalidInput(format!(
            "unsupported AutoRound {scope}: bits={bits}, group_size={group_size}, sym={sym} (expected sym=true with bits=4/group_size={} or bits=3/group_size={})",
            W4A16G128Spec::GROUP_SIZE,
            W3A16G64Spec::GROUP_SIZE,
        )));
    }
    Ok(())
}

fn validate_gptq_object(qcfg: &Map<String, Value>) -> Result<(), HfError> {
    let bits = qcfg.get("bits").and_then(Value::as_u64).unwrap_or(0);
    let group_size = qcfg.get("group_size").and_then(Value::as_u64).unwrap_or(0);
    let sym = qcfg.get("sym").and_then(Value::as_bool).unwrap_or(false);
    let desc_act = qcfg
        .get("desc_act")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if desc_act {
        return Err(HfError::InvalidInput(
            "GPTQ desc_act=true is unsupported for lossless repack (requires desc_act=false)"
                .into(),
        ));
    }
    if bits != 4 || group_size != W4A16G128Spec::GROUP_SIZE as u64 || !sym {
        return Err(HfError::InvalidInput(format!(
            "unsupported GPTQ quantization_config: bits={bits}, group_size={group_size}, sym={sym} (expected bits=4, group_size={}, sym=true, desc_act=false)",
            W4A16G128Spec::GROUP_SIZE
        )));
    }
    Ok(())
}

fn validate_compressed_tensors_object(qcfg: &Map<String, Value>) -> Result<(), HfError> {
    let top_format = qcfg.get("format").and_then(Value::as_str);
    if let Some(fmt) = top_format {
        if fmt != "pack-quantized" {
            return Err(HfError::InvalidInput(format!(
                "unsupported compressed-tensors format {fmt:?} (expected \"pack-quantized\")"
            )));
        }
    }

    let groups = qcfg
        .get("config_groups")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            HfError::InvalidInput(
                "compressed-tensors quantization_config missing config_groups".into(),
            )
        })?;
    if groups.is_empty() {
        return Err(HfError::InvalidInput(
            "compressed-tensors config_groups must not be empty".into(),
        ));
    }

    let mut validated_any = false;
    for (gname, group_val) in groups {
        let Some(gobj) = group_val.as_object() else {
            continue;
        };
        if let Some(gfmt) = gobj.get("format").and_then(Value::as_str) {
            if gfmt != "pack-quantized" {
                return Err(HfError::InvalidInput(format!(
                    "unsupported compressed-tensors group {gname:?} format {gfmt:?} (expected \"pack-quantized\")"
                )));
            }
        }
        let Some(weights) = gobj.get("weights").and_then(Value::as_object) else {
            continue;
        };
        validated_any = true;
        let num_bits = weights.get("num_bits").and_then(Value::as_u64).unwrap_or(0);
        let group_size = weights
            .get("group_size")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let symmetric = weights
            .get("symmetric")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let wtype = weights.get("type").and_then(Value::as_str).unwrap_or("int");
        if num_bits != 4
            || group_size != W4A16G128Spec::GROUP_SIZE as u64
            || !symmetric
            || wtype != "int"
        {
            return Err(HfError::InvalidInput(format!(
                "unsupported compressed-tensors group {gname:?}: type={wtype:?}, num_bits={num_bits}, group_size={group_size}, symmetric={symmetric} (expected type=\"int\", num_bits=4, group_size={}, symmetric=true)",
                W4A16G128Spec::GROUP_SIZE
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
    let mut gu_bits: Option<u64> = None;
    let mut dn_bits: Option<u64> = None;

    if let Some(extra) = qcfg.get("extra_config").and_then(Value::as_object) {
        for (name, val) in extra {
            let Some(bits) = val.get("bits").and_then(Value::as_u64) else {
                continue;
            };
            if bits != 3 && bits != 4 {
                continue;
            }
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

    let eff_gu = gu_bits.or(default_bits)?;
    let eff_dn = dn_bits.or(default_bits)?;
    match (eff_gu, eff_dn) {
        (3, 4) => Some(MoeQuantMode::W3GuW4Dn),
        (3, 3) => Some(MoeQuantMode::W3a16G64),
        (4, 4) => Some(MoeQuantMode::W4a16G128),
        _ => None,
    }
}

fn extract_quant_config(hf_cfg: &Value) -> Option<&Map<String, Value>> {
    hf_cfg
        .get("quantization_config")
        .and_then(Value::as_object)
        .or_else(|| {
            hf_cfg
                .get("text_config")
                .and_then(|tc| tc.get("quantization_config"))
                .and_then(Value::as_object)
        })
}

/// Accumulator for one pre-quantized linear projection (AutoRound, GPTQ-sym, or
/// `compressed-tensors`).
#[derive(Default)]
struct PackedLinearBuffer {
    qweight: Option<(Vec<usize>, Vec<u32>)>,
    scales: Option<(Vec<usize>, Vec<u16>)>,
    qzeros: Option<(Vec<usize>, Vec<u32>)>,
    weight_packed: Option<(Vec<usize>, Vec<u32>)>,
    weight_scale: Option<(Vec<usize>, Vec<u16>)>,
    weight_shape: Option<[usize; 2]>,
}

impl PackedLinearBuffer {
    /// Losslessly repacks this buffer into canonical `W4A16_G128` or `W3A16_G64`.
    pub(crate) fn repack_for_dtype(
        self,
        full_prefix: &str,
        target_dtype: TensorDType,
    ) -> Result<PackedMatrix, HfError> {
        if let (Some((wp_sh, wp)), Some((ws_sh, ws))) = (self.weight_packed, self.weight_scale) {
            if target_dtype != TensorDType::W4A16G128 {
                return Err(HfError::UnsupportedDtype(format!(
                    "compressed-tensors {full_prefix} only supports lossless W4A16_G128 repack, requested {target_dtype:?}"
                )));
            }
            if wp_sh.len() != 2 || ws_sh.len() != 2 {
                return Err(HfError::InvalidShape(format!(
                    "compressed-tensors {full_prefix} expects 2D weight_packed/weight_scale, got {wp_sh:?}/{ws_sh:?}"
                )));
            }
            let n = wp_sh[0];
            let k = wp_sh[1] * W4A16G128Spec::PACK_PER_U32;
            if let Some([sn, sk]) = self.weight_shape {
                if sn != n || sk != k {
                    return Err(HfError::InvalidShape(format!(
                        "compressed-tensors {full_prefix} weight_shape [{sn}, {sk}] != inferred [{n}, {k}]"
                    )));
                }
            }
            if ws_sh[0] != n || ws_sh[1] != k / W4A16G128Spec::GROUP_SIZE {
                return Err(HfError::InvalidShape(format!(
                    "compressed-tensors {full_prefix} weight_scale shape {ws_sh:?} != [{n}, {}]",
                    k / W4A16G128Spec::GROUP_SIZE
                )));
            }
            let (qw, sc) = repack_compressed_tensors_w4a16_g128(&wp, &ws, n, k)?;
            return Ok(PackedMatrix {
                rows: n,
                cols: k,
                qw,
                sc,
            });
        }

        let (qw_sh, qw_in) = self.qweight.ok_or_else(|| {
            HfError::MissingAsset(format!("missing qweight/weight_packed for {full_prefix}"))
        })?;
        let (sc_sh, sc_in) = self.scales.ok_or_else(|| {
            HfError::MissingAsset(format!("missing scales/weight_scale for {full_prefix}"))
        })?;
        if qw_sh.len() != 2 || sc_sh.len() != 2 {
            return Err(HfError::InvalidShape(format!(
                "pre-quantized {full_prefix} expects 2D qweight/scales, got {qw_sh:?}/{sc_sh:?}"
            )));
        }
        let qz_in = self.qzeros.map(|(_, v)| v);
        let n = qw_sh[1];

        match target_dtype {
            TensorDType::W4A16G128 => {
                let k = qw_sh[0] * W4A16G128Spec::PACK_PER_U32;
                let expected_groups = k / W4A16G128Spec::GROUP_SIZE;
                if sc_sh[0] != expected_groups || sc_sh[1] != n {
                    return Err(HfError::InvalidShape(format!(
                        "4-bit {full_prefix} scales shape {sc_sh:?} != [{expected_groups}, {n}] (is this a 3-bit checkpoint?)"
                    )));
                }
                let (qw, sc) = repack_autoround_w4a16_g128(&qw_in, &sc_in, qz_in.as_deref(), k, n)?;
                Ok(PackedMatrix {
                    rows: n,
                    cols: k,
                    qw,
                    sc,
                })
            }
            TensorDType::W3A16G64 => {
                if !qw_sh[0].is_multiple_of(3) {
                    return Err(HfError::InvalidShape(format!(
                        "AutoRound 3-bit {full_prefix} qweight.shape[0] ({}) must be divisible by 3",
                        qw_sh[0]
                    )));
                }
                let k = (qw_sh[0] / 3) * 32;
                let expected_groups = k / W3A16G64Spec::GROUP_SIZE;
                if sc_sh[0] != expected_groups || sc_sh[1] != n {
                    return Err(HfError::InvalidShape(format!(
                        "3-bit {full_prefix} scales shape {sc_sh:?} != [{expected_groups}, {n}]"
                    )));
                }
                let (qw, sc) = repack_autoround_w3a16_g64(&qw_in, &sc_in, qz_in.as_deref(), k, n)?;
                Ok(PackedMatrix {
                    rows: n,
                    cols: k,
                    qw,
                    sc,
                })
            }
            other => Err(HfError::UnsupportedDtype(format!(
                "unsupported pre-quantized repack target dtype {other:?} for {full_prefix}"
            ))),
        }
    }
}

/// Returns `true` if `loader` contains pre-quantized tensors for `prefix` (`qweight` or `weight_packed`).
#[must_use]
pub fn loader_has_prequant(loader: &SafetensorsLoader, prefix: &str) -> bool {
    loader.has(&format!("{prefix}.qweight")) || loader.has(&format!("{prefix}.weight_packed"))
}

/// Loads one pre-quantized linear projection (`qweight` / `weight_packed`) losslessly into
/// `target_dtype` (`W4A16G128` or `W3A16G64`).
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors, asymmetric zero-points, or shape mismatches.
pub fn load_prequant_matrix(
    loader: &SafetensorsLoader,
    prefix: &str,
    target_dtype: TensorDType,
) -> Result<PackedMatrix, HfError> {
    let qw_name = format!("{prefix}.qweight");
    if loader.has(&qw_name) {
        let (qw_info, qw_in) = loader.load_u32_words(&qw_name)?;
        let sc_name = format!("{prefix}.scales");
        let (sc_info, sc_in) = load_scales_f16_direct(loader, &sc_name)?;
        let qz_name = format!("{prefix}.qzeros");
        let qz_in = if loader.has(&qz_name) {
            Some(loader.load_u32_words(&qz_name)?.1)
        } else {
            None
        };
        let buf = PackedLinearBuffer {
            qweight: Some((qw_info.shape, qw_in)),
            scales: Some((sc_info.shape, sc_in)),
            qzeros: qz_in.map(|v| (Vec::new(), v)),
            ..PackedLinearBuffer::default()
        };
        return buf.repack_for_dtype(prefix, target_dtype);
    }

    let wp_name = format!("{prefix}.weight_packed");
    if loader.has(&wp_name) {
        let wzp_name = format!("{prefix}.weight_zero_point");
        if loader.has(&wzp_name) {
            return Err(HfError::InvalidInput(format!(
                "compressed-tensors {wzp_name} has weight_zero_point; only symmetric=true pack-quantized checkpoints are supported"
            )));
        }
        let (wp_info, wp_in) = loader.load_u32_words(&wp_name)?;
        let ws_name = format!("{prefix}.weight_scale");
        let (ws_info, ws_in) = load_scales_f16_direct(loader, &ws_name)?;
        let wsh_name = format!("{prefix}.weight_shape");
        let weight_shape = if loader.has(&wsh_name) {
            let (sh_info, sh_raw) = loader.load_raw_bytes(&wsh_name)?;
            Some(decode_shape_2d(&sh_info.dtype, &sh_raw, &wsh_name)?)
        } else {
            None
        };
        let buf = PackedLinearBuffer {
            weight_packed: Some((wp_info.shape, wp_in)),
            weight_scale: Some((ws_info.shape, ws_in)),
            weight_shape,
            ..PackedLinearBuffer::default()
        };
        return buf.repack_for_dtype(prefix, target_dtype);
    }

    Err(HfError::MissingAsset(format!(
        "missing pre-quantized tensors for prefix {prefix}"
    )))
}

fn load_scales_f16_direct(
    loader: &SafetensorsLoader,
    name: &str,
) -> Result<(crate::safetensors::SafetensorInfo, Vec<u16>), HfError> {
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
        _ => {
            let (info, raw) = loader.load_raw_bytes(name)?;
            let vals = decode_scales_f16(&info.dtype, &raw, name)?;
            Ok((info, vals))
        }
    }
}

/// Loads one linear projection from a random-access [`SafetensorsLoader`] as canonical `W4A16_G128`,
/// losslessly repacking AutoRound/GPTQ-sym/`compressed-tensors` or quantizing float `.weight`.
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors, invalid shapes, or I/O failures.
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

/// Concatenates packed `W4A16_G128` matrices along output rows (e.g. `Q || K || V`) with zero
/// dequantization.
pub fn concat_w4a16_rows(parts: &[&PackedW4Matrix]) -> Result<PackedW4Matrix, HfError> {
    let Some(first) = parts.first() else {
        return Err(HfError::InvalidShape(
            "concat_w4a16_rows requires at least one matrix".into(),
        ));
    };
    let cols = first.cols;
    let mut rows = 0usize;
    let mut qw_len = 0usize;
    let mut sc_len = 0usize;
    for p in parts {
        if p.cols != cols {
            return Err(HfError::InvalidShape(format!(
                "concat_w4a16_rows column mismatch: expected {cols}, got {}",
                p.cols
            )));
        }
        rows += p.rows;
        qw_len += p.qw.len();
        sc_len += p.sc.len();
    }
    let mut qw = Vec::with_capacity(qw_len);
    let mut sc = Vec::with_capacity(sc_len);
    for p in parts {
        qw.extend_from_slice(&p.qw);
        sc.extend_from_slice(&p.sc);
    }
    Ok(PackedW4Matrix { rows, cols, qw, sc })
}

/// Splits a packed `W4A16_G128` Qwen3.8 `q_proj` (`[n_heads, 2, head_dim, hidden]`) into
/// separate `(Q, ATTN_OUT_GATE)` packed matrices without dequantizing.
pub fn deinterleave_w4a16_q_gate(
    packed: &PackedW4Matrix,
    n_heads: usize,
    head_dim: usize,
) -> Result<(PackedW4Matrix, PackedW4Matrix), HfError> {
    let expected_rows = n_heads * 2 * head_dim;
    if packed.rows != expected_rows || !head_dim.is_multiple_of(W4A16G128Spec::TILE_N) {
        return Err(HfError::InvalidShape(format!(
            "deinterleave_w4a16_q_gate invalid dims: rows={} expected={expected_rows} head_dim={head_dim}",
            packed.rows
        )));
    }
    let head_nt = head_dim / W4A16G128Spec::TILE_N;
    let num_kg = packed.cols / W4A16G128Spec::GROUP_SIZE;
    let qw_head_block = head_nt * num_kg * W4A16G128Spec::SUBS_PER_GROUP * W4A16G128Spec::TILE_N;
    let sc_head_block = head_nt * num_kg * W4A16G128Spec::TILE_N;

    let mut q_qw = Vec::with_capacity(n_heads * qw_head_block);
    let mut g_qw = Vec::with_capacity(n_heads * qw_head_block);
    let mut q_sc = Vec::with_capacity(n_heads * sc_head_block);
    let mut g_sc = Vec::with_capacity(n_heads * sc_head_block);
    for h in 0..n_heads {
        let qb = h * 2 * qw_head_block;
        q_qw.extend_from_slice(&packed.qw[qb..qb + qw_head_block]);
        g_qw.extend_from_slice(&packed.qw[qb + qw_head_block..qb + 2 * qw_head_block]);
        let sb = h * 2 * sc_head_block;
        q_sc.extend_from_slice(&packed.sc[sb..sb + sc_head_block]);
        g_sc.extend_from_slice(&packed.sc[sb + sc_head_block..sb + 2 * sc_head_block]);
    }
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

fn decode_scales_f16(dtype: &str, raw: &[u8], name: &str) -> Result<Vec<u16>, HfError> {
    match dtype {
        "F16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(HfError::InvalidShape(format!(
                    "odd F16 byte length {} for {name}",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_le_bytes(b))
                .collect())
        }
        "BF16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(HfError::InvalidShape(format!(
                    "odd BF16 byte length {} for {name}",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16::from_f32(half::bf16::from_le_bytes(b).to_f32()).to_bits())
                .collect())
        }
        "F32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(HfError::InvalidShape(format!(
                    "F32 byte length {} not divisible by 4 for {name}",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f16::from_f32(f32::from_le_bytes(b)).to_bits())
                .collect())
        }
        other => Err(HfError::UnsupportedDtype(format!(
            "unsupported pre-quantized scale dtype {other:?} for {name}"
        ))),
    }
}

fn decode_shape_2d(dtype: &str, raw: &[u8], name: &str) -> Result<[usize; 2], HfError> {
    let vals: Vec<usize> = match dtype {
        "I64" => raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&b| {
                usize::try_from(i64::from_le_bytes(b)).map_err(|_| {
                    HfError::InvalidShape(format!("negative weight_shape dim in {name}"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?,
        "I32" => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| {
                usize::try_from(i32::from_le_bytes(b)).map_err(|_| {
                    HfError::InvalidShape(format!("negative weight_shape dim in {name}"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?,
        other => {
            return Err(HfError::UnsupportedDtype(format!(
                "expected I64/I32 for {name}, got {other:?}"
            )));
        }
    };
    if vals.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "expected 2D weight_shape for {name}, got {vals:?}"
        )));
    }
    Ok([vals[0], vals[1]])
}

// ---------------------------------------------------------------------------
// NVIDIA ModelOpt NVFP4 (`weight` U8 + `weight_scale` F8_E4M3 + `weight_scale_2` F32)
// ---------------------------------------------------------------------------

/// Returns `true` if `loader` contains an NVIDIA ModelOpt NVFP4 triplet for `prefix`.
#[must_use]
pub fn loader_has_nvfp4(loader: &SafetensorsLoader, prefix: &str) -> bool {
    loader.has(&format!("{prefix}.weight"))
        && loader.has(&format!("{prefix}.weight_scale"))
        && loader.has(&format!("{prefix}.weight_scale_2"))
}

/// Streaming accumulator for one NVIDIA ModelOpt NVFP4 linear projection.
#[derive(Default)]
struct Nvfp4LinearBuffer {
    weight: Option<(Vec<usize>, Vec<u8>)>,
    weight_scale: Option<(Vec<usize>, Vec<u8>)>,
    weight_scale_2: Option<f32>,
}

impl Nvfp4LinearBuffer {
    /// Inserts one NVFP4 component tensor (`weight`, `weight_scale`, `weight_scale_2`, `input_scale`).
    pub(crate) fn insert_field(
        &mut self,
        suffix: &str,
        dtype: &str,
        shape: &[usize],
        raw: &[u8],
        full_name: &str,
    ) -> Result<(), HfError> {
        match suffix {
            "weight" => {
                if !matches!(dtype, "U8" | "F4" | "E2M1") {
                    return Err(HfError::UnsupportedDtype(format!(
                        "NVFP4 {full_name} expected U8/F4/E2M1 weight, got {dtype:?}"
                    )));
                }
                self.weight = Some((shape.to_vec(), raw.to_vec()));
            }
            "weight_scale" => {
                if !matches!(dtype, "F8_E4M3" | "U8") {
                    return Err(HfError::UnsupportedDtype(format!(
                        "NVFP4 {full_name} expected F8_E4M3/U8 weight_scale, got {dtype:?}"
                    )));
                }
                self.weight_scale = Some((shape.to_vec(), raw.to_vec()));
            }
            "weight_scale_2" => {
                let gs = decode_scalar_f32(dtype, raw, full_name)?;
                if !gs.is_finite() {
                    return Err(HfError::InvalidInput(format!(
                        "non-finite NVFP4 weight_scale_2 ({gs}) for {full_name}"
                    )));
                }
                self.weight_scale_2 = Some(gs);
            }
            // ModelOpt activation `input_scale` and unknown suffixes are ignored.
            _ => {}
        }
        Ok(())
    }

    /// Losslessly bit-repacks this buffer into canonical tiled `NVFP4_G16`.
    pub(crate) fn repack_nvfp4(self, full_prefix: &str) -> Result<PackedNvfp4Matrix, HfError> {
        let (w_sh, w_u8) = self.weight.ok_or_else(|| {
            HfError::MissingAsset(format!("missing NVFP4 weight for {full_prefix}"))
        })?;
        let (s_sh, s_u8) = self.weight_scale.ok_or_else(|| {
            HfError::MissingAsset(format!("missing NVFP4 weight_scale for {full_prefix}"))
        })?;
        let global_scale = self.weight_scale_2.ok_or_else(|| {
            HfError::MissingAsset(format!("missing NVFP4 weight_scale_2 for {full_prefix}"))
        })?;
        if w_sh.len() != 2 || s_sh.len() != 2 {
            return Err(HfError::InvalidShape(format!(
                "NVFP4 {full_prefix} expects 2D weight/weight_scale, got {w_sh:?}/{s_sh:?}"
            )));
        }
        let rows = w_sh[0];
        let cols = w_sh[1] * 2;
        if s_sh[0] != rows || s_sh[1] != cols / Nvfp4G16Spec::GROUP_SIZE {
            return Err(HfError::InvalidShape(format!(
                "NVFP4 {full_prefix} weight_scale shape {s_sh:?} != [{rows}, {}]",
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
}

/// Loads one NVIDIA ModelOpt NVFP4 projection from a random-access [`SafetensorsLoader`]
/// and losslessly bit-repacks it into canonical tiled `NVFP4_G16`.
pub fn load_nvfp4_matrix(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<PackedNvfp4Matrix, HfError> {
    let mut buf = Nvfp4LinearBuffer::default();
    let w_name = format!("{prefix}.weight");
    let (w_info, w_raw) = loader.load_raw_bytes(&w_name)?;
    buf.insert_field("weight", &w_info.dtype, &w_info.shape, &w_raw, &w_name)?;

    let s_name = format!("{prefix}.weight_scale");
    let (s_info, s_raw) = loader.load_raw_bytes(&s_name)?;
    buf.insert_field(
        "weight_scale",
        &s_info.dtype,
        &s_info.shape,
        &s_raw,
        &s_name,
    )?;

    let gs_name = format!("{prefix}.weight_scale_2");
    let (gs_info, gs_raw) = loader.load_raw_bytes(&gs_name)?;
    buf.insert_field(
        "weight_scale_2",
        &gs_info.dtype,
        &gs_info.shape,
        &gs_raw,
        &gs_name,
    )?;
    buf.repack_nvfp4(prefix)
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

/// Concatenates packed `NVFP4_G16` matrices along output rows (e.g. `Q || K || V`) with zero
/// dequantization.
pub fn concat_nvfp4_rows(parts: &[&PackedNvfp4Matrix]) -> Result<ConcatNvfp4Rows, HfError> {
    let Some(first) = parts.first() else {
        return Err(HfError::InvalidShape(
            "concat_nvfp4_rows requires at least one matrix".into(),
        ));
    };
    let cols = first.cols;
    let mut rows = 0usize;
    let mut qw_len = 0usize;
    let mut sc_len = 0usize;
    let mut global_scales = Vec::with_capacity(parts.len());
    for p in parts {
        if p.cols != cols {
            return Err(HfError::InvalidShape(format!(
                "concat_nvfp4_rows column mismatch: expected {cols}, got {}",
                p.cols
            )));
        }
        rows += p.rows;
        qw_len += p.qw.len();
        sc_len += p.sc.len();
        global_scales.push(p.global_scale);
    }
    let mut qw = Vec::with_capacity(qw_len);
    let mut sc = Vec::with_capacity(sc_len);
    for p in parts {
        qw.extend_from_slice(&p.qw);
        sc.extend_from_slice(&p.sc);
    }
    Ok(ConcatNvfp4Rows {
        rows,
        cols,
        qw,
        sc,
        global_scales,
    })
}

/// Splits a packed `NVFP4_G16` Qwen3.8 `q_proj` (`[n_heads, 2, head_dim, hidden]`) into
/// separate `(Q, ATTN_OUT_GATE)` packed matrices without dequantizing.
pub fn deinterleave_nvfp4_q_gate(
    packed: &PackedNvfp4Matrix,
    n_heads: usize,
    head_dim: usize,
) -> Result<(PackedNvfp4Matrix, PackedNvfp4Matrix), HfError> {
    let expected_rows = n_heads * 2 * head_dim;
    if packed.rows != expected_rows || !head_dim.is_multiple_of(Nvfp4G16Spec::TILE_N) {
        return Err(HfError::InvalidShape(format!(
            "deinterleave_nvfp4_q_gate invalid dims: rows={} expected={expected_rows} head_dim={head_dim}",
            packed.rows
        )));
    }
    let qw_head_block = Nvfp4G16Spec::qweight_u32_count(head_dim, packed.cols);
    let sc_head_block = Nvfp4G16Spec::scale_u8_count(head_dim, packed.cols);

    let mut q_qw = Vec::with_capacity(n_heads * qw_head_block);
    let mut g_qw = Vec::with_capacity(n_heads * qw_head_block);
    let mut q_sc = Vec::with_capacity(n_heads * sc_head_block);
    let mut g_sc = Vec::with_capacity(n_heads * sc_head_block);
    for h in 0..n_heads {
        let qb = h * 2 * qw_head_block;
        q_qw.extend_from_slice(&packed.qw[qb..qb + qw_head_block]);
        g_qw.extend_from_slice(&packed.qw[qb + qw_head_block..qb + 2 * qw_head_block]);
        let sb = h * 2 * sc_head_block;
        q_sc.extend_from_slice(&packed.sc[sb..sb + sc_head_block]);
        g_sc.extend_from_slice(&packed.sc[sb + sc_head_block..sb + 2 * sc_head_block]);
    }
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

fn decode_scalar_f32(dtype: &str, raw: &[u8], name: &str) -> Result<f32, HfError> {
    let vals = crate::safetensors::decode_safetensors_f32(raw, dtype, 1, name)?;
    vals.first()
        .copied()
        .ok_or_else(|| HfError::InvalidShape(format!("empty scalar {name} (dtype={dtype:?})")))
}
