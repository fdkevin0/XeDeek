//! Model-agnostic `MoNE` (Mixture of Novices and Experts) sparse retained-expert mapping
//! (`mone_retained_experts.json`) and constant novice output vector (`experts.novices`) loader.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::prequant::{loader_has_nvfp4, loader_has_prequant};
use crate::safetensors::SafetensorsLoader;
use crate::HfError;

/// Canonical filename for per-layer retained-expert ID maps in MoNE checkpoints.
pub const MONE_RETAINED_EXPERTS_FILE: &str = "mone_retained_experts.json";

/// Per-layer mapping between original router expert IDs (`0..total_experts`) and compact retained
/// expert slots (`0..retained_ids.len()`) or pruned novice slots (`0..pruned_ids.len()`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoneLayerMap {
    total_experts: usize,
    retained_ids: Vec<u32>,
    pruned_ids: Vec<u32>,
    /// Length `total_experts`: `>= 0` gives compact expert index `0..R`, `< 0` encodes `-(novice_idx + 1)`.
    compact_by_orig: Vec<i32>,
}

impl MoneLayerMap {
    /// Builds and validates a layer mapping from `retained_ids` over `0..total_experts`.
    pub fn from_retained(
        total_experts: usize,
        mut retained_ids: Vec<u32>,
    ) -> Result<Self, HfError> {
        if total_experts == 0 {
            return Err(HfError::InvalidInput(
                "MoNE layer mapping requires total_experts > 0".into(),
            ));
        }
        if retained_ids.is_empty() || retained_ids.len() > total_experts {
            return Err(HfError::InvalidInput(format!(
                "MoNE retained expert count {} out of valid range 1..={total_experts}",
                retained_ids.len()
            )));
        }
        retained_ids.sort_unstable();
        let mut compact_by_orig = vec![0i32; total_experts];
        let mut seen = vec![false; total_experts];
        for (compact_idx, &orig) in retained_ids.iter().enumerate() {
            let idx = orig as usize;
            if idx >= total_experts {
                return Err(HfError::InvalidInput(format!(
                    "MoNE retained expert ID {orig} out of bounds for total_experts={total_experts}"
                )));
            }
            if seen[idx] {
                return Err(HfError::InvalidInput(format!(
                    "MoNE retained expert ID {orig} is duplicated"
                )));
            }
            seen[idx] = true;
            compact_by_orig[idx] = compact_idx as i32;
        }
        let mut pruned_ids = Vec::with_capacity(total_experts - retained_ids.len());
        for (orig, &is_kept) in seen.iter().enumerate() {
            if !is_kept {
                let novice_idx = pruned_ids.len() as i32;
                compact_by_orig[orig] = -(novice_idx + 1);
                pruned_ids.push(orig as u32);
            }
        }
        Ok(Self {
            total_experts,
            retained_ids,
            pruned_ids,
            compact_by_orig,
        })
    }

    /// Original router expert count (`E`).
    #[inline]
    #[must_use]
    pub const fn total_experts(&self) -> usize {
        self.total_experts
    }

    /// Number of retained full-MLP experts (`R`).
    #[inline]
    #[must_use]
    pub fn retained_count(&self) -> usize {
        self.retained_ids.len()
    }

    /// Number of pruned/novice expert slots (`E - R`).
    #[inline]
    #[must_use]
    pub fn pruned_count(&self) -> usize {
        self.pruned_ids.len()
    }

    /// Sorted ascending retained original expert IDs (`len == R`).
    #[inline]
    #[must_use]
    pub fn retained_ids(&self) -> &[u32] {
        &self.retained_ids
    }

    /// Sorted ascending pruned original expert IDs (`len == E - R`), matching `experts.novices` row order.
    #[inline]
    #[must_use]
    pub fn pruned_ids(&self) -> &[u32] {
        &self.pruned_ids
    }

    /// Raw lookup table (`>= 0` compact expert index, `< 0` encoded `-(novice_idx + 1)`).
    #[inline]
    #[must_use]
    pub fn compact_by_orig(&self) -> &[i32] {
        &self.compact_by_orig
    }

    /// Returns `Some(compact_idx)` when `orig_eid` is retained, or `None` if pruned/out-of-bounds.
    #[inline]
    #[must_use]
    pub fn compact_of(&self, orig_eid: usize) -> Option<usize> {
        self.compact_by_orig
            .get(orig_eid)
            .copied()
            .filter(|&v| v >= 0)
            .map(|v| v as usize)
    }

    /// Returns `Some(novice_idx)` when `orig_eid` is a pruned novice, or `None` if retained/out-of-bounds.
    #[inline]
    #[must_use]
    pub fn novice_of(&self, orig_eid: usize) -> Option<usize> {
        self.compact_by_orig
            .get(orig_eid)
            .copied()
            .filter(|&v| v < 0)
            .map(|v| (-(v + 1)) as usize)
    }

    /// Returns `true` when `orig_eid` is retained as a full MLP expert.
    #[inline]
    #[must_use]
    pub fn is_retained(&self, orig_eid: usize) -> bool {
        self.compact_of(orig_eid).is_some()
    }
}

/// Model-wide per-layer MoNE retained-expert mapping parsed from `mone_retained_experts.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoneRetainedMap {
    layers: Vec<Option<MoneLayerMap>>,
}

impl MoneRetainedMap {
    /// Returns the MoNE retained-expert mapping for `layer_idx`, if pruned.
    #[inline]
    #[must_use]
    pub fn layer(&self, layer_idx: usize) -> Option<&MoneLayerMap> {
        self.layers.get(layer_idx).and_then(Option::as_ref)
    }

    /// Returns the per-layer map slice (`len == num_hidden_layers`).
    #[inline]
    #[must_use]
    pub fn layers(&self) -> &[Option<MoneLayerMap>] {
        &self.layers
    }

    /// Returns `true` if at least one layer prunes at least one expert (`retained < total`).
    #[must_use]
    pub fn has_any_pruned(&self) -> bool {
        self.layers.iter().flatten().any(|m| m.pruned_count() > 0)
    }

    /// Returns the maximum retained expert count across all mapped layers (or `fallback` if none).
    #[must_use]
    pub fn max_retained_count(&self, fallback: usize) -> usize {
        self.layers
            .iter()
            .flatten()
            .map(MoneLayerMap::retained_count)
            .max()
            .unwrap_or(fallback)
    }

    /// Total retained expert count across all layers (`0` layers default to `total_experts`).
    #[must_use]
    pub fn total_retained_experts(&self, total_experts: usize) -> usize {
        self.layers
            .iter()
            .map(|l| {
                l.as_ref()
                    .map_or(total_experts, MoneLayerMap::retained_count)
            })
            .sum()
    }
}

fn parse_mone_layer_index(key: &str, layer_prefix: &str) -> Option<usize> {
    if key.starts_with("mtp.") || key.starts_with("model.visual.") || key.starts_with("visual.") {
        return None;
    }
    if let Some(rest) = key.strip_prefix(layer_prefix) {
        return rest.split('.').next()?.parse::<usize>().ok();
    }
    let pos = key.find("layers.")?;
    if pos > 0 && key.as_bytes()[pos - 1] != b'.' {
        return None;
    }
    let rest = &key[pos + "layers.".len()..];
    rest.split('.').next()?.parse::<usize>().ok()
}

/// Parses `mone_retained_experts.json` content into a validated [`MoneRetainedMap`].
pub fn parse_mone_retained_experts_json(
    raw: &str,
    layer_prefix: &str,
    num_layers: usize,
    total_experts: usize,
) -> Result<MoneRetainedMap, HfError> {
    let entries: BTreeMap<String, Vec<u32>> = serde_json::from_str(raw)
        .map_err(|e| HfError::InvalidInput(format!("invalid {MONE_RETAINED_EXPERTS_FILE}: {e}")))?;
    let mut layers: Vec<Option<MoneLayerMap>> = vec![None; num_layers];
    for (key, ids) in entries {
        let Some(layer_idx) = parse_mone_layer_index(&key, layer_prefix) else {
            continue;
        };
        if layer_idx >= num_layers {
            return Err(HfError::InvalidInput(format!(
                "{MONE_RETAINED_EXPERTS_FILE} key {key:?} layer {layer_idx} >= num_hidden_layers {num_layers}"
            )));
        }
        if layers[layer_idx].is_some() {
            return Err(HfError::InvalidInput(format!(
                "{MONE_RETAINED_EXPERTS_FILE} contains duplicate entry for layer {layer_idx} ({key:?})"
            )));
        }
        layers[layer_idx] = Some(MoneLayerMap::from_retained(total_experts, ids)?);
    }
    Ok(MoneRetainedMap { layers })
}

/// Loads `mone_retained_experts.json` from `hf_dir` when present, returning `Ok(None)` otherwise.
pub fn load_mone_retained_map(
    hf_dir: &Path,
    layer_prefix: &str,
    num_layers: usize,
    total_experts: usize,
) -> Result<Option<MoneRetainedMap>, HfError> {
    let path = hf_dir.join(MONE_RETAINED_EXPERTS_FILE);
    if !path.is_file() || num_layers == 0 || total_experts == 0 {
        return Ok(None);
    }
    let raw = fs::read_to_string(&path)?;
    let map = parse_mone_retained_experts_json(&raw, layer_prefix, num_layers, total_experts)?;
    Ok(map.has_any_pruned().then_some(map))
}

/// Loads per-layer MoNE constant novice output vectors (`{layer_prefix}{layer}.mlp.experts.novices`,
/// shape `[expected_novices, hidden]`) as FP32, returning `Ok(None)` if the tensor is absent.
pub fn load_mone_novices_f32(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    expected_novices: usize,
    hidden: usize,
) -> Result<Option<Vec<f32>>, HfError> {
    let key = format!("{layer_prefix}{layer}.mlp.experts.novices");
    if expected_novices == 0 || !loader.has(&key) {
        return Ok(None);
    }
    let (shape, vals) = loader.load_f32(&key)?;
    if shape != [expected_novices, hidden] {
        return Err(HfError::InvalidShape(format!(
            "MoNE novices tensor {key} shape {shape:?} != expected [{expected_novices}, {hidden}]"
        )));
    }
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(HfError::InvalidInput(format!(
            "MoNE novices tensor {key} contains non-finite values"
        )));
    }
    Ok(Some(vals))
}

/// Resolves the safetensors expert tensor indices for one MoE layer (auto-detecting compact
/// left-shifted `0..R` vs original-indexed `retained_ids` layouts when `mone` is present).
pub(crate) fn resolve_mone_safetensors_expert_indices(
    loader: &SafetensorsLoader,
    base: &str,
    num_experts: usize,
    mone: Option<&MoneLayerMap>,
) -> Vec<usize> {
    let Some(m) = mone else {
        return (0..num_experts).collect();
    };
    let r = m.retained_count();
    let has_proj = |idx: usize, proj: &str| {
        let p = format!("{base}.{idx}.{proj}");
        loader_has_nvfp4(loader, &p) || loader_has_prequant(loader, &p)
    };
    let has_e = |idx: usize| has_proj(idx, "down_proj") || has_proj(idx, "gate_proj");
    let is_compact = r > 0
        && (0..r).all(has_e)
        && m.retained_ids()
            .iter()
            .all(|&id| (id as usize) < r || !has_e(id as usize));
    if is_compact {
        (0..r).collect()
    } else {
        m.retained_ids().iter().map(|&id| id as usize).collect()
    }
}

/// Rejects checkpoints that would trigger online expert quantization under `native`.
pub fn require_packed_experts(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layers: usize,
    num_experts: usize,
) -> Result<(), HfError> {
    require_packed_experts_from(loader, layer_prefix, 0, layers, num_experts)
}

/// Rejects checkpoints whose MoE layers (`first_moe_layer..layers`) would trigger online expert
/// quantization under `native`.
pub fn require_packed_experts_from(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    first_moe_layer: usize,
    layers: usize,
    num_experts: usize,
) -> Result<(), HfError> {
    require_packed_experts_with_mone(
        loader,
        layer_prefix,
        first_moe_layer,
        layers,
        num_experts,
        None,
    )
}

/// MoNE-aware variant of [`require_packed_experts_from`] validating only the retained experts per layer.
pub fn require_packed_experts_with_mone(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    first_moe_layer: usize,
    layers: usize,
    num_experts: usize,
    mone: Option<&MoneRetainedMap>,
) -> Result<(), HfError> {
    if first_moe_layer >= layers {
        return Ok(());
    }
    let first_base = format!("{layer_prefix}{first_moe_layer}.mlp.experts");
    let first_indices = resolve_mone_safetensors_expert_indices(
        loader,
        &first_base,
        num_experts,
        mone.and_then(|m| m.layer(first_moe_layer)),
    );
    let first_e = first_indices.first().copied().unwrap_or(0);
    let gu_nvfp4 = loader_has_nvfp4(loader, &format!("{first_base}.{first_e}.gate_proj"));
    let dn_nvfp4 = loader_has_nvfp4(loader, &format!("{first_base}.{first_e}.down_proj"));
    let unsupported = |prefix: &str| {
        HfError::UnsupportedDtype(format!(
            "native expert execution requires consistently packed gate/up and down weights ({prefix}). Use a packed checkpoint or explicitly select w4 for floating-point experts"
        ))
    };
    for layer in first_moe_layer..layers {
        let base = format!("{layer_prefix}{layer}.mlp.experts");
        // The expert loader prefers fused floating tensors over per-expert keys.
        if loader.has(&format!("{base}.gate_up_proj")) && loader.has(&format!("{base}.down_proj")) {
            return Err(unsupported(&base));
        }
        let st_indices = resolve_mone_safetensors_expert_indices(
            loader,
            &base,
            num_experts,
            mone.and_then(|m| m.layer(layer)),
        );
        for expert in st_indices {
            for (proj, nvfp4) in [
                ("gate_proj", gu_nvfp4),
                ("up_proj", gu_nvfp4),
                ("down_proj", dn_nvfp4),
            ] {
                let prefix = format!("{base}.{expert}.{proj}");
                if !(if nvfp4 {
                    loader_has_nvfp4(loader, &prefix)
                } else {
                    loader_has_prequant(loader, &prefix)
                }) {
                    return Err(unsupported(&prefix));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mone_retained_experts_and_builds_exact_compact_and_novice_maps() {
        let json = r#"{
            "model.language_model.layers.0.mlp.experts": [0, 1, 2, 4, 7],
            "model.language_model.layers.1.mlp.experts": [1, 3, 5, 6, 7],
            "mtp.layers.0.mlp.experts": [0, 1, 2, 3, 4, 5, 6, 7]
        }"#;
        let map = parse_mone_retained_experts_json(json, "model.language_model.layers.", 2, 8)
            .expect("parse mone");
        assert!(map.has_any_pruned());
        assert_eq!(map.max_retained_count(8), 5);
        assert_eq!(map.total_retained_experts(8), 10);

        let l0 = map.layer(0).expect("layer 0");
        assert_eq!(l0.retained_ids(), &[0, 1, 2, 4, 7]);
        assert_eq!(l0.pruned_ids(), &[3, 5, 6]);
        assert_eq!(l0.compact_of(0), Some(0));
        assert_eq!(l0.compact_of(4), Some(3));
        assert_eq!(l0.compact_of(7), Some(4));
        assert_eq!(l0.compact_of(3), None);
        assert_eq!(l0.novice_of(3), Some(0));
        assert_eq!(l0.novice_of(5), Some(1));
        assert_eq!(l0.novice_of(6), Some(2));
        assert_eq!(l0.novice_of(4), None);

        let l1 = map.layer(1).expect("layer 1");
        assert_eq!(l1.pruned_ids(), &[0, 2, 4]);
        assert_eq!(l1.novice_of(0), Some(0));
        assert_eq!(l1.novice_of(2), Some(1));
        assert_eq!(l1.novice_of(4), Some(2));
    }

    #[test]
    fn rejects_invalid_mone_maps() {
        assert!(MoneLayerMap::from_retained(8, vec![]).is_err());
        assert!(MoneLayerMap::from_retained(8, vec![0, 0, 1]).is_err());
        assert!(MoneLayerMap::from_retained(8, vec![0, 8]).is_err());
        assert!(parse_mone_retained_experts_json(
            r#"{"model.layers.2.mlp.experts": [0, 1]}"#,
            "model.layers.",
            2,
            4
        )
        .is_err());
    }
}
