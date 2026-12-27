//! Optional `Qwen4-35B-A3B-MFlashKV` 3-layer lookahead indexer overlay loader.
//!
//! Parses per-QSA-layer 2D projection weights (`layers.<N>.*` / `model.layers.<N>.*`) from a
//! single `.safetensors` file or directory of `*.safetensors` shards into FP16 bits, returning
//! `Ok(None)` with zero overhead when no overlay path is configured or present on disk.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::load::f32_slice_to_f16_bits;
use crate::safetensors::{read_safetensors_header, SafetensorsLoader};
use crate::HfError;

/// Default lookahead lead distance (`N - 3 -> N`) for Qwen4 QSA prefetch scheduling.
pub const MFLASHKV_LOOKAHEAD_LAYERS: usize = 3;

/// One target QSA layer's lookahead indexer projection weights in IEEE-754 FP16 bits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MFlashKvOverlayLayer {
    /// Target QSA layer index (`N`) that consumes the prefetched KV pages.
    pub target_qsa_layer: usize,
    /// Trigger layer index (`target_qsa_layer.saturating_sub(lookahead_layers)`).
    pub trigger_layer: usize,
    /// Row-major FP16 weight matrix bits (`rows * cols` elements).
    pub weights_f16: Vec<u16>,
    /// Matrix row count.
    pub rows: usize,
    /// Matrix column count.
    pub cols: usize,
}

/// Optional MFlashKV lookahead indexer overlay loaded from safetensors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MFlashKvOverlay {
    /// Number of layers ahead of each target QSA layer to trigger async prefetch.
    pub lookahead_layers: usize,
    /// Per-layer lookahead projection weights sorted by [`MFlashKvOverlayLayer::target_qsa_layer`].
    pub layers: Vec<MFlashKvOverlayLayer>,
}

impl MFlashKvOverlay {
    /// Loads an optional MFlashKV safetensors overlay from a file or directory.
    ///
    /// Returns `Ok(None)` if `path` is `None` or the target file/directory does not exist.
    /// Supports both a single `.safetensors` file and a directory containing an indexed checkpoint
    /// or one or more `*.safetensors` files.
    pub fn load_optional(path: Option<&Path>) -> Result<Option<Self>, HfError> {
        let Some(path) = path else {
            return Ok(None);
        };
        if !path.exists() {
            return Ok(None);
        }
        let shard_paths = collect_overlay_shards(path)?;
        let lookahead_layers = read_overlay_lookahead_layers(&shard_paths)?;
        let loaders = open_overlay_loaders(path, &shard_paths)?;

        let mut by_target: BTreeMap<usize, MFlashKvOverlayLayer> = BTreeMap::new();
        for loader in &loaders {
            for name in loader.tensor_names() {
                let Some(target_qsa_layer) = parse_overlay_layer_index(&name) else {
                    continue;
                };
                if by_target.contains_key(&target_qsa_layer) {
                    return Err(HfError::InvalidInput(format!(
                        "duplicate MFlashKV overlay tensor for layer {target_qsa_layer}: {name}"
                    )));
                }
                let (rows, cols, weights_f16) = load_overlay_matrix_f16(loader, &name)?;
                let trigger_layer = target_qsa_layer.saturating_sub(lookahead_layers);
                by_target.insert(
                    target_qsa_layer,
                    MFlashKvOverlayLayer {
                        target_qsa_layer,
                        trigger_layer,
                        weights_f16,
                        rows,
                        cols,
                    },
                );
            }
        }

        if by_target.is_empty() {
            return Err(HfError::MissingAsset(format!(
                "no layers.<N>.* lookahead indexer tensors found in {}",
                path.display()
            )));
        }

        Ok(Some(Self {
            lookahead_layers,
            layers: by_target.into_values().collect(),
        }))
    }

    /// Looks up the lookahead overlay layer scheduled to fire at `trigger_layer`.
    #[must_use]
    pub fn layer_for_trigger(&self, trigger_layer: usize) -> Option<&MFlashKvOverlayLayer> {
        self.layers
            .iter()
            .find(|layer| layer.trigger_layer == trigger_layer)
    }

    /// Looks up the lookahead overlay layer targeting QSA layer `target_layer`.
    #[must_use]
    pub fn layer_for_target(&self, target_layer: usize) -> Option<&MFlashKvOverlayLayer> {
        self.layers
            .iter()
            .find(|layer| layer.target_qsa_layer == target_layer)
    }

    /// Total FP16 weight payload size across all loaded overlay layers in bytes.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| {
                layer
                    .weights_f16
                    .len()
                    .saturating_mul(std::mem::size_of::<u16>())
            })
            .sum()
    }
}

fn collect_overlay_shards(path: &Path) -> Result<Vec<PathBuf>, HfError> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(HfError::InvalidInput(format!(
            "MFlashKV overlay path is neither a file nor a directory: {}",
            path.display()
        )));
    }
    let mut shards = Vec::new();
    for entry in fs::read_dir(path)? {
        let p = entry?.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            shards.push(p);
        }
    }
    shards.sort_unstable();
    if shards.is_empty() {
        return Err(HfError::MissingAsset(format!(
            "no .safetensors overlay files found in {}",
            path.display()
        )));
    }
    Ok(shards)
}

fn open_overlay_loaders(
    root: &Path,
    shard_paths: &[PathBuf],
) -> Result<Vec<SafetensorsLoader>, HfError> {
    if root.is_dir()
        && (root.join("model.safetensors.index.json").is_file()
            || root.join("consolidated.safetensors.index.json").is_file())
    {
        return Ok(vec![SafetensorsLoader::open(root)?]);
    }
    shard_paths
        .iter()
        .map(SafetensorsLoader::open_single_file)
        .collect()
}

fn read_overlay_lookahead_layers(shard_paths: &[PathBuf]) -> Result<usize, HfError> {
    for shard in shard_paths {
        let header = read_safetensors_header(shard)?;
        if let Some(raw) = header
            .metadata
            .get("lookahead_layers")
            .or_else(|| header.metadata.get("lookahead_distance"))
        {
            let parsed = raw.parse::<usize>().map_err(|_| {
                HfError::InvalidInput(format!(
                    "invalid MFlashKV metadata lookahead_layers={raw:?} in {}",
                    shard.display()
                ))
            })?;
            if parsed == 0 {
                return Err(HfError::InvalidInput(format!(
                    "MFlashKV metadata lookahead_layers must be positive in {}",
                    shard.display()
                )));
            }
            return Ok(parsed);
        }
    }
    Ok(MFLASHKV_LOOKAHEAD_LAYERS)
}

fn parse_overlay_layer_index(name: &str) -> Option<usize> {
    let rest = name
        .strip_prefix("model.layers.")
        .or_else(|| name.strip_prefix("mflashkv.layers."))
        .or_else(|| name.strip_prefix("layers."))?;
    let (idx_str, suffix) = rest.split_once('.')?;
    if suffix.is_empty() {
        return None;
    }
    idx_str.parse::<usize>().ok()
}

fn load_overlay_matrix_f16(
    loader: &SafetensorsLoader,
    name: &str,
) -> Result<(usize, usize, Vec<u16>), HfError> {
    let (_, _, info) = loader.tensor_info(name)?;
    if info.shape.len() != 2 || info.shape[0] == 0 || info.shape[1] == 0 {
        return Err(HfError::InvalidShape(format!(
            "MFlashKV overlay tensor {name} must have non-empty 2D shape, got {:?}",
            info.shape
        )));
    }
    let (rows, cols) = (info.shape[0], info.shape[1]);
    let expected_elems = info.checked_numel()?;
    let weights_f16 = if info.dtype == "F16" {
        let (_, words) = loader.load_u16_words(name)?;
        if words.len() != expected_elems {
            return Err(HfError::InvalidShape(format!(
                "MFlashKV F16 tensor {name} element count {} != expected {expected_elems}",
                words.len()
            )));
        }
        words
    } else {
        let (_, vals) = loader.load_f32(name)?;
        f32_slice_to_f16_bits(&vals)
    };
    Ok((rows, cols, weights_f16))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::{write_safetensors, SafetensorsOutputTensor};
    use half::f16;

    fn write_overlay_file(
        path: &Path,
        entries: &[(&str, &'static str, Vec<usize>, Vec<u8>)],
        metadata: Option<&BTreeMap<String, String>>,
    ) {
        let map: BTreeMap<String, SafetensorsOutputTensor<'_>> = entries
            .iter()
            .map(|(name, dtype, shape, bytes)| {
                (
                    (*name).to_owned(),
                    SafetensorsOutputTensor {
                        dtype,
                        shape: shape.clone(),
                        data: bytes.as_slice(),
                    },
                )
            })
            .collect();
        write_safetensors(path, &map, metadata).expect("write overlay safetensors");
    }

    fn f16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
            .collect()
    }

    #[test]
    fn load_optional_returns_none_for_absent_or_missing_paths() {
        assert_eq!(MFlashKvOverlay::load_optional(None).expect("none"), None);
        let tmp = tempfile::tempdir().expect("tempdir");
        let missing = tmp.path().join("does_not_exist.safetensors");
        assert_eq!(
            MFlashKvOverlay::load_optional(Some(&missing)).expect("missing"),
            None
        );
    }

    #[test]
    fn load_optional_parses_single_file_and_dir_layers_with_exact_trigger_mapping() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let single_path = tmp.path().join("mflashkv.safetensors");
        let l3_vals = [1.0f32, -2.0, 0.5, 4.0, -0.25, 3.0];
        let l7_vals = [0.25f32, 0.5, 0.75, 1.0];
        write_overlay_file(
            &single_path,
            &[
                (
                    "layers.3.lookahead_indexer.weight",
                    "F16",
                    vec![2, 3],
                    f16_bytes(&l3_vals),
                ),
                (
                    "model.layers.7.lookahead_indexer.weight",
                    "F32",
                    vec![2, 2],
                    bytemuck::cast_slice(&l7_vals).to_vec(),
                ),
            ],
            None,
        );

        let overlay = MFlashKvOverlay::load_optional(Some(&single_path))
            .expect("load single")
            .expect("some overlay");
        assert_eq!(overlay.lookahead_layers, MFLASHKV_LOOKAHEAD_LAYERS);
        assert_eq!(overlay.layers.len(), 2);
        assert_eq!(overlay.total_bytes(), (6 + 4) * 2);

        let l3 = overlay.layer_for_target(3).expect("target 3");
        assert_eq!(l3.trigger_layer, 0);
        assert_eq!((l3.rows, l3.cols), (2, 3));
        assert_eq!(l3.weights_f16, f32_slice_to_f16_bits(&l3_vals));
        assert_eq!(overlay.layer_for_trigger(0), Some(l3));

        let l7 = overlay.layer_for_target(7).expect("target 7");
        assert_eq!(l7.trigger_layer, 4);
        assert_eq!((l7.rows, l7.cols), (2, 2));
        assert_eq!(l7.weights_f16, f32_slice_to_f16_bits(&l7_vals));
        assert_eq!(overlay.layer_for_trigger(4), Some(l7));
        assert_eq!(overlay.layer_for_trigger(1), None);

        // Directory containing `*.safetensors` loads identically.
        let dir_overlay = MFlashKvOverlay::load_optional(Some(tmp.path()))
            .expect("load dir")
            .expect("some dir overlay");
        assert_eq!(dir_overlay, overlay);
    }

    #[test]
    fn load_optional_rejects_1d_tensors_empty_dirs_and_corrupt_files() {
        let tmp = tempfile::tempdir().expect("tempdir");

        let one_d = tmp.path().join("bad_1d.safetensors");
        write_overlay_file(
            &one_d,
            &[("layers.3.weight", "F16", vec![4], f16_bytes(&[1.0; 4]))],
            None,
        );
        assert!(MFlashKvOverlay::load_optional(Some(&one_d)).is_err());

        let corrupt = tmp.path().join("corrupt.safetensors");
        fs::write(&corrupt, b"not a valid safetensors header").expect("write corrupt");
        assert!(MFlashKvOverlay::load_optional(Some(&corrupt)).is_err());

        let empty_dir = tmp.path().join("empty_dir");
        fs::create_dir_all(&empty_dir).expect("mkdir");
        assert!(MFlashKvOverlay::load_optional(Some(&empty_dir)).is_err());
    }
}
