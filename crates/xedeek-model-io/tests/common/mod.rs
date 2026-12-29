//! Shared test fixtures for `xedeek-model-io` integration tests.
#![allow(
    dead_code,
    reason = "Shared test helpers used by subsets of integration test binaries"
)]

use std::collections::BTreeMap;
use std::path::Path;

use xedeek_model_io::{write_safetensors, SafetensorsOutputTensor};

pub type StEntry = (String, &'static str, Vec<usize>, Vec<u8>);

pub fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

pub fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            (((i.wrapping_add(seed).wrapping_mul(2_654_435_761) >> 20) & 0xFF) as f32 / 128.0 - 1.0)
                * scale
        })
        .collect()
}

pub fn det_mat(rows: usize, cols: usize, scale: f32) -> Vec<f32> {
    det_vec(rows * cols, 0, scale)
}

pub fn write_st<S: AsRef<str>>(path: &Path, entries: &[(S, &'static str, Vec<usize>, Vec<u8>)]) {
    let map: BTreeMap<_, _> = entries
        .iter()
        .map(|(n, dt, sh, d)| {
            (
                n.as_ref().to_owned(),
                SafetensorsOutputTensor {
                    dtype: dt,
                    shape: sh.clone(),
                    data: d.as_slice(),
                },
            )
        })
        .collect();
    write_safetensors(path, &map, None).expect("write_safetensors");
}
