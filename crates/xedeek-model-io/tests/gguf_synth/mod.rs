//! Pure safe-Rust in-memory GGUF v2/v3 binary synthesizer for offline unit tests.
//!
//! Used exclusively inside `tempfile::tempdir()` — zero `.gguf` files are ever committed.
#![allow(
    dead_code,
    reason = "Shared synthetic GGUF writer helpers used across gguf_* integration test binaries"
)]

use std::fs;
use std::path::Path;

use half::{bf16, f16};
use xedeek_model_io::{GgmlType, GgufArray, GgufValue};

/// Synthetic tensor entry written into a test GGUF shard.
#[derive(Clone)]
pub struct SynthTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub data: Vec<u8>,
}

impl SynthTensor {
    pub fn new(
        name: impl Into<String>,
        dims: Vec<u64>,
        ggml_type: GgmlType,
        data: Vec<u8>,
    ) -> Self {
        Self {
            name: name.into(),
            dims,
            ggml_type,
            data,
        }
    }
}

/// Builder for valid (or intentionally malformed) GGUF v2/v3 byte streams.
pub struct GgufBuilder {
    pub version: u32,
    pub alignment: u64,
    pub kvs: Vec<(String, GgufValue)>,
    pub tensors: Vec<SynthTensor>,
}

impl GgufBuilder {
    pub fn v3() -> Self {
        Self {
            version: 3,
            alignment: 32,
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn v2() -> Self {
        Self {
            version: 2,
            alignment: 32,
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn kv(mut self, key: impl Into<String>, val: GgufValue) -> Self {
        self.kvs.push((key.into(), val));
        self
    }

    pub fn kv_str(self, key: impl Into<String>, val: impl Into<String>) -> Self {
        self.kv(key, GgufValue::String(val.into()))
    }

    pub fn kv_u32(self, key: impl Into<String>, val: u32) -> Self {
        self.kv(key, GgufValue::U32(val))
    }

    pub fn kv_f32(self, key: impl Into<String>, val: f32) -> Self {
        self.kv(key, GgufValue::F32(val))
    }

    pub fn kv_bool(self, key: impl Into<String>, val: bool) -> Self {
        self.kv(key, GgufValue::Bool(val))
    }

    pub fn tensor(
        mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        ggml_type: GgmlType,
        data: Vec<u8>,
    ) -> Self {
        self.tensors
            .push(SynthTensor::new(name, dims, ggml_type, data));
        self
    }

    pub fn zero_tensor(self, name: impl Into<String>, dims: Vec<u64>, ggml_type: GgmlType) -> Self {
        let name_s = name.into();
        let row_b = ggml_type.row_bytes(dims[0], &name_s).expect("valid ne[0]");
        let rows: u64 = dims[1..].iter().product();
        let bytes = usize::try_from(row_b * rows).expect("byte_len fits usize");
        self.tensor(name_s, dims, ggml_type, vec![0u8; bytes])
    }

    pub fn build_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&self.version.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        for (k, v) in &self.kvs {
            push_str(&mut buf, k);
            push_value(&mut buf, v);
        }

        let align = self.alignment.max(1) as usize;
        let mut payloads: Vec<(u64, &[u8])> = Vec::with_capacity(self.tensors.len());
        let mut running_off = 0usize;
        for t in &self.tensors {
            running_off = running_off.div_ceil(align) * align;
            let rel_off = running_off as u64;
            running_off += t.data.len();
            payloads.push((rel_off, &t.data));

            push_str(&mut buf, &t.name);
            buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(t.ggml_type as u32).to_le_bytes());
            buf.extend_from_slice(&rel_off.to_le_bytes());
        }

        if !self.tensors.is_empty() {
            let data_base = buf.len().div_ceil(align) * align;
            buf.resize(data_base + running_off, 0u8);
            for (rel_off, bytes) in payloads {
                let start = data_base + (rel_off as usize);
                buf[start..start + bytes.len()].copy_from_slice(bytes);
            }
        }
        buf
    }

    pub fn write_to(&self, path: &Path) {
        fs::write(path, self.build_bytes()).expect("write synthetic GGUF");
    }
}

pub fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

pub fn push_value(buf: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => {
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.push(*x);
        }
        GgufValue::I8(x) => {
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.push(*x as u8);
        }
        GgufValue::U16(x) => {
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I16(x) => {
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::U32(x) => {
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I32(x) => {
            buf.extend_from_slice(&5u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::F32(x) => {
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::Bool(x) => {
            buf.extend_from_slice(&7u32.to_le_bytes());
            buf.push(u8::from(*x));
        }
        GgufValue::String(s) => {
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(buf, s);
        }
        GgufValue::Array(arr) => {
            buf.extend_from_slice(&9u32.to_le_bytes());
            push_array(buf, arr);
        }
        GgufValue::U64(x) => {
            buf.extend_from_slice(&10u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I64(x) => {
            buf.extend_from_slice(&11u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::F64(x) => {
            buf.extend_from_slice(&12u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
}

fn push_array(buf: &mut Vec<u8>, arr: &GgufArray) {
    match arr {
        GgufArray::U8(v) => {
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            buf.extend_from_slice(v);
        }
        GgufArray::I8(v) => {
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            buf.extend(v.iter().map(|&x| x as u8));
        }
        GgufArray::U16(v) => {
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::I16(v) => {
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::U32(v) => {
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::I32(v) => {
            buf.extend_from_slice(&5u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::F32(v) => {
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::Bool(v) => {
            buf.extend_from_slice(&7u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            buf.extend(v.iter().map(|&b| u8::from(b)));
        }
        GgufArray::String(v) => {
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for s in v {
                push_str(buf, s);
            }
        }
        GgufArray::U64(v) => {
            buf.extend_from_slice(&10u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::I64(v) => {
            buf.extend_from_slice(&11u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::F64(v) => {
            buf.extend_from_slice(&12u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
}

pub fn encode_f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn encode_f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect()
}

pub fn encode_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

/// Encodes one 32-element `block_q4_0` (`d` + planar `qs[16]`).
pub fn encode_q4_0_block(d: f16, nibbles: &[u8; 32]) -> [u8; 18] {
    let mut out = [0u8; 18];
    out[0..2].copy_from_slice(&d.to_le_bytes());
    for j in 0..16 {
        out[2 + j] = (nibbles[j] & 0x0F) | ((nibbles[j + 16] & 0x0F) << 4);
    }
    out
}

/// Encodes one 32-element `block_q4_1` (`d` + `m` + planar `qs[16]`).
pub fn encode_q4_1_block(d: f16, m: f16, nibbles: &[u8; 32]) -> [u8; 20] {
    let mut out = [0u8; 20];
    out[0..2].copy_from_slice(&d.to_le_bytes());
    out[2..4].copy_from_slice(&m.to_le_bytes());
    for j in 0..16 {
        out[4 + j] = (nibbles[j] & 0x0F) | ((nibbles[j + 16] & 0x0F) << 4);
    }
    out
}

/// Encodes 8 `(sc6, m6)` 6-bit pairs into `block_q4_K` / `block_q5_K` `scales[12]`.
pub fn pack_k4_scales(sc: [u8; 8], m: [u8; 8]) -> [u8; 12] {
    let mut q = [0u8; 12];
    for j in 0..4 {
        q[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        q[j + 4] = (m[j] & 63) | ((m[j + 4] >> 4) << 6);
        q[j + 8] = (sc[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4);
    }
    q
}

/// Encodes one 256-element `block_q4_K` (`144` bytes).
pub fn encode_q4_k_block(
    d: f16,
    dmin: f16,
    sc: [u8; 8],
    m: [u8; 8],
    u256: &[u8; 256],
) -> [u8; 144] {
    let mut out = [0u8; 144];
    out[0..2].copy_from_slice(&d.to_le_bytes());
    out[2..4].copy_from_slice(&dmin.to_le_bytes());
    out[4..16].copy_from_slice(&pack_k4_scales(sc, m));
    for chunk64 in 0..4 {
        for l in 0..32 {
            let lo = u256[chunk64 * 64 + l] & 0x0F;
            let hi = u256[chunk64 * 64 + 32 + l] & 0x0F;
            out[16 + chunk64 * 32 + l] = lo | (hi << 4);
        }
    }
    out
}

/// Encodes one 256-element `block_q6_K` (`210` bytes) from signed `q` in `-32..=31`.
pub fn encode_q6_k_block(d: f16, scales: &[i8; 16], q256: &[i8; 256]) -> [u8; 210] {
    let mut out = [0u8; 210];
    for half in 0..2 {
        let base = half * 128;
        for l in 0..32 {
            let u1 = (i32::from(q256[base + l]) + 32) as u8;
            let u2 = (i32::from(q256[base + 32 + l]) + 32) as u8;
            let u3 = (i32::from(q256[base + 64 + l]) + 32) as u8;
            let u4 = (i32::from(q256[base + 96 + l]) + 32) as u8;
            out[half * 64 + l] = (u1 & 0x0F) | ((u3 & 0x0F) << 4);
            out[half * 64 + 32 + l] = (u2 & 0x0F) | ((u4 & 0x0F) << 4);
            out[128 + half * 32 + l] = ((u1 >> 4) & 3)
                | (((u2 >> 4) & 3) << 2)
                | (((u3 >> 4) & 3) << 4)
                | (((u4 >> 4) & 3) << 6);
        }
    }
    for (i, &s) in scales.iter().enumerate() {
        out[192 + i] = s as u8;
    }
    out[208..210].copy_from_slice(&d.to_le_bytes());
    out
}

/// Encodes one 32-element `block_q8_0` (`d` + `qs[32]` signed `i8`, `34` bytes).
pub fn encode_q8_0_block(d: f16, qs: &[i8; 32]) -> [u8; 34] {
    let mut out = [0u8; 34];
    out[0..2].copy_from_slice(&d.to_le_bytes());
    for (j, &q) in qs.iter().enumerate() {
        out[2 + j] = q as u8;
    }
    out
}

/// Encodes one 32-element `block_mxfp4` (`e` + planar `qs[16]`).
pub fn encode_mxfp4_block(e: u8, nibbles: &[u8; 32]) -> [u8; 17] {
    let mut out = [0u8; 17];
    out[0] = e;
    for j in 0..16 {
        out[1 + j] = (nibbles[j] & 0x0F) | ((nibbles[j + 16] & 0x0F) << 4);
    }
    out
}
