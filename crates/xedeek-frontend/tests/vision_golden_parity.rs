//! Live golden parity and CPU latency test for `CpuVisionEncoder`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use half::f16;
use serde::Deserialize;
use xedeek_frontend::vision::CpuVisionEncoder;

#[derive(Deserialize)]
struct GoldenFixture {
    height: usize,
    width: usize,
    grid_thw: [u32; 3],
    num_tokens: usize,
    out_hidden_size: usize,
    rgb_bytes_hex: String,
    embeddings_f32: Vec<f32>,
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn synthetic_rgb(height: usize, width: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(height * width * 3);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 255) / (width - 1).max(1) + y * 3) % 256;
            let g = ((y * 255) / (height - 1).max(1) + x * 5) % 256;
            let b = (x * 7 + y * 11 + ((x / 16) ^ (y / 16)) * 29) % 256;
            buf.push(r as u8);
            buf.push(g as u8);
            buf.push(b as u8);
        }
    }
    buf
}

#[test]
#[ignore = "live model parity test requiring XEDEEK_TEST_MODEL_DIR/qwen4-35b-a3b HF directory and XEDEEK_VISION_GOLDEN_PATH"]
fn live_golden_parity_and_cpu_latency() {
    let model_dir = PathBuf::from(
        std::env::var("XEDEEK_TEST_MODEL_DIR").unwrap_or_else(|_| "models".to_owned()),
    );
    let weights_path = model_dir.join("qwen4-35b-a3b");
    let golden_path = PathBuf::from(std::env::var("XEDEEK_VISION_GOLDEN_PATH").unwrap_or_else(
        |_| {
            std::env::temp_dir()
                .join("qwen4_vision_golden.json")
                .to_string_lossy()
                .into_owned()
        },
    ));

    let t_load = std::time::Instant::now();
    let encoder =
        CpuVisionEncoder::load_from_hf_dir(&weights_path).expect("load HF vision weights");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let golden_raw = fs::read_to_string(&golden_path).expect("read golden json");
    let golden: GoldenFixture = serde_json::from_str(&golden_raw).expect("parse golden json");
    let rgb = xedeek_core::hex_decode(&golden.rgb_bytes_hex).expect("decode rgb hex");

    // Warmup + parity run on 224x224
    let emb = encoder
        .encode_rgb_pixels(&rgb, golden.height, golden.width)
        .expect("encode 224x224");
    assert_eq!(emb.grid_thw, golden.grid_thw);
    assert_eq!(emb.num_tokens, golden.num_tokens);
    assert_eq!(
        emb.embeddings_f16.len(),
        golden.num_tokens * golden.out_hidden_size
    );

    let got_f32: Vec<f32> = emb
        .embeddings_f16
        .iter()
        .map(|&bits| f16::from_bits(bits).to_f32())
        .collect();
    let cos = cosine_similarity(&got_f32, &golden.embeddings_f32);
    let max_abs_diff = got_f32
        .iter()
        .zip(golden.embeddings_f32.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    // Second timed run for warm 224x224 latency
    let emb_224_warm = encoder
        .encode_rgb_pixels(&rgb, 224, 224)
        .expect("warm 224x224");

    // 672x672 benchmark (grid_thw = [1, 42, 42] -> 21x21 = 441 merged tokens)
    let rgb_672 = synthetic_rgb(672, 672);
    let emb_672 = encoder
        .encode_rgb_pixels(&rgb_672, 672, 672)
        .expect("encode 672x672");
    assert_eq!(emb_672.grid_thw, [1, 42, 42]);
    assert_eq!(emb_672.num_tokens, 441);

    // Also verify PNG encode_image_bytes round-trip on a 256x256 synthetic image
    let mut png_bytes = Vec::new();
    let img_buf: image::RgbImage =
        image::ImageBuffer::from_raw(256, 256, synthetic_rgb(256, 256)).expect("rgb buffer");
    img_buf
        .write_to(
            &mut std::io::Cursor::new(&mut png_bytes),
            image::ImageFormat::Png,
        )
        .expect("encode png");
    let emb_png = encoder
        .encode_image_bytes(&png_bytes)
        .expect("encode_image_bytes png");
    assert_eq!(emb_png.grid_thw, [1, 16, 16]);
    assert_eq!(emb_png.num_tokens, 64);

    eprintln!(
        "[xedeek-frontend::vision LIVE] load={load_ms:.1}ms | cos={cos:.8} max_abs_diff={max_abs_diff:.6} | \
         224x224 cold={:.1}ms warm={:.1}ms (49 tok) | 672x672={:.1}ms (441 tok) | 256x256-png={:.1}ms (64 tok)",
        emb.encode_ms, emb_224_warm.encode_ms, emb_672.encode_ms, emb_png.encode_ms
    );

    assert!(
        cos >= 0.9999,
        "golden parity cosine similarity {cos:.8} < 0.9999 (max_abs_diff={max_abs_diff:.6})"
    );
}
