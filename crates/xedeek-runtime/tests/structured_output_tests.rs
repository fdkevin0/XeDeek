//! Integration tests for `llguidance`-backed `json_object` and Draft 2020-12 `json_schema`
//! constrained decoding in `xedeek-runtime::sampler`.

use serde_json::{json, Value};
use xedeek_runtime::sampler::{
    validate_json_schema, ResponseFormatMode, SamplingParams, SamplingParamsError,
    StructuredOutputFactory, StructuredOutputMask, TokenSampler,
};

/// Builds a mixed single-byte + multi-token BPE-like vocabulary (including invalid junk and EOS)
/// capable of expressing arbitrary ASCII JSON, common multi-char JSON fragments, and UTF-8.
fn test_vocab() -> (Vec<Vec<u8>>, u32) {
    let mut vocab: Vec<Vec<u8>> = (0x20u8..=0x7Eu8).map(|b| vec![b]).collect();
    vocab.push(b"\n".to_vec());
    vocab.push(b"\t".to_vec());
    // Multi-character BPE-style pieces + multi-byte UTF-8 + adversarial junk tokens.
    let extra: &[&[u8]] = &[
        b"{\"",
        b"\":",
        b"\",\"",
        b"\"}",
        b"true",
        b"false",
        b"null",
        b"\"name\"",
        b"\"status\"",
        b"\"score\"",
        b"\"active\"",
        b"\"tags\"",
        b"\"address\"",
        b"\"city\"",
        b"\"zip\"",
        b"\"pending\"",
        b"\"approved\"",
        b"\"rejected\"",
        b"\"kind\"",
        b"\"circle\"",
        b"\"rect\"",
        b"\"radius\"",
        b"\"width\"",
        b"\"height\"",
        b"42",
        b"100",
        b"hello",
        b"world",
        b"JUNK_UNQUOTED",
        b"\xE4",     // partial UTF-8 lead byte for '你'
        b"\xBD",     // continuation
        b"\xA0",     // continuation
        b"\xC0\xAF", // invalid overlong UTF-8
        b"\xFF",     // invalid UTF-8
        b"",         // empty piece
    ];
    vocab.extend(extra.iter().map(|s| s.to_vec()));
    let eos_id = vocab.len() as u32;
    vocab.push(b"<|im_end|>".to_vec());
    (vocab, eos_id)
}

/// Runs randomized-logit token generation constrained by `mask` until EOS (or `max_steps`).
fn sample_constrained_json(
    mut mask: StructuredOutputMask,
    vocab: &[Vec<u8>],
    eos_id: u32,
    seed: u64,
    max_steps: usize,
) -> Value {
    let mut sampler = TokenSampler::new(SamplingParams {
        temperature: 0.9,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        seed,
        ..SamplingParams::default()
    });
    let mut rng_state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut bytes = Vec::new();
    let mut reached_eos = false;

    for step in 0..max_steps {
        let mut logits = vec![0.0f32; vocab.len()];
        for (i, slot) in logits.iter_mut().enumerate() {
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add((i as u64) + 1);
            let u = ((rng_state >> 33) as f32) / (u32::MAX as f32);
            *slot = u * 2.0 - 1.0;
        }
        // Mildly favor closing punctuation and EOS after initial tokens so random walks stay short.
        if step > 10 {
            for (i, piece) in vocab.iter().enumerate() {
                if matches!(piece.as_slice(), b"}" | b"]" | b"\"" | b"\"}") {
                    logits[i] += 4.5;
                }
            }
            logits[eos_id as usize] += 4.5;
        }

        mask.mask_logits(&mut logits);
        let tok = sampler.sample(&mut logits, &[]) as u32;
        assert!(
            mask.advance_token(tok),
            "seed={seed} step={step}: masked sampler picked invalid token {tok}"
        );
        if tok == eos_id {
            reached_eos = true;
            break;
        }
        bytes.extend_from_slice(&vocab[tok as usize]);
    }

    assert!(
        reached_eos,
        "seed={seed}: constrained walk did not reach EOS within {max_steps} steps; partial={:?}",
        String::from_utf8_lossy(&bytes)
    );
    let text = String::from_utf8(bytes).expect("constrained output must be valid UTF-8");
    serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("seed={seed}: output failed JSON parse: {e}; text={text:?}"))
}

#[test]
fn validate_json_schema_accepts_valid_and_rejects_invalid_schemas() {
    let valid_complex = json!({
        "type": "object",
        "properties": {
            "user": { "$ref": "#/$defs/User" },
            "status": { "type": "string", "enum": ["pending", "approved", "rejected"] },
            "tags": { "type": "array", "items": { "type": "string", "maxLength": 8 }, "maxItems": 3 }
        },
        "required": ["user", "status", "tags"],
        "additionalProperties": false,
        "$defs": {
            "User": {
                "type": "object",
                "properties": {
                    "name": { "type": "string", "minLength": 1, "maxLength": 12 },
                    "score": { "type": "integer", "minimum": 0, "maximum": 100 },
                    "active": { "type": "boolean" }
                },
                "required": ["name", "score", "active"],
                "additionalProperties": false
            }
        }
    });
    assert!(validate_json_schema(&valid_complex).is_ok());

    let valid_one_of = json!({
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "kind": { "const": "circle" },
                    "radius": { "type": "integer", "minimum": 1, "maximum": 100 }
                },
                "required": ["kind", "radius"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "kind": { "const": "rect" },
                    "width": { "type": "integer", "minimum": 1, "maximum": 100 },
                    "height": { "type": "integer", "minimum": 1, "maximum": 100 }
                },
                "required": ["kind", "width", "height"],
                "additionalProperties": false
            }
        ]
    });
    assert!(validate_json_schema(&valid_one_of).is_ok());

    assert!(validate_json_schema(&json!(true)).is_err());
    assert!(validate_json_schema(&json!("not-an-object")).is_err());
    assert!(validate_json_schema(&json!({ "type": "bogus_type" })).is_err());
    assert!(validate_json_schema(&json!({ "$ref": "#/$defs/MissingDef" })).is_err());
    assert!(
        validate_json_schema(&json!({ "type": "string", "minLength": 10, "maxLength": 2 }))
            .is_err()
    );
    assert!(
        validate_json_schema(&json!({ "type": "integer", "minimum": 50, "maximum": 10 })).is_err()
    );
    assert!(validate_json_schema(&json!({ "enum": [] })).is_err());
    assert!(validate_json_schema(&json!({ "type": "string", "pattern": "[unclosed" })).is_err());
}

#[test]
fn sampling_params_validate_and_serde_roundtrip_json_schema() {
    let schema = json!({
        "type": "object",
        "properties": { "ok": { "type": "boolean" } },
        "required": ["ok"],
        "additionalProperties": false
    });
    let params = SamplingParams {
        response_format: ResponseFormatMode::JsonSchema(schema.clone()),
        ..SamplingParams::greedy()
    };
    assert!(!params.is_pure_greedy());
    assert!(params.validate().is_ok());

    let encoded = serde_json::to_string(&params).expect("serialize SamplingParams");
    let decoded: SamplingParams =
        serde_json::from_str(&encoded).expect("deserialize SamplingParams");
    assert_eq!(decoded, params);
    assert_eq!(
        decoded.response_format,
        ResponseFormatMode::JsonSchema(schema)
    );

    let invalid = SamplingParams {
        response_format: ResponseFormatMode::JsonSchema(json!({ "type": "not_a_type" })),
        ..SamplingParams::default()
    };
    assert!(matches!(
        invalid.validate(),
        Err(SamplingParamsError::InvalidJsonSchema(_))
    ));
}

#[test]
fn json_object_mask_enforces_root_object_and_forces_eos_on_completion() {
    let vocab: Vec<Vec<u8>> = vec![
        b"{".to_vec(),     // 0
        b"}".to_vec(),     // 1
        b"\"a\"".to_vec(), // 2
        b":".to_vec(),     // 3
        b"1".to_vec(),     // 4
        b"junk".to_vec(),  // 5
        Vec::new(),        // 6 (EOS)
    ];
    let mut mask =
        StructuredOutputMask::json_object(&vocab, Some(6)).expect("built-in object schema");

    // Step 0: only `{` (0) is valid.
    let mut logits = [1.0f32, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0];
    mask.mask_logits(&mut logits);
    assert!(logits[0].is_finite());
    assert!(logits[1..].iter().all(|v| *v == f32::NEG_INFINITY));
    assert!(mask.advance_token(0));

    // Step 1: `}` (1) or `"a"` (2) are valid; junk (5) and EOS (6) are masked.
    let mut logits = [5.0f32; 7];
    mask.mask_logits(&mut logits);
    assert_eq!(logits[0], f32::NEG_INFINITY);
    assert!(logits[1].is_finite());
    assert!(logits[2].is_finite());
    assert_eq!(logits[3], f32::NEG_INFINITY);
    assert_eq!(logits[5], f32::NEG_INFINITY);
    assert_eq!(logits[6], f32::NEG_INFINITY);

    assert!(mask.advance_token(2));
    assert!(mask.advance_token(3));
    assert!(mask.advance_token(4));
    assert!(mask.advance_token(1));
    assert!(mask.is_complete());

    // Step complete: ONLY EOS (6) remains unmasked.
    let mut logits = [5.0f32; 7];
    mask.mask_logits(&mut logits);
    assert!(logits[..6].iter().all(|v| *v == f32::NEG_INFINITY));
    assert!(logits[6].is_finite());
    assert!(mask.advance_token(6));
}

fn assert_matches_nested_defs_schema(val: &Value) {
    let root = val.as_object().expect("root must be object");
    assert_eq!(root.len(), 5, "unexpected keys: {root:?}");

    let status = root["status"].as_str().expect("status must be string");
    assert!(matches!(status, "pending" | "approved" | "rejected"));

    let score = root["score"].as_i64().expect("score must be integer");
    assert!((0..=100).contains(&score), "score out of range: {score}");

    assert!(root["active"].is_boolean());

    let tags = root["tags"].as_array().expect("tags must be array");
    assert!((1..=3).contains(&tags.len()), "tags len: {}", tags.len());
    assert!(tags.iter().all(|t| t
        .as_str()
        .is_some_and(|s| (1..=6).contains(&s.chars().count()))));

    let addr = root["address"].as_object().expect("address must be object");
    assert_eq!(addr.len(), 2, "unexpected address keys: {addr:?}");
    let city = addr["city"].as_str().expect("city must be string");
    assert!((1..=8).contains(&city.chars().count()));
    let zip = addr["zip"].as_str().expect("zip must be string");
    assert_eq!(zip.len(), 5);
    assert!(zip.bytes().all(|b| b.is_ascii_digit()));
}

#[test]
fn structured_output_mask_enforces_nested_object_enum_array_int_bool_and_defs_ref() {
    let (vocab, eos_id) = test_vocab();
    let factory = StructuredOutputFactory::new(&vocab, Some(eos_id)).expect("build factory");

    let schema = json!({
        "type": "object",
        "properties": {
            "status": { "type": "string", "enum": ["pending", "approved", "rejected"] },
            "score": { "type": "integer", "minimum": 0, "maximum": 100 },
            "active": { "type": "boolean" },
            "tags": {
                "type": "array",
                "items": { "type": "string", "minLength": 1, "maxLength": 6 },
                "minItems": 1,
                "maxItems": 3
            },
            "address": { "$ref": "#/$defs/Address" }
        },
        "required": ["status", "score", "active", "tags", "address"],
        "additionalProperties": false,
        "$defs": {
            "Address": {
                "type": "object",
                "properties": {
                    "city": { "type": "string", "minLength": 1, "maxLength": 8 },
                    "zip": { "type": "string", "pattern": "^[0-9]{5}$" }
                },
                "required": ["city", "zip"],
                "additionalProperties": false
            }
        }
    });

    let mode = ResponseFormatMode::JsonSchema(schema);
    let seeds = [1u64, 7, 19, 42, 99, 123, 256, 777, 1024, 9999];
    let outputs: Vec<Value> = seeds
        .into_iter()
        .map(|seed| {
            let mask = factory
                .create_mask(&mode)
                .expect("create schema mask")
                .expect("non-text mode must yield mask");
            sample_constrained_json(mask, &vocab, eos_id, seed, 200)
        })
        .collect();

    assert_eq!(outputs.len(), 10);
    outputs.iter().for_each(assert_matches_nested_defs_schema);
}

fn assert_matches_shape_union_schema(val: &Value) {
    let obj = val.as_object().expect("union root must be object");
    match obj["kind"].as_str() {
        Some("circle") => {
            assert_eq!(obj.len(), 2);
            let r = obj["radius"].as_i64().expect("radius must be int");
            assert!((1..=100).contains(&r));
        }
        Some("rect") => {
            assert_eq!(obj.len(), 3);
            let w = obj["width"].as_i64().expect("width must be int");
            let h = obj["height"].as_i64().expect("height must be int");
            assert!((1..=100).contains(&w));
            assert!((1..=100).contains(&h));
        }
        other => panic!("unexpected union discriminator: {other:?}"),
    }
}

#[test]
fn structured_output_mask_enforces_any_of_and_one_of_const_unions() {
    let (vocab, eos_id) = test_vocab();
    let factory = StructuredOutputFactory::new(&vocab, Some(eos_id)).expect("build factory");

    let one_of_schema = json!({
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "kind": { "const": "circle" },
                    "radius": { "type": "integer", "minimum": 1, "maximum": 100 }
                },
                "required": ["kind", "radius"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "kind": { "const": "rect" },
                    "width": { "type": "integer", "minimum": 1, "maximum": 100 },
                    "height": { "type": "integer", "minimum": 1, "maximum": 100 }
                },
                "required": ["kind", "width", "height"],
                "additionalProperties": false
            }
        ]
    });

    let seeds = [3u64, 11, 29, 53, 88, 144];
    let outputs: Vec<Value> = seeds
        .into_iter()
        .map(|seed| {
            let mask = factory
                .json_schema_mask(&one_of_schema)
                .expect("create oneOf mask");
            sample_constrained_json(mask, &vocab, eos_id, seed, 120)
        })
        .collect();

    assert_eq!(outputs.len(), 6);
    outputs.iter().for_each(assert_matches_shape_union_schema);
}

#[test]
fn structured_output_mask_json_object_and_text_modes() {
    let (vocab, eos_id) = test_vocab();
    let factory = StructuredOutputFactory::new(&vocab, Some(eos_id)).expect("build factory");

    assert!(factory
        .create_mask(&ResponseFormatMode::Text)
        .expect("text mode succeeds")
        .is_none());

    let obj = sample_constrained_json(
        factory.json_object_mask().expect("json_object mask"),
        &vocab,
        eos_id,
        2026,
        120,
    );
    assert!(obj.is_object());
}

#[test]
fn structured_output_mask_allows_split_multibyte_utf8_and_rejects_invalid_bytes() {
    let vocab: Vec<Vec<u8>> = vec![
        b"{\"k\":\"".to_vec(), // 0
        vec![0xE4],            // 1: first byte of '你'
        vec![0xBD],            // 2: second byte of '你'
        vec![0xA0],            // 3: third byte of '你'
        b"\"}".to_vec(),       // 4
        vec![0xC0, 0xAF],      // 5: overlong invalid UTF-8
        vec![0xFF],            // 6: invalid UTF-8 byte
        b"<|eos|>".to_vec(),   // 7: EOS
    ];
    let schema = json!({
        "type": "object",
        "properties": { "k": { "type": "string", "minLength": 1 } },
        "required": ["k"],
        "additionalProperties": false
    });
    let mut mask = StructuredOutputMask::json_schema(&schema, &vocab, Some(7)).expect("init mask");

    assert!(mask.advance_token(0));
    let mut logits = [1.0f32; 8];
    mask.mask_logits(&mut logits);
    assert!(logits[1].is_finite(), "UTF-8 lead byte must be allowed");
    assert_eq!(
        logits[5],
        f32::NEG_INFINITY,
        "overlong UTF-8 must be masked"
    );
    assert_eq!(logits[6], f32::NEG_INFINITY, "0xFF byte must be masked");

    assert!(mask.advance_token(1));
    assert!(mask.advance_token(2));
    assert!(mask.advance_token(3));
    assert!(mask.advance_token(4));
    assert!(mask.is_complete());
    assert!(mask.advance_token(7));
}

#[test]
fn structured_output_mask_handles_missing_eos_and_oversized_pieces() {
    let vocab: Vec<Vec<u8>> = vec![
        b"{}".to_vec(),
        vec![b'a'; 2048], // exceeds TokTrie 1024-byte depth limit
    ];
    let mut mask = StructuredOutputMask::json_object(&vocab, None).expect("init without eos");
    let mut logits = [2.0f32, 9.0f32];
    mask.mask_logits(&mut logits);
    assert!(logits[0].is_finite());
    assert_eq!(logits[1], f32::NEG_INFINITY);
    assert!(mask.advance_token(0));
    assert!(mask.is_complete());
}
