//! Integration tests for `llguidance`-backed `json_object` and Draft 2020-12 `json_schema`
//! constrained decoding in `xedeek-runtime::sampler`.

use serde_json::{json, Value};
use xedeek_runtime::sampler::{
    validate_json_schema, ResponseFormatMode, SamplingParams, SamplingParamsError,
    StructuredOutputFactory, StructuredOutputMask, TokenSampler,
};

fn test_vocab() -> (Vec<Vec<u8>>, u32) {
    let mut vocab: Vec<Vec<u8>> = (0x20u8..=0x7Eu8).map(|b| vec![b]).collect();
    let extra: &[&[u8]] = &[
        b"\n",
        b"\t",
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
        b"\xE4",
        b"\xBD",
        b"\xA0",
        b"\xC0\xAF",
        b"\xFF",
        b"",
    ];
    vocab.extend(extra.iter().map(|s| s.to_vec()));
    let eos_id = vocab.len() as u32;
    vocab.push(b"<|im_end|>".to_vec());
    (vocab, eos_id)
}

fn shape_union_schema() -> Value {
    json!({"oneOf": [
        {
            "type": "object",
            "properties": {"kind": {"const": "circle"}, "radius": {"type": "integer", "minimum": 1, "maximum": 100}},
            "required": ["kind", "radius"],
            "additionalProperties": false
        },
        {
            "type": "object",
            "properties": {
                "kind": {"const": "rect"},
                "width": {"type": "integer", "minimum": 1, "maximum": 100},
                "height": {"type": "integer", "minimum": 1, "maximum": 100}
            },
            "required": ["kind", "width", "height"],
            "additionalProperties": false
        }
    ]})
}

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
            *slot = (((rng_state >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        }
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
            "seed={seed} step={step}: invalid token {tok}"
        );
        if tok == eos_id {
            reached_eos = true;
            break;
        }
        bytes.extend_from_slice(&vocab[tok as usize]);
    }
    assert!(
        reached_eos,
        "seed={seed}: did not reach EOS in {max_steps} steps"
    );
    let text = String::from_utf8(bytes).expect("valid UTF-8");
    serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("seed={seed}: JSON parse failed: {e}; text={text:?}"))
}

fn run_seeds(
    factory: &StructuredOutputFactory,
    mode: &ResponseFormatMode,
    vocab: &[Vec<u8>],
    eos_id: u32,
    seeds: &[u64],
    max_steps: usize,
    check: fn(&Value),
) {
    for &seed in seeds {
        let mask = factory
            .create_mask(mode)
            .expect("create mask")
            .expect("non-text mask");
        check(&sample_constrained_json(
            mask, vocab, eos_id, seed, max_steps,
        ));
    }
}

fn assert_invalid_schemas(schemas: &[Value]) {
    for schema in schemas {
        assert!(
            validate_json_schema(schema).is_err(),
            "expected invalid: {schema}"
        );
    }
}

fn assert_masked_state(mask: &StructuredOutputMask, len: usize, allowed: &[usize]) {
    let mut logits = vec![5.0f32; len];
    mask.mask_logits(&mut logits);
    for (idx, &v) in logits.iter().enumerate() {
        if allowed.contains(&idx) {
            assert!(v.is_finite(), "token {idx} should be allowed");
        } else {
            assert_eq!(v, f32::NEG_INFINITY, "token {idx} should be masked");
        }
    }
}

fn advance_all(mask: &mut StructuredOutputMask, tokens: &[u32]) {
    for &t in tokens {
        assert!(mask.advance_token(t), "token {t} should be accepted");
    }
}

#[test]
fn validate_json_schema_accepts_valid_and_rejects_invalid_schemas() {
    let valid_complex = json!({
        "type": "object",
        "properties": {
            "user": {"$ref": "#/$defs/User"},
            "status": {"type": "string", "enum": ["pending", "approved", "rejected"]},
            "tags": {"type": "array", "items": {"type": "string", "maxLength": 8}, "maxItems": 3}
        },
        "required": ["user", "status", "tags"],
        "additionalProperties": false,
        "$defs": {"User": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1, "maxLength": 12},
                "score": {"type": "integer", "minimum": 0, "maximum": 100},
                "active": {"type": "boolean"}
            },
            "required": ["name", "score", "active"],
            "additionalProperties": false
        }}
    });
    assert!(validate_json_schema(&valid_complex).is_ok());
    assert!(validate_json_schema(&shape_union_schema()).is_ok());
    assert_invalid_schemas(&[
        json!(true),
        json!("not-an-object"),
        json!({"type": "bogus_type"}),
        json!({"$ref": "#/$defs/MissingDef"}),
        json!({"type": "string", "minLength": 10, "maxLength": 2}),
        json!({"type": "integer", "minimum": 50, "maximum": 10}),
        json!({"enum": []}),
        json!({"type": "string", "pattern": "[unclosed"}),
    ]);
}

#[test]
fn sampling_params_validate_and_serde_roundtrip_json_schema() {
    let schema = json!({
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": false
    });
    let params = SamplingParams {
        response_format: ResponseFormatMode::JsonSchema(schema.clone()),
        ..SamplingParams::greedy()
    };
    assert!(!params.is_pure_greedy() && params.validate().is_ok());

    let encoded = serde_json::to_string(&params).expect("serialize");
    let decoded: SamplingParams = serde_json::from_str(&encoded).expect("deserialize");
    assert_eq!(decoded, params);
    assert_eq!(
        decoded.response_format,
        ResponseFormatMode::JsonSchema(schema)
    );

    let invalid = SamplingParams {
        response_format: ResponseFormatMode::JsonSchema(json!({"type": "not_a_type"})),
        ..SamplingParams::default()
    };
    assert!(matches!(
        invalid.validate(),
        Err(SamplingParamsError::InvalidJsonSchema(_))
    ));
}

#[test]
fn json_object_mask_enforces_root_object_and_forces_eos_on_completion() {
    let vocab: Vec<Vec<u8>> = [b"{" as &[u8], b"}", b"\"a\"", b":", b"1", b"junk", b""]
        .into_iter()
        .map(<[u8]>::to_vec)
        .collect();
    let mut mask = StructuredOutputMask::json_object(&vocab, Some(6)).expect("object schema");

    assert_masked_state(&mask, 7, &[0]);
    assert!(mask.advance_token(0));
    assert_masked_state(&mask, 7, &[1, 2]);
    advance_all(&mut mask, &[2, 3, 4, 1]);
    assert!(mask.is_complete());
    assert_masked_state(&mask, 7, &[6]);
    assert!(mask.advance_token(6));
}

fn assert_matches_nested_defs_schema(val: &Value) {
    let root = val.as_object().expect("root object");
    assert_eq!(root.len(), 5, "unexpected keys: {root:?}");
    assert!(matches!(
        root["status"].as_str(),
        Some("pending" | "approved" | "rejected")
    ));
    let score = root["score"]
        .as_i64()
        .or_else(|| {
            root["score"]
                .as_f64()
                .filter(|f| f.to_bits() == (-0.0_f64).to_bits())
                .map(|_| 0)
        })
        .expect("int score");
    assert!((0..=100).contains(&score));
    assert!(root["active"].is_boolean());
    let tags = root["tags"].as_array().expect("tags array");
    assert!((1..=3).contains(&tags.len()));
    assert!(tags.iter().all(|t| t
        .as_str()
        .is_some_and(|s| (1..=6).contains(&s.chars().count()))));

    let addr = root["address"].as_object().expect("address object");
    assert_eq!(addr.len(), 2);
    assert!((1..=8).contains(&addr["city"].as_str().expect("city").chars().count()));
    let zip = addr["zip"].as_str().expect("zip");
    assert!(zip.len() == 5 && zip.bytes().all(|b| b.is_ascii_digit()));
}

#[test]
fn structured_output_mask_enforces_nested_object_enum_array_int_bool_and_defs_ref() {
    let (vocab, eos_id) = test_vocab();
    let factory = StructuredOutputFactory::new(&vocab, Some(eos_id)).expect("build factory");
    let mode = ResponseFormatMode::JsonSchema(json!({
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["pending", "approved", "rejected"]},
            "score": {"type": "integer", "minimum": 0, "maximum": 100},
            "active": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 6}, "minItems": 1, "maxItems": 3},
            "address": {"$ref": "#/$defs/Address"}
        },
        "required": ["status", "score", "active", "tags", "address"],
        "additionalProperties": false,
        "$defs": {"Address": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "minLength": 1, "maxLength": 8},
                "zip": {"type": "string", "pattern": "^[0-9]{5}$"}
            },
            "required": ["city", "zip"],
            "additionalProperties": false
        }}
    }));
    run_seeds(
        &factory,
        &mode,
        &vocab,
        eos_id,
        &[1, 7, 19, 42, 99, 123, 256, 777, 1024, 9999],
        200,
        assert_matches_nested_defs_schema,
    );
}

fn assert_matches_shape_union_schema(val: &Value) {
    let obj = val.as_object().expect("union object");
    match obj["kind"].as_str() {
        Some("circle") => {
            assert_eq!(obj.len(), 2);
            assert!((1..=100).contains(&obj["radius"].as_i64().expect("radius")));
        }
        Some("rect") => {
            assert_eq!(obj.len(), 3);
            assert!((1..=100).contains(&obj["width"].as_i64().expect("width")));
            assert!((1..=100).contains(&obj["height"].as_i64().expect("height")));
        }
        other => panic!("unexpected union discriminator: {other:?}"),
    }
}

#[test]
fn structured_output_mask_enforces_any_of_and_one_of_const_unions() {
    let (vocab, eos_id) = test_vocab();
    let factory = StructuredOutputFactory::new(&vocab, Some(eos_id)).expect("build factory");
    run_seeds(
        &factory,
        &ResponseFormatMode::JsonSchema(shape_union_schema()),
        &vocab,
        eos_id,
        &[3, 11, 29, 53, 88, 144],
        120,
        assert_matches_shape_union_schema,
    );
}

#[test]
fn structured_output_mask_json_object_and_text_modes() {
    let (vocab, eos_id) = test_vocab();
    let factory = StructuredOutputFactory::new(&vocab, Some(eos_id)).expect("build factory");
    assert!(factory
        .create_mask(&ResponseFormatMode::Text)
        .expect("text mode")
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
    let vocab: Vec<Vec<u8>> = [
        b"{\"k\":\"" as &[u8],
        b"\xE4",
        b"\xBD",
        b"\xA0",
        b"\"}",
        b"\xC0\xAF",
        b"\xFF",
        b"<|eos|>",
    ]
    .into_iter()
    .map(<[u8]>::to_vec)
    .collect();
    let schema = json!({
        "type": "object",
        "properties": {"k": {"type": "string", "minLength": 1}},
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

    advance_all(&mut mask, &[1, 2, 3, 4]);
    assert!(mask.is_complete());
    assert!(mask.advance_token(7));
}

#[test]
fn structured_output_mask_handles_missing_eos_and_oversized_pieces() {
    let vocab = vec![b"{}".to_vec(), vec![b'a'; 2048]];
    let mut mask = StructuredOutputMask::json_object(&vocab, None).expect("init without eos");
    assert_masked_state(&mask, 2, &[0]);
    assert!(mask.advance_token(0));
    assert!(mask.is_complete());
}
