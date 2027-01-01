//! Integration tests for `llguidance`-backed `json_object` and Draft 2020-12 `json_schema`
//! constrained decoding in `xedeek-runtime::sampler`.

use serde_json::{json, Value};
use xedeek_runtime::sampler::{
    validate_json_schema, ResponseFormatMode, SamplingParams, SamplingParamsError,
    StructuredOutputFactory, StructuredOutputMask, ThinkFence, TokenSampler,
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

const TEKKEN_VOCAB_LEN: usize = 262_144;
const TEKKEN_EOS_ID: u32 = 2;
const TEKKEN_THINK_OPEN_ID: u32 = 34;
const TEKKEN_THINK_CLOSE_ID: u32 = 35;
const TEKKEN_TOOL_CALLS_ID: u32 = 9;
const TEKKEN_ARGS_ID: u32 = 10;
const TEKKEN_NUM_SPECIAL: usize = 1000;
const TEKKEN_HIGH_TOKEN_ID: u32 = 262_143;

fn build_tekken_262k_vocab() -> Vec<Vec<u8>> {
    let mut vocab = vec![Vec::new(); TEKKEN_VOCAB_LEN];
    // Raw single-byte BPE tokens occupy IDs 1000..=1255 (including 0xFF at ID 1255).
    for b in 0u8..=255 {
        vocab[TEKKEN_NUM_SPECIAL + usize::from(b)] = vec![b];
    }
    // High-ID multi-byte tokens across the 262,144-vocab range, including the final ID 262,143.
    let multi: &[(usize, &[u8])] = &[
        (200_000, b"\"action\""),
        (200_001, b"\"deploy\""),
        (200_002, b"\"rollback\""),
        (200_003, b"\"targets\""),
        (200_004, b"\"meta\""),
        (200_005, b"\"env\""),
        (200_006, b"\"prod\""),
        (200_007, b"\"staging\""),
        (200_008, b"\xFF<|eos|>"),
        (200_009, b"\xFF\xFE"),
        (250_000, b"thinking "),
        (262_142, b"\"canary\""),
        (TEKKEN_HIGH_TOKEN_ID as usize, b"\"v1.0\""),
    ];
    for &(id, bytes) in multi {
        vocab[id] = bytes.to_vec();
    }
    vocab
}

fn tekken_nested_deploy_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["deploy", "rollback"]},
            "targets": {"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1, "maxItems": 3},
            "meta": {
                "type": "object",
                "properties": {
                    "env": {"type": "string", "enum": ["prod", "staging"]},
                    "version": {"type": "string", "minLength": 1}
                },
                "required": ["env", "version"],
                "additionalProperties": false
            }
        },
        "required": ["action", "targets", "meta"],
        "additionalProperties": false
    })
}

fn tok_byte(b: u8) -> u32 {
    (TEKKEN_NUM_SPECIAL + usize::from(b)) as u32
}

fn push_ascii_tokens(out: &mut Vec<u32>, text: &str) {
    out.extend(text.bytes().map(tok_byte));
}

fn check_logits_membership(
    mask: &StructuredOutputMask,
    vocab_len: usize,
    allowed: &[u32],
    forbidden: &[u32],
) {
    let mut logits = vec![1.0f32; vocab_len];
    mask.mask_logits(&mut logits);
    for &id in allowed {
        assert!(
            logits[id as usize].is_finite(),
            "token {id} must be allowed"
        );
    }
    for &id in forbidden {
        assert_eq!(
            logits[id as usize],
            f32::NEG_INFINITY,
            "token {id} must be masked"
        );
    }
}

fn decode_tekken_tokens(vocab: &[Vec<u8>], ids: &[u32]) -> String {
    let bytes: Vec<u8> = ids
        .iter()
        .flat_map(|&id| vocab[id as usize].iter().copied())
        .collect();
    String::from_utf8(bytes).expect("valid UTF-8 JSON")
}

#[test]
fn tekken_262k_vocab_llguidance_enforces_nested_schema_and_sanitizes_0xff_and_specials() {
    let vocab = build_tekken_262k_vocab();
    let factory =
        StructuredOutputFactory::new(&vocab, Some(TEKKEN_EOS_ID)).expect("262K factory init");
    let mut mask = factory
        .json_schema_mask(&tekken_nested_deploy_schema())
        .expect("nested schema mask");

    check_logits_membership(
        &mask,
        TEKKEN_VOCAB_LEN,
        &[tok_byte(b'{')],
        &[
            TEKKEN_EOS_ID,
            TEKKEN_TOOL_CALLS_ID,
            TEKKEN_ARGS_ID,
            TEKKEN_THINK_OPEN_ID,
            TEKKEN_THINK_CLOSE_ID,
            tok_byte(0xFF),
            200_008,
            200_009,
            250_000,
            TEKKEN_HIGH_TOKEN_ID,
        ],
    );

    let mut seq = vec![
        tok_byte(b'{'),
        tok_byte(b'\n'),
        tok_byte(b' '),
        200_000,
        tok_byte(b':'),
        200_001,
        tok_byte(b','),
        200_003,
    ];
    push_ascii_tokens(&mut seq, ":[");
    seq.extend([
        262_142,
        tok_byte(b']'),
        tok_byte(b','),
        200_004,
        tok_byte(b':'),
        tok_byte(b'{'),
        200_005,
        tok_byte(b':'),
        200_006,
    ]);
    push_ascii_tokens(&mut seq, ",\"version\":");
    seq.extend([TEKKEN_HIGH_TOKEN_ID, tok_byte(b'}'), tok_byte(b'}')]);

    advance_all(&mut mask, &seq);
    assert!(mask.is_complete());
    check_logits_membership(
        &mask,
        TEKKEN_VOCAB_LEN,
        &[TEKKEN_EOS_ID],
        &[
            tok_byte(b'{'),
            tok_byte(b'}'),
            tok_byte(0xFF),
            200_008,
            TEKKEN_HIGH_TOKEN_ID,
        ],
    );
    assert!(mask.advance_token(TEKKEN_EOS_ID));

    let parsed: Value = serde_json::from_str(&decode_tekken_tokens(&vocab, &seq)).expect("JSON");
    assert_eq!(
        parsed,
        json!({
            "action": "deploy",
            "targets": ["canary"],
            "meta": {"env": "prod", "version": "v1.0"}
        })
    );
}

#[test]
fn tekken_think_fence_transitions_reasoning_to_json_schema_and_supports_direct_skip() {
    let vocab = build_tekken_262k_vocab();
    let factory =
        StructuredOutputFactory::new(&vocab, Some(TEKKEN_EOS_ID)).expect("262K factory init");
    let schema = json!({
        "type": "object",
        "properties": {"env": {"type": "string", "enum": ["prod", "staging"]}},
        "required": ["env"],
        "additionalProperties": false
    });
    let fence = ThinkFence::optional(TEKKEN_THINK_OPEN_ID, TEKKEN_THINK_CLOSE_ID);
    let mode = ResponseFormatMode::JsonSchema(schema).with_think_fence(fence);

    // Path 1: Model opens [THINK], reasons freely (EOS/specials/nested-[THINK] masked), closes [/THINK], emits schema JSON.
    let mut mask = factory
        .create_mask(&mode)
        .expect("create fenced mask")
        .expect("non-text");
    assert!(!mask.is_complete());
    check_logits_membership(
        &mask,
        TEKKEN_VOCAB_LEN,
        &[TEKKEN_THINK_OPEN_ID, tok_byte(b'{')],
        &[
            TEKKEN_EOS_ID,
            TEKKEN_THINK_CLOSE_ID,
            TEKKEN_TOOL_CALLS_ID,
            250_000,
        ],
    );
    assert!(mask.advance_token(TEKKEN_THINK_OPEN_ID));
    assert!(!mask.is_complete());
    check_logits_membership(
        &mask,
        TEKKEN_VOCAB_LEN,
        &[250_000, TEKKEN_HIGH_TOKEN_ID, TEKKEN_THINK_CLOSE_ID],
        &[
            TEKKEN_EOS_ID,
            TEKKEN_THINK_OPEN_ID,
            TEKKEN_TOOL_CALLS_ID,
            tok_byte(0xFF),
            200_008,
        ],
    );
    assert!(!mask.advance_token(TEKKEN_EOS_ID));
    assert!(!mask.advance_token(TEKKEN_THINK_OPEN_ID));
    advance_all(&mut mask, &[250_000, TEKKEN_THINK_CLOSE_ID]);

    // Immediately after [/THINK], strict JSON schema mask is active and [THINK]/prose are blocked.
    check_logits_membership(
        &mask,
        TEKKEN_VOCAB_LEN,
        &[tok_byte(b'{')],
        &[
            TEKKEN_THINK_OPEN_ID,
            TEKKEN_THINK_CLOSE_ID,
            TEKKEN_EOS_ID,
            250_000,
        ],
    );
    let json_toks = [
        tok_byte(b'{'),
        200_005,
        tok_byte(b':'),
        200_006,
        tok_byte(b'}'),
    ];
    advance_all(&mut mask, &json_toks);
    assert!(mask.is_complete());
    assert!(mask.advance_token(TEKKEN_EOS_ID));

    // Path 2: Model skips [THINK] and emits '{' directly at step 0.
    let mut skip_mask = factory.create_mask(&mode).expect("mask").expect("non-text");
    advance_all(&mut skip_mask, &json_toks);
    assert!(skip_mask.is_complete());
    assert!(skip_mask.advance_token(TEKKEN_EOS_ID));
}

#[test]
fn think_fence_inside_mode_and_invalid_fence_validation() {
    let vocab: Vec<Vec<u8>> = [
        b"{" as &[u8],
        b"}",
        b"\"ok\"",
        b":",
        b"true",
        b"reason",
        b"", // 6: <think>
        b"", // 7: </think>
        b"", // 8: EOS
    ]
    .into_iter()
    .map(<[u8]>::to_vec)
    .collect();
    let factory = StructuredOutputFactory::new(&vocab, Some(8)).expect("factory");
    let inside = ResponseFormatMode::JsonObject.with_think_fence(ThinkFence::inside(Some(6), 7));
    let mut mask = factory
        .create_mask(&inside)
        .expect("inside mask")
        .expect("mask");
    check_logits_membership(&mask, 9, &[5, 7], &[6, 8]);
    advance_all(&mut mask, &[5, 7]);
    assert_masked_state(&mask, 9, &[0]);
    advance_all(&mut mask, &[0, 2, 3, 4, 1]);
    assert!(mask.is_complete());
    assert!(mask.advance_token(8));

    // Serde round-trip and validation on AfterThink.
    let params = SamplingParams {
        response_format: inside.clone(),
        ..SamplingParams::greedy()
    };
    assert!(!params.is_pure_greedy() && params.validate().is_ok());
    let roundtrip: SamplingParams =
        serde_json::from_str(&serde_json::to_string(&params).expect("ser")).expect("de");
    assert_eq!(roundtrip.response_format, inside);

    // Reject out-of-range / conflicting ThinkFence IDs cleanly without panicking.
    let bad_close = ResponseFormatMode::JsonObject.with_think_fence(ThinkFence::optional(6, 99));
    let eos_close = ResponseFormatMode::JsonObject.with_think_fence(ThinkFence::optional(6, 8));
    let same_id = ResponseFormatMode::JsonObject.with_think_fence(ThinkFence::optional(7, 7));
    assert!(factory.create_mask(&bad_close).is_err());
    assert!(factory.create_mask(&eos_close).is_err());
    assert!(factory.create_mask(&same_id).is_err());
}

#[test]
fn think_budget_forces_close_tag_and_resumes_unconstrained_answer() {
    let vocab: Vec<Vec<u8>> = [
        b"thought" as &[u8],
        b"answer",
        b"!",
        b"", // 3: <think>
        b"", // 4: </think>
        b"", // 5: EOS
    ]
    .into_iter()
    .map(<[u8]>::to_vec)
    .collect();
    let factory = StructuredOutputFactory::new(&vocab, Some(5)).expect("factory");
    let fence = ThinkFence::inside(Some(3), 4).with_budget(2);
    let mode = ResponseFormatMode::Text.with_think_fence(fence);
    assert!(mode.is_constrained());
    let mut mask = factory.create_mask(&mode).expect("mask").expect("some");

    // First 2 thinking tokens allowed; EOS and nested <think> blocked.
    check_logits_membership(&mask, 6, &[0, 1, 2, 4], &[3, 5]);
    assert!(mask.advance_token(0));
    assert!(mask.advance_token(0));

    // Budget (2) exhausted: ONLY </think> (token 4) is allowed.
    assert_masked_state(&mask, 6, &[4]);
    assert!(!mask.advance_token(0));
    assert!(mask.advance_token(4));

    // After </think>, unconstrained answer generation resumes (including EOS!).
    check_logits_membership(&mask, 6, &[0, 1, 2, 3, 4, 5], &[]);
    assert!(!mask.is_complete());
    assert!(mask.advance_token(1));
    assert!(mask.advance_token(5));
}

#[test]
fn lark_grammar_constrains_protocol_tool_calls_with_optional_think_budget() {
    let vocab: Vec<Vec<u8>> = [
        b"[TOOL_CALLS]" as &[u8],
        b"get_weather",
        b"[ARGS]",
        b"{",
        b"\"city\"",
        b":",
        b"\"Paris\"",
        b"}",
        b"bad_text",
        b"think",
        b"", // 10: [THINK]
        b"", // 11: [/THINK]
        b"", // 12: EOS
    ]
    .into_iter()
    .map(<[u8]>::to_vec)
    .collect();
    let factory = StructuredOutputFactory::new(&vocab, Some(12)).expect("factory");
    let lark = r#"
start: "[TOOL_CALLS]" "get_weather" "[ARGS]" args
args: %json {"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}
"#;
    let fence = ThinkFence::optional(10, 11).with_budget(1);
    let mode = ResponseFormatMode::LarkGrammar(lark.to_owned()).with_think_fence(fence);
    let mut mask = factory.create_mask(&mode).expect("mask").expect("some");

    // Step 0: only [THINK] (10) or [TOOL_CALLS] (0) allowed; prose (8) blocked.
    check_logits_membership(&mask, 13, &[0, 10], &[1, 8, 11, 12]);
    // Enter thinking, spend budget=1 token, then [/THINK] is forced.
    assert!(mask.advance_token(10));
    assert!(mask.advance_token(9));
    assert_masked_state(&mask, 13, &[11]);
    assert!(mask.advance_token(11));

    // Now Lark tool call grammar is enforced token-by-token.
    assert_masked_state(&mask, 13, &[0]);
    advance_all(&mut mask, &[0, 1, 2, 3, 4, 5, 6, 7]);
    assert!(mask.is_complete());
    assert!(mask.advance_token(12));
}

fn assert_bitmask_matches_mask_logits(mask: &StructuredOutputMask, vocab_len: usize) {
    assert_eq!(mask.vocab_len(), vocab_len);
    assert_eq!(mask.row_stride_u32(), vocab_len.div_ceil(32));
    let mut logits = vec![1.0f32; vocab_len];
    mask.mask_logits(&mut logits);
    if let Some(words) = mask.bitmask_u32() {
        assert_eq!(words.len(), vocab_len.div_ceil(32));
        let mut expected_pop = 0usize;
        let mut expected_first = None;
        for (idx, &v) in logits.iter().enumerate() {
            let bit = ((words[idx >> 5] >> (idx & 31)) & 1) != 0;
            assert_eq!(
                bit,
                v.is_finite(),
                "bitmask mismatch vs mask_logits at token {idx}"
            );
            if bit {
                expected_pop += 1;
                if expected_first.is_none() {
                    expected_first = Some(idx as u32);
                }
            }
        }
        for pad in vocab_len..(words.len() * 32) {
            assert_eq!(
                (words[pad >> 5] >> (pad & 31)) & 1,
                0,
                "padding bit {pad} >= vocab_len must be 0"
            );
        }
        assert_eq!(mask.popcount(), Some(expected_pop));
        assert_eq!(mask.first_allowed_token(), expected_first);
    } else {
        assert_eq!(mask.popcount(), None);
        assert_eq!(mask.first_allowed_token(), None);
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}

fn build_tool_think_vocab() -> Vec<Vec<u8>> {
    [
        b"[TOOL_CALLS]" as &[u8],
        b"get_weather",
        b"[ARGS]",
        b"{",
        b"\"city\"",
        b":",
        b"\"Paris\"",
        b"}",
        b"bad_text",
        b"think",
        b"", // 10: [THINK]
        b"", // 11: [/THINK]
        b"", // 12: EOS
    ]
    .into_iter()
    .map(<[u8]>::to_vec)
    .collect()
}

fn build_exact_64_vocab_without_eos() -> Vec<Vec<u8>> {
    let mut vocab = vec![Vec::new(); 64];
    vocab[0] = b"{".to_vec();
    vocab[1] = b"}".to_vec();
    vocab[2] = b"\"k\"".to_vec();
    vocab[3] = b":".to_vec();
    vocab[4] = b"1".to_vec();
    vocab
}

fn assert_lookahead_rows(
    mask: &mut StructuredOutputMask,
    draft_tokens: &[u32],
    expected_rows: &[Vec<u32>],
) {
    let snap_bits = mask.bitmask_u32().map(<[u32]>::to_vec);
    let snap_pop = mask.popcount();
    let snap_complete = mask.is_complete();
    let stride = mask.row_stride_u32();
    let table = mask
        .lookahead_bitmasks(draft_tokens)
        .expect("lookahead_bitmasks");
    assert_eq!(table.len(), expected_rows.len() * stride);
    for (r, exp) in expected_rows.iter().enumerate() {
        assert_eq!(
            &table[r * stride..(r + 1) * stride],
            exp.as_slice(),
            "lookahead row {r} mismatch"
        );
    }
    assert_eq!(mask.bitmask_u32().map(<[u32]>::to_vec), snap_bits);
    assert_eq!(mask.popcount(), snap_pop);
    assert_eq!(mask.is_complete(), snap_complete);
}

#[test]
fn bitmask_popcount_and_real_eos_mapping_match_mask_logits() {
    let vocab_with_eos: Vec<Vec<u8>> = [b"{" as &[u8], b"}", b"\"a\"", b":", b"1", b"junk", b""]
        .into_iter()
        .map(<[u8]>::to_vec)
        .collect();
    let mut mask = StructuredOutputMask::json_object(&vocab_with_eos, Some(6)).expect("init");
    assert_bitmask_matches_mask_logits(&mask, 7);
    assert_eq!(mask.popcount(), Some(1));
    assert_eq!(mask.first_allowed_token(), Some(0));

    advance_all(&mut mask, &[0, 2, 3, 4, 1]);
    assert!(mask.is_complete());
    assert_bitmask_matches_mask_logits(&mask, 7);
    assert_eq!(mask.popcount(), Some(1));
    assert_eq!(mask.first_allowed_token(), Some(6));

    // Without real_eos on an exact 64-token vocab: synthetic tok_eos=64 must never leak or pad.
    let vocab64 = build_exact_64_vocab_without_eos();
    let mut no_eos = StructuredOutputMask::json_object(&vocab64, None).expect("no-eos 64");
    assert_bitmask_matches_mask_logits(&no_eos, 64);
    assert_eq!(no_eos.bitmask_u32().expect("constrained").len(), 2);
    advance_all(&mut no_eos, &[0, 1]);
    assert!(no_eos.is_complete());
    assert_bitmask_matches_mask_logits(&no_eos, 64);
    assert_eq!(no_eos.popcount(), Some(0));
    assert_eq!(no_eos.first_allowed_token(), None);
}

#[test]
fn compute_ff_tokens_only_forces_in_constrained_phase() {
    let vocab = build_tool_think_vocab();
    let factory = StructuredOutputFactory::new(&vocab, Some(12)).expect("factory");
    let lark = r#"
start: "[TOOL_CALLS]" "get_weather" "[ARGS]" args
args: %json {"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}
"#;
    let fence = ThinkFence::optional(10, 11).with_budget(1);
    let mode = ResponseFormatMode::LarkGrammar(lark.to_owned()).with_think_fence(fence);
    let mut mask = factory.create_mask(&mode).expect("mask").expect("some");

    // Never force grammar tokens in AwaitingOptionalThink or InThinking (even at budget limit).
    assert_eq!(mask.compute_ff_tokens(), [] as [u32; 0]);
    assert_bitmask_matches_mask_logits(&mask, vocab.len());
    assert!(mask.advance_token(10));
    assert_eq!(mask.compute_ff_tokens(), [] as [u32; 0]);
    assert_bitmask_matches_mask_logits(&mask, vocab.len());
    assert!(mask.advance_token(9));
    assert_eq!(mask.compute_ff_tokens(), [] as [u32; 0]);
    assert_eq!(mask.popcount(), Some(1));
    assert_eq!(mask.first_allowed_token(), Some(11));

    // Once [/THINK] closes thinking, Constrained phase computes forced tokens non-destructively.
    assert!(mask.advance_token(11));
    let before_bits = mask.bitmask_u32().expect("constrained").to_vec();
    let ff1 = mask.compute_ff_tokens();
    let ff2 = mask.compute_ff_tokens();
    assert_ne!(ff1, [] as [u32; 0]);
    assert_eq!(ff1, ff2);
    assert_eq!(
        mask.bitmask_u32().expect("unchanged"),
        before_bits.as_slice()
    );

    advance_all(&mut mask, &[0, 1, 2, 3, 4, 5, 6, 7]);
    assert!(mask.is_complete());
    assert_eq!(mask.compute_ff_tokens(), [] as [u32; 0]);
}

#[test]
fn rollback_restores_think_fence_budget_and_grammar_losslessly() {
    let vocab = build_tool_think_vocab();
    let factory = StructuredOutputFactory::new(&vocab, Some(12)).expect("factory");
    let lark = r#"
start: "[TOOL_CALLS]" "get_weather" "[ARGS]" args
args: %json {"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}
"#;
    let fence = ThinkFence::optional(10, 11).with_budget(1);
    let mode = ResponseFormatMode::LarkGrammar(lark.to_owned()).with_think_fence(fence);
    let mut mask = factory.create_mask(&mode).expect("mask").expect("some");

    assert!(mask.rollback(0).is_ok());
    assert!(mask.rollback(1).is_err());

    let snap_await = mask.bitmask_u32().expect("await").to_vec();
    assert!(mask.advance_token(10));
    let snap_think0 = mask.bitmask_u32().expect("think0").to_vec();
    assert!(mask.advance_token(9));
    let snap_budget = mask.bitmask_u32().expect("budget").to_vec();
    assert!(mask.advance_token(11));
    let snap_grammar0 = mask.bitmask_u32().expect("grammar0").to_vec();
    advance_all(&mut mask, &[0, 1, 2, 3, 4, 5, 6, 7]);
    let snap_done = mask.bitmask_u32().expect("done").to_vec();
    assert!(mask.advance_token(12));
    assert!(mask.advance_token(12));

    // Roll back duplicate EOS, first EOS, full grammar, close tag, think token, and open tag.
    mask.rollback(2).expect("rollback eos x2");
    assert!(mask.is_complete());
    assert_eq!(mask.bitmask_u32().expect("done"), snap_done.as_slice());

    mask.rollback(8).expect("rollback 8 grammar tokens");
    assert!(!mask.is_complete());
    assert_eq!(mask.bitmask_u32().expect("g0"), snap_grammar0.as_slice());

    mask.rollback(1).expect("rollback close_id");
    assert_eq!(mask.bitmask_u32().expect("budget"), snap_budget.as_slice());

    mask.rollback(1).expect("rollback think token");
    assert_eq!(mask.bitmask_u32().expect("t0"), snap_think0.as_slice());

    mask.rollback(1).expect("rollback open_id");
    assert_eq!(mask.bitmask_u32().expect("await"), snap_await.as_slice());

    // Direct-skip path (AwaitingOptionalThink -> Constrained) and rollback back to optional think.
    assert!(mask.advance_token(0));
    mask.rollback(1).expect("rollback direct skip");
    assert_eq!(mask.bitmask_u32().expect("await2"), snap_await.as_slice());
    assert!(mask.advance_token(10));
    assert_bitmask_matches_mask_logits(&mask, vocab.len());
}

#[test]
fn lookahead_bitmasks_produces_m_rows_and_preserves_state() {
    let vocab = build_tool_think_vocab();
    let factory = StructuredOutputFactory::new(&vocab, Some(12)).expect("factory");
    let lark = r#"
start: "[TOOL_CALLS]" "get_weather" "[ARGS]" args
args: %json {"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}
"#;
    let fence = ThinkFence::inside(Some(10), 11).with_budget(1);
    let mode = ResponseFormatMode::LarkGrammar(lark.to_owned()).with_think_fence(fence);
    let mut mask = factory.create_mask(&mode).expect("mask").expect("some");

    // Build expected rows crossing budget-forced close -> grammar tokens.
    let mut probe = factory.create_mask(&mode).expect("probe").expect("some");
    let r0 = probe.bitmask_u32().expect("r0").to_vec();
    assert!(probe.advance_token(9));
    let r1 = probe.bitmask_u32().expect("r1").to_vec();
    assert!(probe.advance_token(11));
    let r2 = probe.bitmask_u32().expect("r2").to_vec();
    assert!(probe.advance_token(0));
    let r3 = probe.bitmask_u32().expect("r3").to_vec();

    // Valid draft chain [9, 11, 0] produces 4 exact rows and preserves caller state.
    assert_lookahead_rows(&mut mask, &[9, 11, 0], &[r0.clone(), r1.clone(), r2, r3]);

    // Rejected draft token at index 1 (token 8 invalid at budget=1) zero-fills rows 2 and 3.
    let zero_row = vec![0u32; mask.row_stride_u32()];
    assert_lookahead_rows(
        &mut mask,
        &[9, 8, 11],
        &[r0, r1, zero_row.clone(), zero_row],
    );

    // Unconstrained post-think Text mode fills all vocab bits to 1 (and padding bits to 0).
    let text_mode =
        ResponseFormatMode::Text.with_think_fence(ThinkFence::inside(Some(10), 11).with_budget(1));
    let mut text_mask = factory
        .create_mask(&text_mode)
        .expect("text")
        .expect("some");
    assert!(text_mask.advance_token(11));
    assert_eq!(text_mask.bitmask_u32(), None);
    let all_allowed = vec![(1u32 << vocab.len()) - 1];
    assert_lookahead_rows(&mut text_mask, &[8], &[all_allowed.clone(), all_allowed]);
}

fn greedy_encode_pieces(vocab: &[Vec<u8>], text: &str) -> Vec<u32> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < bytes.len() {
        let mut best: Option<(usize, u32)> = None;
        for (id, piece) in vocab.iter().enumerate() {
            if !piece.is_empty()
                && bytes[off..].starts_with(piece)
                && best.is_none_or(|(len, _)| piece.len() > len)
            {
                best = Some((piece.len(), id as u32));
            }
        }
        let Some((len, id)) = best else {
            return Vec::new();
        };
        out.push(id);
        off += len;
    }
    out
}

#[test]
fn canonical_encoder_enables_multi_token_llguidance_compute_ff_tokens() {
    let vocab: Vec<Vec<u8>> = vec![
        b"{".to_vec(),       // 0
        b"\"".to_vec(),      // 1
        b":".to_vec(),       // 2
        b"}".to_vec(),       // 3
        b"a".to_vec(),       // 4
        b"k".to_vec(),       // 5
        b"v".to_vec(),       // 6
        b"c".to_vec(),       // 7 (prefix ambiguity -> popcount > 1!)
        b"cl".to_vec(),      // 8
        b"clus".to_vec(),    // 9
        b"ter".to_vec(),     // 10
        b"cluster".to_vec(), // 11
        b"_name".to_vec(),   // 12
        b"1".to_vec(),       // 13
        b"2".to_vec(),       // 14
        Vec::new(),          // 15: EOS
    ];
    let schema = json!({
        "type": "object",
        "properties": { "cluster_name": { "type": "integer", "enum": [1, 2] } },
        "required": ["cluster_name"],
        "additionalProperties": false
    });
    let approx = StructuredOutputFactory::new(&vocab, Some(15)).expect("approx");
    let mut approx_mask = approx.json_schema_mask(&schema).expect("approx mask");
    assert!(approx_mask.advance_token(0)); // {
    assert!(approx_mask.advance_token(1)); // "
    assert!(approx_mask.popcount().unwrap_or(0) > 1);
    assert_eq!(approx_mask.compute_ff_tokens(), [] as [u32; 0]);

    let vocab_arc = std::sync::Arc::new(vocab.clone());
    let enc: xedeek_runtime::sampler::CanonicalByteEncoder =
        std::sync::Arc::new(move |s| greedy_encode_pieces(&vocab_arc, s));
    let canon =
        StructuredOutputFactory::new_with_encoder(&vocab, Some(15), Some(enc)).expect("canonical");
    let mut canon_mask = canon.json_schema_mask(&schema).expect("canon mask");
    assert!(canon_mask.advance_token(0)); // {
    assert!(canon_mask.advance_token(1)); // "
    assert_eq!(canon_mask.popcount(), Some(1));
    let ff = canon_mask.compute_ff_tokens();
    assert_eq!(ff, vec![11, 12, 1]);
}
