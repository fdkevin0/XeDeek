#!/usr/bin/env python3
"""Reproducible Intel AutoRound symmetric quantization recipe for XeDeek checkpoints.

Presets:
  - `w4a16`: W4A16-G128 (`sym=True`) on MoE routed experts (or dense transformer linears);
    dense GDN/QSA/shared/routers/HC/PLE/MTP/vision/embed/lm_head stay BF16.
  - `w3gu-w4dn`: W3A16-G64 gate/up + W4A16-G128 down + BF16 dense/critical layers.

Pure helpers require only the Python stdlib so they can be tested offline without `torch`.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import shutil
import struct
import sys
from collections.abc import Iterable, Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

PresetName = Literal["w4a16", "w3gu-w4dn"]
VALID_PRESETS: tuple[PresetName, PresetName] = ("w4a16", "w3gu-w4dn")

BF16_SPEC: dict[str, Any] = {"bits": 16, "data_type": "float"}
W4A16_G128_SPEC: dict[str, Any] = {"bits": 4, "group_size": 128, "sym": True, "data_type": "int"}
W3A16_G64_SPEC: dict[str, Any] = {"bits": 3, "group_size": 64, "sym": True, "data_type": "int"}

_SKIPPABLE_FAMILY_TOKENS: dict[str, tuple[str, ...]] = {
    "ple": (
        ".ple.",
        "ple_embedding",
        "ngram_embedding",
        "engram",
        "per_layer_embed",
        "per_layer_input",
        "per_layer_model_projection",
        "per_layer_projection",
        "embed_tokens_per_layer",
    ),
    "vision": ("visual.", ".visual", "vision_tower"),
    "mtp": ("mtp.", ".mtp."),
}
DEFAULT_SKIP_SHARD_FAMILIES: tuple[str, ...] = ("ple", "vision")
_ALWAYS_BF16_SUBSTRINGS = (
    "embed_tokens",
    "lm_head",
    *_SKIPPABLE_FAMILY_TOKENS["vision"],
    *_SKIPPABLE_FAMILY_TOKENS["mtp"],
    *_SKIPPABLE_FAMILY_TOKENS["ple"],
    "hyper_connection",
    "shared_expert_gate",
    ".indexer.",
)
_MOE_DENSE_BF16_SUBSTRINGS = ("linear_attn", "self_attn", "mlp.shared_expert")
_DENSE_SENSITIVE_SUFFIXES = (
    ".linear_attn.in_proj_a",
    ".linear_attn.in_proj_b",
    ".linear_attn.conv1d",
    ".mlp.gate",
)
_GATE_UP_SUFFIXES = (".gate_proj", ".up_proj", ".gate_up_proj", ".w1", ".w3", ".w13")
_DOWN_SUFFIXES = (".down_proj", ".w2")
_DENSE_QUANT_SUFFIXES = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.out_proj",
    ".mlp.gate_proj",
    ".mlp.up_proj",
    ".mlp.gate_up_proj",
    ".mlp.down_proj",
)
_PRESERVED_AUX_FILES = (
    "LICENSE",
    "NOTICE",
    "README-tokenizer.md",
    "configuration.json",
    "encoding_qwen4.py",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)
_AUTOROUND_NGRAM_BUG_OLD = (
    'if hasattr(type(m), "__name__") and "NgramEmbedding" in type(m).__name__:'
)
_AUTOROUND_NGRAM_BUG_NEW = (
    'if hasattr(type(m), "__name__") and "ngramembedding" in type(m).__name__.lower():'
)
_MOE_PROTECTED_REGEXES = (
    ".*embed_tokens.*",
    ".*lm_head.*",
    ".*hyper_connection.*",
    ".*indexer.*",
    ".*linear_attn.*",
    ".*self_attn.*",
    ".*shared_expert.*",
    r".*\.mlp\.gate$",
    ".*mtp.*",
    ".*ple.*",
    ".*visual.*",
)
_MOE_W3_GATE_UP_REGEXES = (
    r"^model\.(language_model\.)?layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|w1|w3)$",
    r"^model\.(language_model\.)?layers\.\d+\.mlp\.experts\.(gate_up_proj|w13)$",
)
_VALID_FP_DTYPES = frozenset({"float", "fp", "bf16", "fp16", "bfloat16", "float16", "float32"})


@dataclass(frozen=True)
class QuantSummary:
    is_moe: bool
    total_modules: int
    bf16_modules: int
    w4_modules: int
    w3_modules: int


@dataclass(frozen=True)
class ShardPartition:
    kept_weight_map: dict[str, str]
    skipped_weight_map: dict[str, str]
    kept_shards: tuple[str, ...]
    skipped_shards: tuple[str, ...]
    mixed_shards: tuple[str, ...]


def configure_hf_transfer(env: MutableMapping[str, str] | None = None) -> bool:
    target = os.environ if env is None else env
    if (existing := target.get("HF_HUB_ENABLE_HF_TRANSFER")) is not None:
        return existing.strip().lower() in ("1", "true", "yes", "on")
    if importlib.util.find_spec("hf_transfer") is not None:
        target["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        return True
    return False


def _normalize_module_name(name: str) -> str:
    return name.strip().removesuffix(".weight")


def _is_routed_expert_module(name: str) -> bool:
    return ".mlp.experts." in name or name.startswith("mlp.experts.")


def _is_always_bf16(name: str) -> bool:
    if name in ("embed_tokens", "lm_head") or name.endswith(
        (".embed_tokens", ".lm_head", ".mlp.gate")
    ):
        return True
    if any(tok in name for tok in _ALWAYS_BF16_SUBSTRINGS):
        return True
    leaf = name.rsplit(".", maxsplit=1)[-1]
    return "norm" in leaf or leaf in ("A_log", "dt_bias")


def _has_any_suffix(name: str, suffixes: tuple[str, ...]) -> bool:
    return name.endswith(suffixes)


def parse_skip_shard_families(raw: str) -> tuple[str, ...]:
    items = tuple(dict.fromkeys(tok.strip().lower() for tok in raw.split(",") if tok.strip()))
    if not items:
        raise ValueError(
            f"Empty --skip-shard-families; choose from {sorted(_SKIPPABLE_FAMILY_TOKENS)}"
        )
    unknown = [tok for tok in items if tok not in _SKIPPABLE_FAMILY_TOKENS]
    if unknown:
        raise ValueError(
            f"Unknown skip shard families {unknown!r}; expected subset of {sorted(_SKIPPABLE_FAMILY_TOKENS)}"
        )
    return items


def _validate_safe_shard_name(shard_name: str) -> str:
    if not isinstance(shard_name, str) or not shard_name or shard_name in (".", ".."):
        raise ValueError(f"Invalid safetensors shard filename: {shard_name!r}")
    if any(c in shard_name for c in ("/", "\\", "\x00")):
        raise ValueError(
            f"Unsafe safetensors shard filename (path separators forbidden): {shard_name!r}"
        )
    if Path(shard_name).is_absolute() or Path(shard_name).name != shard_name:
        raise ValueError(f"Unsafe safetensors shard filename (must be a basename): {shard_name!r}")
    return shard_name


def _resolve_contained_shard(root_dir: Path, shard_name: str) -> Path:
    safe_name = _validate_safe_shard_name(shard_name)
    root_resolved = root_dir.resolve()
    candidate = (root_resolved / safe_name).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(
            f"Safetensors shard {safe_name!r} resolves outside {root_resolved}: {candidate}"
        )
    return candidate


def partition_safetensors_shards(
    weight_map: Mapping[str, str],
    skip_families: Iterable[str] = DEFAULT_SKIP_SHARD_FAMILIES,
) -> ShardPartition:
    """Partition `weight_map` into calibration shards vs purely-skippable auxiliary shards."""
    families = tuple(skip_families)
    unknown = [f for f in families if f not in _SKIPPABLE_FAMILY_TOKENS]
    if unknown:
        raise ValueError(
            f"Unknown skip shard families {unknown!r}; expected subset of {sorted(_SKIPPABLE_FAMILY_TOKENS)}"
        )
    skip_tokens = tuple(tok for f in families for tok in _SKIPPABLE_FAMILY_TOKENS[f])

    shard_to_tensors: dict[str, list[str]] = {}
    for tensor_name, shard_name in sorted(weight_map.items()):
        shard_to_tensors.setdefault(_validate_safe_shard_name(shard_name), []).append(tensor_name)

    kept_shards, skipped_shards, mixed_shards = [], [], []
    for shard_name, tensors in sorted(shard_to_tensors.items()):
        matches = [any(tok in t for tok in skip_tokens) for t in tensors]
        if all(matches):
            skipped_shards.append(shard_name)
        else:
            kept_shards.append(shard_name)
            if any(matches):
                mixed_shards.append(shard_name)

    skipped_set = set(skipped_shards)
    return ShardPartition(
        kept_weight_map={k: v for k, v in sorted(weight_map.items()) if v not in skipped_set},
        skipped_weight_map={k: v for k, v in sorted(weight_map.items()) if v in skipped_set},
        kept_shards=tuple(kept_shards),
        skipped_shards=tuple(skipped_shards),
        mixed_shards=tuple(mixed_shards),
    )


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read the JSON header of a `.safetensors` file using only the Python stdlib."""
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors JSON header in {path}")
    parsed = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Invalid safetensors header object in {path}")
    return parsed


def _safetensors_tensor_bytes(path: Path) -> int:
    try:
        header = read_safetensors_header(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return path.stat().st_size if path.is_file() else 0
    return sum(
        max(0, int(meta["data_offsets"][1]) - int(meta["data_offsets"][0]))
        for key, meta in header.items()
        if key != "__metadata__"
        and isinstance(meta, Mapping)
        and isinstance(meta.get("data_offsets"), list)
        and len(meta["data_offsets"]) == 2
    )


def _is_quantizable_param_key(key: str) -> bool:
    return key.endswith(".weight") or (
        _is_routed_expert_module(key) and _has_any_suffix(key, _GATE_UP_SUFFIXES + _DOWN_SUFFIXES)
    )


def extract_module_names_from_checkpoint(src_dir: Path) -> list[str]:
    idx_path = src_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        if isinstance(wm, Mapping):
            return sorted({_normalize_module_name(k) for k in wm if _is_quantizable_param_key(k)})
    single_path = src_dir / "model.safetensors"
    if single_path.is_file():
        header = read_safetensors_header(single_path)
        return sorted(
            {
                _normalize_module_name(k)
                for k in header
                if k != "__metadata__" and _is_quantizable_param_key(k)
            }
        )
    return []


def stage_calibration_checkpoint(src_dir: Path, stage_dir: Path, partition: ShardPartition) -> Path:
    """Create a zero-copy symlinked calibration directory omitting skipped shards."""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    skipped_set = set(partition.skipped_shards)
    for entry in sorted(src_dir.iterdir()):
        if entry.name != "model.safetensors.index.json" and entry.name not in skipped_set:
            os.symlink(entry.resolve(), stage_dir / entry.name)

    src_idx_path = src_dir / "model.safetensors.index.json"
    metadata: dict[str, Any] = {}
    if src_idx_path.is_file():
        raw_meta = json.loads(src_idx_path.read_text(encoding="utf-8")).get("metadata")
        if isinstance(raw_meta, Mapping):
            metadata = dict(raw_meta)
    kept_bytes = sum(
        _safetensors_tensor_bytes(_resolve_contained_shard(src_dir, s))
        for s in partition.kept_shards
    )
    if kept_bytes > 0:
        metadata["total_size"] = kept_bytes
    (stage_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": metadata, "weight_map": dict(sorted(partition.kept_weight_map.items()))},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return stage_dir


def _resolve_collision_free_shard_name(out_dir: Path, orig_name: str) -> str:
    if not (out_dir / orig_name).exists():
        return orig_name
    stem = orig_name.removesuffix(".safetensors")
    suffix = ".safetensors" if orig_name.endswith(".safetensors") else ""
    candidate = f"preserved-{stem}{suffix}"
    counter = 1
    while (out_dir / candidate).exists():
        candidate = f"preserved-{counter}-{stem}{suffix}"
        counter += 1
    return candidate


def merge_skipped_shards(
    src_dir: Path,
    out_dir: Path,
    skipped_weight_map: Mapping[str, str],
    *,
    link_if_possible: bool = True,
) -> dict[str, Any]:
    """Restore untouched skipped BF16 shards into `out_dir` and reconcile the safetensors index."""
    if not skipped_weight_map:
        return {
            "restored_shards": [],
            "restored_tensors": 0,
            "overwritten_placeholders": 0,
            "total_tensors": 0,
        }

    idx_path, single_path = out_dir / "model.safetensors.index.json", out_dir / "model.safetensors"
    if idx_path.is_file():
        index_data = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = dict(index_data.get("weight_map", {}))
        metadata: dict[str, Any] = dict(index_data.get("metadata", {}))
    elif single_path.is_file():
        weight_map = {
            k: "model.safetensors"
            for k in read_safetensors_header(single_path)
            if k != "__metadata__"
        }
        metadata = {}
    else:
        raise FileNotFoundError(f"Export directory {out_dir} lacks safetensors weights")

    shard_remap: dict[str, str] = {}
    restored_methods: dict[str, str] = {}
    for orig_shard in sorted(set(skipped_weight_map.values())):
        src_shard = _resolve_contained_shard(src_dir, orig_shard)
        if not src_shard.is_file():
            raise FileNotFoundError(f"Skipped source shard missing: {src_shard}")
        target_shard = _validate_safe_shard_name(
            _resolve_collision_free_shard_name(out_dir, orig_shard)
        )
        dst_shard = _resolve_contained_shard(out_dir, target_shard)
        method = "copy"
        if link_if_possible:
            try:
                os.link(src_shard, dst_shard)
                method = "hardlink"
            except OSError:
                shutil.copy2(src_shard, dst_shard)
        else:
            shutil.copy2(src_shard, dst_shard)
        shard_remap[orig_shard] = target_shard
        restored_methods[target_shard] = method

    overwritten = sum(1 for k in skipped_weight_map if k in weight_map)
    for tensor_name, orig_shard in sorted(skipped_weight_map.items()):
        weight_map[tensor_name] = shard_remap[orig_shard]

    resolved = {s: _resolve_contained_shard(out_dir, s) for s in sorted(set(weight_map.values()))}
    if missing := [s for s, p in resolved.items() if not p.is_file()]:
        raise FileNotFoundError(
            f"Reconciled index references missing shard files in {out_dir}: {missing}"
        )
    if (total_bytes := sum(_safetensors_tensor_bytes(p) for p in resolved.values())) > 0:
        metadata["total_size"] = total_bytes
    idx_path.write_text(
        json.dumps(
            {"metadata": metadata, "weight_map": dict(sorted(weight_map.items()))},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "restored_shards": sorted(shard_remap.values()),
        "restored_methods": restored_methods,
        "restored_tensors": len(skipped_weight_map),
        "overwritten_placeholders": overwritten,
        "total_tensors": len(weight_map),
    }


def check_autoround_qwen4_ngram_compat(
    *, apply_patch: bool = False, model_py_path: Path | None = None
) -> tuple[bool | None, str]:
    """Check (and optionally idempotently patch) AutoRound's case-sensitive `NgramEmbedding` check."""
    target_path = model_py_path
    if target_path is None:
        if importlib.util.find_spec("auto_round") is None:
            return None, "auto_round not installed"
        try:
            spec = importlib.util.find_spec("auto_round.utils.model")
        except ModuleNotFoundError:
            return None, "auto_round.utils.model not found"
        if spec is None or not spec.origin:
            return None, "auto_round.utils.model not found"
        target_path = Path(spec.origin).resolve()
    if not target_path.is_file():
        return None, f"missing {target_path}"

    src = target_path.read_text(encoding="utf-8")
    if (
        _AUTOROUND_NGRAM_BUG_NEW in src or "ngramembedding" in src.lower()
    ) and _AUTOROUND_NGRAM_BUG_OLD not in src:
        return True, f"already case-insensitive in {target_path}"
    if _AUTOROUND_NGRAM_BUG_OLD not in src:
        return True, f"pattern not present in {target_path}"
    if not apply_patch:
        return (
            False,
            f"case-sensitive NgramEmbedding bug detected in {target_path} (pass --auto-patch-autoround)",
        )
    try:
        target_path.write_text(
            src.replace(_AUTOROUND_NGRAM_BUG_OLD, _AUTOROUND_NGRAM_BUG_NEW, 1), encoding="utf-8"
        )
    except OSError as exc:
        return False, f"cannot patch read-only {target_path}: {exc}"
    return True, f"patched case-insensitive NGramEmbedding check in {target_path}"


def build_autoround_regex_rules(preset: PresetName, *, is_moe: bool) -> dict[str, dict[str, Any]]:
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected one of {VALID_PRESETS}")
    if not is_moe:
        return {}
    rules = {pat: dict(BF16_SPEC) for pat in _MOE_PROTECTED_REGEXES}
    if preset == "w3gu-w4dn":
        for pat in _MOE_W3_GATE_UP_REGEXES:
            rules[pat] = dict(W3A16_G64_SPEC)
    return rules


def _is_gate_up_name_or_regex(name: str) -> bool:
    if _has_any_suffix(name, _GATE_UP_SUFFIXES) or name in _MOE_W3_GATE_UP_REGEXES:
        return True
    normalized = name.rstrip("$")
    while normalized.endswith(".*"):
        normalized = normalized[:-2]
    normalized = normalized.replace(r"\.", ".")
    if _has_any_suffix(normalized, _GATE_UP_SUFFIXES):
        return True
    leaf = normalized.rsplit(".", maxsplit=1)[-1] if "." in normalized else ""
    if leaf.startswith("(") and leaf.endswith(")"):
        branches = [b.strip() for b in leaf[1:-1].split("|") if b.strip()]
        return bool(branches) and all(f".{b}" in _GATE_UP_SUFFIXES for b in branches)
    return False


def build_layer_config(
    module_names: Iterable[str], preset: PresetName
) -> dict[str, dict[str, Any]]:
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected one of {VALID_PRESETS}")
    normalized = sorted({_normalize_module_name(m) for m in module_names if m and m.strip()})
    is_moe = any(_is_routed_expert_module(m) for m in normalized)
    layer_cfg: dict[str, dict[str, Any]] = {}
    for name in normalized:
        if _is_always_bf16(name):
            spec = BF16_SPEC
        elif is_moe:
            if _is_routed_expert_module(name) and _has_any_suffix(
                name, _GATE_UP_SUFFIXES + _DOWN_SUFFIXES
            ):
                spec = (
                    W3A16_G64_SPEC
                    if preset == "w3gu-w4dn" and _has_any_suffix(name, _GATE_UP_SUFFIXES)
                    else W4A16_G128_SPEC
                )
            else:
                spec = BF16_SPEC
        elif _has_any_suffix(name, _DENSE_QUANT_SUFFIXES) and not _has_any_suffix(
            name, _DENSE_SENSITIVE_SUFFIXES
        ):
            spec = (
                W3A16_G64_SPEC
                if preset == "w3gu-w4dn" and _has_any_suffix(name, _GATE_UP_SUFFIXES)
                else W4A16_G128_SPEC
            )
        else:
            spec = BF16_SPEC
        layer_cfg[name] = dict(spec)
    return layer_cfg


def summarize_layer_config(layer_cfg: Mapping[str, Mapping[str, Any]]) -> QuantSummary:
    bits = [int(spec.get("bits", 16)) for spec in layer_cfg.values()]
    return QuantSummary(
        is_moe=any(_is_routed_expert_module(n) for n in layer_cfg),
        total_modules=len(layer_cfg),
        bf16_modules=sum(b >= 16 for b in bits),
        w4_modules=sum(b == 4 for b in bits),
        w3_modules=sum(b == 3 for b in bits),
    )


def validate_output_config(config_dict: Mapping[str, Any], preset: PresetName) -> list[str]:
    """Validate exported HuggingFace `config.json` for XeDeek compatibility."""
    if preset not in VALID_PRESETS:
        return [f"Unsupported preset {preset!r}; expected one of {VALID_PRESETS}"]
    text_cfg = config_dict.get("text_config")
    tcfg = text_cfg if isinstance(text_cfg, Mapping) else config_dict
    qc = config_dict.get("quantization_config") or (
        text_cfg.get("quantization_config") if isinstance(text_cfg, Mapping) else None
    )
    if not isinstance(qc, Mapping):
        return ["Missing `quantization_config` object in exported config.json"]

    top_bits, top_gs, top_sym = qc.get("bits"), qc.get("group_size"), qc.get("sym")
    errors = [
        msg
        for ok, msg in (
            (
                str(qc.get("quant_method", "")) in ("auto-round", "gptq"),
                f"Unexpected quant_method={qc.get('quant_method')!r}",
            ),
            (top_bits == 4, f"Top-level bits={top_bits!r}; expected 4"),
            (top_gs == 128, f"Top-level group_size={top_gs!r}; expected 128"),
            (top_sym is True, f"Top-level sym={top_sym!r}; symmetric sym=True required"),
            (
                qc.get("packing_format") in (None, "auto_round:auto_gptq", "auto_gptq"),
                f"Unsupported packing_format={qc.get('packing_format')!r}",
            ),
            (
                qc.get("scale_dtype") in (None, "torch.float16", "float16", "fp16"),
                f"Unsupported scale_dtype={qc.get('scale_dtype')!r}",
            ),
        )
        if not ok
    ]

    extra = qc.get("extra_config")
    extra_map: Mapping[str, Any] = extra if isinstance(extra, Mapping) else {}
    num_experts = int(tcfg.get("num_experts", 0) or 0)
    has_w3, protected_dense = False, False

    for mod, spec in extra_map.items():
        if not isinstance(spec, Mapping):
            errors.append(f"extra_config[{mod!r}] is not an object")
            continue
        bits, gs, sym, dtype = (
            spec.get("bits", top_bits),
            spec.get("group_size", top_gs),
            spec.get("sym", top_sym),
            spec.get("data_type"),
        )
        if isinstance(bits, int) and bits >= 16:
            if dtype is not None and str(dtype).lower() not in _VALID_FP_DTYPES:
                errors.append(f"extra_config[{mod!r}] unexpected data_type={dtype!r}")
            if any(tok in mod for tok in _MOE_DENSE_BF16_SUBSTRINGS):
                protected_dense = True
            continue
        if _is_always_bf16(mod) or (
            num_experts > 0 and any(tok in mod for tok in _MOE_DENSE_BF16_SUBSTRINGS)
        ):
            errors.append(
                f"Protected module {mod!r} was quantized to bits={bits!r} (must stay BF16)"
            )
            continue
        if sym is not True:
            errors.append(f"Module {mod!r} has sym={sym!r}; symmetric sym=True required")
        if bits == 4 and gs != 128:
            errors.append(f"4-bit module {mod!r} has group_size={gs!r}; expected 128")
        elif bits == 3:
            has_w3 = True
            if preset != "w3gu-w4dn":
                errors.append(f"Unexpected 3-bit module {mod!r} under preset='w4a16'")
            if gs != 64:
                errors.append(f"3-bit module {mod!r} has group_size={gs!r}; expected 64")
            if not _is_gate_up_name_or_regex(mod):
                errors.append(f"3-bit module {mod!r} is not a gate/up projection")
        elif bits != 4:
            errors.append(f"Unsupported bits={bits!r} for module {mod!r}")

    if preset == "w3gu-w4dn" and not has_w3:
        errors.append(
            "Preset 'w3gu-w4dn' requires bits=3, group_size=64 gate/up entries in extra_config"
        )
    if num_experts > 0 and not protected_dense:
        errors.append(
            "MoE checkpoint extra_config has no BF16-protected linear_attn/self_attn/shared_expert entries"
        )
    return errors


def render_model_card(
    source_repo: str,
    source_revision: str,
    preset: PresetName,
    args: Mapping[str, Any],
    quant_stats: QuantSummary,
    *,
    license_id: str | None = None,
) -> str:
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected one of {VALID_PRESETS}")
    lic = (license_id or str(args.get("license") or "apache-2.0")).strip() or "apache-2.0"
    lic_disp = "Apache-2.0" if lic.lower() == "apache-2.0" else lic
    is_mixed = preset == "w3gu-w4dn"
    tags = ["auto-round", "quantized", "w4a16", "symmetric", "xedeek", "intel-arc"]
    if is_mixed:
        tags.extend(["w3a16-g64", "mixed-precision"])
    tags_yaml = "\n".join(f"  - {t}" for t in tags)
    base_tag = (
        "qwen4-35b-a3b" if "qwen4" in source_repo.lower() else source_repo.split("/")[-1].lower()
    )
    scheme = (
        "Mixed W3A16-G64 (gate/up) + W4A16-G128 (down) + BF16 dense"
        if is_mixed
        else "W4A16-G128 (symmetric) + BF16 dense"
    )
    return (
        f"---\nbase_model: {source_repo}\nlicense: {lic}\nlibrary_name: transformers\ntags:\n{tags_yaml}\n---\n\n"
        f"# {source_repo.split('/')[-1]} — Intel AutoRound (`{preset}`)\n\n"
        f"Standard Intel AutoRound (`auto_round:auto_gptq`, symmetric) quantization of "
        f"[`{source_repo}`](https://huggingface.co/{source_repo}) (`{source_revision}`).\n\n"
        f"- **Preset**: `{preset}` — {scheme}\n"
        f"- **Tuning**: `iters={int(args.get('iters', 200))}`, `nsamples={int(args.get('nsamples', 128))}`, "
        f"`seqlen={int(args.get('seqlen', 2048))}`, `batch_size={int(args.get('batch_size', 1))}`\n"
        f"- **Modules**: `{quant_stats.total_modules}` total (`{quant_stats.w4_modules}` W4, "
        f"`{quant_stats.w3_modules}` W3, `{quant_stats.bf16_modules}` BF16)\n\n"
        f"```bash\nxedeek pull <your-org>/<this-repo> --name {base_tag}\nxedeek daemon start\nxedeek use {base_tag}\n```\n\n"
        f"Derived from [`{source_repo}`](https://huggingface.co/{source_repo}) under **{lic_disp}** license.\n"
    )


def _collect_block_name_to_quantize(module_names: Iterable[str]) -> str | None:
    names = list(module_names)
    for prefix in ("model.language_model.layers", "model.layers"):
        if any(n.startswith(f"{prefix}.") for n in names):
            return prefix
    return None


def resolve_exported_checkpoint_dir(output_dir: Path) -> Path:
    if (output_dir / "config.json").is_file():
        return output_dir
    candidates = [
        c
        for c in sorted(output_dir.iterdir())
        if c.is_dir()
        and not c.name.startswith(".")
        and (c / "config.json").is_file()
        and ((c / "model.safetensors.index.json").is_file() or any(c.glob("*.safetensors")))
    ]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise RuntimeError(
            f"Ambiguous exported checkpoint directories under {output_dir}: {', '.join(c.name for c in candidates)}"
        )
    raise FileNotFoundError(
        f"No exported checkpoint (config.json + .safetensors) found in {output_dir}"
    )


def _filter_supported_kwargs(callable_obj: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    params = inspect.signature(callable_obj).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def _is_multimodal_checkpoint(src_dir: Path) -> bool:
    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        return False
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return cfg.get("model_type") in ("qwen4_moe", "qwen3_5_moe", "qwen3_vl_moe") or any(
        isinstance(a, str) and a.endswith("ForConditionalGeneration")
        for a in (cfg.get("architectures") or [])
    )


def _load_transformers_model(src_dir: Path, load_kwargs: Mapping[str, Any]) -> Any:
    import transformers

    if _is_multimodal_checkpoint(src_dir):
        for cls_name in (
            "AutoModelForImageTextToText",
            "AutoModelForMultimodalLM",
            "AutoModelForCausalLM",
        ):
            if (cls := getattr(transformers, cls_name, None)) is not None:
                return cls.from_pretrained(str(src_dir), **load_kwargs)
    return transformers.AutoModelForCausalLM.from_pretrained(str(src_dir), **load_kwargs)


def _run_quantization(args: argparse.Namespace) -> int:
    token = os.environ.get("HF_TOKEN") or None
    if args.push_to_hub and not token:
        print("ERROR: --push-to-hub requires HF_TOKEN in environment", file=sys.stderr)
        return 2

    configure_hf_transfer()
    if args.disk_stream:
        os.environ.setdefault("AR_DISK_STREAM_MODEL", "1")
    ngram_ok, ngram_note = check_autoround_qwen4_ngram_compat(apply_patch=args.auto_patch_autoround)
    if ngram_ok is not None:
        print(f"[autoround] Qwen4 NGramEmbedding check: {ngram_note}", flush=True)

    import torch
    from auto_round import AutoRound
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer

    model_path = Path(args.model)
    source_revision = args.revision
    if model_path.is_dir():
        local_src, source_repo = model_path.resolve(), args.source_repo or model_path.name
    else:
        source_repo = args.source_repo or args.model
        source_revision = (
            getattr(HfApi(token=token).model_info(args.model, revision=args.revision), "sha", None)
            or args.revision
        )
        local_src = Path(
            snapshot_download(repo_id=args.model, revision=source_revision, token=token)
        )

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    offload_dir = Path(args.offload_dir).resolve() if args.offload_dir else None
    if offload_dir is not None:
        offload_dir.mkdir(parents=True, exist_ok=True)

    quant_src, stage_dir, skipped_wm = local_src, None, {}
    idx_path = local_src / "model.safetensors.index.json"
    if args.skip_unquantized_shards and idx_path.is_file():
        families = parse_skip_shard_families(args.skip_shard_families)
        part = partition_safetensors_shards(
            json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {}),
            skip_families=families,
        )
        if part.skipped_shards:
            stage_dir = (offload_dir or out_dir) / ".autoround_calibration_stage"
            quant_src = stage_calibration_checkpoint(local_src, stage_dir, part)
            skipped_wm = part.skipped_weight_map

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(local_src), trust_remote_code=args.trust_remote_code
        )
        discovered = extract_module_names_from_checkpoint(quant_src)
        model_arg: Any = str(quant_src)
        if not args.disk_stream or not discovered:
            load_kw: dict[str, Any] = {
                "torch_dtype": torch.bfloat16,
                "low_cpu_mem_usage": True,
                "trust_remote_code": args.trust_remote_code,
                "device_map": args.device_map
                or ("auto" if offload_dir is not None or not args.low_gpu_mem_usage else "cpu"),
            }
            if offload_dir is not None:
                load_kw["offload_folder"] = str(offload_dir)
            loaded = _load_transformers_model(quant_src, load_kw)
            discovered = [n for n, m in loaded.named_modules() if isinstance(m, torch.nn.Linear)]
            model_arg = loaded

        layer_cfg = build_layer_config(discovered, args.preset)
        stats = summarize_layer_config(layer_cfg)
        effective_cfg = {
            **build_autoround_regex_rules(args.preset, is_moe=stats.is_moe),
            **layer_cfg,
        }
        raw_kw: dict[str, Any] = {
            "bits": 4,
            "group_size": 128,
            "sym": True,
            "iters": args.iters,
            "nsamples": args.nsamples,
            "seqlen": args.seqlen,
            "batch_size": args.batch_size,
            "gradient_accumulate_steps": args.gradient_accumulate_steps,
            "low_gpu_mem_usage": args.low_gpu_mem_usage,
            "low_cpu_mem_usage": args.low_cpu_mem_usage,
            "scale_dtype": torch.float16,
            "layer_config": effective_cfg,
            "trust_remote_code": bool(args.trust_remote_code),
        }
        if (blk := _collect_block_name_to_quantize(discovered)) is not None:
            raw_kw["block_name_to_quantize"] = blk
        if args.device_map is not None:
            raw_kw["device_map"] = args.device_map
        if offload_dir is not None:
            raw_kw["offload_folder"] = str(offload_dir)
        ar_kwargs = _filter_supported_kwargs(AutoRound.__init__, raw_kw)
        try:
            autoround = AutoRound(model_arg, tokenizer, **ar_kwargs)
        except TypeError:
            if not isinstance(model_arg, str):
                raise
            fb_kw: dict[str, Any] = {
                "torch_dtype": torch.bfloat16,
                "low_cpu_mem_usage": True,
                "device_map": args.device_map or ("auto" if offload_dir is not None else "cpu"),
                "trust_remote_code": args.trust_remote_code,
            }
            if offload_dir is not None:
                fb_kw["offload_folder"] = str(offload_dir)
            autoround = AutoRound(
                _load_transformers_model(quant_src, fb_kw), tokenizer, **ar_kwargs
            )

        autoround.quantize_and_save(output_dir=str(out_dir), format="auto_round:auto_gptq")
        export_dir = resolve_exported_checkpoint_dir(out_dir)
        tokenizer.save_pretrained(str(export_dir))
        for fname in _PRESERVED_AUX_FILES:
            if (src_f := local_src / fname).is_file() and not (export_dir / fname).exists():
                shutil.copy2(src_f, export_dir / fname)
        if skipped_wm:
            merge_skipped_shards(local_src, export_dir, skipped_wm, link_if_possible=True)
    finally:
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    errors = validate_output_config(
        json.loads((export_dir / "config.json").read_text(encoding="utf-8")), args.preset
    )
    if errors:
        print(
            "ERROR: Post-quantization config validation failed:\n"
            + "\n".join(f"  - {e}" for e in errors),
            file=sys.stderr,
        )
        return 1
    (export_dir / "README.md").write_text(
        render_model_card(source_repo, source_revision, args.preset, vars(args), stats),
        encoding="utf-8",
    )
    if args.push_to_hub:
        api = HfApi(token=token)
        api.create_repo(repo_id=args.push_to_hub, exist_ok=True, private=args.private)
        api.upload_folder(
            folder_path=str(export_dir),
            repo_id=args.push_to_hub,
            commit_message=f"Add Intel AutoRound {args.preset} symmetric checkpoint",
        )
    return 0


def _sample_dry_run_modules(model_spec: str) -> list[str]:
    if Path(model_spec).is_dir() and (
        extracted := extract_module_names_from_checkpoint(Path(model_spec))
    ):
        return extracted
    return [
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.up_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.down_proj.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Intel AutoRound symmetric quantization recipe for XeDeek"
    )
    ap.add_argument("--model", required=True, help="HF repo ID or local checkpoint directory")
    ap.add_argument("--preset", choices=VALID_PRESETS, default="w4a16")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--push-to-hub", default=None)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--source-repo", default=None)
    ap.add_argument("--license", default="apache-2.0")
    ap.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--gradient-accumulate-steps", type=int, default=1)
    ap.add_argument("--auto-patch-autoround", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--low-gpu-mem-usage", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--low-cpu-mem-usage", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--disk-stream", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--offload-dir", default=None)
    ap.add_argument("--device-map", default=None)
    ap.add_argument(
        "--skip-unquantized-shards", action=argparse.BooleanOptionalAction, default=False
    )
    ap.add_argument("--skip-shard-families", default=",".join(DEFAULT_SKIP_SHARD_FAMILIES))
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if any(
        v <= 0
        for v in (
            args.iters,
            args.nsamples,
            args.seqlen,
            args.batch_size,
            args.gradient_accumulate_steps,
        )
    ):
        ap.error(
            "--iters, --nsamples, --seqlen, --batch-size, and --gradient-accumulate-steps must be > 0"
        )
    try:
        families = parse_skip_shard_families(args.skip_shard_families)
    except ValueError as exc:
        ap.error(str(exc))

    if args.dry_run:
        hf_transfer_on = configure_hf_transfer()
        stats = summarize_layer_config(
            build_layer_config(_sample_dry_run_modules(args.model), args.preset)
        )
        card = render_model_card(
            args.source_repo or args.model, args.revision, args.preset, vars(args), stats
        )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "model": args.model,
                    "preset": args.preset,
                    "output_dir": str(Path(args.output_dir)),
                    "offload_dir": str(Path(args.offload_dir)) if args.offload_dir else None,
                    "push_to_hub": args.push_to_hub,
                    "hf_token_set": bool(os.environ.get("HF_TOKEN")),
                    "hf_transfer_enabled": hf_transfer_on,
                    "low_memory": {
                        "disk_stream": args.disk_stream,
                        "low_cpu_mem_usage": args.low_cpu_mem_usage,
                        "low_gpu_mem_usage": args.low_gpu_mem_usage,
                        "skip_unquantized_shards": args.skip_unquantized_shards,
                        "skip_shard_families": list(families),
                    },
                    "stats": vars(stats),
                    "model_card_bytes": len(card.encode("utf-8")),
                },
                indent=2,
            )
        )
        return 0
    return _run_quantization(args)


if __name__ == "__main__":
    raise SystemExit(main())
