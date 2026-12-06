#!/usr/bin/env python3
"""Reproducible Intel AutoRound quantization recipe for XeDeek checkpoints.

Produces 100% standard HuggingFace AutoRound (`auto_round:auto_gptq`, `sym=True`)
`.safetensors` checkpoints with zero custom format lock-in:

  - `w4a16`:
      - MoE models (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `Qwen3-30B-A3B`):
        routed MoE experts quantized to `W4A16` (`bits=4, group_size=128, sym=True`);
        dense GDN (`linear_attn`), QSA (`self_attn`), shared experts, routers,
        Hyper-Connections, PLE/Engram, MTP (`mtp.*`), Vision (`model.visual.*`),
        `embed_tokens`, and `lm_head` preserved in BF16 (`bits=16`).
      - Dense models (`Qwen3.8-27B`, `Qwen3.5-27B`, `Qwen3-14B/8B`):
        transformer linear projections quantized to `W4A16` (`bits=4, group_size=128, sym=True`);
        `embed_tokens`, `lm_head`, vision, MTP, norms, and sensitive GDN scalar projections
        preserved in BF16 (`bits=16`).
  - `w3gu-w4dn`:
      - Routed MoE (or dense MLP) `gate_proj` / `up_proj` / `gate_up_proj` quantized to
        `W3A16` (`bits=3, group_size=64, sym=True`); `down_proj` quantized to
        `W4A16` (`bits=4, group_size=128, sym=True`); critical dense layers preserved in BF16.
        Designed to fit all 10,240 experts of `Qwen4-35B-A3B` 100% resident in 16 GB VRAM.

Memory-safe Colab L4 defaults (22.5 GB VRAM / ~53 GB RAM / ~235 GB Disk):
  - Streams safetensors shards on demand via AutoRound (`AR_DISK_STREAM_MODEL=1`,
    `low_cpu_mem_usage=True`, `low_gpu_mem_usage=True`) rather than materializing
    ~110 GB BF16 weights into host CPU RAM.
  - Supports `--skip-unquantized-shards` to omit pure PLE/vision shards during GPU
    calibration and hardlink/copy them intact back into the exported HF repo while
    reconciling `model.safetensors.index.json`.
  - Automatically enables `HF_HUB_ENABLE_HF_TRANSFER=1` when `hf_transfer` is installed.

Pure helpers require only the Python standard library so they can be tested offline
without `torch`.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import inspect
import json
import os
import shutil
import struct
import subprocess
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
    "vision": (
        "visual.",
        ".visual",
        "vision_tower",
    ),
    "mtp": (
        "mtp.",
        ".mtp.",
    ),
}
DEFAULT_SKIP_SHARD_FAMILIES: tuple[str, ...] = ("ple", "vision")

_ALWAYS_BF16_SUBSTRINGS: tuple[str, ...] = (
    "embed_tokens",
    "lm_head",
    *_SKIPPABLE_FAMILY_TOKENS["vision"],
    *_SKIPPABLE_FAMILY_TOKENS["mtp"],
    *_SKIPPABLE_FAMILY_TOKENS["ple"],
    "hyper_connection",
    "shared_expert_gate",
    ".indexer.",
)

_MOE_DENSE_BF16_SUBSTRINGS: tuple[str, ...] = (
    "linear_attn",
    "self_attn",
    "mlp.shared_expert",
)

_DENSE_SENSITIVE_SUFFIXES: tuple[str, ...] = (
    ".linear_attn.in_proj_a",
    ".linear_attn.in_proj_b",
    ".linear_attn.conv1d",
    ".mlp.gate",
)

_GATE_UP_SUFFIXES: tuple[str, ...] = (
    ".gate_proj",
    ".up_proj",
    ".gate_up_proj",
    ".w1",
    ".w3",
    ".w13",
)

_DOWN_SUFFIXES: tuple[str, ...] = (
    ".down_proj",
    ".w2",
)

_DENSE_QUANT_SUFFIXES: tuple[str, ...] = (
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

_PRESERVED_AUX_FILES: tuple[str, ...] = (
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

_MOE_PROTECTED_REGEXES: tuple[str, ...] = (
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

_MOE_W3_GATE_UP_REGEXES: tuple[str, ...] = (
    r"^model\.(language_model\.)?layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|w1|w3)$",
    r"^model\.(language_model\.)?layers\.\d+\.mlp\.experts\.(gate_up_proj|w13)$",
)

_VALID_FP_DTYPES: frozenset[str] = frozenset(
    {"float", "fp", "bf16", "fp16", "bfloat16", "float16", "float32"}
)

_REQUIRED_RUNTIME_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "auto_round",
    "accelerate",
    "safetensors",
    "huggingface_hub",
)

_OPTIONAL_RUNTIME_PACKAGES: tuple[str, ...] = ("hf_transfer",)


@dataclass(frozen=True)
class QuantSummary:
    """Counts of module classifications for reporting and model cards."""

    is_moe: bool
    total_modules: int
    bf16_modules: int
    w4_modules: int
    w3_modules: int


@dataclass(frozen=True)
class ShardPartition:
    """Result of partitioning a `model.safetensors.index.json` weight map by skippable shards."""

    kept_weight_map: dict[str, str]
    skipped_weight_map: dict[str, str]
    kept_shards: tuple[str, ...]
    skipped_shards: tuple[str, ...]
    mixed_shards: tuple[str, ...]


def configure_hf_transfer(env: MutableMapping[str, str] | None = None) -> bool:
    """Enable `HF_HUB_ENABLE_HF_TRANSFER=1` by default when `hf_transfer` is installed."""
    target_env = os.environ if env is None else env
    existing = target_env.get("HF_HUB_ENABLE_HF_TRANSFER")
    if existing is not None:
        return existing.strip().lower() in ("1", "true", "yes", "on")
    if importlib.util.find_spec("hf_transfer") is not None:
        target_env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        return True
    return False


def _normalize_module_name(name: str) -> str:
    cleaned = name.strip()
    if cleaned.endswith(".weight"):
        return cleaned[: -len(".weight")]
    return cleaned


def _is_routed_expert_module(name: str) -> bool:
    return ".mlp.experts." in name or name.startswith("mlp.experts.")


def _is_always_bf16(name: str) -> bool:
    if name in ("embed_tokens", "lm_head") or name.endswith((".embed_tokens", ".lm_head")):
        return True
    if name.endswith(".mlp.gate"):
        return True
    if any(tok in name for tok in _ALWAYS_BF16_SUBSTRINGS):
        return True
    leaf = name.rsplit(".", maxsplit=1)[-1]
    return "norm" in leaf or leaf in ("A_log", "dt_bias")


def _has_any_suffix(name: str, suffixes: tuple[str, ...]) -> bool:
    return any(name.endswith(sfx) for sfx in suffixes)


def parse_skip_shard_families(raw: str) -> tuple[str, ...]:
    """Parse and validate a comma-separated list of skippable shard families."""
    items = tuple(dict.fromkeys(tok.strip().lower() for tok in raw.split(",") if tok.strip()))
    if not items:
        raise ValueError(
            f"Empty --skip-shard-families; choose from {sorted(_SKIPPABLE_FAMILY_TOKENS)}"
        )
    unknown = [tok for tok in items if tok not in _SKIPPABLE_FAMILY_TOKENS]
    if unknown:
        raise ValueError(
            f"Unknown skip shard families {unknown!r}; expected subset of "
            f"{sorted(_SKIPPABLE_FAMILY_TOKENS)}"
        )
    return items


def _tensor_matches_skip_families(tensor_name: str, families: Iterable[str]) -> bool:
    return any(
        tok in tensor_name for family in families for tok in _SKIPPABLE_FAMILY_TOKENS[family]
    )


def _validate_safe_shard_name(shard_name: str) -> str:
    """Validate that a safetensors shard filename is a single safe basename."""
    if not isinstance(shard_name, str) or not shard_name or shard_name in (".", ".."):
        raise ValueError(f"Invalid safetensors shard filename: {shard_name!r}")
    if "/" in shard_name or "\\" in shard_name or "\x00" in shard_name:
        raise ValueError(
            f"Unsafe safetensors shard filename (path separators forbidden): {shard_name!r}"
        )
    p = Path(shard_name)
    if p.is_absolute() or p.name != shard_name:
        raise ValueError(f"Unsafe safetensors shard filename (must be a basename): {shard_name!r}")
    return shard_name


def _resolve_contained_shard(root_dir: Path, shard_name: str) -> Path:
    """Resolve `shard_name` under `root_dir` and reject path traversal or symlink escapes."""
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
    """Partition `weight_map` into calibration shards vs purely-skippable auxiliary shards.

    A shard is skipped ONLY when every tensor residing in that shard belongs to
    `skip_families` (e.g., pure PLE/Engram or pure Vision shards). Mixed shards
    containing both core LLM tensors and auxiliary tensors are kept intact to avoid
    dropping active model weights.
    """
    families = tuple(skip_families)
    unknown = [f for f in families if f not in _SKIPPABLE_FAMILY_TOKENS]
    if unknown:
        raise ValueError(
            f"Unknown skip shard families {unknown!r}; expected subset of "
            f"{sorted(_SKIPPABLE_FAMILY_TOKENS)}"
        )

    shard_to_tensors: dict[str, list[str]] = {}
    for tensor_name, shard_name in sorted(weight_map.items()):
        safe_shard = _validate_safe_shard_name(shard_name)
        shard_to_tensors.setdefault(safe_shard, []).append(tensor_name)

    kept_shards: list[str] = []
    skipped_shards: list[str] = []
    mixed_shards: list[str] = []

    for shard_name, tensors in sorted(shard_to_tensors.items()):
        matches = [_tensor_matches_skip_families(t, families) for t in tensors]
        if all(matches):
            skipped_shards.append(shard_name)
        else:
            kept_shards.append(shard_name)
            if any(matches):
                mixed_shards.append(shard_name)

    skipped_set = set(skipped_shards)
    kept_weight_map = {k: v for k, v in sorted(weight_map.items()) if v not in skipped_set}
    skipped_weight_map = {k: v for k, v in sorted(weight_map.items()) if v in skipped_set}
    return ShardPartition(
        kept_weight_map=kept_weight_map,
        skipped_weight_map=skipped_weight_map,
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
    total = 0
    for key, meta in header.items():
        if key == "__metadata__" or not isinstance(meta, Mapping):
            continue
        offsets = meta.get("data_offsets")
        if isinstance(offsets, list) and len(offsets) == 2:
            total += max(0, int(offsets[1]) - int(offsets[0]))
    return total


def _is_quantizable_param_key(key: str) -> bool:
    if key.endswith(".weight"):
        return True
    # Qwen4 / MoE checkpoints store fused 3D routed expert weights as bare parameters
    # without a `.weight` suffix (e.g. `...mlp.experts.gate_up_proj`, `...mlp.experts.down_proj`).
    return _is_routed_expert_module(key) and _has_any_suffix(
        key, _GATE_UP_SUFFIXES + _DOWN_SUFFIXES
    )


def extract_module_names_from_checkpoint(src_dir: Path) -> list[str]:
    """Extract module names from safetensors metadata without loading weights into RAM."""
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


def stage_calibration_checkpoint(
    src_dir: Path,
    stage_dir: Path,
    partition: ShardPartition,
) -> Path:
    """Create a zero-copy symlinked calibration directory omitting skipped shards."""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    skipped_set = set(partition.skipped_shards)
    for entry in sorted(src_dir.iterdir()):
        name = entry.name
        if name == "model.safetensors.index.json" or name in skipped_set:
            continue
        os.symlink(entry.resolve(), stage_dir / name)

    src_idx_path = src_dir / "model.safetensors.index.json"
    metadata: dict[str, Any] = {}
    if src_idx_path.is_file():
        src_idx = json.loads(src_idx_path.read_text(encoding="utf-8"))
        raw_meta = src_idx.get("metadata")
        if isinstance(raw_meta, Mapping):
            metadata = dict(raw_meta)

    kept_bytes = sum(
        _safetensors_tensor_bytes(_resolve_contained_shard(src_dir, s))
        for s in partition.kept_shards
    )
    if kept_bytes > 0:
        metadata["total_size"] = kept_bytes

    staged_index = {
        "metadata": metadata,
        "weight_map": dict(sorted(partition.kept_weight_map.items())),
    }
    (stage_dir / "model.safetensors.index.json").write_text(
        json.dumps(staged_index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return stage_dir


def _link_or_copy_file(src: Path, dst: Path, *, link_if_possible: bool) -> str:
    if link_if_possible:
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def _resolve_collision_free_shard_name(out_dir: Path, orig_name: str) -> str:
    if not (out_dir / orig_name).exists():
        return orig_name
    stem = orig_name[: -len(".safetensors")] if orig_name.endswith(".safetensors") else orig_name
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
    """Restore untouched skipped BF16 shards into `out_dir` and reconcile the safetensors index.

    Handles both sharded (`model.safetensors.index.json`) and single-file
    (`model.safetensors`) AutoRound exports, resolves filename collisions safely,
    and verifies every indexed shard exists in `out_dir`.
    """
    if not skipped_weight_map:
        return {
            "restored_shards": [],
            "restored_tensors": 0,
            "overwritten_placeholders": 0,
            "total_tensors": 0,
        }

    idx_path = out_dir / "model.safetensors.index.json"
    single_path = out_dir / "model.safetensors"

    if idx_path.is_file():
        index_data = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = dict(index_data.get("weight_map", {}))
        metadata: dict[str, Any] = dict(index_data.get("metadata", {}))
    elif single_path.is_file():
        header = read_safetensors_header(single_path)
        weight_map = {k: "model.safetensors" for k in header if k != "__metadata__"}
        metadata = {}
    else:
        raise FileNotFoundError(
            f"Export directory {out_dir} contains neither model.safetensors.index.json nor model.safetensors"
        )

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
        method = _link_or_copy_file(src_shard, dst_shard, link_if_possible=link_if_possible)
        shard_remap[orig_shard] = target_shard
        restored_methods[target_shard] = method

    overwritten_placeholders = 0
    for tensor_name, orig_shard in sorted(skipped_weight_map.items()):
        if tensor_name in weight_map:
            overwritten_placeholders += 1
        weight_map[tensor_name] = shard_remap[orig_shard]

    referenced_shards = sorted(set(weight_map.values()))
    resolved_shards = {s: _resolve_contained_shard(out_dir, s) for s in referenced_shards}
    missing_shards = [s for s, p in resolved_shards.items() if not p.is_file()]
    if missing_shards:
        raise FileNotFoundError(
            f"Reconciled index references missing shard files in {out_dir}: {missing_shards}"
        )

    total_bytes = sum(_safetensors_tensor_bytes(p) for p in resolved_shards.values())
    if total_bytes > 0:
        metadata["total_size"] = total_bytes

    merged_index = {
        "metadata": metadata,
        "weight_map": dict(sorted(weight_map.items())),
    }
    idx_path.write_text(json.dumps(merged_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "restored_shards": sorted(shard_remap.values()),
        "restored_methods": restored_methods,
        "restored_tensors": len(skipped_weight_map),
        "overwritten_placeholders": overwritten_placeholders,
        "total_tensors": len(weight_map),
    }


def _read_linux_meminfo_bytes() -> tuple[int | None, int | None]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None, None
    total_kb: int | None = None
    avail_kb: int | None = None
    for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                total_kb = int(parts[1])
        elif line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                avail_kb = int(parts[1])
    total_b = total_kb * 1024 if total_kb is not None else None
    avail_b = avail_kb * 1024 if avail_kb is not None else None
    return total_b, avail_b


def _nearest_existing_path(path: Path) -> Path:
    cur = path.resolve()
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur


def _probe_nvidia_gpus() -> list[dict[str, Any]]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                total_mib = float(parts[1])
                free_mib = float(parts[2])
            except ValueError:
                continue
            gpus.append(
                {
                    "name": parts[0],
                    "vram_total_gib": round(total_mib / 1024.0, 2),
                    "vram_free_gib": round(free_mib / 1024.0, 2),
                }
            )
    return gpus


def check_autoround_qwen4_ngram_compat(
    *,
    apply_patch: bool = False,
    model_py_path: Path | None = None,
) -> tuple[bool | None, str]:
    """Check (and optionally idempotently patch) AutoRound's `NgramEmbedding` check for Qwen4.

    Upstream `auto_round/utils/model.py` checks `"NgramEmbedding" in type(m).__name__`,
    missing `Qwen4MoeTextNGramEmbedding` (capital `G`) and causing AutoRound to traverse
    the 128-shard 38.15 GiB PLE table.
    """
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
            f"case-sensitive NgramEmbedding bug detected in {target_path} "
            "(pass --auto-patch-autoround to apply the compatibility patch)",
        )

    try:
        target_path.write_text(
            src.replace(_AUTOROUND_NGRAM_BUG_OLD, _AUTOROUND_NGRAM_BUG_NEW, 1),
            encoding="utf-8",
        )
    except OSError as exc:
        return (
            False,
            f"cannot patch read-only {target_path}: {exc} "
            "(upgrade auto-round or run inside a writable virtualenv)",
        )
    return True, f"patched case-insensitive NGramEmbedding check in {target_path}"


def build_autoround_regex_rules(
    preset: PresetName,
    *,
    is_moe: bool,
) -> dict[str, dict[str, Any]]:
    """Build regex `layer_config` rules so unfused MoE/MTP experts match reliably in AutoRound 0.18+."""
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected one of {VALID_PRESETS}")
    if not is_moe:
        return {}

    rules: dict[str, dict[str, Any]] = {pat: dict(BF16_SPEC) for pat in _MOE_PROTECTED_REGEXES}
    if preset == "w3gu-w4dn":
        for pat in _MOE_W3_GATE_UP_REGEXES:
            rules[pat] = dict(W3A16_G64_SPEC)
    return rules


def _is_gate_up_name_or_regex(name: str) -> bool:
    if _has_any_suffix(name, _GATE_UP_SUFFIXES) or name in _MOE_W3_GATE_UP_REGEXES:
        return True
    # AutoRound >= 0.18.0 compresses layer_config keys into regexes with escaped dots and
    # trailing wildcards, e.g. `.*model\.language_model\.layers\.[0-1]\.mlp\.experts\.gate_up_proj.*`.
    normalized = name.rstrip("$")
    while normalized.endswith(".*"):
        normalized = normalized[:-2]
    normalized = normalized.replace(r"\.", ".")
    if _has_any_suffix(normalized, _GATE_UP_SUFFIXES):
        return True
    if "." in normalized:
        leaf = normalized.rsplit(".", maxsplit=1)[-1]
        if leaf.startswith("(") and leaf.endswith(")"):
            branches = [b.strip() for b in leaf[1:-1].split("|") if b.strip()]
            return bool(branches) and all(f".{b}" in _GATE_UP_SUFFIXES for b in branches)
    return False


def _probe_package_versions(names: Iterable[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for pkg in names:
        if importlib.util.find_spec(pkg) is None:
            versions[pkg] = None
            continue
        dist_name = pkg.replace("_", "-")
        try:
            versions[pkg] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = "installed"
    return versions


def probe_system_resources(
    output_dir: Path | None = None,
    offload_dir: Path | None = None,
    *,
    env: MutableMapping[str, str] | None = None,
) -> dict[str, Any]:
    """Inspect host RAM, disk, GPUs, and Python packages without importing `torch`."""
    target_env = os.environ if env is None else env
    hf_transfer_enabled = configure_hf_transfer(target_env)

    ram_total_b, ram_avail_b = _read_linux_meminfo_bytes()
    ram_total_gib = round(ram_total_b / (1024**3), 2) if ram_total_b is not None else None
    ram_avail_gib = round(ram_avail_b / (1024**3), 2) if ram_avail_b is not None else None

    out_probe = _nearest_existing_path(output_dir or Path("."))
    out_usage = shutil.disk_usage(out_probe)
    out_free_gib = round(out_usage.free / (1024**3), 2)

    offload_free_gib: float | None = None
    if offload_dir is not None:
        off_usage = shutil.disk_usage(_nearest_existing_path(offload_dir))
        offload_free_gib = round(off_usage.free / (1024**3), 2)

    gpus = _probe_nvidia_gpus()
    packages = _probe_package_versions((*_REQUIRED_RUNTIME_PACKAGES, *_OPTIONAL_RUNTIME_PACKAGES))
    missing_packages = [pkg for pkg in _REQUIRED_RUNTIME_PACKAGES if packages.get(pkg) is None]
    ngram_ok, ngram_note = check_autoround_qwen4_ngram_compat(apply_patch=False)

    warnings: list[str] = []
    disk_stream_recommended = ram_total_gib is None or ram_total_gib < 128.0
    low_gpu_mem_recommended = not gpus or min(g["vram_total_gib"] for g in gpus) < 40.0
    skip_shards_recommended = ram_total_gib is not None and ram_total_gib < 96.0

    if ngram_ok is False:
        warnings.append(f"AutoRound Qwen4 PLE compatibility: {ngram_note}")
    tf_ver = packages.get("transformers")
    if tf_ver is not None and tf_ver[0:1].isdigit() and int(tf_ver.split(".", 1)[0]) < 5:
        warnings.append(
            f"Installed transformers=={tf_ver} (< 5.0); Qwen4-35B-A3B (`qwen4_moe`) requires "
            "transformers >= 5.0 and auto-round >= 0.18.0."
        )
    if ram_total_gib is not None and ram_total_gib < 96.0:
        warnings.append(
            f"Host RAM is {ram_total_gib} GiB (< 96 GiB); keep --disk-stream "
            "(AR_DISK_STREAM_MODEL=1) and --low-cpu-mem-usage enabled. For ~106 GiB "
            "Qwen4-35B-A3B checkpoints with 38 GiB PLE tables, pass "
            "--skip-unquantized-shards if calibration hits RAM pressure."
        )
    if out_free_gib < 180.0:
        warnings.append(
            f"Free disk at {out_probe} is {out_free_gib} GiB (< 180 GiB recommended for "
            "downloading ~106 GiB BF16 source + exporting ~62 GiB quantized repo; delete each "
            "exported output directory after --push-to-hub before starting the next preset)."
        )
    if packages.get("hf_transfer") is None:
        warnings.append(
            "Optional package `hf_transfer` is not installed; install it (`pip install hf_transfer`) "
            "for much faster Colab downloads/uploads."
        )

    return {
        "ram_total_gib": ram_total_gib,
        "ram_available_gib": ram_avail_gib,
        "output_disk_path": str(out_probe),
        "output_disk_free_gib": out_free_gib,
        "offload_disk_free_gib": offload_free_gib,
        "gpus": gpus,
        "packages": packages,
        "missing_packages": missing_packages,
        "autoround_qwen4_ngram_ok": ngram_ok,
        "autoround_qwen4_ngram_note": ngram_note,
        "hf_transfer_enabled": hf_transfer_enabled,
        "hf_token_set": bool(target_env.get("HF_TOKEN")),
        "recommendations": {
            "disk_stream": disk_stream_recommended,
            "low_cpu_mem_usage": True,
            "low_gpu_mem_usage": low_gpu_mem_recommended,
            "skip_unquantized_shards_if_oom": skip_shards_recommended,
        },
        "warnings": warnings,
        "ready": len(missing_packages) == 0 and out_free_gib >= 5.0,
    }


def build_layer_config(
    module_names: Iterable[str],
    preset: PresetName,
) -> dict[str, dict[str, Any]]:
    """Classify every model module into AutoRound `layer_config` entries for `preset`.

    Auto-detects MoE vs dense architectures from `.mlp.experts.` presence:
      - On MoE models (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `Qwen3-30B-A3B`):
        ONLY routed expert projections (`.mlp.experts.*`) are quantized (`w4a16` -> all W4A16-G128;
        `w3gu-w4dn` -> gate/up W3A16-G64 + down W4A16-G128). Dense GDN/QSA/shared/router/HC/PLE/
        MTP/Vision/`embed_tokens`/`lm_head` are strictly protected at BF16 (`bits=16`).
      - On dense models (`Qwen3.8-27B`, `Qwen3.5-27B`, `Qwen3-14B/8B`):
        transformer linear projections are quantized (`w4a16` -> all W4A16-G128; `w3gu-w4dn` ->
        MLP gate/up W3A16-G64 + MLP down & attention W4A16-G128) while embeddings, `lm_head`,
        MTP, vision, norms, and GDN `in_proj_a`/`in_proj_b`/`conv1d` remain BF16.
    """
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected one of {VALID_PRESETS}")

    normalized = sorted({_normalize_module_name(m) for m in module_names if m and m.strip()})
    is_moe = any(_is_routed_expert_module(m) for m in normalized)
    layer_cfg: dict[str, dict[str, Any]] = {}

    for name in normalized:
        if _is_always_bf16(name):
            layer_cfg[name] = dict(BF16_SPEC)
            continue

        if is_moe:
            if _is_routed_expert_module(name):
                if preset == "w3gu-w4dn" and _has_any_suffix(name, _GATE_UP_SUFFIXES):
                    layer_cfg[name] = dict(W3A16_G64_SPEC)
                elif _has_any_suffix(name, _GATE_UP_SUFFIXES + _DOWN_SUFFIXES):
                    layer_cfg[name] = dict(W4A16_G128_SPEC)
                else:
                    layer_cfg[name] = dict(BF16_SPEC)
            elif any(tok in name for tok in _MOE_DENSE_BF16_SUBSTRINGS):
                layer_cfg[name] = dict(BF16_SPEC)
            else:
                layer_cfg[name] = dict(BF16_SPEC)
        else:
            if _has_any_suffix(name, _DENSE_SENSITIVE_SUFFIXES):
                layer_cfg[name] = dict(BF16_SPEC)
            elif _has_any_suffix(name, _DENSE_QUANT_SUFFIXES):
                if preset == "w3gu-w4dn" and _has_any_suffix(name, _GATE_UP_SUFFIXES):
                    layer_cfg[name] = dict(W3A16_G64_SPEC)
                else:
                    layer_cfg[name] = dict(W4A16_G128_SPEC)
            else:
                layer_cfg[name] = dict(BF16_SPEC)

    return layer_cfg


def summarize_layer_config(layer_cfg: Mapping[str, Mapping[str, Any]]) -> QuantSummary:
    """Count BF16, W4A16-G128, and W3A16-G64 modules in a built `layer_config`."""
    is_moe = any(_is_routed_expert_module(name) for name in layer_cfg)
    bf16 = sum(1 for spec in layer_cfg.values() if int(spec.get("bits", 16)) >= 16)
    w4 = sum(1 for spec in layer_cfg.values() if int(spec.get("bits", 16)) == 4)
    w3 = sum(1 for spec in layer_cfg.values() if int(spec.get("bits", 16)) == 3)
    return QuantSummary(
        is_moe=is_moe,
        total_modules=len(layer_cfg),
        bf16_modules=bf16,
        w4_modules=w4,
        w3_modules=w3,
    )


def validate_output_config(config_dict: Mapping[str, Any], preset: PresetName) -> list[str]:
    """Validate exported HuggingFace `config.json` before publishing.

    Returns a list of error strings (`[]` indicates a valid XeDeek-compatible checkpoint).
    """
    if preset not in VALID_PRESETS:
        return [f"Unsupported preset {preset!r}; expected one of {VALID_PRESETS}"]

    errors: list[str] = []
    text_cfg = config_dict.get("text_config")
    tcfg = text_cfg if isinstance(text_cfg, Mapping) else config_dict

    qc = config_dict.get("quantization_config")
    if qc is None and isinstance(text_cfg, Mapping):
        qc = text_cfg.get("quantization_config")
    if not isinstance(qc, Mapping):
        return ["Missing `quantization_config` object in exported config.json"]

    method = str(qc.get("quant_method", ""))
    if method not in ("auto-round", "gptq"):
        errors.append(
            f"Unexpected quant_method={method!r}; expected 'auto-round' (or symmetric 'gptq')"
        )

    top_bits = qc.get("bits")
    if top_bits != 4:
        errors.append(f"Top-level bits={top_bits!r}; expected 4 (base W4A16_G128 scheme)")

    top_gs = qc.get("group_size")
    if top_gs != 128:
        errors.append(f"Top-level group_size={top_gs!r}; expected 128")

    top_sym = qc.get("sym")
    if top_sym is not True:
        errors.append(f"Top-level sym={top_sym!r}; XeDeek requires symmetric quantization sym=True")

    packing = qc.get("packing_format")
    if packing is not None and str(packing) not in ("auto_round:auto_gptq", "auto_gptq"):
        errors.append(
            f"Unsupported packing_format={packing!r}; expected 'auto_round:auto_gptq' or 'auto_gptq'"
        )

    scale_dtype = qc.get("scale_dtype")
    if scale_dtype is not None and str(scale_dtype) not in ("torch.float16", "float16", "fp16"):
        errors.append(f"Unsupported scale_dtype={scale_dtype!r}; expected FP16 ('torch.float16')")

    extra = qc.get("extra_config")
    extra_map: Mapping[str, Any] = extra if isinstance(extra, Mapping) else {}
    num_experts = int(tcfg.get("num_experts", 0) or 0)
    has_w3_entries = False
    protected_dense_seen = False

    for mod_name, raw_spec in extra_map.items():
        if not isinstance(raw_spec, Mapping):
            errors.append(f"extra_config[{mod_name!r}] is not an object")
            continue
        bits = raw_spec.get("bits", top_bits)
        gs = raw_spec.get("group_size", top_gs)
        sym = raw_spec.get("sym", top_sym)
        dtype = raw_spec.get("data_type")

        if isinstance(bits, int) and bits >= 16:
            if dtype is not None and str(dtype).lower() not in _VALID_FP_DTYPES:
                errors.append(
                    f"extra_config[{mod_name!r}] has bits={bits} with unexpected data_type={dtype!r}"
                )
            if any(tok in mod_name for tok in _MOE_DENSE_BF16_SUBSTRINGS):
                protected_dense_seen = True
            continue

        if _is_always_bf16(mod_name):
            errors.append(
                f"Protected critical module {mod_name!r} was quantized to bits={bits!r} (must stay BF16)"
            )
            continue

        if num_experts > 0 and any(tok in mod_name for tok in _MOE_DENSE_BF16_SUBSTRINGS):
            errors.append(
                f"MoE dense/shared module {mod_name!r} was quantized to bits={bits!r} (must stay BF16)"
            )
            continue

        if sym is not True:
            errors.append(f"Module {mod_name!r} has sym={sym!r}; symmetric sym=True is required")

        if bits == 4:
            if gs != 128:
                errors.append(f"4-bit module {mod_name!r} has group_size={gs!r}; expected 128")
        elif bits == 3:
            has_w3_entries = True
            if preset != "w3gu-w4dn":
                errors.append(f"Unexpected 3-bit module {mod_name!r} under preset='w4a16'")
            if gs != 64:
                errors.append(f"3-bit module {mod_name!r} has group_size={gs!r}; expected 64")
            if not _is_gate_up_name_or_regex(mod_name):
                errors.append(
                    f"3-bit module {mod_name!r} is not a gate/up projection (down_proj must stay 4-bit)"
                )
        else:
            errors.append(f"Unsupported bits={bits!r} for module {mod_name!r}")

    if preset == "w3gu-w4dn" and not has_w3_entries:
        errors.append(
            "Preset 'w3gu-w4dn' requires bits=3, group_size=64 gate/up entries in extra_config"
        )

    if num_experts > 0 and not protected_dense_seen:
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
    """Generate a HuggingFace `README.md` model card with YAML frontmatter and XeDeek usage."""
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected one of {VALID_PRESETS}")

    resolved_license = (
        license_id or str(args.get("license") or "apache-2.0")
    ).strip() or "apache-2.0"
    license_display = "Apache-2.0" if resolved_license.lower() == "apache-2.0" else resolved_license

    is_mixed = preset == "w3gu-w4dn"
    scheme_label = (
        "Mixed W3A16-G64 (gate/up) + W4A16-G128 (down) + BF16 dense"
        if is_mixed
        else "W4A16-G128 (symmetric) + BF16 dense"
    )
    tags = [
        "auto-round",
        "quantized",
        "w4a16",
        "symmetric",
        "xedeek",
        "intel-arc",
    ]
    if is_mixed:
        tags.append("w3a16-g64")
        tags.append("mixed-precision")

    tags_yaml = "\n".join(f"  - {t}" for t in tags)
    base_tag = (
        "qwen4-35b-a3b" if "qwen4" in source_repo.lower() else source_repo.split("/")[-1].lower()
    )
    iters = int(args.get("iters", 200))
    nsamples = int(args.get("nsamples", 128))
    seqlen = int(args.get("seqlen", 2048))
    batch_size = int(args.get("batch_size", 1))
    interop_note = (
        "Compatible with **XeDeek** (lossless bit-repack into `W3GuW4Dn` fitting all 10,240 experts "
        "in 16 GB Arc A770 VRAM) and standard Intel AutoRound (`auto_round:auto_gptq`) loaders."
        if is_mixed
        else "100% standard `auto_round:auto_gptq` symmetric `W4A16` (`g=128`) checkpoint—compatible "
        "with **XeDeek**, **vLLM**, **SGLang**, and **HuggingFace Transformers**."
    )

    return f"""---
base_model: {source_repo}
license: {resolved_license}
library_name: transformers
tags:
{tags_yaml}
---

# {source_repo.split("/")[-1]} — Intel AutoRound (`{preset}`)

Standard HuggingFace **Intel AutoRound** (`auto_round:auto_gptq`, symmetric) quantization of
[`{source_repo}`](https://huggingface.co/{source_repo}) (revision `{source_revision}`).

{interop_note}

## Quantization Recipe

| Parameter | Value |
|---|---|
| **Upstream Model** | [`{source_repo}`](https://huggingface.co/{source_repo}) (`{source_revision}`) |
| **Preset** | `{preset}` — {scheme_label} |
| **Packing Format** | `auto_round:auto_gptq` (`sym=True`, `scale_dtype=torch.float16`) |
| **SignSGD Tuning** | `iters={iters}`, `nsamples={nsamples}`, `seqlen={seqlen}`, `batch_size={batch_size}` |
| **Architecture Mode** | `{"MoE (routed experts quantized, dense BF16)" if quant_stats.is_moe else "Dense"}` |
| **Modules Classified** | `{quant_stats.total_modules}` total (`{quant_stats.w4_modules}` W4A16-G128, `{quant_stats.w3_modules}` W3A16-G64, `{quant_stats.bf16_modules}` BF16 protected) |

### Protected BF16 Modules
All critical layers remain unquantized (`bits=16`, BF16) to preserve reasoning, coding, and
multimodal accuracy: `embed_tokens`, `lm_head`, Vision tower (`model.visual.*`), native MTP
(`mtp.*`), Hyper-Connections, PLE/Engram, MoE routers, and (on MoE models) dense `linear_attn`
(GDN), `self_attn` (QSA), and `mlp.shared_expert`.

## Running with XeDeek

Pull and serve this standard HuggingFace Safetensors repository directly with **XeDeek**
(zero format conversion — symmetric AutoRound weights are bit-repacked losslessly on load):

```bash
xedeek pull <your-org>/<this-repo> --name {base_tag}
xedeek daemon start
xedeek use {base_tag}
```

## License & Attribution

Quantized weights derived from [`{source_repo}`](https://huggingface.co/{source_repo}), licensed
under the upstream **{license_display}** license. Generated with XeDeek's reproducible
`tools/quantize_autoround.py` recipe.
"""


def _collect_block_name_to_quantize(module_names: Iterable[str]) -> str | None:
    names = list(module_names)
    if any(n.startswith("model.language_model.layers.") for n in names):
        return "model.language_model.layers"
    if any(n.startswith("model.layers.") for n in names):
        return "model.layers"
    return None


def _has_safetensors_weights(directory: Path) -> bool:
    if (directory / "model.safetensors.index.json").is_file():
        return True
    return any(directory.glob("*.safetensors"))


def resolve_exported_checkpoint_dir(output_dir: Path) -> Path:
    """Locate the directory containing `config.json` + `.safetensors` after `quantize_and_save`.

    AutoRound >= 0.18.0 may write into a nested child directory such as
    `<output_dir>/<model_name>-w4g128/` instead of directly into `<output_dir>/`.
    """
    if (output_dir / "config.json").is_file():
        return output_dir

    candidates = [
        child
        for child in sorted(output_dir.iterdir())
        if child.is_dir()
        and not child.name.startswith(".")
        and (child / "config.json").is_file()
        and _has_safetensors_weights(child)
    ]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        names = ", ".join(c.name for c in candidates)
        raise RuntimeError(f"Ambiguous exported checkpoint directories under {output_dir}: {names}")
    raise FileNotFoundError(
        f"No exported checkpoint (config.json + .safetensors) found in {output_dir} or its direct subdirectories"
    )


def _copy_preserved_assets(src_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    if not src_dir.is_dir():
        return copied
    for fname in _PRESERVED_AUX_FILES:
        src = src_dir / fname
        dst = dst_dir / fname
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)
            copied.append(fname)
    return copied


def _filter_supported_kwargs(callable_obj: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(callable_obj)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _is_multimodal_checkpoint(src_dir: Path) -> bool:
    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        return False
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("model_type") in ("qwen4_moe", "qwen3_5_moe", "qwen3_vl_moe"):
        return True
    archs = cfg.get("architectures") or []
    return any(isinstance(a, str) and a.endswith("ForConditionalGeneration") for a in archs)


def _load_transformers_model(src_dir: Path, load_kwargs: Mapping[str, Any]) -> Any:
    import transformers

    if _is_multimodal_checkpoint(src_dir):
        for cls_name in (
            "AutoModelForImageTextToText",
            "AutoModelForMultimodalLM",
            "AutoModelForCausalLM",
        ):
            cls = getattr(transformers, cls_name, None)
            if cls is not None:
                return cls.from_pretrained(str(src_dir), **load_kwargs)
    return transformers.AutoModelForCausalLM.from_pretrained(str(src_dir), **load_kwargs)


def _build_autoround_kwargs(
    *,
    args: argparse.Namespace,
    layer_cfg: Mapping[str, Mapping[str, Any]],
    block_name: str | None,
    scale_dtype: Any,
    offload_dir: Path | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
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
        "scale_dtype": scale_dtype,
        "layer_config": dict(layer_cfg),
        "trust_remote_code": bool(args.trust_remote_code),
    }
    if block_name is not None:
        kwargs["block_name_to_quantize"] = block_name
    if args.device_map is not None:
        kwargs["device_map"] = args.device_map
    if offload_dir is not None:
        kwargs["offload_folder"] = str(offload_dir)
    return kwargs


def _run_quantization(args: argparse.Namespace) -> int:
    token = os.environ.get("HF_TOKEN") or None
    if args.push_to_hub and not token:
        print("ERROR: --push-to-hub requires HF_TOKEN in environment", file=sys.stderr)
        return 2

    hf_transfer_on = configure_hf_transfer()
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

    print(
        f"[autoround] Runtime flags: disk_stream={args.disk_stream} "
        f"(AR_DISK_STREAM_MODEL={os.environ.get('AR_DISK_STREAM_MODEL', '0')}), "
        f"low_cpu_mem_usage={args.low_cpu_mem_usage}, low_gpu_mem_usage={args.low_gpu_mem_usage}, "
        f"hf_transfer={hf_transfer_on}",
        flush=True,
    )

    if model_path.is_dir():
        local_src = model_path.resolve()
        source_repo = args.source_repo or model_path.name
    else:
        source_repo = args.source_repo or args.model
        info = HfApi(token=token).model_info(args.model, revision=args.revision)
        source_revision = getattr(info, "sha", None) or args.revision
        local_src = Path(
            snapshot_download(
                repo_id=args.model,
                revision=source_revision,
                token=token,
            )
        )

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    offload_dir = Path(args.offload_dir).resolve() if args.offload_dir else None
    if offload_dir is not None:
        offload_dir.mkdir(parents=True, exist_ok=True)

    # Optionally omit pure PLE/vision shards during calibration so 40 GB auxiliary tables
    # never pressure host RAM, then restore them verbatim into `out_dir` afterwards.
    quant_src = local_src
    stage_dir: Path | None = None
    skipped_weight_map: dict[str, str] = {}
    idx_path = local_src / "model.safetensors.index.json"
    if args.skip_unquantized_shards and idx_path.is_file():
        families = parse_skip_shard_families(args.skip_shard_families)
        raw_wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        partition = partition_safetensors_shards(raw_wm, skip_families=families)
        if partition.skipped_shards:
            stage_root = offload_dir if offload_dir is not None else out_dir
            stage_dir = stage_root / ".autoround_calibration_stage"
            quant_src = stage_calibration_checkpoint(local_src, stage_dir, partition)
            skipped_weight_map = partition.skipped_weight_map
            print(
                f"[autoround] Staged calibration checkpoint at {quant_src}: "
                f"kept={len(partition.kept_shards)} shards, skipped={len(partition.skipped_shards)} "
                f"pure ({','.join(families)}) shards, mixed_kept={len(partition.mixed_shards)}",
                flush=True,
            )
        else:
            print(
                f"[autoround] --skip-unquantized-shards enabled, but no pure ({','.join(families)}) "
                f"shards found (mixed_kept={len(partition.mixed_shards)}); calibrating full source.",
                flush=True,
            )

    try:
        print(
            f"[autoround] Preparing {source_repo} ({source_revision}) from {quant_src} ...",
            flush=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(local_src), trust_remote_code=args.trust_remote_code
        )
        discovered_modules = extract_module_names_from_checkpoint(quant_src)

        model_arg: Any = str(quant_src)
        loaded_model: Any = None
        if not args.disk_stream or not discovered_modules:
            load_kwargs: dict[str, Any] = {
                "torch_dtype": torch.bfloat16,
                "low_cpu_mem_usage": True,
                "trust_remote_code": args.trust_remote_code,
            }
            if offload_dir is not None:
                load_kwargs["device_map"] = args.device_map or "auto"
                load_kwargs["offload_folder"] = str(offload_dir)
            else:
                load_kwargs["device_map"] = args.device_map or (
                    "cpu" if args.low_gpu_mem_usage else "auto"
                )
            loaded_model = _load_transformers_model(quant_src, load_kwargs)
            discovered_modules = [
                name
                for name, mod in loaded_model.named_modules()
                if isinstance(mod, torch.nn.Linear)
            ]
            model_arg = loaded_model

        layer_cfg = build_layer_config(discovered_modules, args.preset)
        stats = summarize_layer_config(layer_cfg)
        # Merge AutoRound regex rules so fused 3D MoE experts unfused at runtime (and MTP experts)
        # always receive exact BF16 protection and w3gu-w4dn gate/up bit-widths.
        effective_layer_cfg = {
            **build_autoround_regex_rules(args.preset, is_moe=stats.is_moe),
            **layer_cfg,
        }
        print(
            f"[autoround] Classified {stats.total_modules} modules "
            f"(moe={stats.is_moe}, w4={stats.w4_modules}, w3={stats.w3_modules}, bf16={stats.bf16_modules}, "
            f"regex_rules={len(effective_layer_cfg) - len(layer_cfg)})",
            flush=True,
        )

        block_name = _collect_block_name_to_quantize(discovered_modules)
        raw_ar_kwargs = _build_autoround_kwargs(
            args=args,
            layer_cfg=effective_layer_cfg,
            block_name=block_name,
            scale_dtype=torch.float16,
            offload_dir=offload_dir,
        )
        ar_kwargs = _filter_supported_kwargs(AutoRound.__init__, raw_ar_kwargs)

        try:
            autoround = AutoRound(model_arg, tokenizer, **ar_kwargs)
        except TypeError:
            if isinstance(model_arg, str):
                print(
                    "[autoround] Installed AutoRound rejected model path string; falling back to "
                    "low_cpu_mem_usage transformers loading...",
                    flush=True,
                )
                fallback_kwargs: dict[str, Any] = {
                    "torch_dtype": torch.bfloat16,
                    "low_cpu_mem_usage": True,
                    "device_map": args.device_map or ("auto" if offload_dir is not None else "cpu"),
                    "trust_remote_code": args.trust_remote_code,
                }
                if offload_dir is not None:
                    fallback_kwargs["offload_folder"] = str(offload_dir)
                loaded_model = _load_transformers_model(quant_src, fallback_kwargs)
                autoround = AutoRound(loaded_model, tokenizer, **ar_kwargs)
            else:
                raise

        autoround.quantize_and_save(output_dir=str(out_dir), format="auto_round:auto_gptq")
        export_dir = resolve_exported_checkpoint_dir(out_dir)
        if export_dir != out_dir:
            print(f"[autoround] Resolved nested export directory -> {export_dir}", flush=True)
        tokenizer.save_pretrained(str(export_dir))
        copied = _copy_preserved_assets(local_src, export_dir)
        if copied:
            print(f"[autoround] Preserved auxiliary files: {', '.join(copied)}", flush=True)

        if skipped_weight_map:
            merged = merge_skipped_shards(
                local_src,
                export_dir,
                skipped_weight_map,
                link_if_possible=True,
            )
            print(
                f"[autoround] Restored {len(merged['restored_shards'])} untouched shards "
                f"({merged['restored_tensors']} tensors) into {export_dir}/model.safetensors.index.json",
                flush=True,
            )
    finally:
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    exported_cfg_path = export_dir / "config.json"
    exported_cfg = json.loads(exported_cfg_path.read_text(encoding="utf-8"))
    errors = validate_output_config(exported_cfg, args.preset)
    if errors:
        print("ERROR: Post-quantization config validation failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    card = render_model_card(
        source_repo=source_repo,
        source_revision=source_revision,
        preset=args.preset,
        args=vars(args),
        quant_stats=stats,
    )
    (export_dir / "README.md").write_text(card, encoding="utf-8")
    print(f"[autoround] Verified export & wrote model card -> {export_dir}", flush=True)

    if args.push_to_hub:
        if not token:
            print("ERROR: --push-to-hub requires HF_TOKEN in environment", file=sys.stderr)
            return 2
        api = HfApi(token=token)
        api.create_repo(repo_id=args.push_to_hub, exist_ok=True, private=args.private)
        api.upload_folder(
            folder_path=str(export_dir),
            repo_id=args.push_to_hub,
            commit_message=f"Add Intel AutoRound {args.preset} symmetric checkpoint",
        )
        print(
            f"[autoround] Uploaded verified checkpoint -> https://huggingface.co/{args.push_to_hub}"
        )

    return 0


def _sample_dry_run_modules(model_spec: str) -> list[str]:
    local = Path(model_spec)
    if local.is_dir():
        extracted = extract_module_names_from_checkpoint(local)
        if extracted:
            return extracted
    # Compact representative Qwen4-35B-A3B module skeleton when inspecting offline without weights.
    return [
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.up_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.down_proj.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.3.self_attn.o_proj.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Reproducible Intel AutoRound symmetric quantization recipe for XeDeek"
    )
    ap.add_argument(
        "--model",
        default=None,
        help="HuggingFace repo ID (e.g. Qwen/Qwen4-35B-A3B) or local checkpoint directory",
    )
    ap.add_argument(
        "--preset",
        choices=VALID_PRESETS,
        default="w4a16",
        help="Quantization preset: w4a16 (W4A16-G128) or w3gu-w4dn (W3A16-G64 gate/up + W4A16-G128 down)",
    )
    ap.add_argument(
        "--output-dir",
        default=None,
        help="Destination directory for exported HuggingFace AutoRound safetensors checkpoint",
    )
    ap.add_argument(
        "--push-to-hub",
        default=None,
        help="Optional target HuggingFace repo ID to upload after validation (uses HF_TOKEN env var)",
    )
    ap.add_argument("--private", action="store_true", help="Create target HF repo as private")
    ap.add_argument("--revision", default="main", help="Source HuggingFace git revision")
    ap.add_argument(
        "--source-repo",
        default=None,
        help="Override upstream repo ID recorded in model card when --model is a local path",
    )
    ap.add_argument(
        "--license",
        default="apache-2.0",
        help="Upstream license identifier recorded in generated model card (default: apache-2.0)",
    )
    ap.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow executing custom model/tokenizer Python code from the HuggingFace repo (default: disabled)",
    )
    ap.add_argument("--iters", type=int, default=200, help="AutoRound SignSGD iterations per block")
    ap.add_argument("--nsamples", type=int, default=128, help="Calibration sample count")
    ap.add_argument("--seqlen", type=int, default=2048, help="Calibration sequence length")
    ap.add_argument("--batch-size", type=int, default=1, help="Calibration batch size")
    ap.add_argument(
        "--gradient-accumulate-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps (e.g. --batch-size 2 --gradient-accumulate-steps 4 on L4)",
    )
    ap.add_argument(
        "--auto-patch-autoround",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in: idempotently patch AutoRound's case-sensitive NgramEmbedding check for Qwen4 PLE (default: disabled)",
    )
    ap.add_argument(
        "--low-gpu-mem-usage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Offload inactive blocks/activations off GPU VRAM during tuning (default: enabled for 16-24 GB GPUs)",
    )
    ap.add_argument(
        "--low-cpu-mem-usage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable AutoRound immediate-pack/immediate-save low-RAM mode (default: enabled)",
    )
    ap.add_argument(
        "--disk-stream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stream safetensors shards on demand via AR_DISK_STREAM_MODEL=1 without loading full checkpoint into RAM (default: enabled)",
    )
    ap.add_argument(
        "--offload-dir",
        default=None,
        help="Optional disk offload / calibration staging directory for RAM-constrained hosts (e.g. Colab L4)",
    )
    ap.add_argument(
        "--device-map",
        default=None,
        help="Optional explicit device_map passed to AutoRound (e.g. 'cuda:0', 'auto', 'xpu:0')",
    )
    ap.add_argument(
        "--skip-unquantized-shards",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Omit purely PLE/vision shards during GPU calibration and restore them verbatim into the exported repo",
    )
    ap.add_argument(
        "--skip-shard-families",
        default=",".join(DEFAULT_SKIP_SHARD_FAMILIES),
        help="Comma-separated unquantized families eligible for --skip-unquantized-shards (default: ple,vision)",
    )
    ap.add_argument(
        "--verify-env",
        action="store_true",
        help="Preflight check RAM, VRAM, disk space, and installed packages; exits non-zero if runtime prerequisites are missing",
    )
    ap.add_argument(
        "--check-memory",
        action="store_true",
        help="Print host RAM, VRAM, disk space, and low-memory recommendations without importing torch",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments, preview layer classification and model card without importing torch",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if (
        args.iters <= 0
        or args.nsamples <= 0
        or args.seqlen <= 0
        or args.batch_size <= 0
        or args.gradient_accumulate_steps <= 0
    ):
        ap.error(
            "--iters, --nsamples, --seqlen, --batch-size, and --gradient-accumulate-steps "
            "must be positive integers"
        )

    try:
        parse_skip_shard_families(args.skip_shard_families)
    except ValueError as exc:
        ap.error(str(exc))

    if args.verify_env or args.check_memory:
        report = probe_system_resources(
            output_dir=Path(args.output_dir) if args.output_dir else None,
            offload_dir=Path(args.offload_dir) if args.offload_dir else None,
        )
        print(json.dumps(report, indent=2))
        if args.verify_env and not report["ready"]:
            return 1
        return 0

    if not args.model or not args.output_dir:
        ap.error(
            "--model and --output-dir are required unless --verify-env or --check-memory is set"
        )

    if args.dry_run:
        hf_transfer_enabled = configure_hf_transfer()
        sample_mods = _sample_dry_run_modules(args.model)
        layer_cfg = build_layer_config(sample_mods, args.preset)
        stats = summarize_layer_config(layer_cfg)
        source_repo = args.source_repo or args.model
        card = render_model_card(source_repo, args.revision, args.preset, vars(args), stats)
        summary = {
            "dry_run": True,
            "model": args.model,
            "preset": args.preset,
            "output_dir": str(Path(args.output_dir)),
            "offload_dir": str(Path(args.offload_dir)) if args.offload_dir else None,
            "push_to_hub": args.push_to_hub,
            "hf_token_set": bool(os.environ.get("HF_TOKEN")),
            "hf_transfer_enabled": hf_transfer_enabled,
            "low_memory": {
                "disk_stream": args.disk_stream,
                "low_cpu_mem_usage": args.low_cpu_mem_usage,
                "low_gpu_mem_usage": args.low_gpu_mem_usage,
                "skip_unquantized_shards": args.skip_unquantized_shards,
                "skip_shard_families": list(parse_skip_shard_families(args.skip_shard_families)),
            },
            "stats": {
                "is_moe": stats.is_moe,
                "total_modules": stats.total_modules,
                "bf16_modules": stats.bf16_modules,
                "w4_modules": stats.w4_modules,
                "w3_modules": stats.w3_modules,
            },
            "model_card_bytes": len(card.encode("utf-8")),
        }
        print(json.dumps(summary, indent=2))
        return 0

    return _run_quantization(args)


if __name__ == "__main__":
    raise SystemExit(main())
