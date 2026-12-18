#!/usr/bin/env python3
"""Reproducible Intel AutoRound symmetric quantization recipe for XeDeek checkpoints."""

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
_MOE_DENSE_BF16 = ("linear_attn", "self_attn", "mlp.shared_expert")
_ALWAYS_BF16 = (
    "embed_tokens",
    "lm_head",
    "hyper_connection",
    "shared_expert_gate",
    ".indexer.",
    *(t for f in ("vision", "mtp", "ple") for t in _SKIPPABLE_FAMILY_TOKENS[f]),
)
_DENSE_SENSITIVE_SFX = (
    ".linear_attn.in_proj_a",
    ".linear_attn.in_proj_b",
    ".linear_attn.conv1d",
    ".mlp.gate",
)
_GATE_UP_SFX = (".gate_proj", ".up_proj", ".gate_up_proj", ".w1", ".w3", ".w13")
_DOWN_SFX = (".down_proj", ".w2")
_DENSE_QUANT_SFX = (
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
_MOE_PROTECTED_STEMS = (
    "embed_tokens",
    "lm_head",
    "hyper_connection",
    "indexer",
    "linear_attn",
    "self_attn",
    "shared_expert",
    "mtp",
    "ple",
    "visual",
)
_MOE_PROTECTED_REGEXES = (*(f".*{t}.*" for t in _MOE_PROTECTED_STEMS), r".*\.mlp\.gate$")
_MOE_W3_GATE_UP_REGEXES = (
    r"^model\.(language_model\.)?layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|w1|w3)$",
    r"^model\.(language_model\.)?layers\.\d+\.mlp\.experts\.(gate_up_proj|w13)$",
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


def _is_routed_expert(name: str) -> bool:
    return ".mlp.experts." in name or name.startswith("mlp.experts.")


def _is_always_bf16(name: str) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    return (
        name in ("embed_tokens", "lm_head")
        or name.endswith((".embed_tokens", ".lm_head", ".mlp.gate"))
        or any(t in name for t in _ALWAYS_BF16)
        or "norm" in leaf
        or leaf in ("A_log", "dt_bias")
    )


def parse_skip_shard_families(raw: str) -> tuple[str, ...]:
    items = tuple(dict.fromkeys(t.strip().lower() for t in raw.split(",") if t.strip()))
    valid = sorted(_SKIPPABLE_FAMILY_TOKENS)
    if not items:
        raise ValueError(f"Empty --skip-shard-families; choose from {valid}")
    if bad := [t for t in items if t not in _SKIPPABLE_FAMILY_TOKENS]:
        raise ValueError(f"Unknown skip shard families {bad!r}; expected subset of {valid}")
    return items


def _safe_shard(name: str) -> str:
    if not isinstance(name, str) or not name or name in (".", ".."):
        raise ValueError(f"Invalid safetensors shard filename: {name!r}")
    if any(c in name for c in ("/", "\\", "\x00")):
        raise ValueError(f"Unsafe safetensors shard filename (path separators forbidden): {name!r}")
    if Path(name).is_absolute() or Path(name).name != name:
        raise ValueError(f"Unsafe safetensors shard filename (must be a basename): {name!r}")
    return name


def _contained_shard(root_dir: Path, shard_name: str) -> Path:
    safe, root = _safe_shard(shard_name), root_dir.resolve()
    cand = (root / safe).resolve()
    if not cand.is_relative_to(root):
        raise ValueError(f"Safetensors shard {safe!r} resolves outside {root}: {cand}")
    return cand


def _write_index(path: Path, metadata: Mapping[str, Any], weight_map: Mapping[str, str]) -> None:
    obj = {"metadata": dict(metadata), "weight_map": dict(sorted(weight_map.items()))}
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def partition_safetensors_shards(
    weight_map: Mapping[str, str], skip_families: Iterable[str] = DEFAULT_SKIP_SHARD_FAMILIES
) -> ShardPartition:
    """Partition `weight_map` into calibration shards vs purely-skippable auxiliary shards."""
    fams = tuple(skip_families)
    if bad := [f for f in fams if f not in _SKIPPABLE_FAMILY_TOKENS]:
        raise ValueError(f"Unknown skip shard families {bad!r}")
    toks = tuple(t for f in fams for t in _SKIPPABLE_FAMILY_TOKENS[f])
    by_shard: dict[str, list[str]] = {}
    for tname, sname in sorted(weight_map.items()):
        by_shard.setdefault(_safe_shard(sname), []).append(tname)

    kept, skipped, mixed = [], [], []
    for sname, tensors in sorted(by_shard.items()):
        hits = [any(t in tn for t in toks) for tn in tensors]
        if all(hits):
            skipped.append(sname)
        else:
            kept.append(sname)
            if any(hits):
                mixed.append(sname)
    sset, items = set(skipped), sorted(weight_map.items())
    return ShardPartition(
        {k: v for k, v in items if v not in sset},
        {k: v for k, v in items if v in sset},
        tuple(kept),
        tuple(skipped),
        tuple(mixed),
    )


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read the JSON header of a `.safetensors` file using only the Python stdlib."""
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        (hlen,) = struct.unpack("<Q", raw_len)
        hbytes = fh.read(hlen)
        if len(hbytes) != hlen:
            raise ValueError(f"Truncated safetensors JSON header in {path}")
    parsed = json.loads(hbytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Invalid safetensors header object in {path}")
    return parsed


def _st_bytes(path: Path) -> int:
    try:
        hdr = read_safetensors_header(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return path.stat().st_size if path.is_file() else 0
    tot = 0
    for k, m in hdr.items():
        if k != "__metadata__" and isinstance(m, Mapping):
            offs = m.get("data_offsets")
            if isinstance(offs, list) and len(offs) == 2:
                tot += max(0, int(offs[1]) - int(offs[0]))
    return tot


def extract_module_names_from_checkpoint(src_dir: Path) -> list[str]:
    keys: Iterable[str] = ()
    if (idx := src_dir / "model.safetensors.index.json").is_file():
        wm = json.loads(idx.read_text(encoding="utf-8")).get("weight_map", {})
        if isinstance(wm, Mapping):
            keys = wm
    elif (single := src_dir / "model.safetensors").is_file():
        keys = (k for k in read_safetensors_header(single) if k != "__metadata__")
    sfx = _GATE_UP_SFX + _DOWN_SFX
    return sorted(
        {
            k.strip().removesuffix(".weight")
            for k in keys
            if k.endswith(".weight") or (_is_routed_expert(k) and k.endswith(sfx))
        }
    )


def stage_calibration_checkpoint(src_dir: Path, stage_dir: Path, partition: ShardPartition) -> Path:
    """Create a zero-copy symlinked calibration directory omitting skipped shards."""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    sset = set(partition.skipped_shards)
    for entry in sorted(src_dir.iterdir()):
        if entry.name != "model.safetensors.index.json" and entry.name not in sset:
            os.symlink(entry.resolve(), stage_dir / entry.name)
    meta: dict[str, Any] = {}
    if (src_idx := src_dir / "model.safetensors.index.json").is_file():
        raw_m = json.loads(src_idx.read_text(encoding="utf-8")).get("metadata")
        if isinstance(raw_m, Mapping):
            meta = dict(raw_m)
    if (kept_b := sum(_st_bytes(_contained_shard(src_dir, s)) for s in partition.kept_shards)) > 0:
        meta["total_size"] = kept_b
    _write_index(stage_dir / "model.safetensors.index.json", meta, partition.kept_weight_map)
    return stage_dir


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
    idx_p, single_p = out_dir / "model.safetensors.index.json", out_dir / "model.safetensors"
    if idx_p.is_file():
        data = json.loads(idx_p.read_text(encoding="utf-8"))
        wm, meta = dict(data.get("weight_map", {})), dict(data.get("metadata", {}))
    elif single_p.is_file():
        wm = {
            k: "model.safetensors" for k in read_safetensors_header(single_p) if k != "__metadata__"
        }
        meta = {}
    else:
        raise FileNotFoundError(f"Export directory {out_dir} lacks safetensors weights")

    remap: dict[str, str] = {}
    methods: dict[str, str] = {}
    for orig in sorted(set(skipped_weight_map.values())):
        src_s = _contained_shard(src_dir, orig)
        if not src_s.is_file():
            raise FileNotFoundError(f"Skipped source shard missing: {src_s}")
        target = orig
        if (out_dir / target).exists():
            stem = orig.removesuffix(".safetensors")
            sfx = ".safetensors" if orig.endswith(".safetensors") else ""
            target, i = f"preserved-{stem}{sfx}", 1
            while (out_dir / target).exists():
                target, i = f"preserved-{i}-{stem}{sfx}", i + 1
        dst_s = _contained_shard(out_dir, _safe_shard(target))
        method = "copy"
        if link_if_possible:
            try:
                os.link(src_s, dst_s)
                method = "hardlink"
            except OSError:
                shutil.copy2(src_s, dst_s)
        else:
            shutil.copy2(src_s, dst_s)
        remap[orig], methods[target] = target, method

    overwritten = sum(k in wm for k in skipped_weight_map)
    for tname, orig in sorted(skipped_weight_map.items()):
        wm[tname] = remap[orig]
    resolved = {s: _contained_shard(out_dir, s) for s in sorted(set(wm.values()))}
    if missing := [s for s, p in resolved.items() if not p.is_file()]:
        raise FileNotFoundError(f"Missing shard files in {out_dir}: {missing}")
    if (tot := sum(_st_bytes(p) for p in resolved.values())) > 0:
        meta["total_size"] = tot
    _write_index(idx_p, meta, wm)
    return {
        "restored_shards": sorted(remap.values()),
        "restored_methods": methods,
        "restored_tensors": len(skipped_weight_map),
        "overwritten_placeholders": overwritten,
        "total_tensors": len(wm),
    }


def check_autoround_qwen4_ngram_compat(
    *, apply_patch: bool = False, model_py_path: Path | None = None
) -> tuple[bool | None, str]:
    """Check (and optionally idempotently patch) AutoRound's case-sensitive `NgramEmbedding` check."""
    target = model_py_path
    if target is None:
        if importlib.util.find_spec("auto_round") is None:
            return None, "auto_round not installed"
        try:
            spec = importlib.util.find_spec("auto_round.utils.model")
        except ModuleNotFoundError:
            spec = None
        if spec is None or not spec.origin:
            return None, "auto_round.utils.model not found"
        target = Path(spec.origin).resolve()
    if not target.is_file():
        return None, f"missing {target}"
    src = target.read_text(encoding="utf-8")
    if _AUTOROUND_NGRAM_BUG_OLD not in src:
        kind = (
            "already case-insensitive" if "ngramembedding" in src.lower() else "pattern not present"
        )
        return True, f"{kind} in {target}"
    if not apply_patch:
        return False, f"case-sensitive NgramEmbedding bug in {target} (pass --auto-patch-autoround)"
    try:
        target.write_text(
            src.replace(_AUTOROUND_NGRAM_BUG_OLD, _AUTOROUND_NGRAM_BUG_NEW, 1), encoding="utf-8"
        )
    except OSError as exc:
        return False, f"cannot patch read-only {target}: {exc}"
    return True, f"patched case-insensitive NGramEmbedding check in {target}"


def build_autoround_regex_rules(preset: PresetName, *, is_moe: bool) -> dict[str, dict[str, Any]]:
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected one of {VALID_PRESETS}")
    if not is_moe:
        return {}
    rules = {p: dict(BF16_SPEC) for p in _MOE_PROTECTED_REGEXES}
    if preset == "w3gu-w4dn":
        rules.update({p: dict(W3A16_G64_SPEC) for p in _MOE_W3_GATE_UP_REGEXES})
    return rules


def _is_gate_up_pat(name: str) -> bool:
    if name.endswith(_GATE_UP_SFX) or name in _MOE_W3_GATE_UP_REGEXES:
        return True
    norm = name.rstrip("$")
    while norm.endswith(".*"):
        norm = norm[:-2]
    norm = norm.replace(r"\.", ".")
    if norm.endswith(_GATE_UP_SFX):
        return True
    leaf = norm.rsplit(".", 1)[-1] if "." in norm else ""
    if leaf.startswith("(") and leaf.endswith(")"):
        parts = [b.strip() for b in leaf[1:-1].split("|") if b.strip()]
        return bool(parts) and all(f".{b}" in _GATE_UP_SFX for b in parts)
    return False


def build_layer_config(
    module_names: Iterable[str], preset: PresetName
) -> dict[str, dict[str, Any]]:
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected one of {VALID_PRESETS}")
    names = sorted({m.strip().removesuffix(".weight") for m in module_names if m and m.strip()})
    is_moe = any(_is_routed_expert(m) for m in names)
    out: dict[str, dict[str, Any]] = {}
    for n in names:
        q = (
            _is_routed_expert(n) and n.endswith(_GATE_UP_SFX + _DOWN_SFX)
            if is_moe
            else n.endswith(_DENSE_QUANT_SFX) and not n.endswith(_DENSE_SENSITIVE_SFX)
        )
        if _is_always_bf16(n) or not q:
            spec = BF16_SPEC
        elif preset == "w3gu-w4dn" and n.endswith(_GATE_UP_SFX):
            spec = W3A16_G64_SPEC
        else:
            spec = W4A16_G128_SPEC
        out[n] = dict(spec)
    return out


def summarize_layer_config(layer_cfg: Mapping[str, Mapping[str, Any]]) -> QuantSummary:
    bits = [int(s.get("bits", 16)) for s in layer_cfg.values()]
    is_moe = any(_is_routed_expert(n) for n in layer_cfg)
    return QuantSummary(
        is_moe,
        len(layer_cfg),
        sum(b >= 16 for b in bits),
        sum(b == 4 for b in bits),
        sum(b == 3 for b in bits),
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

    tb, tgs, tsym = qc.get("bits"), qc.get("group_size"), qc.get("sym")
    errs: list[str] = []
    if str(qc.get("quant_method", "")) not in ("auto-round", "gptq"):
        errs.append(f"Unexpected quant_method={qc.get('quant_method')!r}")
    if tb != 4:
        errs.append(f"Top-level bits={tb!r}; expected 4")
    if tgs != 128:
        errs.append(f"Top-level group_size={tgs!r}; expected 128")
    if tsym is not True:
        errs.append(f"Top-level sym={tsym!r}; symmetric sym=True required")
    if qc.get("packing_format") not in (None, "auto_round:auto_gptq", "auto_gptq"):
        errs.append(f"Unsupported packing_format={qc.get('packing_format')!r}")
    if qc.get("scale_dtype") not in (None, "torch.float16", "float16", "fp16"):
        errs.append(f"Unsupported scale_dtype={qc.get('scale_dtype')!r}")

    extra = qc.get("extra_config")
    extra_map: Mapping[str, Any] = extra if isinstance(extra, Mapping) else {}
    num_exp = int(tcfg.get("num_experts", 0) or 0)
    has_w3 = prot_dense = False
    for mod, spec in extra_map.items():
        if not isinstance(spec, Mapping):
            errs.append(f"extra_config[{mod!r}] is not an object")
            continue
        b, gs = spec.get("bits", tb), spec.get("group_size", tgs)
        sym, dt = spec.get("sym", tsym), spec.get("data_type")
        if isinstance(b, int) and b >= 16:
            if dt is not None and str(dt).lower() not in _VALID_FP_DTYPES:
                errs.append(f"extra_config[{mod!r}] unexpected data_type={dt!r}")
            prot_dense = prot_dense or any(t in mod for t in _MOE_DENSE_BF16)
            continue
        if _is_always_bf16(mod) or (num_exp > 0 and any(t in mod for t in _MOE_DENSE_BF16)):
            errs.append(f"Protected module {mod!r} was quantized to bits={b!r} (must stay BF16)")
            continue
        if sym is not True:
            errs.append(f"Module {mod!r} has sym={sym!r}; symmetric sym=True required")
        if b == 4 and gs != 128:
            errs.append(f"4-bit module {mod!r} has group_size={gs!r}; expected 128")
        elif b == 3:
            has_w3 = True
            if preset != "w3gu-w4dn":
                errs.append(f"Unexpected 3-bit module {mod!r} under preset='w4a16'")
            if gs != 64:
                errs.append(f"3-bit module {mod!r} has group_size={gs!r}; expected 64")
            if not _is_gate_up_pat(mod):
                errs.append(f"3-bit module {mod!r} is not a gate/up projection")
        elif b != 4:
            errs.append(f"Unsupported bits={b!r} for module {mod!r}")

    if preset == "w3gu-w4dn" and not has_w3:
        errs.append("Preset 'w3gu-w4dn' requires bits=3, group_size=64 gate/up entries")
    if num_exp > 0 and not prot_dense:
        errs.append("MoE extra_config has no BF16-protected linear_attn/self_attn/shared_expert")
    return errs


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
    mixed = preset == "w3gu-w4dn"
    tags = ["auto-round", "quantized", "w4a16", "symmetric", "xedeek", "intel-arc"]
    if mixed:
        tags += ["w3a16-g64", "mixed-precision"]
    short = source_repo.split("/")[-1]
    base_tag = "qwen4-35b-a3b" if "qwen4" in source_repo.lower() else short.lower()
    scheme = (
        "Mixed W3A16-G64 (gate/up) + W4A16-G128 (down) + BF16 dense"
        if mixed
        else "W4A16-G128 (symmetric) + BF16 dense"
    )
    tags_yaml = "\n".join(f"  - {t}" for t in tags)
    it, ns = int(args.get("iters", 200)), int(args.get("nsamples", 128))
    sl, bs = int(args.get("seqlen", 2048)), int(args.get("batch_size", 1))
    s = quant_stats
    return (
        f"---\nbase_model: {source_repo}\nlicense: {lic}\nlibrary_name: transformers\n"
        f"tags:\n{tags_yaml}\n---\n\n# {short} — Intel AutoRound (`{preset}`)\n\n"
        f"Standard Intel AutoRound (`auto_round:auto_gptq`, symmetric) quantization of "
        f"[`{source_repo}`](https://huggingface.co/{source_repo}) (`{source_revision}`).\n\n"
        f"- **Preset**: `{preset}` — {scheme}\n"
        f"- **Tuning**: `iters={it}`, `nsamples={ns}`, `seqlen={sl}`, `batch_size={bs}`\n"
        f"- **Modules**: `{s.total_modules}` total (`{s.w4_modules}` W4, `{s.w3_modules}` W3, `{s.bf16_modules}` BF16)\n\n"
        f"```bash\nxedeek pull <your-org>/<this-repo> --name {base_tag}\nxedeek daemon start\nxedeek use {base_tag}\n```\n\n"
        f"Derived from [`{source_repo}`](https://huggingface.co/{source_repo}) under **{lic_disp}** license.\n"
    )


def resolve_exported_checkpoint_dir(output_dir: Path) -> Path:
    if (output_dir / "config.json").is_file():
        return output_dir
    cands = [
        c
        for c in sorted(output_dir.iterdir())
        if c.is_dir()
        and not c.name.startswith(".")
        and (c / "config.json").is_file()
        and ((c / "model.safetensors.index.json").is_file() or any(c.glob("*.safetensors")))
    ]
    if len(cands) == 1:
        return cands[0]
    if len(cands) > 1:
        raise RuntimeError(
            f"Ambiguous exported dirs under {output_dir}: {', '.join(c.name for c in cands)}"
        )
    raise FileNotFoundError(
        f"No exported checkpoint (config.json + .safetensors) found in {output_dir}"
    )


def _load_model(
    src_dir: Path, args: argparse.Namespace, offload: Path | None, *, fb: bool = False
) -> Any:
    import torch
    import transformers

    dmap = args.device_map or (
        "auto" if offload is not None or (not fb and not args.low_gpu_mem_usage) else "cpu"
    )
    kw: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "trust_remote_code": args.trust_remote_code,
        "device_map": dmap,
    }
    if offload is not None:
        kw["offload_folder"] = str(offload)
    cfg_p = src_dir / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    archs = cfg.get("architectures") or []
    is_mm = cfg.get("model_type") in ("qwen4_moe", "qwen3_5_moe", "qwen3_vl_moe") or any(
        isinstance(a, str) and a.endswith("ForConditionalGeneration") for a in archs
    )
    names = ("AutoModelForImageTextToText", "AutoModelForMultimodalLM", "AutoModelForCausalLM")
    for name in names if is_mm else ("AutoModelForCausalLM",):
        if (cls := getattr(transformers, name, None)) is not None:
            return cls.from_pretrained(str(src_dir), **kw)
    return transformers.AutoModelForCausalLM.from_pretrained(str(src_dir), **kw)


def _run_quantization(args: argparse.Namespace) -> int:
    token = os.environ.get("HF_TOKEN") or None
    if args.push_to_hub and not token:
        print("ERROR: --push-to-hub requires HF_TOKEN in environment", file=sys.stderr)
        return 2
    configure_hf_transfer()
    if args.disk_stream:
        os.environ.setdefault("AR_DISK_STREAM_MODEL", "1")
    ok, note = check_autoround_qwen4_ngram_compat(apply_patch=args.auto_patch_autoround)
    if ok is not None:
        print(f"[autoround] Qwen4 NGramEmbedding check: {note}", flush=True)

    import torch
    from auto_round import AutoRound
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer

    mpath, rev = Path(args.model), args.revision
    if mpath.is_dir():
        local_src, src_repo = mpath.resolve(), args.source_repo or mpath.name
    else:
        src_repo = args.source_repo or args.model
        info = HfApi(token=token).model_info(args.model, revision=args.revision)
        rev = getattr(info, "sha", None) or args.revision
        local_src = Path(snapshot_download(repo_id=args.model, revision=rev, token=token))

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    offload = Path(args.offload_dir).resolve() if args.offload_dir else None
    if offload is not None:
        offload.mkdir(parents=True, exist_ok=True)

    qsrc, stage_dir, skipped_wm = local_src, None, {}
    if (
        args.skip_unquantized_shards
        and (idx := local_src / "model.safetensors.index.json").is_file()
    ):
        wm = json.loads(idx.read_text(encoding="utf-8")).get("weight_map", {})
        part = partition_safetensors_shards(
            wm, skip_families=parse_skip_shard_families(args.skip_shard_families)
        )
        if part.skipped_shards:
            stage_dir = (offload or out_dir) / ".autoround_calibration_stage"
            qsrc, skipped_wm = (
                stage_calibration_checkpoint(local_src, stage_dir, part),
                part.skipped_weight_map,
            )

    try:
        tok = AutoTokenizer.from_pretrained(
            str(local_src), trust_remote_code=args.trust_remote_code
        )
        discovered = extract_module_names_from_checkpoint(qsrc)
        model_arg: Any = str(qsrc)
        if not args.disk_stream or not discovered:
            model_arg = _load_model(qsrc, args, offload)
            discovered = [n for n, m in model_arg.named_modules() if isinstance(m, torch.nn.Linear)]

        lcfg = build_layer_config(discovered, args.preset)
        stats = summarize_layer_config(lcfg)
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
            "trust_remote_code": bool(args.trust_remote_code),
            "layer_config": {
                **build_autoround_regex_rules(args.preset, is_moe=stats.is_moe),
                **lcfg,
            },
        }
        for pfx in ("model.language_model.layers", "model.layers"):
            if any(n.startswith(f"{pfx}.") for n in discovered):
                raw_kw["block_name_to_quantize"] = pfx
                break
        if args.device_map is not None:
            raw_kw["device_map"] = args.device_map
        if offload is not None:
            raw_kw["offload_folder"] = str(offload)
        params = inspect.signature(AutoRound.__init__).parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        ar_kw = dict(raw_kw) if has_varkw else {k: v for k, v in raw_kw.items() if k in params}
        try:
            ar = AutoRound(model_arg, tok, **ar_kw)
        except TypeError:
            if not isinstance(model_arg, str):
                raise
            ar = AutoRound(_load_model(qsrc, args, offload, fb=True), tok, **ar_kw)

        ar.quantize_and_save(output_dir=str(out_dir), format="auto_round:auto_gptq")
        export_dir = resolve_exported_checkpoint_dir(out_dir)
        tok.save_pretrained(str(export_dir))
        for fname in _PRESERVED_AUX_FILES:
            if (src_f := local_src / fname).is_file() and not (export_dir / fname).exists():
                shutil.copy2(src_f, export_dir / fname)
        if skipped_wm:
            merge_skipped_shards(local_src, export_dir, skipped_wm, link_if_possible=True)
    finally:
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    cfg = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
    if errs := validate_output_config(cfg, args.preset):
        print(
            "ERROR: Post-quantization config validation failed:\n"
            + "\n".join(f"  - {e}" for e in errs),
            file=sys.stderr,
        )
        return 1
    card = render_model_card(src_repo, rev, args.preset, vars(args), stats)
    (export_dir / "README.md").write_text(card, encoding="utf-8")
    if args.push_to_hub:
        api = HfApi(token=token)
        api.create_repo(repo_id=args.push_to_hub, exist_ok=True, private=args.private)
        msg = f"Add Intel AutoRound {args.preset} symmetric checkpoint"
        api.upload_folder(folder_path=str(export_dir), repo_id=args.push_to_hub, commit_message=msg)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Intel AutoRound symmetric quantization recipe")
    add = ap.add_argument
    add("--model", required=True, help="HF repo ID or local checkpoint directory")
    add("--preset", choices=VALID_PRESETS, default="w4a16")
    add("--output-dir", required=True)
    add("--push-to-hub", default=None)
    add("--revision", default="main")
    add("--source-repo", default=None)
    add("--license", default="apache-2.0")
    add("--offload-dir", default=None)
    add("--device-map", default=None)
    add("--iters", type=int, default=200)
    add("--nsamples", type=int, default=128)
    add("--seqlen", type=int, default=2048)
    add("--batch-size", type=int, default=1)
    add("--gradient-accumulate-steps", type=int, default=1)
    bool_act = argparse.BooleanOptionalAction
    add("--trust-remote-code", action=bool_act, default=False)
    add("--auto-patch-autoround", action=bool_act, default=False)
    add("--low-gpu-mem-usage", action=bool_act, default=True)
    add("--low-cpu-mem-usage", action=bool_act, default=True)
    add("--disk-stream", action=bool_act, default=True)
    add("--skip-unquantized-shards", action=bool_act, default=False)
    add("--private", action="store_true")
    add("--skip-shard-families", default=",".join(DEFAULT_SKIP_SHARD_FAMILIES))
    add("--dry-run", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    pos = (args.iters, args.nsamples, args.seqlen, args.batch_size, args.gradient_accumulate_steps)
    if any(v <= 0 for v in pos):
        ap.error(
            "--iters, --nsamples, --seqlen, --batch-size, and --gradient-accumulate-steps must be > 0"
        )
    try:
        fams = parse_skip_shard_families(args.skip_shard_families)
    except ValueError as exc:
        ap.error(str(exc))

    if args.dry_run:
        hf_on = configure_hf_transfer()
        mods = (
            extract_module_names_from_checkpoint(Path(args.model))
            if Path(args.model).is_dir()
            else []
        )
        if not mods:
            mods = [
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
        stats = summarize_layer_config(build_layer_config(mods, args.preset))
        card = render_model_card(
            args.source_repo or args.model, args.revision, args.preset, vars(args), stats
        )
        out = {
            "dry_run": True,
            "model": args.model,
            "preset": args.preset,
            "output_dir": str(Path(args.output_dir)),
            "offload_dir": str(Path(args.offload_dir)) if args.offload_dir else None,
            "push_to_hub": args.push_to_hub,
            "hf_token_set": bool(os.environ.get("HF_TOKEN")),
            "hf_transfer_enabled": hf_on,
            "low_memory": {
                "disk_stream": args.disk_stream,
                "low_cpu_mem_usage": args.low_cpu_mem_usage,
                "low_gpu_mem_usage": args.low_gpu_mem_usage,
                "skip_unquantized_shards": args.skip_unquantized_shards,
                "skip_shard_families": list(fams),
            },
            "stats": vars(stats),
            "model_card_bytes": len(card.encode("utf-8")),
        }
        print(json.dumps(out, indent=2))
        return 0
    return _run_quantization(args)


if __name__ == "__main__":
    raise SystemExit(main())
