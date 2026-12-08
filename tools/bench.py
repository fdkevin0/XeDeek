#!/usr/bin/env python3
"""Declarative, drift-proof 3-layer XeDeek benchmark orchestrator, renderer, and CI gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeGuard

from _env import strip_socks_proxy_env

MATRIX_REL_PATH = Path("benchmarks/matrix.json")
RESULTS_REL_DIR = Path("benchmarks/results")
BENCHMARKS_DOC_REL_PATH = Path("docs/BENCHMARKS.md")
SCHEMA_REL_PATH = Path("schemas/benchmark-matrix.schema.json")
MARKER_START = "<!-- BENCHMARK_MATRIX:START -->"
MARKER_END = "<!-- BENCHMARK_MATRIX:END -->"
PROTOCOL_KEYS = ("layer1_hardware", "layer2_serving", "layer3_qualify")
VALID_STRATEGIES = ("pure", "mtp", "dflash", "dflash2", "dspark")
STRATEGY_LABELS = {
    "pure": "Pure",
    "mtp": "Embedded MTP",
    "dflash": "DFlash",
    "dflash2": "DFlash2",
    "dspark": "DSpark",
}

CommandRunner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]
build_subprocess_env = strip_socks_proxy_env


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    return next(
        (p for p in (here.parent, *here.parents) if (p / "Cargo.toml").is_file()), Path.cwd()
    )


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def compute_protocol_sha256(matrix: Mapping[str, Any]) -> str:
    """Hash strictly the 3 protocol blocks (`layer1_hardware`, `layer2_serving`, `layer3_qualify`)."""
    proto = matrix.get("protocol")
    if not isinstance(proto, Mapping):
        raise ValueError("matrix.json missing `protocol` object")
    canonical = json.dumps(
        {k: proto[k] for k in PROTOCOL_KEYS},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_int(v: Any) -> TypeGuard[int]:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> TypeGuard[int | float]:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _nonempty_str(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _check_object_schema(
    obj: Mapping[str, Any], subschema: Mapping[str, Any], label: str
) -> list[str]:
    errs = [
        f"{label}: missing required key {k!r}"
        for k in subschema.get("required", ())
        if k not in obj
    ]
    if subschema.get("additionalProperties") is False:
        extra = sorted(set(obj) - set(subschema.get("properties", ())))
        if extra:
            errs.append(f"{label}: unexpected keys {extra}")
    return errs


def validate_matrix(matrix: Mapping[str, Any]) -> list[str]:
    """Validate `benchmarks/matrix.json` schema and locked protocol invariants."""
    errors: list[str] = []
    if matrix.get("schema_version") != 1:
        errors.append(f"matrix schema_version must be 1, got {matrix.get('schema_version')!r}")
    proto = matrix.get("protocol")
    if not isinstance(proto, Mapping):
        return [*errors, "matrix missing `protocol` object"]

    l1, l2, l3 = (proto.get(k) for k in PROTOCOL_KEYS)
    if not isinstance(l1, Mapping):
        errors.append("protocol missing `layer1_hardware`")
    else:
        errors.extend(
            msg
            for ok, msg in (
                (l1.get("tool") == "xedeek bench", "layer1_hardware.tool must be 'xedeek bench'"),
                (l1.get("spec_enabled") is False, "layer1_hardware.spec_enabled must be false"),
                (
                    isinstance(l1.get("pp"), list)
                    and bool(l1["pp"])
                    and all(_is_int(x) and x > 0 for x in l1["pp"]),
                    "layer1_hardware.pp invalid",
                ),
                (_is_int(l1.get("tg")) and l1["tg"] > 0, "layer1_hardware.tg must be > 0"),
                (
                    isinstance(l1.get("depth"), list)
                    and bool(l1["depth"])
                    and all(_is_int(x) and x >= 0 for x in l1["depth"]),
                    "layer1_hardware.depth invalid",
                ),
                (_is_int(l1.get("warmup")) and l1["warmup"] >= 0, "layer1_hardware.warmup >= 0"),
                (
                    _is_int(l1.get("repetitions")) and l1["repetitions"] >= 1,
                    "layer1_hardware.repetitions >= 1",
                ),
                (l1.get("cache_mode") in ("cold", "warm"), "layer1_hardware.cache_mode invalid"),
            )
            if not ok
        )

    if not isinstance(l2, Mapping):
        errors.append("protocol missing `layer2_serving`")
    else:
        errors.extend(
            msg
            for ok, msg in (
                (l2.get("tool") == "aiperf", "layer2_serving.tool must be 'aiperf'"),
                (
                    _nonempty_str(l2.get("public_dataset")),
                    "layer2_serving.public_dataset non-empty",
                ),
                (
                    l2.get("endpoint_type") in ("chat", "completions"),
                    "layer2_serving.endpoint_type invalid",
                ),
                (isinstance(l2.get("streaming"), bool), "layer2_serving.streaming must be boolean"),
                (_nonempty_str(l2.get("tokenizer")), "layer2_serving.tokenizer non-empty"),
                (
                    isinstance(l2.get("use_server_token_count"), bool),
                    "layer2_serving.use_server_token_count boolean",
                ),
                (_is_num(l2.get("temperature")) and l2["temperature"] >= 0.0, "temperature >= 0"),
                (_is_int(l2.get("max_tokens")) and l2["max_tokens"] >= 1, "max_tokens >= 1"),
                (
                    _is_int(l2.get("warmup_requests")) and l2["warmup_requests"] >= 0,
                    "warmup_requests >= 0",
                ),
                (_is_int(l2.get("requests")) and l2["requests"] >= 1, "requests >= 1"),
                (_is_int(l2.get("concurrency")) and l2["concurrency"] >= 1, "concurrency >= 1"),
                (_is_int(l2.get("seed")), "seed must be an integer"),
            )
            if not ok
        )

    if not isinstance(l3, Mapping):
        errors.append("protocol missing `layer3_qualify`")
    else:
        gates = l3.get("gates")
        errors.extend(
            msg
            for ok, msg in (
                (
                    l3.get("tool") == "xedeek qualify",
                    "layer3_qualify.tool must be 'xedeek qualify'",
                ),
                (
                    _is_int(l3.get("needle_ctx")) and l3["needle_ctx"] > 0,
                    "layer3_qualify.needle_ctx > 0",
                ),
                (
                    isinstance(gates, list)
                    and bool(gates)
                    and all(_nonempty_str(g) for g in gates),
                    "layer3_qualify.gates invalid",
                ),
            )
            if not ok
        )

    models = matrix.get("models")
    if not isinstance(models, Mapping) or not models:
        return [*errors, "matrix missing non-empty `models` mapping"]
    for mid, spec in models.items():
        if not isinstance(spec, Mapping):
            errors.append(f"models[{mid!r}] must be an object")
            continue
        strategies = spec.get("strategies")
        errors.extend(
            msg
            for ok, msg in (
                *(
                    (_nonempty_str(spec.get(f)), f"models[{mid!r}].{f} must be non-empty")
                    for f in ("display_name", "quant", "hf_repo")
                ),
                (
                    _is_int(spec.get("max_ctx")) and spec["max_ctx"] > 0,
                    f"models[{mid!r}].max_ctx > 0",
                ),
                (
                    _is_num(spec.get("vram_cap_gb")) and spec["vram_cap_gb"] > 0.0,
                    f"models[{mid!r}].vram_cap_gb > 0",
                ),
                (
                    isinstance(strategies, list)
                    and bool(strategies)
                    and strategies[0] == "pure"
                    and len(set(strategies)) == len(strategies)
                    and all(s in VALID_STRATEGIES for s in strategies),
                    f"models[{mid!r}].strategies must be unique values in {VALID_STRATEGIES} starting with 'pure'",
                ),
            )
            if not ok
        )
    return errors


def validate_ledger(
    ledger: Mapping[str, Any],
    matrix: Mapping[str, Any],
    expected_sha: str,
    *,
    expected_host: str | None = None,
    expected_model: str | None = None,
) -> list[str]:
    """Validate a single `benchmarks/results/<host>/<model>.json` ledger."""
    errors: list[str] = []
    model_id, host, models = ledger.get("model"), ledger.get("host"), matrix.get("models", {})
    errors.extend(
        msg
        for ok, msg in (
            (
                ledger.get("schema_version") == 1,
                f"ledger schema_version must be 1, got {ledger.get('schema_version')!r}",
            ),
            (
                isinstance(model_id, str) and model_id in models,
                f"unknown ledger model {model_id!r}",
            ),
            (
                expected_model is None or model_id == expected_model,
                f"ledger model {model_id!r} mismatches stem {expected_model!r}",
            ),
            (_nonempty_str(host), "ledger host must be non-empty"),
            (
                expected_host is None or host == expected_host,
                f"ledger host {host!r} mismatches dir {expected_host!r}",
            ),
            (_nonempty_str(ledger.get("git_sha")), "ledger missing `git_sha`"),
            (_nonempty_str(ledger.get("timestamp_utc")), "ledger missing `timestamp_utc`"),
            (
                ledger.get("protocol_sha256") == expected_sha,
                f"protocol_sha256 drift: got {ledger.get('protocol_sha256')!r}, expected {expected_sha!r}",
            ),
            (isinstance(ledger.get("hardware"), Mapping), "ledger missing `hardware` object"),
        )
        if not ok
    )
    if "layer2" in ledger:
        l2 = ledger["layer2"]
        if not isinstance(l2, Mapping):
            errors.append("ledger `layer2` must be an object")
        elif isinstance(model_id, str) and model_id in models:
            allowed = set(models[model_id]["strategies"])
            for sname, metrics in l2.items():
                if sname not in allowed:
                    errors.append(f"ledger layer2 strategy {sname!r} not declared for {model_id!r}")
                if not isinstance(metrics, Mapping):
                    errors.append(f"ledger layer2[{sname!r}] must be an object")
    if "layer3" in ledger and not (
        isinstance(ledger["layer3"], Mapping) and isinstance(ledger["layer3"].get("ok"), bool)
    ):
        errors.append("ledger `layer3` must be an object with boolean `ok`")
    return errors


def validate_repo_schemas(repo_root: Path) -> list[str]:
    """Validate `matrix.json` and all tracked ledgers against `schemas/benchmark-matrix.schema.json`."""
    schema_path = repo_root / SCHEMA_REL_PATH
    if not schema_path.is_file():
        return []
    schema = load_json(schema_path)
    defs = schema["$defs"]
    matrix = load_json(repo_root / MATRIX_REL_PATH)
    errors = _check_object_schema(matrix, schema, "matrix")
    errors.extend(
        _check_object_schema(
            matrix["protocol"], schema["properties"]["protocol"], "matrix.protocol"
        )
    )
    for key in PROTOCOL_KEYS:
        errors.extend(
            _check_object_schema(
                matrix["protocol"][key],
                schema["properties"]["protocol"]["properties"][key],
                f"matrix.protocol.{key}",
            )
        )
    for hkey, hentry in matrix.get("hosts", {}).items():
        errors.extend(
            _check_object_schema(
                hentry,
                schema["properties"]["hosts"]["additionalProperties"],
                f"matrix.hosts.{hkey}",
            )
        )
    for mid, mentry in matrix["models"].items():
        errors.extend(_check_object_schema(mentry, defs["ModelEntry"], f"matrix.models.{mid}"))
    allowed = set(defs["Strategy"]["enum"])
    if allowed != set(VALID_STRATEGIES):
        errors.append(
            f"Strategy enum drift: schema={sorted(allowed)} vs bench={sorted(VALID_STRATEGIES)}"
        )
    for host, stem, _, ledger in discover_ledgers(repo_root):
        pfx = f"ledger[{host}/{stem}]"
        errors.extend(_check_object_schema(ledger, defs["LedgerResult"], pfx))
        if "layer1" in ledger:
            errors.extend(
                _check_object_schema(ledger["layer1"], defs["Layer1Result"], f"{pfx}.layer1")
            )
        if "layer2" in ledger:
            for sname, entry in ledger["layer2"].items():
                if sname not in allowed:
                    errors.append(f"{pfx}.layer2: invalid strategy {sname!r}")
                errors.extend(
                    _check_object_schema(
                        entry, defs["Layer2StrategyResult"], f"{pfx}.layer2.{sname}"
                    )
                )
        if "layer3" in ledger:
            errors.extend(
                _check_object_schema(ledger["layer3"], defs["Layer3Result"], f"{pfx}.layer3")
            )
    return errors


def _default_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd), capture_output=True, text=True, check=False, env=build_subprocess_env(os.environ)
    )


def resolve_xedeek_binary(repo_root: Path, explicit: str | None = None) -> Path:
    if explicit:
        candidate = Path(explicit).expanduser()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Specified --xedeek-bin does not exist: {candidate}")
    if on_path := shutil.which("xedeek"):
        return Path(on_path)
    release_bin = repo_root / "target" / "release" / "xedeek"
    if release_bin.is_file():
        return release_bin
    raise FileNotFoundError(f"`xedeek` binary not found in PATH or at {release_bin}")


def build_layer1_cmd(
    xedeek_bin: Path,
    model_id: str,
    model_spec: Mapping[str, Any],
    l1: Mapping[str, Any],
    json_out: Path,
) -> list[str]:
    return [
        str(xedeek_bin),
        "bench",
        model_id,
        "--pp",
        ",".join(str(x) for x in l1["pp"]),
        "--tg",
        str(l1["tg"]),
        "--depth",
        ",".join(str(x) for x in l1["depth"]),
        "--warmup",
        str(l1["warmup"]),
        "--repetitions",
        str(l1["repetitions"]),
        "--cache-mode",
        str(l1["cache_mode"]),
        "--max-ctx",
        str(model_spec["max_ctx"]),
        "--vram-cap-gb",
        str(model_spec["vram_cap_gb"]),
        "--format",
        "json",
        "--json-out",
        str(json_out),
    ]


def build_layer2_cmd(
    aiperf_bin: str,
    model_id: str,
    base_url: str,
    l2: Mapping[str, Any],
    artifact_dir: Path,
    *,
    tokenizer: str | None = None,
    api_key: str | None = None,
) -> list[str]:
    cmd = [
        aiperf_bin,
        "profile",
        "--model",
        model_id,
        "--url",
        base_url.rstrip("/"),
        "--endpoint-type",
        str(l2["endpoint_type"]),
        "--public-dataset",
        str(l2["public_dataset"]),
        "--concurrency",
        str(l2["concurrency"]),
        "--warmup-request-count",
        str(l2["warmup_requests"]),
        "--request-count",
        str(l2["requests"]),
        "--random-seed",
        str(l2["seed"]),
        "--tokenizer",
        tokenizer or str(l2.get("tokenizer") or "builtin"),
        "--extra-inputs",
        f"temperature:{l2['temperature']}",
        "--extra-inputs",
        f"max_tokens:{l2['max_tokens']}",
        "--ui-type",
        "none",
        "--artifact-dir",
        str(artifact_dir),
    ]
    if l2.get("streaming"):
        cmd.append("--streaming")
    if l2.get("use_server_token_count"):
        cmd.append("--use-server-token-count")
    if api_key:
        cmd.extend(["--api-key", api_key])
    return cmd


def build_layer3_cmd(
    xedeek_bin: Path,
    base_url: str,
    model_id: str,
    l3: Mapping[str, Any],
    *,
    server_pid: int | None = None,
    api_key: str | None = None,
) -> list[str]:
    cmd = [
        str(xedeek_bin),
        "--json",
        "qualify",
        "--base-url",
        base_url.rstrip("/"),
        "--model",
        model_id,
        "--needle-ctx",
        str(l3["needle_ctx"]),
    ]
    if server_pid is not None:
        cmd.extend(["--server-pid", str(server_pid)])
    if api_key:
        cmd.extend(["--api-key", api_key])
    return cmd


def _stat(raw: Mapping[str, Any], key: str, field: str) -> float | None:
    obj = raw.get(key)
    return (
        round(float(obj[field]), 2)
        if isinstance(obj, Mapping) and obj.get(field) is not None
        else None
    )


def parse_layer1_report(raw: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "load_s": round(float(raw.get("load_ms", 0.0)) / 1000.0, 2),
        "prefill_tok_s": {
            str(p["label"]): round(float(p["prefill_tok_s"]), 2)
            for p in raw.get("prefill", [])
            if isinstance(p, Mapping) and "label" in p and "prefill_tok_s" in p
        },
        "decode_tok_s": {
            str(p["label"]): round(float(p["decode_tok_s"]), 2)
            for p in raw.get("decode", [])
            if isinstance(p, Mapping) and "label" in p and "decode_tok_s" in p
        },
    }
    if isinstance(peak := raw.get("peak_memory"), Mapping):
        if peak.get("peak_drm_vram_gib") is not None:
            out["peak_vram_gib"] = round(float(peak["peak_drm_vram_gib"]), 2)
        if peak.get("peak_rss_gib") is not None:
            out["peak_rss_gib"] = round(float(peak["peak_rss_gib"]), 2)
    return out


def parse_layer2_export(
    raw: Mapping[str, Any], metrics: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ttft_p50_ms": _stat(raw, "time_to_first_token", "p50"),
        "ttft_mean_ms": _stat(raw, "time_to_first_token", "avg"),
        "itl_p50_ms": _stat(raw, "inter_token_latency", "p50"),
        "tok_s_per_user_p50": _stat(raw, "output_token_throughput_per_user", "p50"),
        "tok_s_per_user_mean": _stat(raw, "output_token_throughput_per_user", "avg"),
        "tok_s_total": _stat(raw, "output_token_throughput", "avg"),
        "completed_requests": int(_stat(raw, "completed_request_count", "avg") or 0),
        "error_rate_pct": _stat(raw, "request_error_rate", "avg") or 0.0,
    }
    if isinstance(metrics, Mapping):
        if isinstance(spec := metrics.get("speculative"), Mapping):
            if (proposed := int(spec.get("proposed_total") or 0)) > 0:
                out["accept_rate"] = round(int(spec.get("accepted_total") or 0) / proposed, 4)
            if _is_num(spec.get("tokens_per_step")) and float(spec["tokens_per_step"]) > 0.0:
                out["tokens_per_step"] = round(float(spec["tokens_per_step"]), 2)
        if (
            isinstance(hw := metrics.get("hardware"), Mapping)
            and hw.get("gpu_vram_resident_bytes") is not None
        ):
            out["vram_gib"] = round(float(hw["gpu_vram_resident_bytes"]) / (1024.0**3), 2)
    return out


def parse_layer3_report(raw: Mapping[str, Any]) -> dict[str, Any]:
    raw_gates = raw.get("gates")
    out: dict[str, Any] = {
        "ok": bool(raw.get("ok")),
        "flags": list(raw.get("flags", [])),
        "gates": {
            str(k): bool(v.get("passed")) for k, v in raw_gates.items() if isinstance(v, Mapping)
        }
        if isinstance(raw_gates, Mapping)
        else {},
    }
    if raw.get("peak_drm_vram_gib") is not None:
        out["peak_vram_gib"] = round(float(raw["peak_drm_vram_gib"]), 2)
    if raw.get("peak_rss_gib") is not None:
        out["peak_rss_gib"] = round(float(raw["peak_rss_gib"]), 2)
    return out


def fetch_server_metrics(base_url: str, *, api_key: str | None = None) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported URL (expected http:// or https://): {base_url}")
    headers = {
        "Accept": "application/json",
        **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
    }
    try:
        with urllib.request.urlopen(
            urllib.request.Request(f"{base_url.rstrip('/')}/api/metrics", headers=headers),
            timeout=5.0,
        ) as resp:
            body = json.loads(resp.read().decode("utf-8")) if resp.status == 200 else {}
            return body if isinstance(body, dict) else {}
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return {}


def run_benchmark(
    repo_root: Path,
    *,
    model_id: str,
    host: str,
    layer: str = "all",
    strategy: str | None = None,
    base_url: str = "http://127.0.0.1:8080",
    xedeek_bin: Path | None = None,
    aiperf_bin: str | None = None,
    tokenizer: str | None = None,
    api_key: str | None = None,
    server_pid: int | None = None,
    runner: CommandRunner = _default_runner,
    metrics_fetcher: Callable[[str], dict[str, Any]] | None = None,
) -> Path:
    """Execute requested layers and write a protocol-stamped JSON ledger."""
    matrix = load_json(repo_root / MATRIX_REL_PATH)
    if errs := validate_matrix(matrix):
        raise ValueError(f"Invalid benchmarks/matrix.json: {'; '.join(errs)}")
    if model_id not in matrix["models"]:
        raise ValueError(f"Unknown model {model_id!r}; declared: {sorted(matrix['models'])}")

    model_spec, proto = matrix["models"][model_id], matrix["protocol"]
    proto_sha = compute_protocol_sha256(matrix)
    ledger_path = repo_root / RESULTS_REL_DIR / host / f"{model_id}.json"
    existing = load_json(ledger_path) if ledger_path.is_file() else {}
    ledger: dict[str, Any] = existing if existing.get("protocol_sha256") == proto_sha else {}

    git_proc = runner(["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"])
    ledger.update(
        {
            "schema_version": 1,
            "model": model_id,
            "host": host,
            "git_sha": ((git_proc.stdout or "").strip() if git_proc.returncode == 0 else "")
            or "unknown",
            "protocol_sha256": proto_sha,
            "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hardware": {"host_label": matrix.get("hosts", {}).get(host, {}).get("label", host)},
        }
    )

    with tempfile.TemporaryDirectory(prefix=f"xedeek-matrix-{model_id}-") as tmp:
        tmp_dir = Path(tmp)
        if layer in ("1", "all"):
            l1_out = tmp_dir / "layer1.json"
            proc = runner(
                build_layer1_cmd(
                    xedeek_bin or resolve_xedeek_binary(repo_root),
                    model_id,
                    model_spec,
                    proto["layer1_hardware"],
                    l1_out,
                )
            )
            if proc.returncode != 0 or not l1_out.is_file():
                raise RuntimeError(
                    f"Layer 1 failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}"
                )
            ledger["layer1"] = parse_layer1_report(load_json(l1_out))

        if layer in ("2", "all"):
            resolved_aiperf = aiperf_bin or shutil.which("aiperf")
            if not resolved_aiperf:
                raise FileNotFoundError("`aiperf` not found in PATH")
            strategies = [strategy] if strategy else list(model_spec["strategies"])
            for s in strategies:
                if s not in model_spec["strategies"]:
                    raise ValueError(f"Strategy {s!r} not declared for {model_id!r}")
            l2_results: dict[str, Any] = dict(ledger.get("layer2", {}))
            fetch_fn = metrics_fetcher or (lambda u: fetch_server_metrics(u, api_key=api_key))
            for sname in strategies:
                art_dir = tmp_dir / f"layer2_{sname}"
                proc = runner(
                    build_layer2_cmd(
                        resolved_aiperf,
                        model_id,
                        base_url,
                        proto["layer2_serving"],
                        art_dir,
                        tokenizer=tokenizer,
                        api_key=api_key,
                    )
                )
                export_json = art_dir / "profile_export_aiperf.json"
                if proc.returncode != 0 or not export_json.is_file():
                    raise RuntimeError(
                        f"Layer 2 ({sname}) failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}"
                    )
                l2_results[sname] = parse_layer2_export(load_json(export_json), fetch_fn(base_url))
            ledger["layer2"] = l2_results

        if layer in ("3", "all"):
            proc = runner(
                build_layer3_cmd(
                    xedeek_bin or resolve_xedeek_binary(repo_root),
                    base_url,
                    model_id,
                    proto["layer3_qualify"],
                    server_pid=server_pid,
                    api_key=api_key,
                )
            )
            stdout = (proc.stdout or "").strip()
            if proc.returncode != 0 or not stdout:
                raise RuntimeError(
                    f"Layer 3 failed (rc={proc.returncode}): {(proc.stderr or stdout)[-800:]}"
                )
            ledger["layer3"] = parse_layer3_report(json.loads(stdout))

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ledger_path


def discover_ledgers(repo_root: Path) -> list[tuple[str, str, Path, dict[str, Any]]]:
    results_dir = repo_root / RESULTS_REL_DIR
    if not results_dir.is_dir():
        return []
    return [
        (p.parent.name, p.stem, p, load_json(p))
        for p in sorted(results_dir.glob("*/*.json"))
        if p.is_file()
    ]


def _fmt(val: Any, suffix: str = "", digits: int = 1) -> str:
    return f"`{val:,.{digits}f}{suffix}`" if _is_num(val) else "—"


def render_matrix_markdown(
    matrix: Mapping[str, Any], ledgers: Sequence[tuple[str, str, Path, dict[str, Any]]]
) -> str:
    """Deterministically render Layer 1/2/3 tables from tracked ledgers."""
    sha = compute_protocol_sha256(matrix)
    l1_cfg, l2_cfg, l3_cfg = (matrix["protocol"][k] for k in PROTOCOL_KEYS)
    models = matrix["models"]
    order = {mid: i for i, mid in enumerate(models)}
    ordered = sorted(ledgers, key=lambda x: (x[0], order.get(x[1], 999), x[1]))

    l1_lines = [
        f"Locked protocol SHA-256: `{sha[:12]}` (source: `benchmarks/matrix.json`).",
        "",
        "### Layer 1: Hardware Roofline — Pure Only (`xedeek bench`, `spec = off`)",
        "",
        f"Cold salted prompts (`--pp {','.join(str(x) for x in l1_cfg['pp'])} --tg {l1_cfg['tg']} "
        f"--depth {','.join(str(x) for x in l1_cfg['depth'])} --warmup {l1_cfg['warmup']} "
        f"--repetitions {l1_cfg['repetitions']} --cache-mode {l1_cfg['cache_mode']}`):",
        "",
        "| Model | Quant | Host | Cold Load | `pp512` | `pp2048` | `tg128@d0` | `tg128@d4096` | Peak VRAM |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    l1_rows = []
    for host, mid, _, ledger in ordered:
        l1 = ledger.get("layer1")
        if not isinstance(l1, Mapping) or mid not in models:
            continue
        spec = models[mid]
        pf = l1.get("prefill_tok_s") if isinstance(l1.get("prefill_tok_s"), Mapping) else {}
        dc = l1.get("decode_tok_s") if isinstance(l1.get("decode_tok_s"), Mapping) else {}
        l1_rows.append(
            f"| [`{spec['display_name']}`](https://huggingface.co/{spec['hf_repo']}) | `{spec['quant']}` | `{host}` | "
            f"{_fmt(l1.get('load_s'), ' s')} | {_fmt(pf.get('pp512'), ' tok/s')} | {_fmt(pf.get('pp2048'), ' tok/s')} | "
            f"{_fmt(dc.get('tg128@d0'), ' tok/s')} | {_fmt(dc.get('tg128@d4096'), ' tok/s')} | {_fmt(l1.get('peak_vram_gib'), ' GiB', 2)} |"
        )
    l1_lines.extend(
        l1_rows or ["| _Pending live matrix ledgers_ | — | — | — | — | — | — | — | — |"]
    )

    l2_lines = [
        "",
        f"### Layer 2: Real-Workload Speculative Decoding (`{l2_cfg['tool']} {l2_cfg['public_dataset']}`, `B={l2_cfg['concurrency']}`)",
        "",
        f"Locked dataset (`--public-dataset {l2_cfg['public_dataset']} --tokenizer {l2_cfg['tokenizer']} "
        f"--warmup-request-count {l2_cfg['warmup_requests']} --request-count {l2_cfg['requests']} "
        f"--random-seed {l2_cfg['seed']}`, `temperature={l2_cfg['temperature']}`, `max_tokens={l2_cfg['max_tokens']}`):",
        "",
        "| Model | Strategy | Host | TTFT p50 | ITL p50 | User tok/s (p50 / mean) | Sys tok/s | Accept / T/STP | Speedup vs Pure |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    l2_rows = []
    for host, mid, _, ledger in ordered:
        l2 = ledger.get("layer2")
        if not isinstance(l2, Mapping) or mid not in models:
            continue
        spec = models[mid]
        pure_m = l2.get("pure") if isinstance(l2.get("pure"), Mapping) else {}
        pure_u = pure_m.get("tok_s_per_user_mean") or pure_m.get("tok_s_per_user_p50")
        for sname in spec["strategies"]:
            m = l2.get(sname)
            if not isinstance(m, Mapping):
                continue
            p50, mean = m.get("tok_s_per_user_p50"), m.get("tok_s_per_user_mean")
            user_s = (
                f"`{float(p50):.1f} / {float(mean):.1f}`"
                if _is_num(p50) and _is_num(mean)
                else _fmt(mean if mean is not None else p50, " tok/s")
            )
            acc, tps = m.get("accept_rate"), m.get("tokens_per_step")
            spec_s = (
                f"`{float(acc) * 100.0:.1f}% / {float(tps):.2f}`"
                if _is_num(acc) and _is_num(tps)
                else (f"`— / {float(tps):.2f}`" if _is_num(tps) else "—")
            )
            cur_u = mean if _is_num(mean) else p50
            speedup = (
                "`1.00x`"
                if sname == "pure"
                else (
                    f"`{float(cur_u) / float(pure_u):.2f}x`"
                    if _is_num(cur_u) and _is_num(pure_u) and float(pure_u) > 0.0
                    else "—"
                )
            )
            l2_rows.append(
                f"| `{spec['display_name']}` | {STRATEGY_LABELS.get(sname, sname)} | `{host}` | "
                f"{_fmt(m.get('ttft_p50_ms'), ' ms')} | {_fmt(m.get('itl_p50_ms'), ' ms', 2)} | "
                f"{user_s} | {_fmt(m.get('tok_s_total'), ' tok/s')} | {spec_s} | {speedup} |"
            )
    l2_lines.extend(
        l2_rows or ["| _Pending live matrix ledgers_ | — | — | — | — | — | — | — | — |"]
    )

    l3_lines: list[str] = []
    l3_entries = [
        (h, mid, ld["layer3"])
        for h, mid, _, ld in ordered
        if isinstance(ld.get("layer3"), Mapping) and mid in models
    ]
    if l3_entries:
        l3_lines = [
            "",
            f"### Layer 3: Qualification (`{l3_cfg['tool']}`, `--needle-ctx {l3_cfg['needle_ctx']}`)",
            "",
            "| Model | Host | Verdict | Gates | Peak VRAM |",
            "|---|---|---|---|---:|",
            *(
                f"| `{models[mid]['display_name']}` | `{host}` | `{'PASS' if l3.get('ok') else 'FAIL'}` | "
                f"`{sum(bool(v) for v in (l3.get('gates') or {}).values())}/{len(l3.get('gates') or {})}` | "
                f"{_fmt(l3.get('peak_vram_gib'), ' GiB', 2)} |"
                for host, mid, l3 in l3_entries
            ),
        ]
    return "\n".join([*l1_lines, *l2_lines, *l3_lines])


def update_benchmarks_doc(doc_text: str, rendered_block: str) -> str:
    start_idx, end_idx = doc_text.find(MARKER_START), doc_text.find(MARKER_END)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise ValueError(f"Missing {MARKER_START} ... {MARKER_END} markers in docs/BENCHMARKS.md")
    return f"{doc_text[: start_idx + len(MARKER_START)]}\n{rendered_block}\n{doc_text[end_idx:]}"


def check_benchmark_repo(repo_root: Path) -> list[str]:
    """Offline CI drift gate validating matrix, schemas, ledgers, and rendered docs/BENCHMARKS.md."""
    matrix_path = repo_root / MATRIX_REL_PATH
    if not matrix_path.is_file():
        return [f"Missing declarative benchmark spec: {MATRIX_REL_PATH}"]
    matrix = load_json(matrix_path)
    if errors := validate_matrix(matrix):
        return errors

    expected_sha = compute_protocol_sha256(matrix)
    ledgers = discover_ledgers(repo_root)
    for host, stem, path, ledger in ledgers:
        rel = path.relative_to(repo_root)
        errors.extend(
            f"{rel}: {err}"
            for err in validate_ledger(
                ledger, matrix, expected_sha, expected_host=host, expected_model=stem
            )
        )
    errors.extend(validate_repo_schemas(repo_root))

    doc_path = repo_root / BENCHMARKS_DOC_REL_PATH
    if not doc_path.is_file():
        return [*errors, f"Missing benchmark doc: {BENCHMARKS_DOC_REL_PATH}"]
    doc_text = doc_path.read_text(encoding="utf-8")
    try:
        expected_doc = update_benchmarks_doc(doc_text, render_matrix_markdown(matrix, ledgers))
    except ValueError as exc:
        errors.append(str(exc))
    else:
        if doc_text != expected_doc:
            errors.append(
                f"{BENCHMARKS_DOC_REL_PATH} rendered matrix section is out of sync; run `just bench-render`"
            )
    return errors


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Declarative 3-layer XeDeek benchmark tool")
    sub = ap.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="Run locked benchmark layers and write a JSON ledger")
    run_p.add_argument("--model", required=True)
    run_p.add_argument("--host", default="a770-16g-zen4")
    run_p.add_argument("--layer", choices=("1", "2", "3", "all"), default="all")
    run_p.add_argument("--strategy", choices=VALID_STRATEGIES, default=None)
    run_p.add_argument("--base-url", default="http://127.0.0.1:8080")
    run_p.add_argument("--xedeek-bin", default=None)
    run_p.add_argument("--aiperf-bin", default=None)
    run_p.add_argument("--tokenizer", default=None)
    run_p.add_argument("--server-pid", type=int, default=None)
    run_p.add_argument("--api-key", default=None)
    ren_p = sub.add_parser("render", help="Render Layer 1/2/3 Markdown tables from ledgers")
    ren_p.add_argument("--write", action="store_true")
    sub.add_parser("check", help="Offline CI gate: verify matrix, ledgers, and docs/BENCHMARKS.md")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    repo_root = find_repo_root()
    if args.command == "run":
        out_path = run_benchmark(
            repo_root,
            model_id=args.model,
            host=args.host,
            layer=args.layer,
            strategy=args.strategy,
            base_url=args.base_url,
            xedeek_bin=Path(args.xedeek_bin) if args.xedeek_bin else None,
            aiperf_bin=args.aiperf_bin,
            tokenizer=args.tokenizer,
            api_key=args.api_key,
            server_pid=args.server_pid,
        )
        print(f"Wrote benchmark ledger -> {out_path}")
        return 0
    if args.command == "render":
        matrix = load_json(repo_root / MATRIX_REL_PATH)
        if errs := validate_matrix(matrix):
            print("\n".join(f"ERROR: {e}" for e in errs), file=sys.stderr)
            return 1
        rendered = render_matrix_markdown(matrix, discover_ledgers(repo_root))
        if args.write:
            doc_path = repo_root / BENCHMARKS_DOC_REL_PATH
            doc_path.write_text(
                update_benchmarks_doc(doc_path.read_text(encoding="utf-8"), rendered),
                encoding="utf-8",
            )
            print(f"Updated {BENCHMARKS_DOC_REL_PATH}")
        else:
            print(rendered)
        return 0
    if errors := check_benchmark_repo(repo_root):
        print(
            f"ERROR: benchmark matrix drift check failed ({len(errors)} issue(s)):\n"
            + "\n".join(f"  - {e}" for e in errors),
            file=sys.stderr,
        )
        return 1
    matrix = load_json(repo_root / MATRIX_REL_PATH)
    print(
        f"OK [benchmark-matrix]: protocol={compute_protocol_sha256(matrix)[:12]}, models={len(matrix['models'])}, ledgers={len(discover_ledgers(repo_root))}, docs/BENCHMARKS.md in sync."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
