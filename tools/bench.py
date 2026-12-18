#!/usr/bin/env python3
"""Declarative, drift-proof 3-layer XeDeek benchmark orchestrator, renderer, and CI gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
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
    blob = json.dumps({k: proto[k] for k in PROTOCOL_KEYS}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _is_int(v: Any) -> TypeGuard[int]:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> TypeGuard[int | float]:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _validate_schema(
    val: Any, sch: Mapping[str, Any], defs: Mapping[str, Any], lbl: str
) -> list[str]:
    if "$ref" in sch:
        return _validate_schema(val, defs[str(sch["$ref"]).removeprefix("#/$defs/")], defs, lbl)
    if "type" in sch:
        ts = [sch["type"]] if isinstance(sch["type"], str) else list(sch["type"])
        ok = (
            ("object" in ts and isinstance(val, Mapping))
            or ("array" in ts and isinstance(val, list))
            or ("string" in ts and isinstance(val, str))
            or ("integer" in ts and _is_int(val))
            or ("number" in ts and _is_num(val))
            or ("boolean" in ts and isinstance(val, bool))
            or ("null" in ts and val is None)
        )
        if not ok:
            return [f"{lbl}: expected {ts}, got {type(val).__name__}"]
    errs: list[str] = []
    if "const" in sch and (val != sch["const"] or type(val) is not type(sch["const"])):
        errs.append(f"{lbl}: must be {sch['const']!r}, got {val!r}")
    if "enum" in sch and val not in sch["enum"]:
        errs.append(f"{lbl}: {val!r} not in {sch['enum']}")
    if isinstance(val, str):
        if "minLength" in sch and len(val.strip()) < sch["minLength"]:
            errs.append(f"{lbl}: minLength={sch['minLength']}")
        if "pattern" in sch and not re.fullmatch(sch["pattern"], val):
            errs.append(f"{lbl}: pattern mismatch")
    if _is_num(val):
        if "minimum" in sch and val < sch["minimum"]:
            errs.append(f"{lbl}: {val} < {sch['minimum']}")
        if "exclusiveMinimum" in sch and val <= sch["exclusiveMinimum"]:
            errs.append(f"{lbl}: {val} <= {sch['exclusiveMinimum']}")
        if "maximum" in sch and val > sch["maximum"]:
            errs.append(f"{lbl}: {val} > {sch['maximum']}")
    if isinstance(val, list):
        if "minItems" in sch and len(val) < sch["minItems"]:
            errs.append(f"{lbl}: minItems={sch['minItems']}")
        if sch.get("uniqueItems") and len(set(val)) != len(val):
            errs.append(f"{lbl}: items must be unique")
        if "items" in sch:
            for i, it in enumerate(val):
                errs.extend(_validate_schema(it, sch["items"], defs, f"{lbl}[{i}]"))
    if isinstance(val, Mapping):
        if "minProperties" in sch and len(val) < sch["minProperties"]:
            errs.append(f"{lbl}: minProperties={sch['minProperties']}")
        errs.extend(f"{lbl}: missing {k!r}" for k in sch.get("required", ()) if k not in val)
        props, addl = sch.get("properties", {}), sch.get("additionalProperties", True)
        if addl is False and (extra := sorted(set(val) - set(props))):
            errs.append(f"{lbl}: unexpected keys {extra}")
        for k, v in val.items():
            if "propertyNames" in sch:
                errs.extend(_validate_schema(k, sch["propertyNames"], defs, f"{lbl}.{k}"))
            if k in props:
                errs.extend(_validate_schema(v, props[k], defs, f"{lbl}.{k}"))
            elif isinstance(addl, Mapping):
                errs.extend(_validate_schema(v, addl, defs, f"{lbl}.{k}"))
    return errs


def _load_schema(repo_root: Path | None = None) -> dict[str, Any]:
    return load_json((repo_root or find_repo_root()) / SCHEMA_REL_PATH)


def validate_matrix(
    matrix: Mapping[str, Any], schema: Mapping[str, Any] | None = None
) -> list[str]:
    sch = schema or _load_schema()
    errs = _validate_schema(matrix, sch, sch.get("$defs", {}), "matrix")
    if isinstance(models := matrix.get("models"), Mapping):
        for mid, spec in models.items():
            if (
                isinstance(spec, Mapping)
                and isinstance(s := spec.get("strategies"), list)
                and s
                and s[0] != "pure"
            ):
                errs.append(f"matrix.models.{mid}.strategies must start with 'pure'")
    return errs


def validate_ledger(
    ledger: Mapping[str, Any],
    matrix: Mapping[str, Any],
    expected_sha: str,
    *,
    expected_host: str | None = None,
    expected_model: str | None = None,
    schema: Mapping[str, Any] | None = None,
) -> list[str]:
    sch = schema or _load_schema()
    defs = sch.get("$defs", {})
    errs = _validate_schema(ledger, defs["LedgerResult"], defs, "ledger")
    mid, host, models = ledger.get("model"), ledger.get("host"), matrix.get("models", {})
    if not (isinstance(mid, str) and mid in models):
        errs.append(f"unknown ledger model {mid!r}")
    if expected_model is not None and mid != expected_model:
        errs.append(f"ledger model {mid!r} mismatches stem {expected_model!r}")
    if expected_host is not None and host != expected_host:
        errs.append(f"ledger host {host!r} mismatches dir {expected_host!r}")
    if (got_sha := ledger.get("protocol_sha256")) != expected_sha:
        errs.append(f"protocol_sha256 drift: got {got_sha!r}, expected {expected_sha!r}")
    if isinstance(l2 := ledger.get("layer2"), Mapping) and isinstance(mid, str) and mid in models:
        allowed = set(models[mid]["strategies"])
        for s in l2:
            if s not in allowed:
                errs.append(f"ledger layer2 strategy {s!r} not declared for {mid!r}")
    return errs


def validate_repo_schemas(repo_root: Path) -> list[str]:
    sp = repo_root / SCHEMA_REL_PATH
    if not sp.is_file():
        return []
    sch = load_json(sp)
    defs = sch["$defs"]
    errs = _validate_schema(load_json(repo_root / MATRIX_REL_PATH), sch, defs, "matrix")
    if (allowed := set(defs["Strategy"]["enum"])) != set(VALID_STRATEGIES):
        errs.append(f"Strategy enum drift: {sorted(allowed)} vs {sorted(VALID_STRATEGIES)}")
    for host, stem, _, ledger in discover_ledgers(repo_root):
        errs.extend(_validate_schema(ledger, defs["LedgerResult"], defs, f"ledger[{host}/{stem}]"))
    return errs


def _default_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    env = build_subprocess_env(os.environ)
    return subprocess.run(list(cmd), capture_output=True, text=True, check=False, env=env)


def resolve_xedeek_binary(repo_root: Path, explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified --xedeek-bin does not exist: {p}")
    if on_path := shutil.which("xedeek"):
        return Path(on_path)
    if (rel := repo_root / "target" / "release" / "xedeek").is_file():
        return rel
    raise FileNotFoundError(f"`xedeek` binary not found in PATH or at {rel}")


def _stat(raw: Mapping[str, Any], key: str, field: str) -> float | None:
    obj = raw.get(key)
    if isinstance(obj, Mapping) and obj.get(field) is not None:
        return round(float(obj[field]), 2)
    return None


def _copy_peak_mem(src: Mapping[str, Any], dst: dict[str, Any]) -> None:
    for sk, dk in (("peak_drm_vram_gib", "peak_vram_gib"), ("peak_rss_gib", "peak_rss_gib")):
        if src.get(sk) is not None:
            dst[dk] = round(float(src[sk]), 2)


def parse_layer1_report(raw: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"load_s": round(float(raw.get("load_ms", 0.0)) / 1000.0, 2)}
    for k in ("prefill", "decode"):
        fk = f"{k}_tok_s"
        rows = [p for p in raw.get(k, []) if isinstance(p, Mapping) and "label" in p and fk in p]
        out[fk] = {str(p["label"]): round(float(p[fk]), 2) for p in rows}
    if isinstance(peak := raw.get("peak_memory"), Mapping):
        _copy_peak_mem(peak, out)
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
    if not isinstance(metrics, Mapping):
        return out
    if isinstance(spec := metrics.get("speculative"), Mapping):
        if (prop := int(spec.get("proposed_total") or 0)) > 0:
            out["accept_rate"] = round(int(spec.get("accepted_total") or 0) / prop, 4)
        if _is_num(tps := spec.get("tokens_per_step")) and float(tps) > 0.0:
            out["tokens_per_step"] = round(float(tps), 2)
    if (
        isinstance(hw := metrics.get("hardware"), Mapping)
        and hw.get("gpu_vram_resident_bytes") is not None
    ):
        out["vram_gib"] = round(float(hw["gpu_vram_resident_bytes"]) / (1024.0**3), 2)
    return out


def parse_layer3_report(raw: Mapping[str, Any]) -> dict[str, Any]:
    g = raw.get("gates")
    gates = (
        {str(k): bool(v.get("passed")) for k, v in g.items() if isinstance(v, Mapping)}
        if isinstance(g, Mapping)
        else {}
    )
    out: dict[str, Any] = {
        "ok": bool(raw.get("ok")),
        "flags": list(raw.get("flags", [])),
        "gates": gates,
    }
    _copy_peak_mem(raw, out)
    return out


def fetch_server_metrics(base_url: str, *, api_key: str | None = None) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported URL (expected http:// or https://): {base_url}")
    hdrs = {"Accept": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/metrics", headers=hdrs)
        with urllib.request.urlopen(req, timeout=5.0) as r:
            body = json.loads(r.read().decode("utf-8")) if r.status == 200 else {}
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

    spec, proto = matrix["models"][model_id], matrix["protocol"]
    proto_sha = compute_protocol_sha256(matrix)
    ledger_path = repo_root / RESULTS_REL_DIR / host / f"{model_id}.json"
    existing = load_json(ledger_path) if ledger_path.is_file() else {}
    ledger: dict[str, Any] = existing if existing.get("protocol_sha256") == proto_sha else {}
    git = runner(["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"])
    sha = ((git.stdout or "").strip() if git.returncode == 0 else "") or "unknown"
    ledger.update(
        schema_version=1,
        model=model_id,
        host=host,
        protocol_sha256=proto_sha,
        git_sha=sha,
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        hardware={"host_label": matrix.get("hosts", {}).get(host, {}).get("label", host)},
    )
    url = base_url.rstrip("/")

    with tempfile.TemporaryDirectory(prefix=f"xedeek-matrix-{model_id}-") as tmp:
        td = Path(tmp)
        if layer in ("1", "all"):
            l1, out = proto["layer1_hardware"], td / "layer1.json"
            xbin = str(xedeek_bin or resolve_xedeek_binary(repo_root))
            cmd = [
                xbin,
                "bench",
                model_id,
                "--pp",
                ",".join(map(str, l1["pp"])),
                "--tg",
                str(l1["tg"]),
            ]
            cmd += ["--depth", ",".join(map(str, l1["depth"])), "--warmup", str(l1["warmup"])]
            cmd += ["--repetitions", str(l1["repetitions"]), "--cache-mode", str(l1["cache_mode"])]
            cmd += ["--max-ctx", str(spec["max_ctx"]), "--vram-cap-gb", str(spec["vram_cap_gb"])]
            cmd += ["--format", "json", "--json-out", str(out)]
            proc = runner(cmd)
            if proc.returncode != 0 or not out.is_file():
                err = (proc.stderr or proc.stdout)[-800:]
                raise RuntimeError(f"Layer 1 failed (rc={proc.returncode}): {err}")
            ledger["layer1"] = parse_layer1_report(load_json(out))

        if layer in ("2", "all"):
            abin = aiperf_bin or shutil.which("aiperf")
            if not abin:
                raise FileNotFoundError("`aiperf` not found in PATH")
            strats = [strategy] if strategy else list(spec["strategies"])
            for s in strats:
                if s not in spec["strategies"]:
                    raise ValueError(f"Strategy {s!r} not declared for {model_id!r}")
            l2, l2_res = proto["layer2_serving"], dict(ledger.get("layer2", {}))
            fetch = metrics_fetcher or (lambda u: fetch_server_metrics(u, api_key=api_key))
            tok = tokenizer or str(l2.get("tokenizer") or "builtin")
            for sname in strats:
                art = td / f"layer2_{sname}"
                cmd = [abin, "profile", "--model", model_id, "--url", url]
                cmd += [
                    "--endpoint-type",
                    str(l2["endpoint_type"]),
                    "--public-dataset",
                    str(l2["public_dataset"]),
                ]
                cmd += [
                    "--concurrency",
                    str(l2["concurrency"]),
                    "--warmup-request-count",
                    str(l2["warmup_requests"]),
                ]
                cmd += [
                    "--request-count",
                    str(l2["requests"]),
                    "--random-seed",
                    str(l2["seed"]),
                    "--tokenizer",
                    tok,
                ]
                cmd += [
                    "--extra-inputs",
                    f"temperature:{l2['temperature']}",
                    "--extra-inputs",
                    f"max_tokens:{l2['max_tokens']}",
                ]
                cmd += ["--ui-type", "none", "--artifact-dir", str(art)]
                if l2.get("streaming"):
                    cmd.append("--streaming")
                if l2.get("use_server_token_count"):
                    cmd.append("--use-server-token-count")
                if api_key:
                    cmd += ["--api-key", api_key]
                proc = runner(cmd)
                exp = art / "profile_export_aiperf.json"
                if proc.returncode != 0 or not exp.is_file():
                    err = (proc.stderr or proc.stdout)[-800:]
                    raise RuntimeError(f"Layer 2 ({sname}) failed (rc={proc.returncode}): {err}")
                l2_res[sname] = parse_layer2_export(load_json(exp), fetch(base_url))
            ledger["layer2"] = l2_res

        if layer in ("3", "all"):
            xbin = str(xedeek_bin or resolve_xedeek_binary(repo_root))
            cmd = [xbin, "--json", "qualify", "--base-url", url, "--model", model_id]
            cmd += ["--needle-ctx", str(proto["layer3_qualify"]["needle_ctx"])]
            if server_pid is not None:
                cmd += ["--server-pid", str(server_pid)]
            if api_key:
                cmd += ["--api-key", api_key]
            proc = runner(cmd)
            stdout = (proc.stdout or "").strip()
            if proc.returncode != 0 or not stdout:
                err = (proc.stderr or stdout)[-800:]
                raise RuntimeError(f"Layer 3 failed (rc={proc.returncode}): {err}")
            ledger["layer3"] = parse_layer3_report(json.loads(stdout))

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ledger_path


def discover_ledgers(repo_root: Path) -> list[tuple[str, str, Path, dict[str, Any]]]:
    d = repo_root / RESULTS_REL_DIR
    if not d.is_dir():
        return []
    return [
        (p.parent.name, p.stem, p, load_json(p)) for p in sorted(d.glob("*/*.json")) if p.is_file()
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
    pending = ["| _Pending live matrix ledgers_ | — | — | — | — | — | — | — | — |"]
    l1_rows, l2_rows, l3_rows = [], [], []

    for host, mid, _, ledger in sorted(ledgers, key=lambda x: (x[0], order.get(x[1], 999), x[1])):
        if mid not in models:
            continue
        spec = models[mid]
        if isinstance(l1 := ledger.get("layer1"), Mapping):
            pf = l1.get("prefill_tok_s") if isinstance(l1.get("prefill_tok_s"), Mapping) else {}
            dc = l1.get("decode_tok_s") if isinstance(l1.get("decode_tok_s"), Mapping) else {}
            l1_rows.append(
                f"| [`{spec['display_name']}`](https://huggingface.co/{spec['hf_repo']}) | `{spec['quant']}` | `{host}` | "
                f"{_fmt(l1.get('load_s'), ' s')} | {_fmt(pf.get('pp512'), ' tok/s')} | {_fmt(pf.get('pp2048'), ' tok/s')} | "
                f"{_fmt(dc.get('tg128@d0'), ' tok/s')} | {_fmt(dc.get('tg128@d4096'), ' tok/s')} | {_fmt(l1.get('peak_vram_gib'), ' GiB', 2)} |"
            )
        if isinstance(l2 := ledger.get("layer2"), Mapping):
            pure = l2.get("pure") if isinstance(l2.get("pure"), Mapping) else {}
            pure_u = pure.get("tok_s_per_user_mean") or pure.get("tok_s_per_user_p50")
            for sn in spec["strategies"]:
                if not isinstance(m := l2.get(sn), Mapping):
                    continue
                p50, mean = m.get("tok_s_per_user_p50"), m.get("tok_s_per_user_mean")
                acc, tps = m.get("accept_rate"), m.get("tokens_per_step")
                if _is_num(p50) and _is_num(mean):
                    user_s = f"`{float(p50):.1f} / {float(mean):.1f}`"
                else:
                    user_s = _fmt(mean if mean is not None else p50, " tok/s")
                if _is_num(acc) and _is_num(tps):
                    spec_s = f"`{float(acc) * 100.0:.1f}% / {float(tps):.2f}`"
                else:
                    spec_s = f"`— / {float(tps):.2f}`" if _is_num(tps) else "—"
                cur_u = mean if _is_num(mean) else p50
                if sn == "pure":
                    spd = "`1.00x`"
                elif _is_num(cur_u) and _is_num(pure_u) and float(pure_u) > 0.0:
                    spd = f"`{float(cur_u) / float(pure_u):.2f}x`"
                else:
                    spd = "—"
                l2_rows.append(
                    f"| `{spec['display_name']}` | {STRATEGY_LABELS.get(sn, sn)} | `{host}` | "
                    f"{_fmt(m.get('ttft_p50_ms'), ' ms')} | {_fmt(m.get('itl_p50_ms'), ' ms', 2)} | "
                    f"{user_s} | {_fmt(m.get('tok_s_total'), ' tok/s')} | {spec_s} | {spd} |"
                )
        if isinstance(l3 := ledger.get("layer3"), Mapping):
            g = l3.get("gates") or {}
            verdict = "PASS" if l3.get("ok") else "FAIL"
            vram = _fmt(l3.get("peak_vram_gib"), " GiB", 2)
            l3_rows.append(
                f"| `{spec['display_name']}` | `{host}` | `{verdict}` | `{sum(map(bool, g.values()))}/{len(g)}` | {vram} |"
            )

    pp_s, dep_s = ",".join(map(str, l1_cfg["pp"])), ",".join(map(str, l1_cfg["depth"]))
    lines = [
        f"Locked protocol SHA-256: `{sha[:12]}` (source: `benchmarks/matrix.json`).",
        "",
        "### Layer 1: Hardware Roofline — Pure Only (`xedeek bench`, `spec = off`)",
        "",
        f"Cold salted prompts (`--pp {pp_s} --tg {l1_cfg['tg']} --depth {dep_s} --warmup {l1_cfg['warmup']} "
        f"--repetitions {l1_cfg['repetitions']} --cache-mode {l1_cfg['cache_mode']}`):",
        "",
        "| Model | Quant | Host | Cold Load | `pp512` | `pp2048` | `tg128@d0` | `tg128@d4096` | Peak VRAM |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *(l1_rows or pending),
        "",
        f"### Layer 2: Real-Workload Speculative Decoding (`{l2_cfg['tool']} {l2_cfg['public_dataset']}`, `B={l2_cfg['concurrency']}`)",
        "",
        f"Locked dataset (`--public-dataset {l2_cfg['public_dataset']} --tokenizer {l2_cfg['tokenizer']} "
        f"--warmup-request-count {l2_cfg['warmup_requests']} --request-count {l2_cfg['requests']} "
        f"--random-seed {l2_cfg['seed']}`, `temperature={l2_cfg['temperature']}`, `max_tokens={l2_cfg['max_tokens']}`):",
        "",
        "| Model | Strategy | Host | TTFT p50 | ITL p50 | User tok/s (p50 / mean) | Sys tok/s | Accept / T/STP | Speedup vs Pure |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *(l2_rows or pending),
    ]
    if l3_rows:
        lines += [
            "",
            f"### Layer 3: Qualification (`{l3_cfg['tool']}`, `--needle-ctx {l3_cfg['needle_ctx']}`)",
            "",
            "| Model | Host | Verdict | Gates | Peak VRAM |",
            "|---|---|---|---|---:|",
            *l3_rows,
        ]
    return "\n".join(lines)


def update_benchmarks_doc(doc_text: str, rendered_block: str) -> str:
    s, e = doc_text.find(MARKER_START), doc_text.find(MARKER_END)
    if s == -1 or e == -1 or e < s:
        raise ValueError(f"Missing {MARKER_START} ... {MARKER_END} markers in docs/BENCHMARKS.md")
    return f"{doc_text[: s + len(MARKER_START)]}\n{rendered_block}\n{doc_text[e:]}"


def check_benchmark_repo(repo_root: Path) -> list[str]:
    """Offline CI drift gate validating matrix, schemas, ledgers, and rendered docs/BENCHMARKS.md."""
    mp = repo_root / MATRIX_REL_PATH
    if not mp.is_file():
        return [f"Missing declarative benchmark spec: {MATRIX_REL_PATH}"]
    matrix = load_json(mp)
    if errs := validate_matrix(matrix):
        return errs
    sha, ledgers = compute_protocol_sha256(matrix), discover_ledgers(repo_root)
    for host, stem, path, ledger in ledgers:
        rel = path.relative_to(repo_root)
        lerrs = validate_ledger(ledger, matrix, sha, expected_host=host, expected_model=stem)
        errs.extend(f"{rel}: {e}" for e in lerrs)
    errs.extend(validate_repo_schemas(repo_root))
    doc_path = repo_root / BENCHMARKS_DOC_REL_PATH
    if not doc_path.is_file():
        return [*errs, f"Missing benchmark doc: {BENCHMARKS_DOC_REL_PATH}"]
    doc_text = doc_path.read_text(encoding="utf-8")
    try:
        expected = update_benchmarks_doc(doc_text, render_matrix_markdown(matrix, ledgers))
    except ValueError as exc:
        errs.append(str(exc))
    else:
        if doc_text != expected:
            errs.append(
                f"{BENCHMARKS_DOC_REL_PATH} rendered matrix section is out of sync; run `just bench-render`"
            )
    return errs


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Declarative 3-layer XeDeek benchmark tool")
    sub = ap.add_subparsers(dest="command", required=True)
    rp = sub.add_parser("run", help="Run locked benchmark layers and write a JSON ledger")
    rp.add_argument("--model", required=True)
    rp.add_argument("--host", default="a770-16g-zen4")
    rp.add_argument("--layer", choices=("1", "2", "3", "all"), default="all")
    rp.add_argument("--strategy", choices=VALID_STRATEGIES, default=None)
    rp.add_argument("--base-url", default="http://127.0.0.1:8080")
    for opt in ("--xedeek-bin", "--aiperf-bin", "--tokenizer", "--api-key"):
        rp.add_argument(opt, default=None)
    rp.add_argument("--server-pid", type=int, default=None)
    sub.add_parser("render", help="Render Layer 1/2/3 Markdown tables").add_argument(
        "--write", action="store_true"
    )
    sub.add_parser("check", help="Offline CI gate: verify matrix, ledgers, and docs/BENCHMARKS.md")

    args, root = ap.parse_args(argv), find_repo_root()
    if args.command == "run":
        xbin = Path(args.xedeek_bin) if args.xedeek_bin else None
        out = run_benchmark(
            root,
            model_id=args.model,
            host=args.host,
            layer=args.layer,
            strategy=args.strategy,
            base_url=args.base_url,
            xedeek_bin=xbin,
            aiperf_bin=args.aiperf_bin,
            tokenizer=args.tokenizer,
            api_key=args.api_key,
            server_pid=args.server_pid,
        )
        print(f"Wrote benchmark ledger -> {out}")
        return 0
    if args.command == "render":
        matrix = load_json(root / MATRIX_REL_PATH)
        if errs := validate_matrix(matrix):
            print("\n".join(f"ERROR: {e}" for e in errs), file=sys.stderr)
            return 1
        rendered = render_matrix_markdown(matrix, discover_ledgers(root))
        if args.write:
            dp = root / BENCHMARKS_DOC_REL_PATH
            dp.write_text(
                update_benchmarks_doc(dp.read_text(encoding="utf-8"), rendered), encoding="utf-8"
            )
            print(f"Updated {BENCHMARKS_DOC_REL_PATH}")
        else:
            print(rendered)
        return 0
    if errs := check_benchmark_repo(root):
        body = "\n".join(f"  - {e}" for e in errs)
        print(
            f"ERROR: benchmark matrix drift check failed ({len(errs)} issue(s)):\n{body}",
            file=sys.stderr,
        )
        return 1
    matrix = load_json(root / MATRIX_REL_PATH)
    sha, n_m, n_l = (
        compute_protocol_sha256(matrix)[:12],
        len(matrix["models"]),
        len(discover_ledgers(root)),
    )
    print(
        f"OK [benchmark-matrix]: protocol={sha}, models={n_m}, ledgers={n_l}, docs/BENCHMARKS.md in sync."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
