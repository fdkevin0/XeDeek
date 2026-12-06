#!/usr/bin/env python3
"""Unified XeDeek performance & correctness benchmark runner powered by `aiperf`.

Merges Tier A (Synthetic Random Floor B=1 / B=4 / Long-ISL), Tier B (Random
Multi-Turn Conversation), and optional native `xedeek qualify` correctness gates
into a single command with both a visual terminal report and structured JSON
output for LLM-assisted optimization decisions.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SUITE_DEFAULTS: dict[str, dict[str, Any]] = {
    "a1": {
        "label": "Tier A: Random B=1",
        "tier": "A",
        "concurrency": 1,
        "isl": 512,
        "osl": 256,
        "request_count": 8,
        "warmup": 2,
        "multi_turn": False,
    },
    "a4": {
        "label": "Tier A: Random B=4",
        "tier": "A",
        "concurrency": 4,
        "isl": 512,
        "osl": 256,
        "request_count": 16,
        "warmup": 4,
        "multi_turn": False,
    },
    "a1_long": {
        "label": "Tier A: Random 4K B=1",
        "tier": "A",
        "concurrency": 1,
        "isl": 4096,
        "osl": 256,
        "request_count": 4,
        "warmup": 1,
        "multi_turn": False,
    },
    "b": {
        "label": "Tier B: Multi-Turn B=4",
        "tier": "B",
        "concurrency": 4,
        "isl": 256,
        "osl": 256,
        "shared_sys": 512,
        "num_sessions": 8,
        "turns_mean": 4,
        "multi_turn": True,
    },
}


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in (here.parent, *here.parents):
        if (p / "Cargo.toml").is_file() and (p / "tools").is_dir():
            return p
    return Path.cwd()


def xdg_config_dir(env: Mapping[str, str] | None = None) -> Path:
    src = os.environ if env is None else env
    xdg = src.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".config"
    return base / "xedeek"


def xdg_models_dir(env: Mapping[str, str] | None = None) -> Path:
    src = os.environ if env is None else env
    xdg = src.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".local" / "share"
    return base / "xedeek" / "models"


def resolve_tokenizer_dir(
    repo_root: Path,
    models_config: Path | None,
    daemon_config: Path | None,
    model: str,
    explicit: str | None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    if explicit:
        p = Path(explicit)
        return p.parent if p.is_file() else p
    src = os.environ if env is None else env
    cfg_dir = xdg_config_dir(src)
    models_path = models_config or (cfg_dir / "models.json")
    daemon_path = daemon_config or (cfg_dir / "daemon.json")
    env_models_dir = src.get("XEDEEK_MODELS_DIR", "").strip()
    if env_models_dir:
        models_dir = Path(env_models_dir)
    else:
        models_dir = xdg_models_dir(src)
        if daemon_path.is_file():
            dcfg = json.loads(daemon_path.read_text(encoding="utf-8"))
            raw_dir = dcfg.get("models_dir", "")
            if raw_dir:
                p = Path(raw_dir)
                models_dir = p if p.is_absolute() else (daemon_path.parent / p).resolve()
    if models_path.is_file():
        reg = json.loads(models_path.read_text(encoding="utf-8"))
        entry = reg.get(model, {}) if isinstance(reg, dict) else {}
        if isinstance(entry, dict):
            target_rel = entry.get("tokenizer") or entry.get("model")
            if target_rel:
                tok_path = Path(target_rel)
                if not tok_path.is_absolute():
                    tok_path = models_dir / tok_path
                return tok_path.parent if tok_path.is_file() else tok_path
    fallback = (models_dir / model).resolve()
    return fallback if fallback.is_dir() else (repo_root / "models" / model).resolve()


def prepare_disposable_daemon_config(
    src_cfg: Mapping[str, Any],
    *,
    src_daemon_dir: Path,
    port: int,
    socket_path: Path,
    model_name: str,
    max_batch_size: int,
    moe_cpu_threads: int,
) -> dict[str, Any]:
    """Build an isolated disposable `daemon.json`, absolutizing any relative `models_dir`."""
    dcfg = dict(src_cfg)
    raw_dir = dcfg.get("models_dir", "")
    if isinstance(raw_dir, str) and raw_dir.strip():
        p = Path(raw_dir)
        if not p.is_absolute():
            dcfg["models_dir"] = str((src_daemon_dir / p).resolve())
    dcfg.update(
        {
            "host": "127.0.0.1",
            "port": port,
            "socket_path": str(socket_path),
            "default_model": model_name,
            "max_batch_size": max_batch_size,
            "moe_cpu_threads": moe_cpu_threads,
        }
    )
    return dcfg


def _tail_log(log_path: Path | None, max_chars: int = 2000) -> str:
    if log_path is None or not log_path.is_file():
        return ""
    try:
        content = log_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    if not content:
        return ""
    tail = content[-max_chars:]
    return f"\n--- {log_path.name} (tail) ---\n{tail}"


def wait_ready(
    base_url: str,
    timeout_s: float = 120.0,
    *,
    proc: subprocess.Popen[str] | None = None,
    log_path: Path | None = None,
) -> None:
    deadline = time.monotonic() + timeout_s
    url = _validate_http_url(f"{base_url.rstrip('/')}/ready")
    while time.monotonic() < deadline:
        if proc is not None:
            rc = proc.poll()
            if rc is not None:
                raise RuntimeError(
                    f"Disposable XeDeek daemon exited early with code {rc} before {url} became ready."
                    f"{_tail_log(log_path)}"
                )
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(
        f"Server did not become ready at {url} within {timeout_s:.0f}s{_tail_log(log_path)}"
    )


def _validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported URL (expected http:// or https://): {url}")
    return url


def fetch_server_metrics(
    base_url: str,
    *,
    api_key: str | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Query `GET /api/metrics` JSON from a live XeDeek server (spawned or `--url` attached)."""
    url = _validate_http_url(f"{base_url.rstrip('/')}/api/metrics")
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status != 200:
                print(
                    f"[xedeek-benchmark] Warning: GET {url} returned HTTP {resp.status}",
                    file=sys.stderr,
                    flush=True,
                )
                return {}
            payload = json.loads(resp.read().decode("utf-8"))
            return payload if isinstance(payload, dict) else {}
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
        print(
            f"[xedeek-benchmark] Warning: failed to fetch {url}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return {}


def _bytes_to_mib(val: Any) -> float | None:
    if isinstance(val, (int, float)) and val >= 0:
        return round(float(val) / (1024.0 * 1024.0), 1)
    return None


def _bytes_to_gib(val: Any) -> float | None:
    if isinstance(val, (int, float)) and val >= 0:
        return round(float(val) / (1024.0 * 1024.0 * 1024.0), 3)
    return None


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def extract_server_provenance(
    metrics: dict[str, Any],
    *,
    qualify_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract normalized runtime, hardware, and speculative provenance from `/api/metrics`."""
    if not metrics and not qualify_result:
        return {}

    runtime = _as_dict(metrics.get("runtime"))
    hardware = _as_dict(metrics.get("hardware"))
    spec = _as_dict(metrics.get("speculative"))
    last = _as_dict(metrics.get("last"))

    info: dict[str, Any] = {}
    if runtime:
        if runtime.get("model_name"):
            info["model_name"] = str(runtime["model_name"])
        if runtime.get("moe_quant"):
            info["moe_quant"] = str(runtime["moe_quant"])
        if runtime.get("max_ctx") is not None:
            info["max_ctx"] = int(runtime["max_ctx"])
        if runtime.get("hot_cap") is not None:
            info["hot_cap"] = int(runtime["hot_cap"])
        if runtime.get("num_experts") is not None:
            info["num_experts"] = int(runtime["num_experts"])
        if runtime.get("dflash2_enabled") is not None:
            info["spec"] = bool(runtime["dflash2_enabled"])
        vram_used_mib = _bytes_to_mib(runtime.get("vram_used_bytes"))
        if vram_used_mib is not None:
            info["vram_used_mib"] = vram_used_mib
        vram_cap_mib = _bytes_to_mib(runtime.get("vram_cap_bytes"))
        if vram_cap_mib is not None:
            info["vram_cap_mib"] = vram_cap_mib

    hw_out: dict[str, Any] = {}
    drm_vram_gib = _bytes_to_gib(hardware.get("gpu_vram_resident_bytes"))
    if drm_vram_gib is not None:
        hw_out["drm_vram_gib"] = drm_vram_gib
    drm_gtt_gib = _bytes_to_gib(hardware.get("gpu_gtt_resident_bytes"))
    if drm_gtt_gib is not None:
        hw_out["drm_gtt_gib"] = drm_gtt_gib
    if hardware.get("drm_gtt_spill_mb") is not None:
        hw_out["drm_gtt_spill_mb"] = round(float(hardware["drm_gtt_spill_mb"]), 3)
    if hardware.get("gpu_clock_mhz") is not None:
        hw_out["gpu_clock_mhz"] = int(hardware["gpu_clock_mhz"])
    if hardware.get("gpu_temp_pkg_c") is not None:
        hw_out["gpu_temp_pkg_c"] = round(float(hardware["gpu_temp_pkg_c"]), 2)
    if qualify_result is not None:
        if qualify_result.get("peak_drm_vram_gib") is not None:
            hw_out["peak_drm_vram_gib"] = round(float(qualify_result["peak_drm_vram_gib"]), 3)
        if qualify_result.get("peak_rss_gib") is not None:
            hw_out["peak_rss_gib"] = round(float(qualify_result["peak_rss_gib"]), 3)
    if hw_out:
        info["hardware"] = hw_out

    spec_out: dict[str, Any] = {}
    proposed = int(spec.get("proposed_total") or 0)
    accepted = int(spec.get("accepted_total") or 0)
    rounds = int(spec.get("verify_rounds_total") or 0)
    if proposed > 0:
        spec_out["accept_rate"] = round(accepted / proposed, 4)
    elif last.get("accept_rate") is not None and float(last["accept_rate"]) > 0.0:
        spec_out["accept_rate"] = round(float(last["accept_rate"]), 4)
    if spec.get("tokens_per_step") is not None and float(spec["tokens_per_step"]) > 0.0:
        spec_out["tokens_per_step"] = round(float(spec["tokens_per_step"]), 2)
    if spec.get("avg_k") is not None and float(spec["avg_k"]) > 0.0:
        spec_out["avg_k"] = round(float(spec["avg_k"]), 2)
    if rounds > 0:
        spec_out["verify_rounds_total"] = rounds
    if spec_out:
        info["speculative"] = spec_out

    return info


def extract_stat(d: dict[str, Any], key: str, field: str = "avg") -> float | None:
    obj = d.get(key)
    if isinstance(obj, dict) and field in obj and obj[field] is not None:
        return round(float(obj[field]), 2)
    return None


def parse_aiperf_export(export_path: Path, suite_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    raw = json.loads(export_path.read_text(encoding="utf-8"))
    return {
        "suite": suite_id,
        "label": spec["label"],
        "tier": spec["tier"],
        "concurrency": spec["concurrency"],
        "isl_avg": extract_stat(raw, "input_sequence_length", "avg"),
        "osl_avg": extract_stat(raw, "output_sequence_length", "avg"),
        "completed_requests": int(raw.get("completed_request_count", {}).get("avg", 0) or 0),
        "error_rate_pct": extract_stat(raw, "request_error_rate", "avg") or 0.0,
        "ttft_ms": {
            "p50": extract_stat(raw, "time_to_first_token", "p50"),
            "p95": extract_stat(raw, "time_to_first_token", "p95"),
            "avg": extract_stat(raw, "time_to_first_token", "avg"),
        },
        "itl_ms": {
            "p50": extract_stat(raw, "inter_token_latency", "p50"),
            "p95": extract_stat(raw, "inter_token_latency", "p95"),
            "avg": extract_stat(raw, "inter_token_latency", "avg"),
        },
        "tok_s_per_user": {
            "p50": extract_stat(raw, "output_token_throughput_per_user", "p50"),
            "avg": extract_stat(raw, "output_token_throughput_per_user", "avg"),
        },
        "tok_s_total": extract_stat(raw, "output_token_throughput", "avg"),
        "req_s": extract_stat(raw, "request_throughput", "avg"),
        "prompt_cache_read_pct": extract_stat(raw, "overall_usage_prompt_cache_read_pct", "avg")
        or 0.0,
        "duration_s": extract_stat(raw, "benchmark_duration", "avg"),
    }


def build_aiperf_cmd(
    aiperf_bin: str,
    model_name: str,
    base_url: str,
    tokenizer_dir: Path,
    spec: dict[str, Any],
    seed: int,
    out_dir: Path,
    *,
    ignore_eos: bool = True,
    api_key: str | None = None,
) -> list[str]:
    """Construct `aiperf profile` argv with fixed-OSL `ignore_eos:true` enforcement."""
    cmd = [
        aiperf_bin,
        "profile",
        "--model",
        model_name,
        "--url",
        base_url,
        "--endpoint-type",
        "chat",
        "--streaming",
        "--tokenizer",
        str(tokenizer_dir),
        "--isl",
        str(spec["isl"]),
        "--osl",
        str(spec["osl"]),
        "--concurrency",
        str(spec["concurrency"]),
        "--random-seed",
        str(seed),
        "--ui-type",
        "none",
        "--server-metrics",
        f"{base_url.rstrip('/')}/metrics",
        "--artifact-dir",
        str(out_dir),
    ]
    if ignore_eos:
        cmd += ["--extra-inputs", "ignore_eos:true"]
    if api_key:
        cmd += ["--api-key", api_key]
    if spec["multi_turn"]:
        cmd += [
            "--shared-system-prompt-length",
            str(spec["shared_sys"]),
            "--num-sessions",
            str(spec["num_sessions"]),
            "--session-turns-mean",
            str(spec["turns_mean"]),
        ]
    else:
        cmd += [
            "--request-count",
            str(spec["request_count"]),
            "--warmup-request-count",
            str(spec["warmup"]),
        ]
    return cmd


def run_aiperf_suite(
    aiperf_bin: str,
    model_name: str,
    base_url: str,
    tokenizer_dir: Path,
    suite_id: str,
    spec: dict[str, Any],
    seed: int,
    artifact_root: Path,
    verbose: bool,
    *,
    ignore_eos: bool = True,
    api_key: str | None = None,
) -> dict[str, Any]:
    out_dir = artifact_root / suite_id
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = build_aiperf_cmd(
        aiperf_bin=aiperf_bin,
        model_name=model_name,
        base_url=base_url,
        tokenizer_dir=tokenizer_dir,
        spec=spec,
        seed=seed,
        out_dir=out_dir,
        ignore_eos=ignore_eos,
        api_key=api_key,
    )

    print(
        f"[xedeek-benchmark] Running {spec['label']} ({suite_id})...", file=sys.stderr, flush=True
    )
    proc = subprocess.run(
        cmd,
        stdout=None if verbose else subprocess.PIPE,
        stderr=None if verbose else subprocess.STDOUT,
        text=True,
        check=False,
    )
    export_json = out_dir / "profile_export_aiperf.json"
    if proc.returncode != 0 or not export_json.is_file():
        tail = (proc.stdout or "")[-1500:]
        raise RuntimeError(f"aiperf suite '{suite_id}' failed (rc={proc.returncode}).\n{tail}")
    return parse_aiperf_export(export_json, suite_id, spec)


def resolve_xedeek_binary(repo_root: Path, explicit: str | None = None) -> Path:
    """Resolve `xedeek` executable via `--xedeek-bin`, `PATH`, or local `target/release/xedeek`."""
    if explicit:
        candidate = Path(explicit).expanduser()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Specified --xedeek-bin does not exist: {candidate}")
    on_path = shutil.which("xedeek")
    if on_path:
        return Path(on_path)
    release_bin = repo_root / "target" / "release" / "xedeek"
    if release_bin.is_file():
        return release_bin
    raise FileNotFoundError(
        f"`xedeek` binary not found in PATH or at {release_bin}; pass --xedeek-bin or build release"
    )


def build_qualify_cmd(
    xedeek_bin: Path,
    base_url: str,
    model_name: str,
    *,
    needle_ctx: int,
    prompts_path: Path | None = None,
    server_pid: int | None = None,
    memory_cap_gib: float | None = None,
    timeout_s: float | None = None,
    api_key: str | None = None,
) -> list[str]:
    """Construct the argv for native `xedeek --json qualify`."""
    cmd = [
        str(xedeek_bin),
        "--json",
        "qualify",
        "--base-url",
        base_url.rstrip("/"),
        "--model",
        model_name,
        "--needle-ctx",
        str(needle_ctx),
    ]
    if prompts_path is not None and prompts_path.is_file():
        cmd.extend(["--prompts", str(prompts_path)])
    if server_pid is not None:
        cmd.extend(["--server-pid", str(server_pid)])
    if memory_cap_gib is not None:
        cmd.extend(["--memory-cap-gib", str(memory_cap_gib)])
    if timeout_s is not None:
        cmd.extend(["--timeout", str(timeout_s)])
    if api_key:
        cmd.extend(["--api-key", api_key])
    return cmd


def parse_qualify_report(raw_json: str) -> dict[str, Any]:
    """Extract normalized bench summary from `xedeek --json qualify` schema-v2 stdout."""
    data = json.loads(raw_json)
    return {
        "ok": bool(data.get("ok")),
        "flags": data.get("flags", []),
        "peak_drm_vram_gib": data.get("peak_drm_vram_gib"),
        "peak_rss_gib": data.get("peak_rss_gib"),
        "gates": {k: bool(v.get("passed")) for k, v in data.get("gates", {}).items()},
    }


def _default_qualify_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), capture_output=True, text=True, check=False)


def run_qualify_gate(
    repo_root: Path,
    base_url: str,
    model_name: str,
    server_pid: int | None,
    needle_ctx: int,
    *,
    xedeek_bin: Path | None = None,
    memory_cap_gib: float | None = None,
    timeout_s: float | None = None,
    api_key: str | None = None,
    runner: Callable[[Sequence[str]], subprocess.CompletedProcess[str]] = _default_qualify_runner,
) -> dict[str, Any]:
    resolved_bin = xedeek_bin or resolve_xedeek_binary(repo_root)
    prompts_path = repo_root / "bench" / "prompts.json"
    cmd = build_qualify_cmd(
        resolved_bin,
        base_url,
        model_name,
        needle_ctx=needle_ctx,
        prompts_path=prompts_path if prompts_path.is_file() else None,
        server_pid=server_pid,
        memory_cap_gib=memory_cap_gib,
        timeout_s=timeout_s,
        api_key=api_key,
    )
    print(
        f"[xedeek-benchmark] Running correctness gate ({resolved_bin.name} --json qualify)...",
        file=sys.stderr,
        flush=True,
    )
    proc = runner(cmd)
    stdout = (proc.stdout or "").strip()
    if not stdout:
        stderr_tail = (proc.stderr or "")[-1000:]
        raise RuntimeError(
            f"`xedeek --json qualify` produced empty stdout (rc={proc.returncode}).\n{stderr_tail}"
        )
    return parse_qualify_report(stdout)


def render_bar(val: float, max_val: float, width: int = 28) -> str:
    if max_val <= 0 or val <= 0:
        return " " * width
    filled = round((val / max_val) * width)
    filled = max(1, min(width, filled))
    return "█" * filled + "░" * (width - filled)


def format_num(val: float | None, fmt: str = ".1f") -> str:
    return "-" if val is None else format(val, fmt)


def render_visual_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    srv = report.get("server", {})
    meta = report.get("meta", {})
    lines.append("=" * 98)
    lines.append(
        f"  XeDeek Standardized Benchmark Report  |  Model: {meta['model']}  |  {meta['timestamp_utc']}"
    )
    if srv:
        lines.append(
            f"  Engine: quant={srv.get('moe_quant', '?')}  hot_cap={srv.get('hot_cap', '?')}  "
            f"vram={srv.get('vram_used_mib', '?')} MiB  max_ctx={srv.get('max_ctx', '?')}  "
            f"spec={srv.get('spec', '?')}"
        )
        hw = srv.get("hardware", {})
        spec_stats = srv.get("speculative", {})
        extras: list[str] = []
        if hw.get("peak_drm_vram_gib") is not None:
            extras.append(f"peak_vram={hw['peak_drm_vram_gib']:.2f} GiB")
        elif hw.get("drm_vram_gib") is not None:
            extras.append(f"drm_vram={hw['drm_vram_gib']:.2f} GiB")
        if hw.get("drm_gtt_gib") is not None:
            extras.append(f"drm_gtt={hw['drm_gtt_gib']:.2f} GiB")
        if spec_stats.get("accept_rate") is not None:
            extras.append(f"spec_alpha={spec_stats['accept_rate']:.3f}")
        if spec_stats.get("tokens_per_step") is not None:
            extras.append(f"tok/step={spec_stats['tokens_per_step']:.2f}")
        if extras:
            lines.append("  Telemetry: " + "  ".join(extras))
    lines.append("=" * 98)

    header = (
        f"{'Suite':<24} {'B':>2} {'ISL/OSL':>9} {'TTFT p50/p95(ms)':>18} "
        f"{'ITL p50/p95(ms)':>16} {'User t/s':>9} {'Tot t/s':>9} {'Cache%':>7}"
    )
    lines.append(header)
    lines.append("-" * 98)

    suites = report.get("suites", [])
    for s in suites:
        isl_osl = f"{round(s['isl_avg'] or 0)}/{round(s['osl_avg'] or 0)}"
        ttft = f"{format_num(s['ttft_ms']['p50'])}/{format_num(s['ttft_ms']['p95'])}"
        itl = f"{format_num(s['itl_ms']['p50'], '.2f')}/{format_num(s['itl_ms']['p95'], '.2f')}"
        lines.append(
            f"{s['label']:<24} {s['concurrency']:>2} {isl_osl:>9} {ttft:>18} "
            f"{itl:>16} {format_num(s['tok_s_per_user']['p50']):>9} "
            f"{format_num(s['tok_s_total']):>9} {format_num(s['prompt_cache_read_pct']):>6}%"
        )

    if suites:
        lines.append("")
        lines.append("Throughput Comparison (Aggregate Output tok/s vs Per-User p50 tok/s):")
        max_tot = max((s["tok_s_total"] or 0.0) for s in suites)
        for s in suites:
            tot = s["tok_s_total"] or 0.0
            usr = s["tok_s_per_user"]["p50"] or 0.0
            bar = render_bar(tot, max_tot, width=32)
            lines.append(f"  {s['label']:<24} {bar}  {tot:6.1f} tot | {usr:5.1f} /user")

    qual = report.get("qualify")
    if qual is not None:
        lines.append("")
        gate_str = "  ".join(
            f"{k}:{'PASS' if v else 'FAIL'}" for k, v in qual.get("gates", {}).items()
        )
        lines.append(f"Correctness Gate (xedeek qualify): ok={qual.get('ok')}  [{gate_str}]")

    lines.append("=" * 98)
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified XeDeek aiperf + qualify benchmark runner")
    ap.add_argument("--model", default="qwen4-35b-a3b", help="Registered model ID in models.json")
    ap.add_argument(
        "--daemon-config",
        default=None,
        help="Path to daemon.json (default: $XDG_CONFIG_HOME/xedeek/daemon.json)",
    )
    ap.add_argument(
        "--models-config",
        default=None,
        help="Path to models.json (default: $XDG_CONFIG_HOME/xedeek/models.json)",
    )
    ap.add_argument(
        "--url",
        default=None,
        help="Attach to existing daemon URL (e.g. http://127.0.0.1:8080) instead of launching a disposable daemon",
    )
    ap.add_argument(
        "--xedeek-bin",
        default=None,
        help="Path to `xedeek` executable (default: PATH, then target/release/xedeek)",
    )
    ap.add_argument(
        "--port",
        type=int,
        default=18080,
        help="Port for auto-launched disposable `xedeek daemon run`",
    )
    ap.add_argument(
        "--tokenizer",
        default=None,
        help="Local tokenizer directory (auto-resolved from models.json)",
    )
    ap.add_argument(
        "--suites", default="a1,a4,b", help="Comma-separated suites: a1,a4,a1_long,b,qualify"
    )
    ap.add_argument(
        "--max-batch-size", type=int, default=4, help="Daemon max_batch_size when auto-launching"
    )
    ap.add_argument(
        "--max-ctx", type=int, default=16384, help="Model max_ctx override when auto-launching"
    )
    ap.add_argument(
        "--moe-cpu-threads", type=int, default=6, help="Daemon moe_cpu_threads when auto-launching"
    )
    ap.add_argument(
        "--l2-cache-mb",
        type=int,
        default=1024,
        help="Model l2_cache_mb override when auto-launching",
    )
    ap.add_argument("--random-seed", type=int, default=42, help="Deterministic seed for aiperf")
    ap.add_argument(
        "--no-ignore-eos",
        action="store_true",
        help="Disable passing ignore_eos:true to aiperf (allows early EOS)",
    )
    ap.add_argument("--api-key", default=None, help="Optional Bearer API key for server requests")
    ap.add_argument("--json-out", default=None, help="Write structured JSON report to this path")
    ap.add_argument(
        "--json-only", action="store_true", help="Print only JSON to stdout (no visual table)"
    )
    ap.add_argument("--artifact-dir", default=None, help="Directory for raw aiperf artifacts")
    ap.add_argument("--verbose", action="store_true", help="Stream raw aiperf output")
    args = ap.parse_args()

    repo_root = find_repo_root()
    aiperf_bin = shutil.which("aiperf")
    if not aiperf_bin:
        print(
            "ERROR: `aiperf` not found in PATH. Install via: uv tool install --python 3.12 aiperf",
            file=sys.stderr,
        )
        return 2

    model_name = args.model
    daemon_cfg_path = Path(args.daemon_config).resolve() if args.daemon_config else None
    models_cfg_path = Path(args.models_config).resolve() if args.models_config else None
    tokenizer_dir = resolve_tokenizer_dir(
        repo_root, models_cfg_path, daemon_cfg_path, model_name, args.tokenizer
    )
    if not tokenizer_dir.is_dir():
        print(f"ERROR: tokenizer directory not found: {tokenizer_dir}", file=sys.stderr)
        return 2

    requested = [s.strip() for s in args.suites.split(",") if s.strip()]
    run_qualify = "qualify" in requested
    aiperf_suites = [s for s in requested if s != "qualify"]
    for s in aiperf_suites:
        if s not in SUITE_DEFAULTS:
            print(
                f"ERROR: unknown suite '{s}'. Valid: {', '.join(SUITE_DEFAULTS)}, qualify",
                file=sys.stderr,
            )
            return 2

    artifact_root = (
        Path(args.artifact_dir)
        if args.artifact_dir
        else Path(tempfile.mkdtemp(prefix=f"xedeek-bench-{model_name}-"))
    )
    artifact_root.mkdir(parents=True, exist_ok=True)

    srv_proc: subprocess.Popen[str] | None = None
    log_fh = None
    srv_log = artifact_root / "xedeek_daemon.log"
    base_url = args.url or f"http://127.0.0.1:{args.port}"

    try:
        if not args.url:
            xedeek_bin = resolve_xedeek_binary(repo_root, args.xedeek_bin)
            cfg_dir = xdg_config_dir()
            src_daemon = daemon_cfg_path or (cfg_dir / "daemon.json")
            src_models = models_cfg_path or (cfg_dir / "models.json")
            src_dcfg: dict[str, Any] = (
                json.loads(src_daemon.read_text(encoding="utf-8")) if src_daemon.is_file() else {}
            )
            dcfg = prepare_disposable_daemon_config(
                src_dcfg,
                src_daemon_dir=src_daemon.parent,
                port=args.port,
                socket_path=artifact_root / "bench-daemon.sock",
                model_name=model_name,
                max_batch_size=args.max_batch_size,
                moe_cpu_threads=args.moe_cpu_threads,
            )
            reg: dict[str, Any] = (
                json.loads(src_models.read_text(encoding="utf-8")) if src_models.is_file() else {}
            )
            if model_name in reg and isinstance(reg[model_name], dict):
                reg[model_name]["max_ctx"] = args.max_ctx
                reg[model_name]["max_batch_size"] = args.max_batch_size
                reg[model_name]["l2_cache_mb"] = args.l2_cache_mb
            tmp_daemon = artifact_root / "daemon.json"
            tmp_models = artifact_root / "models.json"
            tmp_daemon.write_text(json.dumps(dcfg, indent=2) + "\n", encoding="utf-8")
            tmp_models.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")

            srv_cmd = [str(xedeek_bin), "daemon", "run", "--config", str(tmp_daemon)]
            print(
                f"[xedeek-benchmark] Launching disposable daemon for model '{model_name}'...",
                file=sys.stderr,
                flush=True,
            )
            log_fh = srv_log.open("w", encoding="utf-8")
            srv_proc = subprocess.Popen(srv_cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True)
            wait_ready(base_url, timeout_s=120.0, proc=srv_proc, log_path=srv_log)
            log_fh.flush()

        pre_metrics = fetch_server_metrics(base_url, api_key=args.api_key)
        suite_results = [
            run_aiperf_suite(
                aiperf_bin=aiperf_bin,
                model_name=model_name,
                base_url=base_url,
                tokenizer_dir=tokenizer_dir,
                suite_id=s,
                spec=SUITE_DEFAULTS[s],
                seed=args.random_seed,
                artifact_root=artifact_root,
                verbose=args.verbose,
                ignore_eos=not args.no_ignore_eos,
                api_key=args.api_key,
            )
            for s in aiperf_suites
        ]

        qualify_result = (
            run_qualify_gate(
                repo_root=repo_root,
                base_url=base_url,
                model_name=model_name,
                server_pid=srv_proc.pid if srv_proc else None,
                needle_ctx=min(args.max_ctx, 16384),
                xedeek_bin=resolve_xedeek_binary(repo_root, args.xedeek_bin),
                api_key=args.api_key,
            )
            if run_qualify
            else None
        )
        post_metrics = fetch_server_metrics(base_url, api_key=args.api_key) or pre_metrics
        server_info = extract_server_provenance(post_metrics, qualify_result=qualify_result)

        report: dict[str, Any] = {
            "schema_version": 1,
            "meta": {
                "model": model_name,
                "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "random_seed": args.random_seed,
                "max_batch_size": args.max_batch_size,
                "max_ctx": args.max_ctx,
                "artifact_dir": str(artifact_root),
            },
            "server": server_info,
            "suites": suite_results,
        }
        if qualify_result is not None:
            report["qualify"] = qualify_result

        if args.json_out:
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        if args.json_only:
            print(json.dumps(report, indent=2))
        else:
            print(render_visual_report(report))
            if args.json_out:
                print(f"JSON metrics saved -> {args.json_out}")
        return 0
    finally:
        if srv_proc is not None and srv_proc.poll() is None:
            srv_proc.send_signal(signal.SIGTERM)
            try:
                srv_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv_proc.kill()
                srv_proc.wait()
        if log_fh is not None:
            log_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
