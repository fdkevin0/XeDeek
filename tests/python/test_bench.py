"""Tier-1 unit tests for `tools/bench.py` (`/api/metrics`, `aiperf`, and `xedeek qualify`)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import bench


def _sample_dashboard_metrics_payload() -> dict[str, Any]:
    """Payload matching `crates/xedeek-runtime/src/telemetry/dashboard_json.rs`."""
    return {
        "runtime": {
            "model_name": "qwen4-35b-a3b",
            "max_ctx": 131072,
            "hot_cap": 256,
            "num_experts": 256,
            "moe_quant": "w3_gu_w4_dn",
            "vram_used_bytes": 14_712 * 1024 * 1024,
            "vram_cap_bytes": 15_744 * 1024 * 1024,
            "dflash2_enabled": True,
            "uptime_s": 42.5,
        },
        "hardware": {
            "gpu_vram_resident_bytes": int(14.375 * 1024**3),
            "gpu_gtt_resident_bytes": int(1.25 * 1024**3),
            "drm_gtt_spill_mb": 12.5,
            "gpu_clock_mhz": 2400,
            "gpu_temp_pkg_c": 61.25,
        },
        "speculative": {
            "proposed_total": 400,
            "accepted_total": 310,
            "verify_rounds_total": 200,
            "avg_k": 2.0,
            "tokens_per_step": 2.55,
        },
        "last": {
            "accept_rate": 0.75,
        },
    }


def test_fetch_server_metrics_and_extract_provenance_against_loopback() -> None:
    expected = _sample_dashboard_metrics_payload()
    seen_auth: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen_auth.append(self.headers.get("Authorization"))
            if self.path == "/api/metrics":
                body = json.dumps(expected).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        payload = bench.fetch_server_metrics(base_url, api_key="secret-key", timeout_s=5.0)
    finally:
        server.shutdown()
        server.server_close()

    assert seen_auth == ["Bearer secret-key"]
    assert payload == expected

    prov = bench.extract_server_provenance(
        payload,
        qualify_result={"ok": True, "peak_drm_vram_gib": 14.512, "peak_rss_gib": 5.125},
    )
    assert prov == {
        "model_name": "qwen4-35b-a3b",
        "moe_quant": "w3_gu_w4_dn",
        "max_ctx": 131072,
        "hot_cap": 256,
        "num_experts": 256,
        "spec": True,
        "vram_used_mib": 14712.0,
        "vram_cap_mib": 15744.0,
        "hardware": {
            "drm_vram_gib": 14.375,
            "drm_gtt_gib": 1.25,
            "drm_gtt_spill_mb": 12.5,
            "gpu_clock_mhz": 2400,
            "gpu_temp_pkg_c": 61.25,
            "peak_drm_vram_gib": 14.512,
            "peak_rss_gib": 5.125,
        },
        "speculative": {
            "accept_rate": 0.775,
            "tokens_per_step": 2.55,
            "avg_k": 2.0,
            "verify_rounds_total": 200,
        },
    }


def test_fetch_server_metrics_rejects_non_http_scheme() -> None:
    with pytest.raises(ValueError, match="Unsupported URL"):
        bench.fetch_server_metrics("file:///etc/passwd")


def test_build_aiperf_cmd_forwards_ignore_eos_and_api_key(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    out_dir = tmp_path / "out"

    cmd_default = bench.build_aiperf_cmd(
        aiperf_bin="aiperf",
        model_name="qwen4-35b-a3b",
        base_url="http://127.0.0.1:8080",
        tokenizer_dir=tok_dir,
        spec=bench.SUITE_DEFAULTS["a1"],
        seed=42,
        out_dir=out_dir,
        api_key="tok-123",
    )
    idx = cmd_default.index("--extra-inputs")
    assert cmd_default[idx + 1] == "ignore_eos:true"
    key_idx = cmd_default.index("--api-key")
    assert cmd_default[key_idx + 1] == "tok-123"
    assert "--request-count" in cmd_default

    cmd_no_ignore = bench.build_aiperf_cmd(
        aiperf_bin="aiperf",
        model_name="qwen4-35b-a3b",
        base_url="http://127.0.0.1:8080",
        tokenizer_dir=tok_dir,
        spec=bench.SUITE_DEFAULTS["b"],
        seed=42,
        out_dir=out_dir,
        ignore_eos=False,
    )
    assert "--extra-inputs" not in cmd_no_ignore
    assert "--shared-system-prompt-length" in cmd_no_ignore


def test_build_qualify_cmd_includes_expected_native_cli_flags(tmp_path: Path) -> None:
    xedeek_bin = tmp_path / "xedeek"
    prompts = tmp_path / "prompts.json"
    prompts.write_text("{}", encoding="utf-8")

    cmd = bench.build_qualify_cmd(
        xedeek_bin,
        "http://127.0.0.1:8080/",
        "qwen4-35b-a3b",
        needle_ctx=8192,
        prompts_path=prompts,
        server_pid=4242,
        memory_cap_gib=15.5,
        timeout_s=120.0,
        api_key="test-token",
    )
    assert cmd == [
        str(xedeek_bin),
        "--json",
        "qualify",
        "--base-url",
        "http://127.0.0.1:8080",
        "--model",
        "qwen4-35b-a3b",
        "--needle-ctx",
        "8192",
        "--prompts",
        str(prompts),
        "--server-pid",
        "4242",
        "--memory-cap-gib",
        "15.5",
        "--timeout",
        "120.0",
        "--api-key",
        "test-token",
    ]


def test_run_qualify_gate_invokes_native_binary_and_parses_schema_v2(tmp_path: Path) -> None:
    fake_bin = tmp_path / "xedeek"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    (tmp_path / "bench").mkdir()
    (tmp_path / "bench" / "prompts.json").write_text("{}", encoding="utf-8")

    recorded: list[list[str]] = []
    payload = {
        "schema_version": 2,
        "timestamp_utc": "2026-12-05T00:00:00Z",
        "base_url": "http://127.0.0.1:8080",
        "model": "test-model",
        "ok": True,
        "flags": [],
        "peak_drm_vram_gib": 12.34,
        "peak_rss_gib": 4.56,
        "gates": {
            "load": {"passed": True},
            "chat": {"passed": True},
            "reasoning": {"passed": True},
            "tools": {"passed": True},
            "needle": {"passed": True},
        },
    }

    def fake_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        recorded.append(list(cmd))
        return subprocess.CompletedProcess(list(cmd), 0, stdout=json.dumps(payload), stderr="")

    res = bench.run_qualify_gate(
        repo_root=tmp_path,
        base_url="http://127.0.0.1:8080",
        model_name="test-model",
        server_pid=999,
        needle_ctx=4096,
        xedeek_bin=fake_bin,
        runner=fake_runner,
    )
    assert len(recorded) == 1
    assert recorded[0][:3] == [str(fake_bin), "--json", "qualify"]
    assert res == {
        "ok": True,
        "flags": [],
        "peak_drm_vram_gib": 12.34,
        "peak_rss_gib": 4.56,
        "gates": {
            "load": True,
            "chat": True,
            "reasoning": True,
            "tools": True,
            "needle": True,
        },
    }


def test_run_qualify_gate_preserves_failure_report_and_rejects_empty_stdout(tmp_path: Path) -> None:
    fake_bin = tmp_path / "xedeek"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    fail_payload = {
        "schema_version": 2,
        "ok": False,
        "flags": ["FAIL_NEEDLE", "MEMORY_CAP_EXCEEDED"],
        "peak_drm_vram_gib": 16.5,
        "peak_rss_gib": 6.0,
        "gates": {"load": {"passed": True}, "needle": {"passed": False}},
    }

    def fail_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            list(cmd), 1, stdout=json.dumps(fail_payload), stderr="gate failed"
        )

    res = bench.run_qualify_gate(
        repo_root=tmp_path,
        base_url="http://127.0.0.1:8080",
        model_name="test-model",
        server_pid=None,
        needle_ctx=2048,
        xedeek_bin=fake_bin,
        runner=fail_runner,
    )
    assert res["ok"] is False
    assert res["flags"] == ["FAIL_NEEDLE", "MEMORY_CAP_EXCEEDED"]
    assert res["gates"] == {"load": True, "needle": False}

    def empty_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(list(cmd), 2, stdout="", stderr="binary crashed")

    with pytest.raises(RuntimeError, match="empty stdout"):
        bench.run_qualify_gate(
            repo_root=tmp_path,
            base_url="http://127.0.0.1:8080",
            model_name="test-model",
            server_pid=None,
            needle_ctx=2048,
            xedeek_bin=fake_bin,
            runner=empty_runner,
        )


def test_resolve_xedeek_binary_explicit_and_missing(tmp_path: Path) -> None:
    fake_bin = tmp_path / "xedeek"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    assert bench.resolve_xedeek_binary(tmp_path, str(fake_bin)) == fake_bin
    with pytest.raises(FileNotFoundError, match="does not exist"):
        bench.resolve_xedeek_binary(tmp_path, str(tmp_path / "nonexistent-xedeek"))


def test_parse_aiperf_export_and_visual_report_with_provenance(tmp_path: Path) -> None:
    export = tmp_path / "profile_export_aiperf.json"
    export.write_text(
        json.dumps(
            {
                "input_sequence_length": {"avg": 512.0},
                "output_sequence_length": {"avg": 256.0},
                "time_to_first_token": {"p50": 180.5, "p95": 210.2, "avg": 185.0},
                "inter_token_latency": {"p50": 18.25, "p95": 21.1, "avg": 19.0},
                "output_token_throughput_per_user": {"p50": 54.8, "avg": 53.9},
                "output_token_throughput": {"avg": 54.8},
                "request_throughput": {"avg": 1.67},
                "completed_request_count": {"avg": 8},
                "overall_usage_prompt_cache_read_pct": {"avg": 50.0},
                "benchmark_duration": {"avg": 4.8},
            }
        ),
        encoding="utf-8",
    )
    parsed = bench.parse_aiperf_export(export, "a1", bench.SUITE_DEFAULTS["a1"])
    assert parsed["suite"] == "a1"
    assert parsed["prompt_cache_read_pct"] == 50.0
    assert parsed["tok_s_total"] == 54.8

    prov = bench.extract_server_provenance(
        _sample_dashboard_metrics_payload(),
        qualify_result={"ok": True, "peak_drm_vram_gib": 14.51},
    )
    rendered = bench.render_visual_report(
        {
            "meta": {"model": "qwen4-35b-a3b", "timestamp_utc": "2026-12-05T00:00:00Z"},
            "server": prov,
            "suites": [parsed],
            "qualify": {"ok": True, "gates": {"load": True, "needle": True}},
        }
    )
    assert "quant=w3_gu_w4_dn" in rendered
    assert "peak_vram=14.51 GiB" in rendered
    assert "drm_gtt=1.25 GiB" in rendered
    assert "spec_alpha=0.775" in rendered
    assert "tok/step=2.55" in rendered
    assert "Correctness Gate (xedeek qualify): ok=True  [load:PASS  needle:PASS]" in rendered


def test_resolve_tokenizer_dir_uses_xdg_models_dir_and_hf_model_dir(tmp_path: Path) -> None:
    models_root = tmp_path / "xdg_data" / "xedeek" / "models"
    hf_dir = models_root / "qwen4-35b-a3b-w3guw4dn-autoround"
    hf_dir.mkdir(parents=True)
    (hf_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    models_json = tmp_path / "models.json"
    models_json.write_text(
        json.dumps({"qwen4": {"model": "qwen4-35b-a3b-w3guw4dn-autoround"}}),
        encoding="utf-8",
    )
    resolved = bench.resolve_tokenizer_dir(
        tmp_path,
        models_json,
        tmp_path / "missing_daemon.json",
        "qwen4",
        None,
        env={"XDG_DATA_HOME": str(tmp_path / "xdg_data")},
    )
    assert resolved == hf_dir

    override_dir = tmp_path / "override_models"
    resolved_env = bench.resolve_tokenizer_dir(
        tmp_path,
        models_json,
        tmp_path / "missing_daemon.json",
        "qwen4",
        None,
        env={"XEDEEK_MODELS_DIR": str(override_dir)},
    )
    assert resolved_env == override_dir / "qwen4-35b-a3b-w3guw4dn-autoround"


def test_prepare_disposable_daemon_config_absolutizes_relative_models_dir(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "xdg_cfg" / "xedeek"
    cfg_dir.mkdir(parents=True)
    dcfg = bench.prepare_disposable_daemon_config(
        {"models_dir": "./models", "idle_timeout_secs": 30},
        src_daemon_dir=cfg_dir,
        port=18080,
        socket_path=tmp_path / "bench.sock",
        model_name="qwen4-35b-a3b",
        max_batch_size=4,
        moe_cpu_threads=6,
    )
    assert dcfg["models_dir"] == str((cfg_dir / "models").resolve())
    assert dcfg["default_model"] == "qwen4-35b-a3b"
    assert dcfg["idle_timeout_secs"] == 30

    empty_dir_cfg = bench.prepare_disposable_daemon_config(
        {"models_dir": ""},
        src_daemon_dir=cfg_dir,
        port=18080,
        socket_path=tmp_path / "bench.sock",
        model_name="qwen4-35b-a3b",
        max_batch_size=1,
        moe_cpu_threads=0,
    )
    assert empty_dir_cfg["models_dir"] == ""


def test_wait_ready_fails_fast_when_daemon_exits_early(tmp_path: Path) -> None:
    log_path = tmp_path / "xedeek_daemon.log"
    log_path.write_text("FATAL: missing zebin_pack\n", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.exit(7)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    proc.wait(timeout=5)
    with pytest.raises(RuntimeError, match="exited early with code 7"):
        bench.wait_ready(
            "http://127.0.0.1:1",
            timeout_s=30.0,
            proc=proc,
            log_path=log_path,
        )
