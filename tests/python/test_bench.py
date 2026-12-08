"""Tier-1 unit tests for the declarative 3-layer benchmark framework (`tools/bench.py`)."""

from __future__ import annotations

import copy
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import bench

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_matrix() -> dict[str, Any]:
    return bench.load_json(REPO_ROOT / bench.MATRIX_REL_PATH)


def _sample_ledger(matrix: dict[str, Any], *, host: str = "a770-16g-zen4") -> dict[str, Any]:
    return {
        "schema_version": 1,
        "model": "qwen4-35b-a3b",
        "host": host,
        "git_sha": "ce913d0",
        "protocol_sha256": bench.compute_protocol_sha256(matrix),
        "timestamp_utc": "2026-12-07T10:00:00Z",
        "hardware": {"host_label": "Arc A770 16GB @ 16.0 Gbps + Ryzen 5 7500F (91.7 GiB DDR5)"},
        "layer1": {
            "load_s": 10.9,
            "prefill_tok_s": {"pp512": 1992.0, "pp2048": 2028.0},
            "decode_tok_s": {"tg128@d0": 137.4, "tg128@d4096": 122.1},
            "peak_vram_gib": 14.92,
            "peak_rss_gib": 3.2,
        },
        "layer2": {
            "pure": {
                "ttft_p50_ms": 210.4,
                "itl_p50_ms": 8.1,
                "tok_s_per_user_p50": 123.5,
                "tok_s_per_user_mean": 120.0,
                "tok_s_total": 120.0,
                "completed_requests": 24,
                "error_rate_pct": 0.0,
            },
            "mtp": {
                "ttft_p50_ms": 212.1,
                "itl_p50_ms": 6.45,
                "tok_s_per_user_p50": 155.0,
                "tok_s_per_user_mean": 150.0,
                "tok_s_total": 150.0,
                "completed_requests": 24,
                "error_rate_pct": 0.0,
                "accept_rate": 0.54,
                "tokens_per_step": 1.54,
            },
        },
        "layer3": {
            "ok": True,
            "flags": [],
            "gates": {
                "load": True,
                "chat": True,
                "reasoning": True,
                "tools": True,
                "needle": True,
                "memory": True,
            },
            "peak_vram_gib": 15.35,
        },
    }


def _make_fake_repo(tmp_path: Path, matrix: dict[str, Any], ledger: dict[str, Any] | None) -> Path:
    (tmp_path / "benchmarks").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / bench.MATRIX_REL_PATH).write_text(
        json.dumps(matrix, indent=2) + "\n", encoding="utf-8"
    )
    if ledger is not None:
        lp = tmp_path / bench.RESULTS_REL_DIR / ledger["host"] / f"{ledger['model']}.json"
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    rendered = bench.render_matrix_markdown(matrix, bench.discover_ledgers(tmp_path))
    (tmp_path / bench.BENCHMARKS_DOC_REL_PATH).write_text(
        f"# Benchmarks\n\n{bench.MARKER_START}\n{rendered}\n{bench.MARKER_END}\n", encoding="utf-8"
    )
    return tmp_path


def _make_fake_runner(captured: list[list[str]]) -> bench.CommandRunner:
    def _runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        argv = list(cmd)
        captured.append(argv)
        if argv[0] == "git":
            return subprocess.CompletedProcess(argv, 0, stdout="deadbeef1234\n", stderr="")
        if "bench" in argv:
            Path(argv[argv.index("--json-out") + 1]).write_text(
                json.dumps(
                    {
                        "load_ms": 11200.0,
                        "prefill": [
                            {"label": "pp512", "prefill_tok_s": 1950.5},
                            {"label": "pp2048", "prefill_tok_s": 2010.25},
                        ],
                        "decode": [
                            {"label": "tg128@d0", "decode_tok_s": 138.4},
                            {"label": "tg128@d4096", "decode_tok_s": 121.8},
                        ],
                        "peak_memory": {"peak_drm_vram_gib": 14.95, "peak_rss_gib": 3.1},
                    }
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if "profile" in argv:
            art = Path(argv[argv.index("--artifact-dir") + 1])
            art.mkdir(parents=True, exist_ok=True)
            (art / "profile_export_aiperf.json").write_text(
                json.dumps(
                    {
                        "time_to_first_token": {"p50": 180.5, "avg": 185.0},
                        "inter_token_latency": {"p50": 7.25},
                        "output_token_throughput_per_user": {"p50": 140.2, "avg": 138.0},
                        "output_token_throughput": {"avg": 138.0},
                        "completed_request_count": {"avg": 24},
                        "request_error_rate": {"avg": 0.0},
                    }
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if "qualify" in argv:
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps(
                    {
                        "ok": True,
                        "flags": [],
                        "peak_drm_vram_gib": 15.32,
                        "gates": {
                            k: {"passed": True}
                            for k in ("load", "chat", "reasoning", "tools", "needle", "memory")
                        },
                    }
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="unexpected")

    return _runner


def test_protocol_sha256_stability_and_sensitivity() -> None:
    base = _sample_matrix()
    sha = bench.compute_protocol_sha256(base)
    assert len(sha) == 64

    added_model = copy.deepcopy(base)
    added_model["models"]["extra"] = {
        "display_name": "X",
        "quant": "W4A16_G128",
        "hf_repo": "o/x",
        "max_ctx": 8192,
        "vram_cap_gb": 15.0,
        "strategies": ["pure"],
    }
    assert bench.compute_protocol_sha256(added_model) == sha

    mut_l1 = copy.deepcopy(base)
    mut_l1["protocol"]["layer1_hardware"]["tg"] = 256
    assert bench.compute_protocol_sha256(mut_l1) != sha

    mut_l2 = copy.deepcopy(base)
    mut_l2["protocol"]["layer2_serving"]["requests"] = 32
    assert bench.compute_protocol_sha256(mut_l2) != sha

    mut_l3 = copy.deepcopy(base)
    mut_l3["protocol"]["layer3_qualify"]["needle_ctx"] = 8192
    assert bench.compute_protocol_sha256(mut_l3) != sha


def test_validate_matrix_and_ledger_reject_drift() -> None:
    matrix = _sample_matrix()
    assert bench.validate_matrix(matrix) == []
    bad_m = copy.deepcopy(matrix)
    bad_m["protocol"]["layer1_hardware"]["spec_enabled"] = True
    bad_m["models"]["qwen4-35b-a3b"]["strategies"] = ["mtp", "pure"]
    joined_m = "\n".join(bench.validate_matrix(bad_m))
    assert "spec_enabled must be false" in joined_m
    assert "starting with 'pure'" in joined_m

    sha = bench.compute_protocol_sha256(matrix)
    good = _sample_ledger(matrix)
    assert (
        bench.validate_ledger(
            good, matrix, sha, expected_host="a770-16g-zen4", expected_model="qwen4-35b-a3b"
        )
        == []
    )
    bad_l = copy.deepcopy(good)
    bad_l["protocol_sha256"] = "0" * 64
    bad_l["layer2"]["dspark"] = {"tok_s_total": 99.0}
    joined_l = "\n".join(
        bench.validate_ledger(
            bad_l, matrix, sha, expected_host="a770-16g-zen4", expected_model="qwen4-35b-a3b"
        )
    )
    assert "protocol_sha256 drift" in joined_l
    assert "strategy 'dspark' not declared" in joined_l


def test_run_benchmark_executes_all_three_layers_and_writes_valid_ledger(tmp_path: Path) -> None:
    matrix = _sample_matrix()
    _make_fake_repo(tmp_path, matrix, ledger=None)
    fake_bin = tmp_path / "xedeek"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    captured: list[list[str]] = []
    out_path = bench.run_benchmark(
        tmp_path,
        model_id="qwen4-35b-a3b",
        host="a770-16g-zen4",
        xedeek_bin=fake_bin,
        aiperf_bin="aiperf",
        runner=_make_fake_runner(captured),
        metrics_fetcher=lambda _u: {
            "speculative": {"proposed_total": 100, "accepted_total": 55, "tokens_per_step": 1.55},
            "hardware": {"gpu_vram_resident_bytes": int(15.2 * (1024**3))},
        },
    )
    written = bench.load_json(out_path)
    assert (
        bench.validate_ledger(
            written,
            matrix,
            bench.compute_protocol_sha256(matrix),
            expected_host="a770-16g-zen4",
            expected_model="qwen4-35b-a3b",
        )
        == []
    )
    assert written["git_sha"] == "deadbeef1234"
    assert written["layer1"]["load_s"] == 11.2
    assert sorted(written["layer2"]) == ["dflash2", "mtp", "pure"]
    assert written["layer2"]["mtp"]["accept_rate"] == 0.55
    assert written["layer3"]["ok"] is True
    assert len(captured) == 6
    assert "--use-server-token-count" in captured[2]
    assert "ALL_PROXY" not in bench.build_subprocess_env(
        {"PATH": "/usr/bin", "ALL_PROXY": "socks5://127.0.0.1:1080"}
    )


def test_render_determinism_and_drift_detection(tmp_path: Path) -> None:
    matrix = _sample_matrix()
    repo = _make_fake_repo(tmp_path, matrix, _sample_ledger(matrix))
    assert bench.check_benchmark_repo(repo) == []

    doc_path = repo / bench.BENCHMARKS_DOC_REL_PATH
    doc_text = doc_path.read_text(encoding="utf-8")
    assert "`1.25x`" in doc_text
    assert "`54.0% / 1.54`" in doc_text

    doc_path.write_text(doc_text.replace("`1.25x`", "`9.99x`"), encoding="utf-8")
    assert "out of sync" in "\n".join(bench.check_benchmark_repo(repo))

    doc_path.write_text(doc_text, encoding="utf-8")
    drifted = copy.deepcopy(matrix)
    drifted["protocol"]["layer2_serving"]["max_tokens"] = 512
    (repo / bench.MATRIX_REL_PATH).write_text(
        json.dumps(drifted, indent=2) + "\n", encoding="utf-8"
    )
    assert "protocol_sha256 drift" in "\n".join(bench.check_benchmark_repo(repo))


def test_live_repo_check_and_missing_binary(tmp_path: Path) -> None:
    assert bench.check_benchmark_repo(REPO_ROOT) == []
    assert bench.validate_repo_schemas(REPO_ROOT) == []
    with pytest.raises(FileNotFoundError, match="does not exist"):
        bench.resolve_xedeek_binary(tmp_path, str(tmp_path / "missing-xedeek"))
