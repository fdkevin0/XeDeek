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
                "ttft_mean_ms": 215.0,
                "itl_p50_ms": 8.1,
                "tok_s_per_user_p50": 123.5,
                "tok_s_per_user_mean": 120.0,
                "tok_s_total": 120.0,
                "completed_requests": 24,
                "error_rate_pct": 0.0,
            },
            "mtp": {
                "ttft_p50_ms": 212.1,
                "ttft_mean_ms": 216.0,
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
            "peak_rss_gib": 4.1,
        },
    }


def _make_fake_repo(tmp_path: Path, matrix: dict[str, Any], ledger: dict[str, Any] | None) -> Path:
    (tmp_path / "benchmarks").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / bench.MATRIX_REL_PATH).write_text(
        json.dumps(matrix, indent=2) + "\n", encoding="utf-8"
    )
    if ledger is not None:
        ledger_path = tmp_path / bench.RESULTS_REL_DIR / ledger["host"] / f"{ledger['model']}.json"
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    rendered = bench.render_matrix_markdown(matrix, bench.discover_ledgers(tmp_path))
    doc = f"# Benchmarks\n\n{bench.MARKER_START}\n{rendered}\n{bench.MARKER_END}\n"
    (tmp_path / bench.BENCHMARKS_DOC_REL_PATH).write_text(doc, encoding="utf-8")
    rendered_models = bench.render_models_markdown(matrix)
    models_doc = (
        f"# Models\n\n{bench.MODELS_MARKER_START}\n{rendered_models}\n{bench.MODELS_MARKER_END}\n"
    )
    (tmp_path / bench.MODELS_DOC_REL_PATH).write_text(models_doc, encoding="utf-8")
    return tmp_path


def _make_fake_runner(captured: list[list[str]]) -> bench.CommandRunner:
    def _runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        argv = list(cmd)
        captured.append(argv)
        if argv[0] == "git":
            return subprocess.CompletedProcess(argv, 0, stdout="deadbeef1234\n", stderr="")
        if "bench" in argv:
            out_path = Path(argv[argv.index("--json-out") + 1])
            out_path.write_text(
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
            art_dir = Path(argv[argv.index("--artifact-dir") + 1])
            art_dir.mkdir(parents=True, exist_ok=True)
            (art_dir / "profile_export_aiperf.json").write_text(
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
            payload = {
                "ok": True,
                "flags": [],
                "peak_drm_vram_gib": 15.32,
                "peak_rss_gib": 3.9,
                "gates": {
                    "load": {"passed": True},
                    "chat": {"passed": True},
                    "reasoning": {"passed": True},
                    "tools": {"passed": True},
                    "needle": {"passed": True},
                    "memory": {"passed": True},
                },
            }
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(payload), stderr="")
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="unexpected command")

    return _runner


def _has_substr(items: Sequence[str], needle: str) -> bool:
    return any(needle in item for item in items)


def _check_object_schema(obj: dict[str, Any], subschema: dict[str, Any], label: str) -> list[str]:
    errors: list[str] = []
    required = subschema.get("required", [])
    props = subschema.get("properties", {})
    for key in required:
        if key not in obj:
            errors.append(f"{label}: missing required key {key!r}")
    if subschema.get("additionalProperties") is False:
        extra = sorted(set(obj) - set(props))
        if extra:
            errors.append(f"{label}: unexpected keys {extra}")
    return errors


def _validate_matrix_and_ledgers_against_schema(repo_root: Path) -> list[str]:
    schema = bench.load_json(repo_root / "schemas" / "benchmark-matrix.schema.json")
    defs = schema["$defs"]
    matrix = bench.load_json(repo_root / bench.MATRIX_REL_PATH)
    errors = _check_object_schema(matrix, schema, "matrix")
    errors.extend(
        _check_object_schema(
            matrix["protocol"], schema["properties"]["protocol"], "matrix.protocol"
        )
    )
    for key in bench.PROTOCOL_KEYS:
        errors.extend(
            _check_object_schema(
                matrix["protocol"][key],
                schema["properties"]["protocol"]["properties"][key],
                f"matrix.protocol.{key}",
            )
        )
    for host_key, host_entry in matrix.get("hosts", {}).items():
        errors.extend(
            _check_object_schema(
                host_entry,
                schema["properties"]["hosts"]["additionalProperties"],
                f"matrix.hosts.{host_key}",
            )
        )
    for mid, model_entry in matrix["models"].items():
        errors.extend(_check_object_schema(model_entry, defs["ModelEntry"], f"matrix.models.{mid}"))

    allowed_strategies = set(defs["Strategy"]["enum"])
    if allowed_strategies != set(bench.VALID_STRATEGIES):
        errors.append(
            f"Strategy enum drift: schema={sorted(allowed_strategies)} vs bench={sorted(bench.VALID_STRATEGIES)}"
        )

    for host, model_stem, _path, ledger in bench.discover_ledgers(repo_root):
        prefix = f"ledger[{host}/{model_stem}]"
        errors.extend(_check_object_schema(ledger, defs["LedgerResult"], prefix))
        if "layer1" in ledger:
            errors.extend(
                _check_object_schema(ledger["layer1"], defs["Layer1Result"], f"{prefix}.layer1")
            )
        if "layer2" in ledger:
            for strategy_name, entry in ledger["layer2"].items():
                if strategy_name not in allowed_strategies:
                    errors.append(f"{prefix}.layer2: invalid strategy {strategy_name!r}")
                errors.extend(
                    _check_object_schema(
                        entry,
                        defs["Layer2StrategyResult"],
                        f"{prefix}.layer2.{strategy_name}",
                    )
                )
        if "layer3" in ledger:
            errors.extend(
                _check_object_schema(ledger["layer3"], defs["Layer3Result"], f"{prefix}.layer3")
            )
    return errors


def test_protocol_sha256_stable_across_model_changes_and_sensitive_to_knobs() -> None:
    base = _sample_matrix()
    base_sha = bench.compute_protocol_sha256(base)
    assert len(base_sha) == 64

    added_model = copy.deepcopy(base)
    added_model["models"]["extra-model"] = {
        "display_name": "Extra",
        "quant": "W4A16_G128",
        "hf_repo": "org/extra",
        "max_ctx": 8192,
        "vram_cap_gb": 15.0,
        "strategies": ["pure"],
    }
    assert bench.compute_protocol_sha256(added_model) == base_sha

    changed_l1 = copy.deepcopy(base)
    changed_l1["protocol"]["layer1_hardware"]["tg"] = 256
    assert bench.compute_protocol_sha256(changed_l1) != base_sha

    changed_l2 = copy.deepcopy(base)
    changed_l2["protocol"]["layer2_serving"]["requests"] = 32
    assert bench.compute_protocol_sha256(changed_l2) != base_sha

    changed_l3 = copy.deepcopy(base)
    changed_l3["protocol"]["layer3_qualify"]["needle_ctx"] = 8192
    assert bench.compute_protocol_sha256(changed_l3) != base_sha


def test_validate_matrix_accepts_repo_spec_and_rejects_invalid_knobs() -> None:
    matrix = _sample_matrix()
    assert bench.validate_matrix(matrix) == []

    bad = copy.deepcopy(matrix)
    bad["protocol"]["layer1_hardware"]["spec_enabled"] = True
    bad["models"]["qwen4-35b-a3b"]["strategies"] = ["mtp", "pure"]
    errors = bench.validate_matrix(bad)
    joined = "\n".join(errors)
    assert "spec_enabled must be false" in joined
    assert "starting with 'pure'" in joined


def test_validate_ledger_catches_protocol_drift_and_undeclared_strategy() -> None:
    matrix = _sample_matrix()
    expected_sha = bench.compute_protocol_sha256(matrix)
    good = _sample_ledger(matrix)
    assert (
        bench.validate_ledger(
            good,
            matrix,
            expected_sha,
            expected_host="a770-16g-zen4",
            expected_model="qwen4-35b-a3b",
        )
        == []
    )

    bad = copy.deepcopy(good)
    bad["protocol_sha256"] = "0" * 64
    bad["layer2"]["dspark"] = {"tok_s_total": 99.0}
    errors = bench.validate_ledger(
        bad, matrix, expected_sha, expected_host="a770-16g-zen4", expected_model="qwen4-35b-a3b"
    )
    joined = "\n".join(errors)
    assert "protocol_sha256 drift" in joined
    assert "strategy 'dspark' not declared" in joined


def test_run_benchmark_executes_all_three_layers_and_writes_valid_ledger(tmp_path: Path) -> None:
    matrix = _sample_matrix()
    _make_fake_repo(tmp_path, matrix, ledger=None)
    fake_xedeek = tmp_path / "xedeek"
    fake_xedeek.write_text("#!/bin/sh\n", encoding="utf-8")

    captured: list[list[str]] = []
    out_path = bench.run_benchmark(
        tmp_path,
        model_id="qwen4-35b-a3b",
        host="a770-16g-zen4",
        layer="all",
        base_url="http://127.0.0.1:8080",
        xedeek_bin=fake_xedeek,
        aiperf_bin="aiperf",
        runner=_make_fake_runner(captured),
        metrics_fetcher=lambda _url: {
            "speculative": {"proposed_total": 100, "accepted_total": 55, "tokens_per_step": 1.55},
            "hardware": {"gpu_vram_resident_bytes": int(15.2 * (1024**3))},
        },
    )

    assert out_path == tmp_path / "benchmarks" / "results" / "a770-16g-zen4" / "qwen4-35b-a3b.json"
    written = bench.load_json(out_path)
    expected_sha = bench.compute_protocol_sha256(matrix)
    assert (
        bench.validate_ledger(
            written,
            matrix,
            expected_sha,
            expected_host="a770-16g-zen4",
            expected_model="qwen4-35b-a3b",
        )
        == []
    )
    assert written["git_sha"] == "deadbeef1234"
    assert written["layer1"]["load_s"] == 11.2
    assert written["layer1"]["prefill_tok_s"]["pp2048"] == 2010.25
    assert written["layer1"]["decode_tok_s"]["tg128@d4096"] == 121.8
    assert sorted(written["layer2"].keys()) == ["dflash2", "mtp", "pure"]
    assert written["layer2"]["mtp"]["accept_rate"] == 0.55
    assert written["layer2"]["mtp"]["tokens_per_step"] == 1.55
    assert written["layer3"]["ok"] is True
    assert len(captured) == 6  # git + L1 bench + L2 pure + L2 mtp + L2 dflash2 + L3 qualify
    l2_cmd = captured[2]
    assert "--public-dataset" in l2_cmd
    assert l2_cmd[l2_cmd.index("--public-dataset") + 1] == "spec_bench"
    assert l2_cmd[l2_cmd.index("--tokenizer") + 1] == "builtin"
    assert "--use-server-token-count" in l2_cmd

    clean_env = bench.build_subprocess_env(
        {
            "PATH": "/usr/bin",
            "ALL_PROXY": "socks5://127.0.0.1:1080",
            "all_proxy": "socks5h://127.0.0.1:1080",
            "HTTPS_PROXY": "http://127.0.0.1:7890",
        }
    )
    assert "ALL_PROXY" not in clean_env
    assert "all_proxy" not in clean_env
    assert clean_env["HTTPS_PROXY"] == "http://127.0.0.1:7890"


def test_render_determinism_and_check_catches_doc_and_protocol_drift(tmp_path: Path) -> None:
    matrix = _sample_matrix()
    ledger = _sample_ledger(matrix)
    repo = _make_fake_repo(tmp_path, matrix, ledger)

    assert bench.check_benchmark_repo(repo) == []
    doc_text = (repo / bench.BENCHMARKS_DOC_REL_PATH).read_text(encoding="utf-8")
    assert f"`{bench.compute_protocol_sha256(matrix)[:12]}`" in doc_text
    assert "`1.25x`" in doc_text
    assert "`54.0% / 1.54`" in doc_text
    assert "`6/6`" in doc_text

    # Tampering with a rendered number in docs/BENCHMARKS.md must fail `check`.
    tampered_doc = doc_text.replace("`1.25x`", "`9.99x`")
    (repo / bench.BENCHMARKS_DOC_REL_PATH).write_text(tampered_doc, encoding="utf-8")
    doc_errors = bench.check_benchmark_repo(repo)
    assert _has_substr(doc_errors, "out of sync")

    # Restore doc, then mutate protocol knob -> ledger protocol_sha256 drift must fail `check`.
    (repo / bench.BENCHMARKS_DOC_REL_PATH).write_text(doc_text, encoding="utf-8")
    drifted_matrix = copy.deepcopy(matrix)
    drifted_matrix["protocol"]["layer2_serving"]["max_tokens"] = 512
    (repo / bench.MATRIX_REL_PATH).write_text(
        json.dumps(drifted_matrix, indent=2) + "\n", encoding="utf-8"
    )
    drift_errors = bench.check_benchmark_repo(repo)
    assert _has_substr(drift_errors, "protocol_sha256 drift")


def test_render_models_markdown_and_check_catches_models_doc_drift(tmp_path: Path) -> None:
    matrix = _sample_matrix()
    ledger = _sample_ledger(matrix)
    repo = _make_fake_repo(tmp_path, matrix, ledger)

    rendered = bench.render_models_markdown(matrix)
    assert "| Model | Quant | Strategies |" in rendered
    assert (
        "| [`Qwen4-35B-A3B`](https://huggingface.co/fdkevin/Qwen4-35B-A3B-W3GuW4Dn-AutoRound) "
        "| `W3_GU_W4_DN` | Pure, Embedded MTP, DFlash2 |"
    ) in rendered
    assert "tok/s" not in rendered

    models_path = repo / bench.MODELS_DOC_REL_PATH
    original = models_path.read_text(encoding="utf-8")
    models_path.write_text(original.replace("W3_GU_W4_DN", "BROKEN_QUANT"), encoding="utf-8")
    errors = bench.check_benchmark_repo(repo)
    assert _has_substr(errors, "docs/MODELS.md")
    assert _has_substr(errors, "out of sync")


def test_benchmark_matrix_schema_matches_matrix_and_ledgers() -> None:
    assert _validate_matrix_and_ledgers_against_schema(REPO_ROOT) == []


def test_check_passes_on_live_repository_and_rejects_missing_xedeek_bin(tmp_path: Path) -> None:
    assert bench.check_benchmark_repo(REPO_ROOT) == []
    with pytest.raises(FileNotFoundError, match="does not exist"):
        bench.resolve_xedeek_binary(tmp_path, str(tmp_path / "missing-xedeek"))
