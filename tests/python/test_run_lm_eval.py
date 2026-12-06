"""Tier 1 unit tests for `tools/run_lm_eval.py`."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

import run_lm_eval

SAMPLE_RESULTS_PAYLOAD = {
    "results": {
        "gsm8k": {
            "alias": "gsm8k",
            "exact_match,strict-match": 0.75,
            "exact_match_stderr,strict-match": 0.0993,
            "exact_match,flexible-extract": 0.80,
            "exact_match_stderr,flexible-extract": 0.0918,
        },
        "ifeval": {
            "alias": "ifeval",
            "prompt_level_strict_acc,none": 0.68,
            "prompt_level_strict_acc_stderr,none": 0.0469,
            "inst_level_strict_acc,none": 0.74,
            "inst_level_strict_acc_stderr,none": "N/A",
        },
    }
}


def test_suite_quick() -> None:
    cmd = run_lm_eval.build_command(suite="quick")
    assert cmd == [
        "uvx",
        "--from",
        "lm-eval[api]",
        "lm_eval",
        "--model",
        "local-chat-completions",
        "--model_args",
        "model=qwen4-35b-a3b,base_url=http://127.0.0.1:8080/v1/chat/completions,num_concurrent=1,tokenized_requests=False",
        "--tasks",
        "gsm8k",
        "--gen_kwargs",
        "max_gen_toks=2048",
        "--output_path",
        "bench/eval_results",
        "--apply_chat_template",
        "--limit",
        "20",
    ]


def test_suite_standard() -> None:
    cmd = run_lm_eval.build_command(suite="standard")
    assert cmd[cmd.index("--tasks") + 1] == "gsm8k,ifeval"
    assert cmd[cmd.index("--limit") + 1] == "100"
    assert "--apply_chat_template" in cmd


def test_suite_zh() -> None:
    cmd = run_lm_eval.build_command(suite="zh")
    assert cmd[cmd.index("--tasks") + 1] == "ceval-valid"
    assert cmd[cmd.index("--limit") + 1] == "50"


def test_suite_full_omits_limit_by_default() -> None:
    cmd = run_lm_eval.build_command(suite="full")
    assert cmd[cmd.index("--tasks") + 1] == "gsm8k,ifeval,ceval-valid"
    assert "--limit" not in cmd


def test_suite_full_with_user_limit() -> None:
    cmd = run_lm_eval.build_command(suite="full", limit=42)
    assert cmd[cmd.index("--tasks") + 1] == "gsm8k,ifeval,ceval-valid"
    assert cmd[cmd.index("--limit") + 1] == "42"


def test_custom_tasks_limit_and_concurrency() -> None:
    cmd = run_lm_eval.build_command(
        suite="quick",
        tasks="mmlu_pro,humaneval",
        limit=15,
        base_url="http://127.0.0.1:9000/v1/chat/completions",
        model_name="custom-model",
        num_concurrent=4,
        apply_chat_template=False,
        output_dir=Path("out/custom"),
    )
    assert cmd[cmd.index("--tasks") + 1] == "mmlu_pro,humaneval"
    assert cmd[cmd.index("--limit") + 1] == "15"
    assert cmd[cmd.index("--output_path") + 1] == "out/custom"
    assert (
        cmd[cmd.index("--model_args") + 1]
        == "model=custom-model,base_url=http://127.0.0.1:9000/v1/chat/completions,num_concurrent=4,tokenized_requests=False"
    )
    assert "--apply_chat_template" not in cmd


def test_custom_tasks_without_limit_omits_suite_limit() -> None:
    cmd = run_lm_eval.build_command(suite="quick", tasks="hellaswag")
    assert cmd[cmd.index("--tasks") + 1] == "hellaswag"
    assert "--limit" not in cmd


def test_custom_max_gen_toks_and_validation() -> None:
    cmd = run_lm_eval.build_command(suite="quick", max_gen_toks=4096)
    assert cmd[cmd.index("--gen_kwargs") + 1] == "max_gen_toks=4096"
    with pytest.raises(ValueError, match="max-gen-toks"):
        run_lm_eval.build_command(suite="quick", max_gen_toks=0)


def test_health_url_derivation() -> None:
    assert (
        run_lm_eval.health_url_for("http://127.0.0.1:8080/v1/chat/completions")
        == "http://127.0.0.1:8080/health"
    )
    assert (
        run_lm_eval.health_url_for("https://eval.local:8443/api/v1/chat/completions")
        == "https://eval.local:8443/health"
    )
    with pytest.raises(ValueError, match="Invalid --base-url"):
        run_lm_eval.health_url_for("file://localhost/etc/passwd")
    with pytest.raises(ValueError, match="Invalid --base-url"):
        run_lm_eval.health_url_for("ftp://example.com/v1")


def test_build_env_hf_endpoint_and_socks_sanitization() -> None:
    env_keep = run_lm_eval.build_env(
        {"HF_ENDPOINT": "https://mirror.example", "PATH": "/usr/bin"}, None
    )
    assert env_keep["HF_ENDPOINT"] == "https://mirror.example"
    assert env_keep["PATH"] == "/usr/bin"
    assert env_keep["UV_NO_CONFIG"] == "1"

    env_override = run_lm_eval.build_env(
        {"HF_ENDPOINT": "https://old.example"}, "https://new.example"
    )
    assert env_override["HF_ENDPOINT"] == "https://new.example"
    assert env_override["UV_NO_CONFIG"] == "1"

    env_sanitized = run_lm_eval.build_env(
        {
            "PATH": "/usr/bin",
            "ALL_PROXY": "socks5://127.0.0.1:1080",
            "all_proxy": "socks5h://127.0.0.1:1080",
            "HTTPS_PROXY": "http://127.0.0.1:7890",
            "UV_NO_CONFIG": "0",
        },
        None,
    )
    assert "ALL_PROXY" not in env_sanitized
    assert "all_proxy" not in env_sanitized
    assert env_sanitized["UV_NO_CONFIG"] == "1"
    assert env_sanitized["HTTPS_PROXY"] == "http://127.0.0.1:7890"


def test_dry_run_exits_zero_and_skips_health_and_runner() -> None:
    called: list[str] = []

    def fail_health(_url: str) -> tuple[bool, str]:
        called.append("health")
        return False, "should not run"

    def fail_runner(_cmd: list[str], _env: dict[str, str]) -> int:
        called.append("runner")
        return 1

    stdout = io.StringIO()
    with redirect_stdout(stdout):
        rc = run_lm_eval.main(
            ["--suite", "quick", "--model", "qwen4-test", "--dry-run"],
            env={"PATH": "/usr/bin"},
            health_checker=fail_health,
            runner=fail_runner,
        )

    assert rc == 0
    assert called == []
    rendered = stdout.getvalue().strip()
    assert "uvx --from 'lm-eval[api]' lm_eval" in rendered
    assert "model=qwen4-test" in rendered
    assert "--tasks gsm8k" in rendered
    assert "--gen_kwargs max_gen_toks=2048" in rendered
    assert "--limit 20" in rendered


def test_dry_run_custom_max_gen_toks_and_hf_endpoint() -> None:
    stdout = io.StringIO()
    with redirect_stdout(stdout):
        rc = run_lm_eval.main(
            [
                "--suite",
                "zh",
                "--max-gen-toks",
                "4096",
                "--hf-endpoint",
                "https://mirror.example",
                "--dry-run",
            ],
            env={"PATH": "/usr/bin"},
        )
    assert rc == 0
    rendered = stdout.getvalue().strip()
    assert rendered.startswith("HF_ENDPOINT=https://mirror.example uvx ")
    assert "--gen_kwargs max_gen_toks=4096" in rendered


def test_main_passes_sanitized_env_to_runner(tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def fake_runner(cmd: list[str], env: dict[str, str]) -> int:
        captured["cmd"] = cmd
        captured["env"] = env
        return 0

    rc = run_lm_eval.main(
        ["--suite", "quick", "--max-gen-toks", "3072", "--output-dir", str(tmp_path)],
        env={
            "PATH": "/usr/bin",
            "ALL_PROXY": "socks5://127.0.0.1:1080",
            "all_proxy": "socks5h://127.0.0.1:1080",
        },
        health_checker=lambda _url: (True, "ok"),
        runner=fake_runner,
    )

    assert rc == 0
    cmd = captured["cmd"]
    env = captured["env"]
    assert isinstance(cmd, list)
    assert isinstance(env, dict)
    assert cmd[cmd.index("--gen_kwargs") + 1] == "max_gen_toks=3072"
    assert "ALL_PROXY" not in env
    assert "all_proxy" not in env
    assert env["UV_NO_CONFIG"] == "1"


def test_health_failure_aborts_before_runner() -> None:
    runner_called: list[bool] = []

    def unhealthy(_url: str) -> tuple[bool, str]:
        return False, "server down"

    def runner(_cmd: list[str], _env: dict[str, str]) -> int:
        runner_called.append(True)
        return 0

    stderr = io.StringIO()
    with redirect_stderr(stderr):
        rc = run_lm_eval.main(
            ["--suite", "quick"],
            env={"PATH": "/usr/bin"},
            health_checker=unhealthy,
            runner=runner,
        )

    assert rc == 1
    assert runner_called == []
    assert "server down" in stderr.getvalue()


def test_main_prints_summary_from_output_json(tmp_path: Path) -> None:
    def fake_runner(_cmd: list[str], _env: dict[str, str]) -> int:
        result_dir = tmp_path / "qwen3.8-flash-next"
        result_dir.mkdir(parents=True, exist_ok=True)
        (result_dir / "results_2026-11-28T14-00-00.json").write_text(
            json.dumps(SAMPLE_RESULTS_PAYLOAD),
            encoding="utf-8",
        )
        return 0

    stdout = io.StringIO()
    with redirect_stdout(stdout):
        rc = run_lm_eval.main(
            ["--suite", "standard", "--output-dir", str(tmp_path)],
            env={"PATH": "/usr/bin"},
            health_checker=lambda _url: (True, "ok"),
            runner=fake_runner,
        )

    assert rc == 0
    output = stdout.getvalue()
    assert "gsm8k" in output
    assert "0.7500" in output
    assert "±0.0993" in output
    assert "ifeval" in output
    assert "0.6800" in output
    assert "N/A" in output


def test_parse_eval_summary_and_empty_table() -> None:
    rows = run_lm_eval.parse_eval_summary(SAMPLE_RESULTS_PAYLOAD)
    assert rows == [
        run_lm_eval.MetricRow("gsm8k", "exact_match", "strict-match", 0.75, 0.0993),
        run_lm_eval.MetricRow("gsm8k", "exact_match", "flexible-extract", 0.80, 0.0918),
        run_lm_eval.MetricRow("ifeval", "prompt_level_strict_acc", "none", 0.68, 0.0469),
        run_lm_eval.MetricRow("ifeval", "inst_level_strict_acc", "none", 0.74, None),
    ]
    assert (
        run_lm_eval.format_summary_table([])
        == "No numeric evaluation metrics found in results JSON."
    )
