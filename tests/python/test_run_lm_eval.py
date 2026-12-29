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


@pytest.mark.parametrize(
    ("suite", "tasks", "limit", "exp_tasks", "exp_pkg", "exp_tail"),
    [
        ("quick", None, None, "gsm8k", "lm-eval[api]", ["--apply_chat_template", "--limit", "20"]),
        (
            "standard",
            None,
            None,
            "gsm8k,ifeval",
            "lm-eval[api,ifeval]",
            ["--apply_chat_template", "--limit", "100"],
        ),
        (
            "zh",
            None,
            None,
            "ceval-valid",
            "lm-eval[api]",
            ["--apply_chat_template", "--limit", "50"],
        ),
        (
            "full",
            None,
            None,
            "gsm8k,ifeval,ceval-valid",
            "lm-eval[api,ifeval]",
            ["--apply_chat_template"],
        ),
        (
            "full",
            None,
            42,
            "gsm8k,ifeval,ceval-valid",
            "lm-eval[api,ifeval]",
            ["--apply_chat_template", "--limit", "42"],
        ),
        ("quick", "hellaswag", None, "hellaswag", "lm-eval[api]", ["--apply_chat_template"]),
        (
            "quick",
            "gsm8k, ifeval",
            None,
            "gsm8k, ifeval",
            "lm-eval[api,ifeval]",
            ["--apply_chat_template"],
        ),
    ],
)
def test_build_command_suites_and_overrides(
    suite: str,
    tasks: str | None,
    limit: int | None,
    exp_tasks: str,
    exp_pkg: str,
    exp_tail: list[str],
) -> None:
    cmd = run_lm_eval.build_command(suite=suite, tasks=tasks, limit=limit)
    assert cmd[:6] == [
        "uvx",
        "--from",
        exp_pkg,
        "lm_eval",
        "--model",
        "local-chat-completions",
    ]
    assert cmd[cmd.index("--tasks") + 1] == exp_tasks
    assert cmd[14:] == exp_tail


def test_build_command_custom_args_and_validation() -> None:
    cmd = run_lm_eval.build_command(
        tasks="mmlu_pro,humaneval",
        limit=15,
        base_url="http://127.0.0.1:9000/v1/chat/completions",
        model_name="custom-model",
        num_concurrent=4,
        max_gen_toks=4096,
        apply_chat_template=False,
        output_dir=Path("out/custom"),
    )
    assert cmd[cmd.index("--output_path") + 1] == "out/custom"
    assert cmd[cmd.index("--gen_kwargs") + 1] == "max_gen_toks=4096"
    margs = "model=custom-model,base_url=http://127.0.0.1:9000/v1/chat/completions,num_concurrent=4,tokenized_requests=False"
    assert cmd[cmd.index("--model_args") + 1] == margs
    assert "--apply_chat_template" not in cmd
    with pytest.raises(ValueError, match="max-gen-toks"):
        run_lm_eval.build_command(max_gen_toks=0)


def test_health_url_and_build_env_sanitization() -> None:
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
    raw = {
        "PATH": "/usr/bin",
        "HF_ENDPOINT": "https://old.example",
        "ALL_PROXY": "socks5://127.0.0.1:1080",
        "all_proxy": "socks5h://127.0.0.1:1080",
        "HTTPS_PROXY": "http://127.0.0.1:7890",
        "UV_NO_CONFIG": "0",
    }
    assert run_lm_eval.build_env(raw, "https://new.example") == {
        "PATH": "/usr/bin",
        "HF_ENDPOINT": "https://new.example",
        "HTTPS_PROXY": "http://127.0.0.1:7890",
        "UV_NO_CONFIG": "1",
    }


def test_dry_run_skips_health_and_runner() -> None:
    called: list[str] = []
    out = io.StringIO()
    argv = [
        "--suite",
        "zh",
        "--model",
        "qwen4-test",
        "--max-gen-toks",
        "4096",
        "--hf-endpoint",
        "https://mirror.example",
        "--dry-run",
    ]
    with redirect_stdout(out):
        rc = run_lm_eval.main(
            argv,
            env={"PATH": "/usr/bin"},
            health_checker=lambda _u: (called.append("health") or False, "no"),
            runner=lambda _c, _e: called.append("runner") or 1,
        )
    assert rc == 0
    assert called == []
    text = out.getvalue().strip()
    assert text.startswith("HF_ENDPOINT=https://mirror.example uvx ")
    assert "model=qwen4-test" in text
    assert "--gen_kwargs max_gen_toks=4096" in text


def test_health_failure_aborts_before_runner() -> None:
    called: list[bool] = []
    err = io.StringIO()
    with redirect_stderr(err):
        rc = run_lm_eval.main(
            ["--suite", "quick"],
            env={"PATH": "/usr/bin"},
            health_checker=lambda _u: (False, "server down"),
            runner=lambda _c, _e: called.append(True) or 0,
        )
    assert rc == 1
    assert called == []
    assert "server down" in err.getvalue()


def test_main_runs_with_sanitized_env_and_prints_summary(tmp_path: Path) -> None:
    captured_env: dict[str, str] = {}

    def fake_runner(_cmd: list[str], env: dict[str, str]) -> int:
        captured_env.update(env)
        p = tmp_path / "model" / "results_2026.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(SAMPLE_RESULTS_PAYLOAD), encoding="utf-8")
        return 0

    out = io.StringIO()
    with redirect_stdout(out):
        rc = run_lm_eval.main(
            ["--suite", "standard", "--max-gen-toks", "3072", "--output-dir", str(tmp_path)],
            env={"PATH": "/usr/bin", "ALL_PROXY": "socks5://127.0.0.1:1080"},
            health_checker=lambda _u: (True, "ok"),
            runner=fake_runner,
        )
    assert rc == 0
    assert "ALL_PROXY" not in captured_env
    assert captured_env["UV_NO_CONFIG"] == "1"
    text = out.getvalue()
    assert "gsm8k" in text
    assert "0.7500" in text
    assert "±0.0993" in text
    assert "N/A" in text
    assert (
        run_lm_eval.format_summary_table([])
        == "No numeric evaluation metrics found in results JSON."
    )
