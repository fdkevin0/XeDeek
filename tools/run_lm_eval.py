#!/usr/bin/env python3
"""Standard EleutherAI lm-evaluation-harness runner for XeDeek via uvx.

Runs ``uvx --from "lm-eval[api]" lm_eval`` against an OpenAI-compatible
XeDeek server endpoint (``local-chat-completions``) without adding torch or
transformers dependencies to ``uv.lock``.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_MODEL_NAME = "qwen4-35b-a3b"
DEFAULT_OUTPUT_DIR = Path("bench/eval_results")
DEFAULT_NUM_CONCURRENT = 1
DEFAULT_MAX_GEN_TOKS = 2048
DEFAULT_HEALTH_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class SuiteSpec:
    tasks: str
    default_limit: int | None
    description: str


SUITES: dict[str, SuiteSpec] = {
    "quick": SuiteSpec(
        tasks="gsm8k",
        default_limit=20,
        description="Fast ~2-3 min math sanity check (gsm8k, limit 20)",
    ),
    "standard": SuiteSpec(
        tasks="gsm8k,ifeval",
        default_limit=100,
        description="Balanced math + instruction-following benchmark (gsm8k,ifeval, limit 100)",
    ),
    "zh": SuiteSpec(
        tasks="ceval-valid",
        default_limit=50,
        description="Chinese knowledge & reasoning benchmark (ceval-valid, limit 50)",
    ),
    "full": SuiteSpec(
        tasks="gsm8k,ifeval,ceval-valid",
        default_limit=None,
        description="Full suite without default sample limit (gsm8k,ifeval,ceval-valid)",
    ),
}


@dataclass(frozen=True)
class MetricRow:
    task: str
    metric: str
    filter_name: str
    value: float
    stderr: float | None


def build_parser() -> argparse.ArgumentParser:
    suite_help = "; ".join(f"{name}: {spec.description}" for name, spec in SUITES.items())
    parser = argparse.ArgumentParser(
        description="Run EleutherAI lm-evaluation-harness against a XeDeek OpenAI endpoint via uvx.",
    )
    parser.add_argument(
        "--suite",
        choices=tuple(SUITES.keys()),
        default="quick",
        help=f"Built-in evaluation suite ({suite_help}). Default: quick.",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Comma-separated lm_eval task list overriding --suite (omits suite default --limit unless --limit is set).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of samples per task (overrides suite default limit).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=DEFAULT_BASE_URL,
        help=f"OpenAI chat completions endpoint URL. Default: {DEFAULT_BASE_URL}.",
    )
    parser.add_argument(
        "--model-name",
        "--model",
        dest="model_name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"Model identifier sent in API requests. Default: {DEFAULT_MODEL_NAME}.",
    )
    parser.add_argument(
        "--num-concurrent",
        type=int,
        default=DEFAULT_NUM_CONCURRENT,
        help=f"Concurrent HTTP requests (keep 1 for single-GPU Arc A770). Default: {DEFAULT_NUM_CONCURRENT}.",
    )
    parser.add_argument(
        "--max-gen-toks",
        type=int,
        default=DEFAULT_MAX_GEN_TOKS,
        help=(
            "Maximum generated tokens per sample passed via --gen_kwargs max_gen_toks=<N> "
            f"(avoids lm_eval's 256-token truncation on reasoning models). Default: {DEFAULT_MAX_GEN_TOKS}."
        ),
    )
    parser.add_argument(
        "--apply-chat-template",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass --apply_chat_template to lm_eval (enabled by default for local-chat-completions).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for lm_eval JSON results. Default: {DEFAULT_OUTPUT_DIR}.",
    )
    parser.add_argument(
        "--hf-endpoint",
        type=str,
        default=None,
        help="Optional HuggingFace Hub mirror URL passed as HF_ENDPOINT (preserves existing HF_ENDPOINT if unset).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact uvx command without performing health checks or running evaluation.",
    )
    return parser


def resolve_tasks_and_limit(
    suite: str,
    tasks: str | None,
    limit: int | None,
) -> tuple[str, int | None]:
    """Return effective (tasks, limit) for the requested suite/overrides."""
    if tasks is not None:
        cleaned = tasks.strip()
        if not cleaned:
            raise ValueError("--tasks must not be empty")
        return cleaned, limit
    spec = SUITES[suite]
    effective_limit = limit if limit is not None else spec.default_limit
    return spec.tasks, effective_limit


def health_url_for(base_url: str) -> str:
    """Derive ``<origin>/health`` from an HTTP(S) endpoint URL."""
    parts = urllib.parse.urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"Invalid --base-url (expected http(s)://host[:port]/...): {base_url!r}")
    return f"{parts.scheme}://{parts.netloc}/health"


def build_command(
    *,
    suite: str = "quick",
    tasks: str | None = None,
    limit: int | None = None,
    base_url: str = DEFAULT_BASE_URL,
    model_name: str = DEFAULT_MODEL_NAME,
    num_concurrent: int = DEFAULT_NUM_CONCURRENT,
    max_gen_toks: int = DEFAULT_MAX_GEN_TOKS,
    apply_chat_template: bool = True,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> list[str]:
    """Construct the ``uvx --from "lm-eval[api]" lm_eval ...`` argv list."""
    if num_concurrent < 1:
        raise ValueError("--num-concurrent must be >= 1")
    if max_gen_toks < 1:
        raise ValueError("--max-gen-toks must be >= 1")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be >= 1")

    effective_tasks, effective_limit = resolve_tasks_and_limit(suite, tasks, limit)
    model_args = (
        f"model={model_name},"
        f"base_url={base_url},"
        f"num_concurrent={num_concurrent},"
        "tokenized_requests=False"
    )
    cmd = [
        "uvx",
        "--from",
        "lm-eval[api]",
        "lm_eval",
        "--model",
        "local-chat-completions",
        "--model_args",
        model_args,
        "--tasks",
        effective_tasks,
        "--gen_kwargs",
        f"max_gen_toks={max_gen_toks}",
        "--output_path",
        str(output_dir),
    ]
    if apply_chat_template:
        cmd.append("--apply_chat_template")
    if effective_limit is not None:
        cmd.extend(["--limit", str(effective_limit)])
    return cmd


def build_env(base_env: Mapping[str, str], hf_endpoint: str | None) -> dict[str, str]:
    """Build sanitized subprocess environment for ``uvx`` / ``lm_eval``.

    Drops ``ALL_PROXY``/``all_proxy`` (prevents ``httpx`` ``socksio`` ImportError
    in ``uvx`` sandboxes) and forces ``UV_NO_CONFIG=1`` (avoids stale mirror
    timeouts in user ``~/.config/uv/uv.toml``).
    """
    env = dict(base_env)
    env.pop("ALL_PROXY", None)
    env.pop("all_proxy", None)
    env["UV_NO_CONFIG"] = "1"
    if hf_endpoint:
        env["HF_ENDPOINT"] = hf_endpoint
    return env


def format_dry_run_command(cmd: Sequence[str], env: Mapping[str, str]) -> str:
    """Format a copy-pasteable shell command, prefixing HF_ENDPOINT when set."""
    quoted = shlex.join(cmd)
    hf_endpoint = env.get("HF_ENDPOINT")
    if hf_endpoint:
        return f"HF_ENDPOINT={shlex.quote(hf_endpoint)} {quoted}"
    return quoted


def check_health(base_url: str, timeout: float = DEFAULT_HEALTH_TIMEOUT_S) -> tuple[bool, str]:
    """Hit ``GET <origin>/health`` to verify XeDeek server availability."""
    url = health_url_for(base_url)
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if 200 <= status < 300:
                return True, f"Health check OK ({status}) at {url}"
            return False, f"Health check failed with HTTP {status} at {url}"
    except urllib.error.HTTPError as exc:
        return False, f"Health check failed with HTTP {exc.code} at {url}: {exc.reason}"
    except (urllib.error.URLError, OSError) as exc:
        return (
            False,
            f"Cannot reach XeDeek server at {url} ({exc}). "
            "Ensure the XeDeek daemon is running (`xedeek daemon start` and `xedeek use <model>`) "
            "or pass --base-url.",
        )


def find_latest_results_json(output_dir: Path, since_mtime: float = 0.0) -> Path | None:
    """Find the most recently modified ``results*.json`` file under ``output_dir``."""
    if not output_dir.exists():
        return None
    candidates: list[tuple[float, Path]] = []
    for path in output_dir.rglob("results*.json"):
        if not path.is_file():
            continue
        mtime = path.stat().st_mtime
        if mtime >= since_mtime:
            candidates.append((mtime, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def parse_eval_summary(payload: Mapping[str, Any]) -> list[MetricRow]:
    """Extract normalized metric rows from an ``lm_eval`` output JSON payload."""
    results = payload.get("results")
    if not isinstance(results, Mapping):
        return []

    rows: list[MetricRow] = []
    for task_name, metrics in results.items():
        if not isinstance(metrics, Mapping):
            continue
        for key, raw_val in metrics.items():
            if not isinstance(key, str) or key == "alias":
                continue
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                continue

            metric_name, sep, filter_name = key.partition(",")
            if metric_name.endswith("_stderr"):
                continue

            stderr_key = f"{metric_name}_stderr,{filter_name}" if sep else f"{metric_name}_stderr"
            raw_stderr = metrics.get(stderr_key)
            stderr_val = (
                float(raw_stderr)
                if not isinstance(raw_stderr, bool) and isinstance(raw_stderr, (int, float))
                else None
            )
            rows.append(
                MetricRow(
                    task=str(task_name),
                    metric=metric_name,
                    filter_name=filter_name or "none",
                    value=float(raw_val),
                    stderr=stderr_val,
                )
            )
    return rows


def format_summary_table(rows: Sequence[MetricRow]) -> str:
    """Render a concise ASCII summary table for parsed ``lm_eval`` metrics."""
    if not rows:
        return "No numeric evaluation metrics found in results JSON."

    headers = ("Task", "Metric", "Filter", "Score", "Stderr")
    formatted_rows = [
        (
            row.task,
            row.metric,
            row.filter_name,
            f"{row.value:.4f}",
            f"±{row.stderr:.4f}" if row.stderr is not None else "N/A",
        )
        for row in rows
    ]
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in formatted_rows)) for i in range(len(headers))
    ]

    def _fmt(cols: Sequence[str]) -> str:
        return " | ".join(
            cols[i].rjust(widths[i]) if i >= 3 else cols[i].ljust(widths[i])
            for i in range(len(cols))
        )

    sep = "-+-".join("-" * w for w in widths)
    lines = [_fmt(headers), sep, *(_fmt(r) for r in formatted_rows)]
    return "\n".join(lines)


def _default_runner(cmd: list[str], env: dict[str, str]) -> int:
    proc = subprocess.run(cmd, env=env, check=False)
    return proc.returncode


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    health_checker: Callable[[str], tuple[bool, str]] | None = None,
    runner: Callable[[list[str], dict[str, str]], int] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cmd = build_command(
            suite=args.suite,
            tasks=args.tasks,
            limit=args.limit,
            base_url=args.base_url,
            model_name=args.model_name,
            num_concurrent=args.num_concurrent,
            max_gen_toks=args.max_gen_toks,
            apply_chat_template=args.apply_chat_template,
            output_dir=args.output_dir,
        )
        health_url_for(args.base_url)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    effective_env = build_env(os.environ if env is None else env, args.hf_endpoint)
    if args.dry_run:
        print(format_dry_run_command(cmd, effective_env))
        return 0

    check_fn = check_health if health_checker is None else health_checker
    ok, msg = check_fn(args.base_url)
    if not ok:
        print(f"Error: {msg}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.time() - 1.0
    run_fn = _default_runner if runner is None else runner
    rc = run_fn(cmd, effective_env)
    if rc != 0:
        return rc

    results_path = find_latest_results_json(args.output_dir, since_mtime=started_at)
    if results_path is None:
        print(f"Warning: no results*.json found under {args.output_dir}", file=sys.stderr)
        return 0

    payload = json.loads(results_path.read_text(encoding="utf-8"))
    rows = parse_eval_summary(payload)
    print(f"\n=== lm-evaluation-harness summary ({results_path}) ===")
    print(format_summary_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
