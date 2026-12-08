#!/usr/bin/env python3
"""EleutherAI lm-evaluation-harness runner for XeDeek via uvx (`local-chat-completions`)."""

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

from _env import strip_socks_proxy_env

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_MODEL_NAME = "qwen4-35b-a3b"
DEFAULT_OUTPUT_DIR = Path("bench/eval_results")

SUITES: dict[str, tuple[str, int | None]] = {
    "quick": ("gsm8k", 20),
    "standard": ("gsm8k,ifeval", 100),
    "zh": ("ceval-valid", 50),
    "full": ("gsm8k,ifeval,ceval-valid", None),
}


@dataclass(frozen=True)
class MetricRow:
    task: str
    metric: str
    filter_name: str
    value: float
    stderr: float | None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run lm_eval against a XeDeek OpenAI endpoint via uvx."
    )
    ap.add_argument("--suite", choices=tuple(SUITES), default="quick")
    ap.add_argument("--tasks", default=None, help="Comma-separated tasks overriding --suite.")
    ap.add_argument("--limit", type=int, default=None, help="Max samples per task.")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model-name", "--model", dest="model_name", default=DEFAULT_MODEL_NAME)
    ap.add_argument("--num-concurrent", type=int, default=1)
    ap.add_argument("--max-gen-toks", type=int, default=2048)
    ap.add_argument("--apply-chat-template", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--hf-endpoint", default=None)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def health_url_for(base_url: str) -> str:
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
    num_concurrent: int = 1,
    max_gen_toks: int = 2048,
    apply_chat_template: bool = True,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> list[str]:
    if num_concurrent < 1:
        raise ValueError("--num-concurrent must be >= 1")
    if max_gen_toks < 1:
        raise ValueError("--max-gen-toks must be >= 1")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be >= 1")

    if tasks is not None:
        effective_tasks, effective_limit = tasks.strip(), limit
        if not effective_tasks:
            raise ValueError("--tasks must not be empty")
    else:
        effective_tasks, default_limit = SUITES[suite]
        effective_limit = limit if limit is not None else default_limit

    model_args = f"model={model_name},base_url={base_url},num_concurrent={num_concurrent},tokenized_requests=False"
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
    env = strip_socks_proxy_env(base_env)
    env["UV_NO_CONFIG"] = "1"
    if hf_endpoint:
        env["HF_ENDPOINT"] = hf_endpoint
    return env


def check_health(base_url: str, timeout: float = 5.0) -> tuple[bool, str]:
    url = health_url_for(base_url)
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, method="GET"), timeout=timeout
        ) as resp:
            status = getattr(resp, "status", 200)
            return (200 <= status < 300, f"Health check ({status}) at {url}")
    except urllib.error.HTTPError as exc:
        return False, f"Health check failed with HTTP {exc.code} at {url}: {exc.reason}"
    except (urllib.error.URLError, OSError) as exc:
        return False, f"Cannot reach XeDeek server at {url} ({exc})."


def parse_eval_summary(payload: Mapping[str, Any]) -> list[MetricRow]:
    results = payload.get("results")
    if not isinstance(results, Mapping):
        return []
    rows: list[MetricRow] = []
    for task_name, metrics in results.items():
        if not isinstance(metrics, Mapping):
            continue
        for key, raw_val in metrics.items():
            if (
                not isinstance(key, str)
                or key == "alias"
                or isinstance(raw_val, bool)
                or not isinstance(raw_val, (int, float))
            ):
                continue
            metric_name, sep, filter_name = key.partition(",")
            if metric_name.endswith("_stderr"):
                continue
            raw_se = metrics.get(
                f"{metric_name}_stderr,{filter_name}" if sep else f"{metric_name}_stderr"
            )
            stderr = (
                float(raw_se)
                if not isinstance(raw_se, bool) and isinstance(raw_se, (int, float))
                else None
            )
            rows.append(
                MetricRow(
                    str(task_name), metric_name, filter_name or "none", float(raw_val), stderr
                )
            )
    return rows


def format_summary_table(rows: Sequence[MetricRow]) -> str:
    if not rows:
        return "No numeric evaluation metrics found in results JSON."
    headers = ("Task", "Metric", "Filter", "Score", "Stderr")
    table = [
        (
            r.task,
            r.metric,
            r.filter_name,
            f"{r.value:.4f}",
            f"±{r.stderr:.4f}" if r.stderr is not None else "N/A",
        )
        for r in rows
    ]
    widths = [max(len(headers[i]), *(len(r[i]) for r in table)) for i in range(len(headers))]

    def _fmt(cols: Sequence[str]) -> str:
        return " | ".join(
            cols[i].rjust(widths[i]) if i >= 3 else cols[i].ljust(widths[i])
            for i in range(len(cols))
        )

    return "\n".join(
        [_fmt(headers), "-+-".join("-" * w for w in widths), *(_fmt(r) for r in table)]
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    health_checker: Callable[[str], tuple[bool, str]] | None = None,
    runner: Callable[[list[str], dict[str, str]], int] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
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
        hf_ep = effective_env.get("HF_ENDPOINT")
        prefix = f"HF_ENDPOINT={shlex.quote(hf_ep)} " if hf_ep else ""
        print(f"{prefix}{shlex.join(cmd)}")
        return 0

    ok, msg = (check_health if health_checker is None else health_checker)(args.base_url)
    if not ok:
        print(f"Error: {msg}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.time() - 1.0
    run_fn = runner or (lambda c, e: subprocess.run(c, env=e, check=False).returncode)
    rc = run_fn(cmd, effective_env)
    if rc != 0:
        return rc

    candidates = [
        (p.stat().st_mtime, p)
        for p in args.output_dir.rglob("results*.json")
        if p.is_file() and p.stat().st_mtime >= started_at
    ]
    if not candidates:
        print(f"Warning: no results*.json found under {args.output_dir}", file=sys.stderr)
        return 0
    results_path = max(candidates, key=lambda item: item[0])[1]
    rows = parse_eval_summary(json.loads(results_path.read_text(encoding="utf-8")))
    print(f"\n=== lm-evaluation-harness summary ({results_path}) ===\n{format_summary_table(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
