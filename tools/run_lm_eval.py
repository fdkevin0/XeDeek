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
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--limit", type=int, default=None)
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
        eff_tasks, eff_limit = tasks.strip(), limit
        if not eff_tasks:
            raise ValueError("--tasks must not be empty")
    else:
        eff_tasks, def_lim = SUITES[suite]
        eff_limit = limit if limit is not None else def_lim

    task_names = [t.strip() for t in eff_tasks.split(",") if t.strip()]
    pkg_spec = "lm-eval[api,ifeval]" if "ifeval" in task_names else "lm-eval[api]"
    margs = f"model={model_name},base_url={base_url},num_concurrent={num_concurrent},tokenized_requests=False"
    cmd = [
        "uvx",
        "--from",
        pkg_spec,
        "lm_eval",
        "--model",
        "local-chat-completions",
        "--model_args",
        margs,
        "--tasks",
        eff_tasks,
        "--gen_kwargs",
        f"max_gen_toks={max_gen_toks}",
        "--output_path",
        str(output_dir),
    ]
    if apply_chat_template:
        cmd.append("--apply_chat_template")
    if eff_limit is not None:
        cmd.extend(["--limit", str(eff_limit)])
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
        ) as r:
            st = getattr(r, "status", 200)
            return (200 <= st < 300, f"Health check ({st}) at {url}")
    except urllib.error.HTTPError as exc:
        return False, f"Health check failed with HTTP {exc.code} at {url}: {exc.reason}"
    except (urllib.error.URLError, OSError) as exc:
        return False, f"Cannot reach XeDeek server at {url} ({exc})."


def parse_eval_summary(payload: Mapping[str, Any]) -> list[MetricRow]:
    results = payload.get("results")
    if not isinstance(results, Mapping):
        return []
    rows: list[MetricRow] = []
    for task, metrics in results.items():
        if not isinstance(metrics, Mapping):
            continue
        for key, val in metrics.items():
            if (
                not isinstance(key, str)
                or key == "alias"
                or isinstance(val, bool)
                or not isinstance(val, (int, float))
            ):
                continue
            mname, sep, fname = key.partition(",")
            if mname.endswith("_stderr"):
                continue
            se = metrics.get(f"{mname}_stderr,{fname}" if sep else f"{mname}_stderr")
            stderr = (
                float(se) if not isinstance(se, bool) and isinstance(se, (int, float)) else None
            )
            rows.append(MetricRow(str(task), mname, fname or "none", float(val), stderr))
    return rows


def format_summary_table(rows: Sequence[MetricRow]) -> str:
    if not rows:
        return "No numeric evaluation metrics found in results JSON."
    hdrs = ("Task", "Metric", "Filter", "Score", "Stderr")
    tbl = [
        (
            r.task,
            r.metric,
            r.filter_name,
            f"{r.value:.4f}",
            f"±{r.stderr:.4f}" if r.stderr is not None else "N/A",
        )
        for r in rows
    ]
    ws = [max(len(hdrs[i]), *(len(r[i]) for r in tbl)) for i in range(5)]

    def _row(c: Sequence[str]) -> str:
        return " | ".join(c[i].rjust(ws[i]) if i >= 3 else c[i].ljust(ws[i]) for i in range(5))

    return "\n".join([_row(hdrs), "-+-".join("-" * w for w in ws), *(_row(r) for r in tbl)])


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

    eff_env = build_env(os.environ if env is None else env, args.hf_endpoint)
    if args.dry_run:
        ep = eff_env.get("HF_ENDPOINT")
        print(f"{f'HF_ENDPOINT={shlex.quote(ep)} ' if ep else ''}{shlex.join(cmd)}")
        return 0
    ok, msg = (check_health if health_checker is None else health_checker)(args.base_url)
    if not ok:
        print(f"Error: {msg}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time() - 1.0
    rc = (runner or (lambda c, e: subprocess.run(c, env=e, check=False).returncode))(cmd, eff_env)
    if rc != 0:
        return rc
    cands = [
        (p.stat().st_mtime, p)
        for p in args.output_dir.rglob("results*.json")
        if p.is_file() and p.stat().st_mtime >= started
    ]
    if not cands:
        print(f"Warning: no results*.json found under {args.output_dir}", file=sys.stderr)
        return 0
    rp = max(cands, key=lambda item: item[0])[1]
    rows = parse_eval_summary(json.loads(rp.read_text(encoding="utf-8")))
    print(f"\n=== lm-evaluation-harness summary ({rp}) ===\n{format_summary_table(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
