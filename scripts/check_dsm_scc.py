#!/usr/bin/env python3
"""Verify every workspace crate has 0 top-level module SCCs via `cargo-modules`."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

WORKSPACE_CRATES: tuple[tuple[str, str], ...] = (
    ("xedeek-core", "xedeek_core"),
    ("xedeek-sys", "xedeek_sys"),
    ("xedeek-runtime", "xedeek_runtime"),
    ("xedeek-model-io", "xedeek_model_io"),
    ("xedeek-frontend", "xedeek_frontend"),
    ("xedeek-gpu", "xedeek_gpu"),
    ("xedeek-cpu", "xedeek_cpu"),
    ("xedeek-engine", "xedeek_engine"),
    ("xedeek-server", "xedeek_server"),
    ("xedeek-cli", "xedeek_cli"),
)

EDGE_RE = re.compile(r'^\s*"([^"]+)"\s*->\s*"([^"]+)"\s*\[([^\]]*)\]')


def tarjan_scc(nodes: set[str], edges: set[tuple[str, str]]) -> list[list[str]]:
    adj: dict[str, set[str]] = defaultdict(set)
    for u, v in edges:
        if u != v:
            adj[u].add(v)
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(adj[v]):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for v in sorted(nodes):
        if v not in indices:
            strongconnect(v)
    return sccs


def top_mod(node: str, crate_root: str) -> str:
    prefix = f"{crate_root}::"
    stripped = node[len(prefix) :] if node.startswith(prefix) else node
    return stripped.split("::", 1)[0]


def check_crate(pkg: str, crate_root: str) -> list[list[str]]:
    cmd = [
        "cargo",
        "modules",
        "dependencies",
        "-p",
        pkg,
        "--lib",
        "--no-externs",
        "--no-sysroot",
        "--no-fns",
        "--no-traits",
        "--no-types",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"cargo modules failed for {pkg}:\n{res.stderr}")

    nodes: set[str] = set()
    uses: list[tuple[str, str]] = []
    for line in res.stdout.splitlines():
        m = EDGE_RE.match(line)
        if not m:
            continue
        u, v, attrs = m.groups()
        nodes.add(u)
        nodes.add(v)
        if 'label="uses"' in attrs:
            uses.append((u, v))

    top_nodes = {top_mod(n, crate_root) for n in nodes if n != crate_root}
    top_edges = {
        (top_mod(u, crate_root), top_mod(v, crate_root))
        for u, v in uses
        if u != crate_root and v != crate_root and top_mod(u, crate_root) != top_mod(v, crate_root)
    }
    return tarjan_scc(top_nodes, top_edges)


def main() -> int:
    max_workers = min(len(WORKSPACE_CRATES), os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(lambda item: (item[0], check_crate(*item)), WORKSPACE_CRATES))

    failed = False
    for pkg, sccs in results:
        if sccs:
            failed = True
            sys.stderr.write(f"FAIL [rust-dsm]: {pkg} has {len(sccs)} top-level SCC(s): {sccs}\n")
    if failed:
        return 1
    print(
        f"OK [rust-dsm]: {len(WORKSPACE_CRATES)}/{len(WORKSPACE_CRATES)} workspace crates have 0 top-level module SCCs."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
