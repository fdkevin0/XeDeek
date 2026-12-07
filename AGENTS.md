# XeDeek Agent & Contributor Guide

XeDeek is a Pure Safe Rust (`6/8` crates `#![forbid(unsafe_code)]`) + zero-SYCL Intel Level Zero ESIMD LLM inference engine for Intel Arc GPUs and heterogeneous CPU MoE.

## Documentation Map

- Architecture, 8-crate safety boundaries, and roadmap: `docs/ARCHITECTURE.md`
- Supported models and `models.json` recipes: `docs/MODELS.md`
- CLI workflows, daemon, benchmarking, and AutoRound quantization: `docs/WORKFLOWS.md`
- Measured benchmarks and declarative matrix: `docs/BENCHMARKS.md` (`benchmarks/matrix.json`)
- PR rules, commit style, and verification tiers: `CONTRIBUTING.md`

## Safe Local Verification

Run offline checks freely without waiting for approval:

```bash
just check                       # local offline suite (fmt, clippy, deslop, tests, python, docs, hygiene)
./scripts/check.sh --strict all  # exact CI strict gate
just bench-check                 # verify benchmarks/matrix.json, ledgers, and docs/BENCHMARKS.md sync
```

## Non-Negotiable Invariants

- Keep `xedeek-core`, `xedeek-runtime`, `xedeek-hf`, `xedeek-server`, `xedeek-engine`, and `xedeek-cli` `#![forbid(unsafe_code)]`; confine all FFI, SIMD, and `io_uring` `unsafe` code to `xedeek-l0` and `xedeek-cpu-moe` with `// SAFETY:` comments.
- Never add new entries to `.deslop-allow` or commit `.env`, `xedeek.json`, `.zebin_pack`, or personal paths/hostnames.
- Never edit `docs/BENCHMARKS.md` matrix tables by hand; update `benchmarks/results/` ledgers and run `just bench-render`.
- Ask before destructive git actions, pushing to remote, or modifying running user services (`xedeek.service`).
