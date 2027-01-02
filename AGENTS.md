# XeDeek

XeDeek runs LLM inference on Intel GPUs using Rust and ESIMD kernels via Zero-UMD Direct-xe (with Level Zero fallback) without a SYCL runtime.

## Project boundaries

- See [Architecture](docs/ARCHITECTURE.md) for crate ownership and kernel invariants. Keep `#![forbid(unsafe_code)]` in `xedeek-{core,runtime,model-io,frontend,engine,server,cli}`. Confine Rust `unsafe` to `xedeek-sys`, `xedeek-gpu`, and `xedeek-cpu` and explain each use with `// SAFETY:`.
- Never reintroduce `.deslop-allow` or commit secrets, `.env`, `xedeek.json`, `.zebin_pack`, personal paths or hostnames.
- Ask before destructive Git operations, pushing or modifying `xedeek.service`.

## Verification

Run relevant local checks without approval. Fix failures caused by your changes and rerun affected checks. If a check is blocked, complete the others and report what remains unverified and why.

- **Offline** — Use `just check` for every PR. Use `./scripts/check.sh --strict all` to fail on missing optional tools.
- **Kernels, engine or serving** — Run the relevant `#[ignore]` GPU tests and `xedeek qualify`. See [CLI workflows](docs/WORKFLOWS.md#bench--qualify) for commands and include results in the PR per [Contributing](CONTRIBUTING.md).
- **Benchmarks** — Edit `benchmarks/` and run `just bench-render` to regenerate the [benchmark tables](docs/BENCHMARKS.md). Never edit generated tables by hand. Verify with `just bench-check`.
