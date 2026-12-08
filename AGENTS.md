# XeDeek Agent Guide

Pure Safe Rust (`6/8` `#![forbid(unsafe_code)]`) + zero-SYCL Level Zero ESIMD LLM engine.

- Docs: `docs/{ARCHITECTURE,MODELS,WORKFLOWS,BENCHMARKS}.md`, `CONTRIBUTING.md`
- Verify freely: `just check`, `./scripts/check.sh --strict all`, `just bench-check`

## Invariants

- Keep `xedeek-{core,runtime,hf,server,engine,cli}` `#![forbid(unsafe_code)]`; confine `unsafe` to `xedeek-l0` & `xedeek-cpu-moe` with `// SAFETY:`.
- Never add `.deslop-allow` entries or commit `.env`, `xedeek.json`, `.zebin_pack`, or personal paths/hostnames.
- Never hand-edit generated tables in `docs/BENCHMARKS.md` or `docs/MODELS.md`; update `benchmarks/` and run `just bench-render`.
- Ask before destructive git, pushing, or modifying `xedeek.service`.
