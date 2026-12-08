# Contributing

Follow [Code of Conduct](CODE_OF_CONDUCT.md); report vulnerabilities via [Security Policy](SECURITY.md).

```bash
just check   # offline CI parity (./scripts/check.sh all) — required on every PR
just fmt     # Rust, Python, C++, TOML
```

- **Live GPU**: Run `#[ignore]` hardware tests + `xedeek qualify` for kernel/engine/serving changes and include results in the PR.
- **PRs**: Branch from `main`, English only, add regression tests, update docs, never commit secrets/`xedeek.json`/local paths/`.zebin_pack`. Squash-merged on green CI.
