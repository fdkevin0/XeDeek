# Contributing

Open an issue first for architecture, ABI, or loader changes. Follow [Code of Conduct](CODE_OF_CONDUCT.md); report security issues via [Security Policy](SECURITY.md).

## Checks

```bash
just check   # or: ./scripts/check.sh all (offline CI parity)
just fmt     # Rust, Python, C++, TOML
```

- **Offline**: Required on every PR without GPU/weights.
- **Live GPU**: Run `#[ignore]` hardware tests + `xedeek qualify` for kernel/engine/serving changes and include results in the PR.

## PRs & License

Branch from `main`, use English, add regression tests, update docs, never commit secrets/`xedeek.json`/local paths/`.zebin_pack`. Squash-merged with passing CI. Dual-licensed: [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
