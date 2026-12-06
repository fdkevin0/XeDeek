# Contributing

Bug reports, documentation improvements, and focused pull requests are welcome.
For larger architectural, kernel ABI, or quantization/loader changes, open an issue
first to agree on the problem and scope.

All participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
Report security vulnerabilities through the [Security Policy](SECURITY.md)
instead of public issues or pull requests.

## Development

XeDeek uses a single offline check script (`scripts/check.sh`) shared between
local development (`just`) and CI so there is zero local-vs-CI drift.

Before opening a pull request, run:

```bash
# Run the full offline check suite (formatting, lints, docs, hygiene, tests)
just check
# Or directly without `just`:
./scripts/check.sh all

# Auto-format Rust, Python, C++, and TOML sources
just fmt
```

### Verification Tiers

- **Offline checks (`./scripts/check.sh all`)**: Must pass on every PR without GPU hardware or model weights. Covers Rust formatting/Clippy/architecture (`deslop-please`)/rustdoc/unit+integration+`schemars` schema-parity tests, Python Ruff/`ty`/pytest, C++ `clang-format` + ESIMD/ABI static checks, TOML (`taplo`), Markdown/links (`rumdl`, `lychee`), `typos`, shell syntax/`shellcheck`, workflow lint/security (`actionlint`, `zizmor`), dependency policy (`cargo-deny`, `cargo-machete`), and repo hygiene (no personal paths, secrets, or forbidden tracked files).
- **Live GPU/model checks**: Hardware tests marked `#[ignore]` (Intel Arc A770 + local HuggingFace Safetensors weights) and server qualification (`xedeek qualify`) should be run and summarized in the PR description whenever kernel, engine, or serving behavior changes.

Add regression tests for behavior changes and update relevant documentation.
Keep code, comments, commit messages, documentation, issues, and pull requests
in English. Never commit credentials, tokens, `xedeek.json`, local model paths,
or compiled `.zebin_pack` artifacts.

## Pull Requests

Create a branch from `main` and keep each pull request focused on one logical
change. Explain the problem, resulting behavior, and validation performed. All
changes to `main` go through a pull request with passing CI and resolved review
discussions. Pull requests are squash merged.

## Licensing

Contributions are dual-licensed under `MIT OR Apache-2.0`
([LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE)).
