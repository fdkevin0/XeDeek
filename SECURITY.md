# Security Policy

Security fixes target the latest published release and `main`. Upgrade before
checking whether an issue still reproduces.

## Reporting a Vulnerability

Use [GitHub private vulnerability reporting](https://github.com/fdkevin0/XeDeek/security/advisories/new).
Do not disclose vulnerabilities in public issues or pull requests.

Include the affected version or commit SHA, reproduction steps, expected and
actual behavior, and potential impact. Before attaching logs or configs, scrub
secrets and private state:

- `HF_TOKEN`, API keys, bearer tokens, and `.env` values
- Local `xedeek.json`, `~/.config/xedeek/{daemon.json,models.json}`, and personal filesystem paths
- Private prompts, model outputs, and session JSONL logs (`~/.local/state/xedeek/`)

This project is maintained by one person; response times are best effort.
