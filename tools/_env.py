"""Shared subprocess environment helpers for Python CLI tools."""

from __future__ import annotations

from collections.abc import Mapping

SOCKS_PROXY_ENV_KEYS = ("ALL_PROXY", "all_proxy")


def strip_socks_proxy_env(base_env: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of ``base_env`` without SOCKS proxy vars that break ``httpx`` without ``socksio``."""
    return {k: v for k, v in base_env.items() if k not in SOCKS_PROXY_ENV_KEYS}
