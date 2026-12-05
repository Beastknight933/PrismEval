"""Safe, zero-network live-evaluation preflight and credential-presence validator.

Never prints, logs, returns, or exposes secret credential values, prefixes, or lengths.
Live VLM evaluation also requires explicit authorization before any API request is allowed.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from typing import Iterable

from factory.eval_schemas import ModelSpec
from factory.models_config import DEFAULT_LIVE_MODELS

PROVIDER_ENV_VARS: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}


@dataclass(frozen=True)
class ProviderPreflightStatus:
    """Safe boolean-only configuration status for a single model provider."""

    provider: str
    checked_env_vars: tuple[str, ...]
    has_credentials: bool
    litellm_available: bool


@dataclass(frozen=True)
class LiveEvalPreflightReport:
    """Aggregate preflight status across requested live models."""

    litellm_available: bool
    explicit_authorization: bool
    providers: tuple[ProviderPreflightStatus, ...]
    ready_for_live_eval: bool


def _env_var_present(name: str) -> bool:
    """Return True iff the environment variable exists and is non-whitespace."""
    val = os.environ.get(name)
    return bool(val is not None and val.strip())


def is_litellm_available() -> bool:
    """Check whether litellm is importable without importing or calling any provider."""
    return importlib.util.find_spec("litellm") is not None


def check_provider_config(provider: str) -> ProviderPreflightStatus:
    """Check credential presence for a declared provider without reading secret values."""
    normalized = provider.strip().lower()
    if normalized == "gemini":
        normalized = "google"
    env_vars = PROVIDER_ENV_VARS.get(normalized, ())
    has_creds = any(_env_var_present(var) for var in env_vars)
    return ProviderPreflightStatus(
        provider=normalized,
        checked_env_vars=env_vars,
        has_credentials=has_creds,
        litellm_available=is_litellm_available(),
    )


def run_live_eval_preflight(
    models: Iterable[ModelSpec] = DEFAULT_LIVE_MODELS,
    explicit_authorization: bool = False,
) -> LiveEvalPreflightReport:
    """Validate whether live evaluation can run safely without making any network calls."""
    litellm_ok = is_litellm_available()
    seen_providers: list[str] = []
    statuses: list[ProviderPreflightStatus] = []

    for spec in models:
        if spec.is_mock:
            continue
        prov = spec.provider.strip().lower()
        if prov in seen_providers:
            continue
        seen_providers.append(prov)
        statuses.append(check_provider_config(prov))

    all_creds = all(s.has_credentials for s in statuses) if statuses else False
    ready = bool(explicit_authorization and litellm_ok and all_creds)
    return LiveEvalPreflightReport(
        litellm_available=litellm_ok,
        explicit_authorization=bool(explicit_authorization),
        providers=tuple(statuses),
        ready_for_live_eval=ready,
    )


def assert_live_eval_authorized(
    models: Iterable[ModelSpec] = DEFAULT_LIVE_MODELS,
    explicit_authorization: bool = False,
) -> LiveEvalPreflightReport:
    """Guard entrypoints against accidental or unauthorized live API spending."""
    report = run_live_eval_preflight(
        models=models,
        explicit_authorization=explicit_authorization,
    )
    if not report.explicit_authorization:
        raise PermissionError(
            "Live VLM evaluation is disabled: explicit_authorization=True is required."
        )
    if not report.litellm_available:
        raise RuntimeError(
            "Live VLM evaluation unavailable: litellm package is not installed."
        )
    missing = [s.provider for s in report.providers if not s.has_credentials]
    if missing:
        raise RuntimeError(
            f"Live VLM evaluation blocked: missing environment credentials for providers: {', '.join(missing)}"
        )
    return report
