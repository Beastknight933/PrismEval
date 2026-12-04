"""Tests for safe zero-network live-evaluation preflight checks."""

from __future__ import annotations

import pytest

from factory.models_config import DEFAULT_LIVE_MODELS, KEYLESS_MOCK_MODELS
from factory.preflight import (
    assert_live_eval_authorized,
    check_provider_config,
    run_live_eval_preflight,
)


def test_preflight_never_exposes_secret_values(monkeypatch):
    sentinel = "DUMMY_TEST_CREDENTIAL_XYZ_987654"
    monkeypatch.setenv("OPENAI_API_KEY", sentinel)
    monkeypatch.setenv("ANTHROPIC_API_KEY", sentinel)
    monkeypatch.setenv("GEMINI_API_KEY", sentinel)

    report = run_live_eval_preflight(DEFAULT_LIVE_MODELS, explicit_authorization=False)
    serialized = repr(report)

    assert sentinel not in serialized
    assert report.ready_for_live_eval is False
    assert all(p.has_credentials is True for p in report.providers)


def test_preflight_blocks_without_explicit_authorization(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini")

    with pytest.raises(PermissionError, match="explicit_authorization=True"):
        assert_live_eval_authorized(DEFAULT_LIVE_MODELS, explicit_authorization=False)


def test_preflight_blocks_when_provider_env_missing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    status_openai = check_provider_config("openai")
    status_anthropic = check_provider_config("anthropic")
    status_gemini = check_provider_config("gemini")

    assert status_openai.has_credentials is False
    assert status_anthropic.has_credentials is False
    assert status_gemini.has_credentials is False

    with pytest.raises(RuntimeError, match="missing environment credentials"):
        assert_live_eval_authorized(DEFAULT_LIVE_MODELS, explicit_authorization=True)


def test_preflight_ignores_mock_models(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    report = run_live_eval_preflight(KEYLESS_MOCK_MODELS, explicit_authorization=False)
    assert report.providers == ()
    assert report.ready_for_live_eval is False
