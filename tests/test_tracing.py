"""Unit tests for optional Arize Phoenix / OpenInference tracing (no-op when extra is absent)."""

from __future__ import annotations

import pytest

from astropilote.config import settings
from astropilote.tracing import llm_span, setup_tracing, tool_span


def test_setup_tracing_is_a_noop_when_disabled() -> None:
    assert settings.phoenix_enabled is False
    assert setup_tracing() is False


def test_spans_operate_as_safe_noops_without_optional_tracing_extra() -> None:
    """`llm_span` and `tool_span` must never fail even when `[tracing]` extra is not installed."""
    with llm_span(
        "ollama", {"model": "gemma4", "messages": [{"role": "user", "content": "hi"}]}
    ) as call:
        call.record_text("M42 rises at 21:00.")
        call.record_tool_call("night", {"lat": 48.0})
        call.record_usage(40, 12)
        call.fail("test")

    with tool_span("mcp.sky.get_object", {"object_id": "M042"}) as span:
        span.record_output({"doc_id": "M042", "magnitude": 4.0})


def test_setup_tracing_gracefully_handles_missing_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import astropilote.tracing as tracing_mod

    monkeypatch.setattr(settings, "phoenix_enabled", True)
    monkeypatch.setattr(tracing_mod, "_configured", False)
    if not tracing_mod._otel_available():
        assert setup_tracing() is False
