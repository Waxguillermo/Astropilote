"""Opt-in Arize Phoenix tracing (OpenTelemetry spans with OpenInference semantics).

All OpenTelemetry and OpenInference imports are deferred so AstroPilote works out of the box
with zero tracing dependencies installed. Install the optional extra to enable tracing:

    uv sync --extra tracing
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from astropilote.config import settings

logger = logging.getLogger(__name__)

_TRACER_NAME = "astropilote"
_NON_PARAM_KEYS = frozenset({"model", "messages", "tools", "stream", "stream_options"})

_setup_lock = threading.Lock()
_configured = False


def _otel_available() -> bool:
    try:
        import openinference.instrumentation  # noqa: F401
        import opentelemetry.trace  # noqa: F401

        return True
    except ImportError:
        return False


def setup_tracing() -> bool:
    """Export spans to Phoenix and instrument LangGraph + Anthropic, once per process.

    Returns whether tracing is active. Gracefully returns `False` when `PHOENIX_ENABLED`
    is disabled or when the optional `[tracing]` extra is not installed.
    """
    global _configured
    if not settings.phoenix_enabled:
        return False
    with _setup_lock:
        if _configured:
            return True
        try:
            from openinference.instrumentation.anthropic import AnthropicInstrumentor
            from openinference.instrumentation.langchain import LangChainInstrumentor
            from phoenix.otel import register
        except ImportError:
            logger.warning(
                "PHOENIX_ENABLED=true but optional tracing dependencies are not installed. "
                "Install them with: uv sync --extra tracing"
            )
            return False

        tracer_provider = register(
            project_name=settings.phoenix_project_name,
            endpoint=settings.phoenix_collector_endpoint,
            batch=True,
            set_global_tracer_provider=True,
            verbose=False,
        )
        LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
        AnthropicInstrumentor().instrument(tracer_provider=tracer_provider)
        _configured = True
    logger.info(
        "Phoenix tracing enabled: project=%s endpoint=%s",
        settings.phoenix_project_name,
        settings.phoenix_collector_endpoint,
    )
    return True


def _tracer() -> Any:
    from opentelemetry import trace

    return trace.get_tracer(_TRACER_NAME)


def _parent_context() -> Any:
    from opentelemetry import trace

    if not _configured or trace.get_current_span().get_span_context().is_valid:
        return None
    import langchain_core.callbacks  # noqa: F401
    import langchain_core.runnables.config  # noqa: F401
    from openinference.instrumentation.langchain import get_current_span as langchain_span

    node_span = langchain_span()
    return trace.set_span_in_context(node_span) if node_span is not None else None


def _to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


class LLMSpan:
    """Records the outcome of one LLM HTTP request on its span (no-op when tracing is inactive)."""

    def __init__(self, span: Any = None) -> None:
        self.span = span

    def record_text(self, text: str) -> None:
        if self.span is None or not self.span.is_recording():
            return
        from openinference.instrumentation import Message, get_llm_attributes, get_output_attributes

        self.span.set_attributes(
            get_llm_attributes(output_messages=[Message(role="assistant", content=text)])
        )
        self.span.set_attributes(get_output_attributes(text))

    def record_tool_call(self, name: str, arguments: str | dict[str, Any]) -> None:
        if self.span is None or not self.span.is_recording():
            return
        from openinference.instrumentation import (
            Message,
            ToolCall,
            get_llm_attributes,
            get_output_attributes,
        )

        call = ToolCall(function={"name": name, "arguments": arguments})
        self.span.set_attributes(
            get_llm_attributes(output_messages=[Message(role="assistant", tool_calls=[call])])
        )
        self.span.set_attributes(get_output_attributes(arguments))

    def record_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        if self.span is None or not self.span.is_recording():
            return
        from openinference.instrumentation import TokenCount, get_llm_attributes

        self.span.set_attributes(
            get_llm_attributes(
                token_count=TokenCount(
                    prompt=prompt_tokens,
                    completion=completion_tokens,
                    total=prompt_tokens + completion_tokens,
                )
            )
        )

    def fail(self, description: str) -> None:
        if self.span is None:
            return
        from opentelemetry.trace import Status, StatusCode

        self.span.set_status(Status(StatusCode.ERROR, description))


@contextmanager
def llm_span(provider: str, body: Mapping[str, Any]) -> Iterator[LLMSpan]:
    """Trace one OpenAI-style / Ollama chat request as an OpenInference LLM span."""
    if not _otel_available():
        yield LLMSpan(None)
        return

    from openinference.instrumentation import (
        Message,
        Tool,
        get_attributes_from_context,
        get_input_attributes,
        get_llm_attributes,
        get_span_kind_attributes,
    )
    from opentelemetry.trace import Status, StatusCode

    model = str(body.get("model", ""))
    span = _tracer().start_span(f"{provider}.chat {model}", context=_parent_context())
    if span.is_recording():
        tools = [Tool(json_schema=tool) for tool in body.get("tools") or []]
        span.set_attributes(get_span_kind_attributes("llm"))
        span.set_attributes(
            get_llm_attributes(
                provider=provider,
                model_name=model,
                invocation_parameters={k: v for k, v in body.items() if k not in _NON_PARAM_KEYS},
                input_messages=[
                    Message(role=str(m.get("role", "")), content=str(m.get("content", "")))
                    for m in body.get("messages") or []
                ],
                tools=tools or None,
            )
        )
        span.set_attributes(get_input_attributes(_to_json(body.get("messages") or [])))
        span.set_attributes(dict(get_attributes_from_context()))
    try:
        yield LLMSpan(span)
    except Exception as exc:
        span.record_exception(exc)
        span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
        raise
    finally:
        span.end()


class ToolSpan:
    """Records the result of one tool call on its span (no-op when tracing is inactive)."""

    def __init__(self, span: Any = None) -> None:
        self.span = span

    def record_output(self, output: Any) -> None:
        if self.span is None or not self.span.is_recording():
            return
        from openinference.instrumentation import get_output_attributes

        self.span.set_attributes(
            get_output_attributes(_to_json(output), mime_type="application/json")
        )


@contextmanager
def tool_span(name: str, arguments: Mapping[str, Any]) -> Iterator[ToolSpan]:
    """Trace one tool invocation as an OpenInference TOOL span."""
    if not _otel_available():
        yield ToolSpan(None)
        return

    from openinference.instrumentation import (
        get_attributes_from_context,
        get_input_attributes,
        get_span_kind_attributes,
        get_tool_attributes,
    )
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode

    span = _tracer().start_span(name, context=_parent_context())
    if span.is_recording():
        args_json = _to_json(dict(arguments))
        span.set_attributes(get_span_kind_attributes("tool"))
        span.set_attributes(get_tool_attributes(name=name, parameters=args_json))
        span.set_attributes(get_input_attributes(args_json, mime_type="application/json"))
        span.set_attributes(dict(get_attributes_from_context()))
    with trace.use_span(
        span, end_on_exit=True, record_exception=False, set_status_on_exception=False
    ):
        try:
            yield ToolSpan(span)
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise


__all__ = ["LLMSpan", "ToolSpan", "llm_span", "setup_tracing", "tool_span"]
