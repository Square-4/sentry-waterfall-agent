"""Sentry Agent Tracing helpers for native sentry-sdk 3.x streaming spans."""

from __future__ import annotations

import json
import os
from typing import Any

import sentry_sdk
import sentry_sdk.ai


def init_sentry(
    *,
    dsn: str | None = None,
    environment: str = "development",
    traces_sample_rate: float = 1.0,
    before_send_span: Any = None,
    disabled_integrations: list[Any] | None = None,
) -> bool:
    """Initialize Sentry SDK 3.x with GenAI input/output capture enabled."""
    resolved_dsn = (dsn if dsn is not None else os.getenv("SENTRY_DSN", "")).strip()
    kwargs: dict[str, Any] = {
        "dsn": resolved_dsn,
        "environment": environment,
        "traces_sample_rate": traces_sample_rate,
        "data_collection": {"gen_ai": {"inputs": True, "outputs": True}},
    }
    if before_send_span is not None:
        kwargs["before_send_span"] = before_send_span
    if disabled_integrations is not None:
        kwargs["disabled_integrations"] = disabled_integrations
    sentry_sdk.init(**kwargs)
    return bool(resolved_dsn)


def set_conversation(conversation_id: str, *, user_id: str = "demo-oncall-user") -> None:
    """Attach an opaque conversation ID so Sentry groups turns in AI Agents -> Conversations."""
    sentry_sdk.set_user({"id": user_id})
    sentry_sdk.ai.set_conversation_id(conversation_id)


def clear_conversation() -> None:
    scope = sentry_sdk.get_current_scope()
    if hasattr(scope, "remove_conversation_id"):
        scope.remove_conversation_id()


def set_span_json(span: Any, key: str, value: Any) -> None:
    span.set_attribute(key, json.dumps(value, ensure_ascii=False))


def set_span_error(span: Any, error_type: str, message: str) -> None:
    span.status = "error"
    span.set_attribute("error.type", error_type)
    span.set_attribute("sentry.status.message", message[:300])


def start_agent_span(*, op: str, name: str, attributes: dict[str, Any] | None = None):
    attrs: dict[str, Any] = {"sentry.op": op}
    if attributes:
        attrs.update(attributes)
    return sentry_sdk.start_span(name=name, attributes=attrs)
