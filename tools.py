"""Incident triage tools with Sentry-observable buggy vs. fixed behavior."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

VALID_SERVICES = ("gateway", "router", "billing", "worker")

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search incident runbooks and router remediation docs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 2},
                    "service": {"type": "string", "enum": list(VALID_SERVICES)},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query", "service", "top_k"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_log_chunk",
            "description": "Read recent structured log entries for a service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "enum": list(VALID_SERVICES)},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["service", "limit"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_incident_summary",
            "description": "Persist a concise triage summary for the on-call handoff.",
            "parameters": {
                "type": "object",
                "properties": {
                    "incident_id": {"type": "string"},
                    "root_cause": {"type": "string"},
                    "action_item": {"type": "string"},
                },
                "required": ["incident_id", "root_cause", "action_item"],
                "additionalProperties": False,
            },
        },
    },
]


class SearchDocsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=2)
    service: Literal["gateway", "router", "billing", "worker"]
    top_k: int = Field(ge=1, le=10)


class ReadLogChunkArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service: Literal["gateway", "router", "billing", "worker"]
    limit: int = Field(ge=1, le=20)


class SaveSummaryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    incident_id: str = Field(min_length=3)
    root_cause: str = Field(min_length=5)
    action_item: str = Field(min_length=5)


_RUNBOOKS = [
    {
        "id": "RB-104",
        "service": "router",
        "title": "Handling HTTP 429 RPM Spikes in Waterfall Ladders",
        "summary": "Trip a per-slot circuit breaker immediately on 429 using Retry-After seconds so subsequent turns skip the hot slot.",
        "full_text": (
            "When slot-1 returns HTTP 429 during burst traffic, every turn that fails to check cooldown "
            "adds 300-800ms tail latency and burns retry quota. Always parse Retry-After, persist cooldown "
            "state atomically, and rotate healthy siblings. " * 28
        ),
    },
    {
        "id": "RB-117",
        "service": "router",
        "title": "Detecting Silent Empty SSE Streams (HTTP 200)",
        "summary": "Buffer prelude chunks up to MAX_STREAM_PRELUDE_CHUNKS; treat zero-payload EOF as EmptyStreamError and cool down the slot.",
        "full_text": (
            "An upstream proxy can return HTTP 200 text/event-stream and emit only keepalive comments "
            "before closing. Uptime monitors stay green while agents hang and re-enter the fallback loop. "
            "Raise EmptyStreamError and place the slot in cooldown for 300s while emitting a Sentry span error. " * 28
        ),
    },
    {
        "id": "RB-209",
        "service": "gateway",
        "title": "Preventing Context-Window Spillover to Heavy Fallback Models",
        "summary": "Summarize verbose tool outputs below 350 tokens so conversations stay on cheap 3.2k-context slots.",
        "full_text": (
            "Appending raw multi-KB logs into message history silently pushes prompts above 94% of "
            "cheap fast-model context windows. Routers then skip the fast slot and spill onto 20x costlier "
            "128k fallback models without throwing any HTTP error. " * 24
        ),
    },
]


def _build_verbose_log_dump(service: str) -> list[dict[str, str]]:
    """Generate a realistic noisy log payload (~14 KB raw) to demonstrate token bloat."""
    rows: list[dict[str, str]] = []
    for i in range(60):
        level = "WARN" if i % 10 == 0 else ("ERROR" if i in (14, 29, 44) else "INFO")
        if i == 14:
            msg = "slot=slot-1-primary-pro status=429 retry_after=60s reason=rpm_exhausted"
        elif i == 29:
            msg = "slot=slot-2-secondary-stream http=200 prelude_chunks=64 payload_chunks=0 error=EmptyStreamError"
        elif i == 44:
            msg = "slot=slot-3-tertiary-cheap skipped=context_limit_94pct est_tokens=3640 slot_ctx=3200 spillover=slot-4-fallback-heavy"
        else:
            msg = f"heartbeat tick={i:03d} svc={service} worker=w{(i % 4) + 1} queue_depth={i % 7} cache_hit=true region=ap-south-1"
        rows.append(
            {
                "ts": f"2026-12-20T06:15:{i:02d}Z",
                "level": level,
                "service": service,
                "msg": msg,
                "trace_meta": f"pod=triage-7f9b8c-{(i % 3)} build=2026.12.20 span_hint=waterfall_step_{i:02d}",
            }
        )
    return rows


def _tool_error_payload(tool_name: str, exc: Exception, fixed_mode: bool) -> dict[str, Any]:
    if fixed_mode and isinstance(exc, ValidationError):
        return {
            "ok": False,
            "error_type": "ValidationError",
            "tool": tool_name,
            "hint": "Fix the arguments to match the JSON schema and retry once.",
            "issues": [
                {"field": ".".join(str(p) for p in err["loc"]), "message": err["msg"]}
                for err in exc.errors()
            ],
        }
    return {
        "ok": False,
        "error_type": type(exc).__name__,
        "error": f"{tool_name} failed: invalid input",
    }


def execute_tool(
    name: str,
    raw_arguments: str,
    *,
    fixed_mode: bool,
    saved_summaries: list[dict[str, str]],
) -> tuple[bool, str, str | None, str | None]:
    """Execute a tool call.

    Returns (ok, json_result_str, error_type, error_message).
    """
    try:
        parsed = json.loads(raw_arguments)
        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments must decode to a JSON object")
    except (json.JSONDecodeError, ValueError) as exc:
        err_msg = "Malformed JSON arguments; expected a valid JSON object matching schema." if fixed_mode else str(exc)
        payload = {"ok": False, "error_type": "JSONDecodeError", "error": err_msg}
        return False, json.dumps(payload), "JSONDecodeError", err_msg

    try:
        if name == "search_docs":
            args = SearchDocsArgs.model_validate(parsed)
            hits = [
                rb for rb in _RUNBOOKS
                if rb["service"] == args.service or any(w in rb["title"].lower() or w in rb["summary"].lower() for w in args.query.lower().split())
            ][: args.top_k]
            if fixed_mode:
                result = {
                    "ok": True,
                    "matches": [
                        {"id": h["id"], "title": h["title"], "summary": h["summary"]}
                        for h in hits
                    ],
                }
            else:
                # Buggy mode returns full raw runbooks, inflating conversation history tokens.
                result = {"ok": True, "matches": hits}
            return True, json.dumps(result), None, None

        if name == "read_log_chunk":
            if fixed_mode:
                args = ReadLogChunkArgs.model_validate(parsed)
                raw_rows = _build_verbose_log_dump(args.service)
                signal_rows = [r for r in raw_rows if r["level"] in ("ERROR", "WARN")][: args.limit]
                result = {
                    "ok": True,
                    "service": args.service,
                    "total_scanned": len(raw_rows),
                    "truncated": True,
                    "high_signal_events": [
                        {"ts": r["ts"], "level": r["level"], "msg": r["msg"]}
                        for r in signal_rows[:6]
                    ],
                }
            else:
                # Buggy mode skips strict cap & dumps all noisy heartbeats verbatim.
                service = str(parsed.get("service", "router"))
                if service not in VALID_SERVICES:
                    raise ValueError(f"Unknown service: {service}")
                raw_rows = _build_verbose_log_dump(service)
                result = {"ok": True, "service": service, "rows": raw_rows}
            return True, json.dumps(result), None, None

        if name == "save_incident_summary":
            args = SaveSummaryArgs.model_validate(parsed)
            record = args.model_dump()
            saved_summaries.append(record)
            return True, json.dumps({"ok": True, "saved": record}), None, None

        return (
            False,
            json.dumps({"ok": False, "error_type": "UnknownTool", "error": f"Unknown tool '{name}'"}),
            "UnknownTool",
            f"Unknown tool '{name}'",
        )

    except ValidationError as exc:
        payload = _tool_error_payload(name, exc, fixed_mode=fixed_mode)
        err_msg = payload.get("hint") or payload.get("error") or str(exc)
        return False, json.dumps(payload), "ValidationError", err_msg
    except Exception as exc:
        payload = _tool_error_payload(name, exc, fixed_mode=fixed_mode)
        err_msg = payload.get("error") or str(exc)
        return False, json.dumps(payload), type(exc).__name__, err_msg
