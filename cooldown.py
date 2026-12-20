"""Thread-safe per-slot cooldown circuit breaker inspired by llm-waterfall-router."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class CooldownEntry:
    slot_id: str
    reason: str
    status_code: int | None
    until_epoch: float
    error_preview: str


class CooldownManager:
    """Tracks temporary slot cooldowns after rate limits or silent empty streams."""

    def __init__(self, state_path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, CooldownEntry] = {}
        self._state_path = state_path

    def reset(self) -> None:
        with self._lock:
            self._entries.clear()
            if self._state_path and self._state_path.exists():
                self._state_path.unlink(missing_ok=True)

    def get(self, slot_id: str) -> CooldownEntry | None:
        now = time.time()
        with self._lock:
            entry = self._entries.get(slot_id)
            if entry is None:
                return None
            if entry.until_epoch <= now:
                self._entries.pop(slot_id, None)
                return None
            return entry

    def record_failure(
        self,
        slot_id: str,
        *,
        status_code: int | None,
        reason: str,
        error_text: str,
        retry_after_s: int | None = None,
    ) -> CooldownEntry:
        duration_s = retry_after_s
        if duration_s is None:
            if reason == "RPM":
                duration_s = 60
            elif reason == "EMPTY_STREAM":
                duration_s = 300
            elif reason == "TIMEOUT":
                duration_s = 90
            else:
                duration_s = 45

        entry = CooldownEntry(
            slot_id=slot_id,
            reason=reason,
            status_code=status_code,
            until_epoch=time.time() + max(5, duration_s),
            error_preview=error_text[:200],
        )
        with self._lock:
            self._entries[slot_id] = entry
            self._persist_locked()
        return entry

    def snapshot(self) -> dict[str, dict[str, object]]:
        now = time.time()
        with self._lock:
            active = {
                sid: asdict(entry)
                for sid, entry in self._entries.items()
                if entry.until_epoch > now
            }
            return active

    def _persist_locked(self) -> None:
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {sid: asdict(entry) for sid, entry in self._entries.items()}
        tmp = self._state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self._state_path)
