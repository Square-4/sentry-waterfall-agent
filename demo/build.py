"""Build docs/index.html (the live demo page) from the saved results.

Usage: python demo/build.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from summarize_runs import load_runs  # noqa: E402

RESULTS = ROOT / "results"
PROVIDERS = {
    "google-ai-studio": "Google AI Studio",
    "numes": "Numes",
    "inferall": "InferAll",
    "nvidia-nim": "NVIDIA NIM",
    "orcarouter": "OrcaRouter",
    "amd-token-factory": "AMD Token Factory",
    "ovhcloud-anon": "OVHcloud",
    "ovhcloud": "OVHcloud",
    "zro": "Zro",
    "openrouter": "OpenRouter",
    "kilo": "Kilo Gateway",
}


def load(name: str) -> list[dict]:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def outcome(call: dict) -> str:
    """One short label for a call that got no answer."""
    error = call.get("error") or ""
    if "slot_in_cooldown" in error:
        return "skipped after a failure"
    if "timeout" in error.lower():
        return "timeout"
    if "402_cap" in error or "trial_rpm" in error:
        return "my free limit"
    code = re.search(r"(?:Error code: |error \()(\d{3})", error)
    status = code.group(1) if code else str(call.get("http_status") or "")
    names = {"404": "not available", "410": "retired", "429": "rate limit", "503": "busy", "402": "needs payment"}
    return f"{status} {names.get(status, 'error')}".strip()


def routes(name: str) -> list[dict]:
    out = []
    for r in load(name):
        calls = [{"a": c.get("answered"), "x": None if c.get("answered") else outcome(c)} for c in r["calls"]]
        provider = re.sub(r"-(k|p)\d$", "", r["provider"])
        out.append(
            {"p": PROVIDERS.get(provider, provider), "m": r["requested_model"], "v": r["verdict"], "c": calls}
        )
    return out


def exact_test() -> list[dict]:
    rows: dict[str, dict] = {}
    for r in load("route_audit_inferall_auto1.json"):
        call = r["calls"][0]
        rows[r["requested_model"]] = {"m": r["requested_model"], "auto": call["answered"], "s": call["latency_s"], "x": {}}
    for path in sorted(RESULTS.glob("route_audit_inferall_exact*.json")):
        for r in load(path.name):
            row = rows.get(r["requested_model"])
            for call in r["calls"] if row else []:
                label = outcome(call) if not call.get("answered") else "answered"
                row["x"][label] = row["x"].get(label, 0) + 1
                eol = re.search(r"end of life on (\d{4}-\d{2}-\d{2})", call.get("error") or "")
                if eol:
                    row["eol"] = eol.group(1)
    return list(rows.values())


def live_runs() -> list[dict]:
    return [
        {
            "k": kind,
            "n": i + 1,
            "t": round(r["total_latency_s"], 1),
            "w": round(r["timeout_wait_s"], 1),
            "s": r["model_mismatches"],
            "a": len(r["winning_slots"]),
        }
        for kind, runs in load_runs().items()
        for i, r in enumerate(runs)
    ]


def main() -> None:
    data = {
        "routes": routes("route_audit_audit1.json"),
        "wide": routes("route_audit_wide.json"),
        "libs": json.loads((RESULTS / "integration_check.json").read_text(encoding="utf-8")),
        "exact": exact_test(),
        "runs": live_runs(),
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = (ROOT / "demo" / "template.html").read_text(encoding="utf-8").replace("/*DATA*/null", payload)
    (ROOT / "docs" / "index.html").write_text(page, encoding="utf-8")
    print(f"docs/index.html: {len(page):,} characters, {len(data['routes'])} router routes, {len(data['wide'])} wide routes, {len(data['runs'])} runs")


if __name__ == "__main__":
    main()
