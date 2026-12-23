"""Without a router, the live commands should say so instead of crashing or looking successful."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("command", [["audit_routes.py"], ["run_demo.py", "--live", "--mode", "fixed"]])
def test_missing_router_is_explained(command):
    env = {**os.environ, "LIVE_ROUTER_URL": "http://127.0.0.1:9", "SENTRY_DSN": ""}
    done = subprocess.run([sys.executable, *command], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 1
    assert "LIVE_ROUTER_URL" in done.stderr and "Traceback" not in done.stderr
