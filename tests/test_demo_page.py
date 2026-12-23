"""The demo page repeats the swap rules in JavaScript. This keeps both versions in step."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import test_model_swap
from sentry_model_swap import is_model_swap

ROOT = Path(__file__).resolve().parent.parent
CASES = [
    case
    for test in (test_model_swap.test_real_swaps_are_flagged, test_model_swap.test_pins_aliases_and_missing_names_are_not_flagged)
    for case in test.pytestmark[0].args[1]
    if None not in case
]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_page_and_python_agree():
    page = (ROOT / "demo" / "template.html").read_text(encoding="utf-8")
    rules = re.search(r"const normalize=.*?\n}\n", page, re.S).group(0)
    script = f"{rules}console.log(JSON.stringify({json.dumps(CASES)}.map(([a,b])=>compare(a,b)==='swap')))"
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [is_model_swap(a, b) for a, b in CASES]
