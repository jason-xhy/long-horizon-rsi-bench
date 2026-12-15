"""Tests for real subprocess-executed Long-Horizon RSI code tasks."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rsi_engine.live_code_tasks import run_live_code_rsi_benchmark


def test_live_code_rsi_lifts_pass_rate_with_zero_forgetting(tmp_path: pathlib.Path):
    out_file = tmp_path / "live_eval.json"
    rep = run_live_code_rsi_benchmark(out_path=out_file)
    assert rep["schema"] == "live-code-rsi-eval-v1"
    assert rep["total_tasks"] == 4
    assert rep["pre_pass_rate"] == 0.25
    assert rep["post_pass_rate"] == 1.0
    assert rep["anchor_forgetting"] == 0
    assert rep["rounds_executed"] == 3
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["post_pass_rate"] == 1.0
