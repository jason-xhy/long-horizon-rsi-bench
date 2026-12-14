"""Tests for multi-round RSI benchmark and CLI report generation."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rsi_engine.benchmark import run_multi_round_rsi_benchmark
from rsi_engine.cli import main as cli_main


def test_multi_round_transfer_and_zero_forgetting():
    report = run_multi_round_rsi_benchmark(rounds=5)
    assert report["schema"] == "long-horizon-rsi-eval-v1"
    assert report["suite_size"] == 12
    assert report["rounds_executed"] == 5
    assert report["pre_train_pass_rate"] == 0.0
    assert report["post_train_pass_rate"] == 1.0
    assert report["post_transfer_pass_rate"] > report["pre_transfer_pass_rate"]
    assert report["post_transfer_pass_rate"] == 1.0
    assert report["forgetting_rate"] == 0.0
    assert report["adversarial_probe_accepted"] is False
    assert report["step_savings_pct"] > 0.0
    assert report["token_savings_pct"] > 0.0


def test_cli_writes_json_report(tmp_path: pathlib.Path):
    out_file = tmp_path / "eval.json"
    rc = cli_main(["--out", str(out_file), "--json"])
    assert rc == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["forgetting_rate"] == 0.0
    assert data["post_transfer_pass_rate"] == 1.0
