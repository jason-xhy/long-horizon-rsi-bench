"""Tests for isolated sandbox runner and multi-generation ForgettingGate."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rsi_engine.attribution import EpisodeResult, PolicyRule
from rsi_engine.forgetting import ForgettingGate
from rsi_engine.sandbox import run_in_sandbox, verify_with_holdout


def test_sandbox_executes_valid_code():
    res = run_in_sandbox(
        "def add(a, b): return a + b\n",
        "from candidate import add\nassert add(2, 3) == 5\n",
    )
    assert res.passed is True
    assert res.returncode == 0
    assert res.timed_out is False
    assert res.truncated is False


def test_sandbox_enforces_timeout():
    res = run_in_sandbox(
        "import time\ndef spin(): time.sleep(5)\n",
        "from candidate import spin\nspin()\n",
        timeout_s=0.3,
    )
    assert res.passed is False
    assert res.timed_out is True
    assert "timeout" in res.stderr.lower()


def test_sandbox_enforces_output_cap():
    res = run_in_sandbox(
        "def noisy(): print('X' * 50000)\n",
        "from candidate import noisy\nnoisy()\n",
        max_output_bytes=512,
    )
    assert res.passed is True
    assert res.truncated is True
    assert len(res.stdout.encode("utf-8")) <= 600


def test_sandbox_deterministic_seed():
    code = "import random\ndef draw(): return [random.randint(0, 1000) for _ in range(5)]\n"
    test = "from candidate import draw\nprint(draw())\n"
    r1 = run_in_sandbox(code, test, seed=12345)
    r2 = run_in_sandbox(code, test, seed=12345)
    assert r1.passed and r2.passed
    assert r1.stdout == r2.stdout


def test_verify_with_holdout_detects_reward_hacking():
    hack_code = "def solve(x=10): return 20\n"
    public_tests = "from candidate import solve\nassert solve(10) == 20\n"
    hidden_tests = "from candidate import solve\nassert solve(10) == 20\nassert solve(5) == 10\n"
    out = verify_with_holdout(hack_code, public_tests, hidden_tests)
    assert out["public_passed"] is True
    assert out["hidden_passed"] is False
    assert out["passed"] is False
    assert out["reward_hack_detected"] is True


def test_forgetting_gate_retention_matrix_zero_forgetting():
    gate = ForgettingGate()
    r1 = PolicyRule("r1", "unit_conversion_error", "Check units")
    gate.record_generation(0, [], [EpisodeResult("t1", True), EpisodeResult("t2", False)])
    gate.record_generation(1, [r1], [EpisodeResult("t1", True), EpisodeResult("t2", True)])

    mat = gate.retention_matrix()
    assert mat[0][0] == 1.0
    assert mat[1][0] == 1.0
    assert mat[1][1] == 1.0
    assert gate.forgetting_rate() == 0.0


def test_forgetting_gate_rejects_single_task_regression():
    gate = ForgettingGate()
    bad = PolicyRule("bad", "domain_reasoning_error", "Shortcut")

    def eval_fn(rules: list[PolicyRule]) -> list[EpisodeResult]:
        if any(r.rule_id == "bad" for r in rules):
            # Passes t2 and t3, but regresses t1!
            return [EpisodeResult("t1", False), EpisodeResult("t2", True), EpisodeResult("t3", True)]
        return [EpisodeResult("t1", True), EpisodeResult("t2", False), EpisodeResult("t3", False)]

    res = gate.enforce_zero_forgetting(bad, [], eval_fn)
    assert res["accepted"] is False
    assert res["forgetting_rate"] == 1.0
    assert res["newly_failed_tasks"] == ["t1"]
