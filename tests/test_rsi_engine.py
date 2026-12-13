"""Tests for ModelScope 2027 Track 4.3 Long-Horizon RSI attribution and regression gate."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rsi_engine.attribution import EpisodeResult, PolicyRule, RSIGovernor


def test_failure_attribution_and_distillation():
    gov = RSIGovernor()
    eps = [
        EpisodeResult("t1", False, "Dimension mismatch: m vs psi", steps_taken=5),
        EpisodeResult("t2", False, "Unit error in kW to TR", steps_taken=6),
        EpisodeResult("t3", True, "", steps_taken=4),
    ]
    rule = gov.distill_candidate_rule(eps)
    assert rule is not None
    assert rule.trigger_category == "unit_conversion_error"


def test_regression_gate_accepts_improvement_and_rejects_regression():
    gov = RSIGovernor()

    def eval_suite(rules: list[PolicyRule]) -> list[EpisodeResult]:
        has_unit_rule = any(r.trigger_category == "unit_conversion_error" for r in rules)
        has_bad_rule = any(r.rule_id == "bad-rule" for r in rules)
        if has_bad_rule:
            return [EpisodeResult("t1", False, "broke"), EpisodeResult("t2", False, "broke")]
        return [
            EpisodeResult("t1", True),
            EpisodeResult("t2", has_unit_rule, "" if has_unit_rule else "unit error"),
        ]

    good_rule = PolicyRule("r-unit", "unit_conversion_error", "Check units")
    res_good = gov.evaluate_with_gate(good_rule, eval_suite)
    assert res_good["accepted"] is True
    assert res_good["baseline_passed"] == 1
    assert res_good["trial_passed"] == 2
    assert len(gov.active_rules) == 1

    bad_rule = PolicyRule("bad-rule", "domain_reasoning_error", "Harmful shortcut")
    res_bad = gov.evaluate_with_gate(bad_rule, eval_suite)
    assert res_bad["accepted"] is False
    assert len(gov.active_rules) == 1  # rolled back cleanly
