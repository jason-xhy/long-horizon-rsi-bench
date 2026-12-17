"""Tests for RSI attribution, Shapley credit assignment, Pareto frontier, and regression gate."""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rsi_engine.attribution import (
    EpisodeResult,
    ParetoPoint,
    PolicyRule,
    RSIGovernor,
    compute_pareto_frontier,
    leave_one_out_attribution,
    shapley_attribution,
)


@pytest.mark.parametrize(
    ("error_log", "steps", "expected_cat"),
    [
        ("Dimension mismatch: kW vs TR", 10, "unit_conversion_error"),
        ("Horizon stall in solver", 45, "horizon_stall_or_timeout"),
        ("Missing deliverable file: out.json", 12, "missing_deliverable_artifact"),
        ("JSON schema parse error", 8, "output_schema_violation"),
        ("Wrong sign in bending moment", 15, "domain_reasoning_error"),
    ],
)
def test_attribute_failure_all_categories(error_log: str, steps: int, expected_cat: str):
    ep = EpisodeResult("t1", False, error_log, steps_taken=steps)
    assert RSIGovernor.attribute_failure(ep) == expected_cat


def test_attribute_failure_passed_returns_none():
    assert RSIGovernor.attribute_failure(EpisodeResult("t1", True, "", steps_taken=50)) == "none"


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


def test_distill_returns_none_when_all_pass():
    gov = RSIGovernor()
    assert gov.distill_candidate_rule([EpisodeResult("t1", True)]) is None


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
    assert len(gov.active_rules) == 1


def test_leave_one_out_attribution_identifies_causal_rule():
    rules = [
        PolicyRule("r1", "unit_conversion_error", "Check units"),
        PolicyRule("r2", "output_schema_violation", "Check schema"),
    ]

    def eval_fn(rs: list[PolicyRule]) -> list[EpisodeResult]:
        cats = {r.trigger_category for r in rs}
        return [
            EpisodeResult("t1", "unit_conversion_error" in cats, steps_taken=10),
            EpisodeResult("t2", "output_schema_violation" in cats, steps_taken=10),
        ]

    loo = leave_one_out_attribution(rules, eval_fn)
    assert loo["r1"]["marginal_pass_gain"] == 0.5
    assert loo["r2"]["marginal_pass_gain"] == 0.5


def test_shapley_attribution_efficiency_exact():
    rules = [
        PolicyRule("r1", "unit_conversion_error", "Check units"),
        PolicyRule("r2", "output_schema_violation", "Check schema"),
        PolicyRule("r3", "missing_deliverable_artifact", "Check files"),
    ]

    def eval_fn(rs: list[PolicyRule]) -> list[EpisodeResult]:
        cats = {r.trigger_category for r in rs}
        return [
            EpisodeResult("t1", "unit_conversion_error" in cats),
            EpisodeResult("t2", "output_schema_violation" in cats),
            EpisodeResult("t3", "missing_deliverable_artifact" in cats),
            EpisodeResult("t4", True),
        ]

    phi = shapley_attribution(rules, eval_fn, max_exact_n=6)
    # Efficiency: sum(phi) == v(N) - v(empty) = 1.0 - 0.25 = 0.75
    assert abs(sum(phi.values()) - 0.75) < 1e-3
    assert all(abs(v - 0.25) < 1e-3 for v in phi.values())


def test_shapley_monte_carlo_for_large_rule_set():
    rules = [PolicyRule(f"r{i}", f"cat_{i}", "dir") for i in range(8)]

    def eval_fn(rs: list[PolicyRule]) -> list[EpisodeResult]:
        cats = {r.trigger_category for r in rs}
        return [EpisodeResult(f"t{i}", f"cat_{i}" in cats) for i in range(8)]

    phi = shapley_attribution(rules, eval_fn, max_exact_n=4, samples=40, seed=7)
    assert len(phi) == 8
    assert abs(sum(phi.values()) - 1.0) < 0.05


def test_compute_pareto_frontier_filters_dominated_points():
    pts = [
        ParetoPoint("dom1", pass_at_1=0.5, compute_cost=100.0, rules_count=1),
        ParetoPoint("dominated", pass_at_1=0.5, compute_cost=150.0, rules_count=2),
        ParetoPoint("best", pass_at_1=1.0, compute_cost=80.0, rules_count=3),
    ]
    frontier = compute_pareto_frontier(pts)
    labels = [p.label for p in frontier]
    assert "best" in labels
    assert "dominated" not in labels
    assert "dom1" not in labels
    assert all(p.is_pareto_optimal for p in frontier)
