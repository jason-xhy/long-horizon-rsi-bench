"""Long-Horizon RSI Engine: Failure Attribution, Shapley Credit & Pareto Frontier.

Implements Track 4.3 (Long-Horizon Recursive Self-Improvement) core loop:
1. Structured failure attribution (classifies trajectory failures into concrete
   root-cause categories rather than raw text).
2. Experience distillation into versioned policy rules.
3. Fail-closed regression gate: rejects any candidate rule/strategy update if
   pass rate on the held-out regression suite drops below the baseline.
4. Leave-one-out & Shapley-value causal credit assignment across multi-step
   RSI patches/rules, plus Pareto frontier extraction (pass@1 vs compute cost).
"""
from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class EpisodeResult:
    task_id: str
    passed: bool
    error_log: str = ""
    steps_taken: int = 0
    tokens_used: int = 0


@dataclass(frozen=True)
class PolicyRule:
    rule_id: str
    trigger_category: str
    directive: str


@dataclass(frozen=True)
class ParetoPoint:
    """Represents a policy configuration on the pass@1 vs compute-cost plane."""

    label: str
    pass_at_1: float
    compute_cost: float
    rules_count: int
    is_pareto_optimal: bool = False


@dataclass
class RSIGovernor:
    """Manages iterative self-improvement with a fail-closed regression gate."""

    active_rules: list[PolicyRule] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)

    @staticmethod
    def attribute_failure(ep: EpisodeResult) -> str:
        if ep.passed:
            return "none"
        msg = (ep.error_log or "").lower()
        if "dimension mismatch" in msg or "unit" in msg:
            return "unit_conversion_error"
        if "timeout" in msg or "stall" in msg or ep.steps_taken > 40:
            return "horizon_stall_or_timeout"
        if "missing file" in msg or "deliverable" in msg or "no such file" in msg:
            return "missing_deliverable_artifact"
        if "schema" in msg or "json" in msg or "parse" in msg:
            return "output_schema_violation"
        return "domain_reasoning_error"

    def distill_candidate_rule(self, failed_episodes: list[EpisodeResult]) -> PolicyRule | None:
        counts: dict[str, int] = {}
        for ep in failed_episodes:
            cat = self.attribute_failure(ep)
            if cat != "none":
                counts[cat] = counts.get(cat, 0) + 1
        if not counts:
            return None
        top_cat = max(counts, key=lambda k: counts[k])
        directives = {
            "unit_conversion_error": "Run deterministic dimensional-analysis conversion before emitting numeric outputs.",
            "horizon_stall_or_timeout": "Checkpoint sub-goals every 8 steps and summarize state before continuing.",
            "missing_deliverable_artifact": "Run disk deliverable audit on all requested output paths prior to final reply.",
            "output_schema_violation": "Validate serialized JSON/CSV/YAML outputs against target schema before finishing.",
            "domain_reasoning_error": "Require independent verifier pass before accepting final engineering conclusions.",
        }
        return PolicyRule(
            rule_id=f"rule-{len(self.active_rules) + 1}-{top_cat}",
            trigger_category=top_cat,
            directive=directives[top_cat],
        )

    def evaluate_with_gate(
        self,
        candidate: PolicyRule,
        eval_fn: Callable[[list[PolicyRule]], list[EpisodeResult]],
    ) -> dict:
        """Evaluates `candidate` on regression + unseen tasks; rolls back on regression."""
        baseline_eps = eval_fn(self.active_rules)
        base_pass = sum(1 for e in baseline_eps if e.passed)

        trial_rules = [*self.active_rules, candidate]
        trial_eps = eval_fn(trial_rules)
        trial_pass = sum(1 for e in trial_eps if e.passed)

        accepted = trial_pass >= base_pass and trial_pass > 0
        if accepted:
            self.active_rules = trial_rules

        record = {
            "candidate_rule": candidate.rule_id,
            "baseline_passed": base_pass,
            "trial_passed": trial_pass,
            "total": len(trial_eps),
            "accepted": accepted,
        }
        self.history.append(record)
        return record


def _eval_metrics(
    rules: list[PolicyRule],
    eval_fn: Callable[[list[PolicyRule]], list[EpisodeResult]],
) -> tuple[float, int, int]:
    eps = eval_fn(rules)
    if not eps:
        return 0.0, 0, 0
    pass_rate = sum(1 for e in eps if e.passed) / len(eps)
    total_steps = sum(e.steps_taken for e in eps)
    total_tokens = sum(e.tokens_used for e in eps)
    return pass_rate, total_steps, total_tokens


def leave_one_out_attribution(
    rules: list[PolicyRule],
    eval_fn: Callable[[list[PolicyRule]], list[EpisodeResult]],
) -> dict[str, dict]:
    """Compute leave-one-out causal impact of each rule in `rules`."""
    if not rules:
        return {}
    full_rate, full_steps, full_tokens = _eval_metrics(rules, eval_fn)
    out: dict[str, dict] = {}
    for idx, rule in enumerate(rules):
        ablated = [r for j, r in enumerate(rules) if j != idx]
        ab_rate, ab_steps, ab_tokens = _eval_metrics(ablated, eval_fn)
        out[rule.rule_id] = {
            "trigger_category": rule.trigger_category,
            "full_pass_rate": round(full_rate, 4),
            "ablated_pass_rate": round(ab_rate, 4),
            "marginal_pass_gain": round(full_rate - ab_rate, 4),
            "step_delta": ab_steps - full_steps,
            "token_delta": ab_tokens - full_tokens,
        }
    return out


def shapley_attribution(
    rules: list[PolicyRule],
    eval_fn: Callable[[list[PolicyRule]], list[EpisodeResult]],
    *,
    max_exact_n: int = 6,
    samples: int = 64,
    seed: int = 42,
) -> dict[str, float]:
    """Compute Shapley-value causal credit for each rule in `rules`.

    Uses exact coalition enumeration when ``len(rules) <= max_exact_n`` and
    deterministic Monte Carlo permutation sampling otherwise.
    Satisfies efficiency: sum(phi_i) == v(N) - v(empty).
    """
    n = len(rules)
    if n == 0:
        return {}

    cache: dict[tuple[int, ...], float] = {}

    def value(subset_indices: tuple[int, ...]) -> float:
        if subset_indices not in cache:
            sub_rules = [rules[i] for i in subset_indices]
            rate, _, _ = _eval_metrics(sub_rules, eval_fn)
            cache[subset_indices] = rate
        return cache[subset_indices]

    phi = [0.0] * n
    if n <= max_exact_n:
        n_fact = math.factorial(n)
        for i in range(n):
            others = [j for j in range(n) if j != i]
            for k in range(len(others) + 1):
                weight = math.factorial(k) * math.factorial(n - k - 1) / n_fact
                for comb in itertools.combinations(others, k):
                    s_without = tuple(sorted(comb))
                    s_with = tuple(sorted((*comb, i)))
                    phi[i] += weight * (value(s_with) - value(s_without))
    else:
        rng = random.Random(seed)
        indices = list(range(n))
        for _ in range(samples):
            perm = indices[:]
            rng.shuffle(perm)
            current: list[int] = []
            prev_val = value(())
            for idx in perm:
                current.append(idx)
                cur_val = value(tuple(sorted(current)))
                phi[idx] += (cur_val - prev_val) / samples
                prev_val = cur_val

    return {rules[i].rule_id: round(phi[i], 4) for i in range(n)}


def compute_pareto_frontier(points: list[ParetoPoint]) -> list[ParetoPoint]:
    """Return non-dominated points maximizing `pass_at_1` and minimizing `compute_cost`."""
    if not points:
        return []
    frontier: list[ParetoPoint] = []
    for i, pt in enumerate(points):
        dominated = False
        for j, other in enumerate(points):
            if i == j:
                continue
            better_or_eq = (
                other.pass_at_1 >= pt.pass_at_1
                and other.compute_cost <= pt.compute_cost
            )
            strictly_better = (
                other.pass_at_1 > pt.pass_at_1
                or other.compute_cost < pt.compute_cost
            )
            if better_or_eq and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(
                ParetoPoint(
                    label=pt.label,
                    pass_at_1=pt.pass_at_1,
                    compute_cost=pt.compute_cost,
                    rules_count=pt.rules_count,
                    is_pareto_optimal=True,
                )
            )
    return sorted(frontier, key=lambda p: (p.compute_cost, -p.pass_at_1))
