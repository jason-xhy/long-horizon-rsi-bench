"""Long-Horizon RSI Engine: Failure Attribution, Experience Transfer & Regression Gate.

Implements Track 4.3 (Long-Horizon Recursive Self-Improvement) core loop:
1. Structured failure attribution (classifies trajectory failures into concrete
   root-cause categories rather than raw text).
2. Experience distillation into versioned policy rules.
3. Fail-closed regression gate: rejects any candidate rule/strategy update if
   pass rate on the held-out regression suite drops below the baseline.
"""
from __future__ import annotations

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
