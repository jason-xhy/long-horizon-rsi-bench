"""Multi-generation catastrophic-forgetting & regression gate.

Tracks per-task pass/fail retention across generations G_0..G_T, constructs the
lower-triangular retention matrix R[i][j] (retention at G_i of tasks solved by
G_j), and enforces `forgetting_rate == 0.0` before accepting any policy update.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from rsi_engine.attribution import EpisodeResult, PolicyRule


@dataclass(frozen=True)
class GenerationSnapshot:
    """Immutable evaluation snapshot at generation G_t."""

    generation: int
    rule_ids: tuple[str, ...]
    task_outcomes: dict[str, bool]
    pass_rate: float


@dataclass
class ForgettingGate:
    """Multi-generation retention tracker and zero-forgetting gate."""

    snapshots: list[GenerationSnapshot] = field(default_factory=list)
    gate_log: list[dict] = field(default_factory=list)
    u5_stage_b_rejections: list[int] = field(default_factory=list)

    def record_generation(
        self,
        generation: int,
        rules: list[PolicyRule],
        episodes: list[EpisodeResult],
    ) -> GenerationSnapshot:
        outcomes = {ep.task_id: bool(ep.passed) for ep in episodes}
        pass_rate = sum(1 for v in outcomes.values() if v) / len(outcomes) if outcomes else 0.0
        snap = GenerationSnapshot(
            generation=generation,
            rule_ids=tuple(r.rule_id for r in rules),
            task_outcomes=outcomes,
            pass_rate=round(pass_rate, 4),
        )
        self.snapshots.append(snap)
        return snap

    def retention_matrix(self) -> list[list[float | None]]:
        """Return R[i][j]: fraction of tasks passing at G_j that still pass at G_i (i >= j)."""
        n = len(self.snapshots)
        matrix: list[list[float | None]] = [[None for _ in range(n)] for _ in range(n)]
        for j in range(n):
            solved_at_j = [tid for tid, ok in self.snapshots[j].task_outcomes.items() if ok]
            for i in range(j, n):
                if not solved_at_j:
                    matrix[i][j] = 1.0
                else:
                    retained = sum(
                        1 for tid in solved_at_j if self.snapshots[i].task_outcomes.get(tid, False)
                    )
                    matrix[i][j] = round(retained / len(solved_at_j), 4)
        return matrix

    def forgetting_rate(self, current_index: int | None = None) -> float:
        """Fraction of tasks solved in any prior generation that fail in `current_index`."""
        if len(self.snapshots) < 2:
            return 0.0
        idx = len(self.snapshots) - 1 if current_index is None else current_index
        if idx <= 0:
            return 0.0
        cur_outcomes = self.snapshots[idx].task_outcomes
        prior_passed: set[str] = set()
        for prev in self.snapshots[:idx]:
            prior_passed.update(tid for tid, ok in prev.task_outcomes.items() if ok)
        if not prior_passed:
            return 0.0
        regressed = [tid for tid in prior_passed if not cur_outcomes.get(tid, False)]
        return round(len(regressed) / len(prior_passed), 4)

    def enforce_zero_forgetting(
        self,
        candidate: PolicyRule,
        current_rules: list[PolicyRule],
        eval_fn: Callable[[list[PolicyRule]], list[EpisodeResult]],
    ) -> dict:
        """Evaluate `candidate` and reject unless `forgetting_rate == 0.0` and pass rate >= baseline."""
        base_eps = eval_fn(current_rules)
        base_map = {ep.task_id: bool(ep.passed) for ep in base_eps}
        base_passed_ids = {tid for tid, ok in base_map.items() if ok}

        trial_rules = [*current_rules, candidate]
        trial_eps = eval_fn(trial_rules)
        trial_map = {ep.task_id: bool(ep.passed) for ep in trial_eps}
        trial_passed_ids = {tid for tid, ok in trial_map.items() if ok}

        newly_failed = sorted(base_passed_ids - trial_passed_ids)
        newly_passed = sorted(trial_passed_ids - base_passed_ids)
        forgetting = round(len(newly_failed) / max(1, len(base_passed_ids)), 4) if base_passed_ids else 0.0

        base_rate = len(base_passed_ids) / len(base_eps) if base_eps else 0.0
        trial_rate = len(trial_passed_ids) / len(trial_eps) if trial_eps else 0.0

        accepted = (forgetting == 0.0) and (trial_rate >= base_rate) and (len(trial_passed_ids) > 0)
        record = {
            "candidate_rule": candidate.rule_id,
            "accepted": accepted,
            "forgetting_rate": forgetting,
            "baseline_pass_rate": round(base_rate, 4),
            "trial_pass_rate": round(trial_rate, 4),
            "newly_failed_tasks": newly_failed,
            "newly_passed_tasks": newly_passed,
        }
        self.gate_log.append(record)
        return record

    def enforce_paired_sequential(
        self,
        candidate: PolicyRule,
        current_rules: list[PolicyRule],
        parent_episodes: list[EpisodeResult],
        eval_fn: Callable[[list[PolicyRule]], list[EpisodeResult]],
        *,
        target_diff: int = 1,
        alpha: float = 0.01,
        drift_reset_idx: int = 1,
        perm: list[int] | None = None,
    ) -> dict:
        """AV-PSG paired sequential gating with parent outcome reuse & C++17 native bounds."""
        from rsi_engine.native_bridge import avpsg_evaluate_paired

        trial_rules = [*current_rules, candidate]
        trial_eps = eval_fn(trial_rules)

        z_parent = [1 if ep.passed else 0 for ep in parent_episodes]
        y_cand = [1 if ep.passed else 0 for ep in trial_eps]
        n_tasks = min(len(z_parent), len(y_cand))

        decision, cells_eval, det_lo, det_hi = avpsg_evaluate_paired(
            y_cand[:n_tasks],
            z_parent[:n_tasks],
            perm=perm,
            target_diff=target_diff,
            alpha=alpha,
            drift_reset_idx=drift_reset_idx,
        )

        # Fail-closed zero-forgetting verification on evaluated tasks
        base_passed = {ep.task_id for ep in parent_episodes if ep.passed}
        trial_passed = {ep.task_id for ep in trial_eps if ep.passed}
        newly_failed = sorted(base_passed - trial_passed)
        forgetting = round(len(newly_failed) / max(1, len(base_passed)), 4) if base_passed else 0.0

        accepted = (decision == 1) and (forgetting == 0.0) and (len(trial_passed) > 0)
        # Savings count both reused parent cells (n_tasks) and early-stopped candidate cells
        total_naive_cells = 2 * n_tasks
        actual_cells = cells_eval
        eval_savings_pct = round(100.0 * (1.0 - actual_cells / max(1, total_naive_cells)), 2)

        record = {
            "candidate_rule": candidate.rule_id,
            "decision": decision,
            "accepted": accepted,
            "forgetting_rate": forgetting,
            "cells_evaluated": cells_eval,
            "naive_cells": total_naive_cells,
            "eval_savings_pct": eval_savings_pct,
            "det_lower": det_lo,
            "det_upper": det_hi,
            "newly_failed_tasks": newly_failed,
        }
        self.gate_log.append(record)
        return record

    def enforce_lexicographic_sequential(
        self,
        candidate: PolicyRule,
        current_rules: list[PolicyRule],
        parent_episodes: list[EpisodeResult],
        eval_fn: Callable[[list[PolicyRule]], list[EpisodeResult]],
        *,
        tau_cost: float = 0.05,
        alpha: float = 0.05,
        round_idx: int = 1,
        lam_max: float = 0.75,
        c_max: float | None = None,
        perm: list[int] | None = None,
    ) -> dict:
        """Lexicographic anytime-valid paired sequential gate (accuracy OR zero-forgetting cost drop)."""
        from rsi_engine.native_bridge import avpsg_evaluate_lexicographic

        trial_rules = [*current_rules, candidate]
        trial_eps = eval_fn(trial_rules)
        n_tasks = min(len(parent_episodes), len(trial_eps))

        pass_diff = [
            (1 if trial_eps[i].passed else 0) - (1 if parent_episodes[i].passed else 0)
            for i in range(n_tasks)
        ]
        # Composite cost proxy: tokens_used + 100 * steps_taken (or pure steps if tokens==0)
        parent_costs = [
            float(parent_episodes[i].tokens_used or 0) + 100.0 * float(parent_episodes[i].steps_taken)
            for i in range(n_tasks)
        ]
        trial_costs = [
            float(trial_eps[i].tokens_used or 0) + 100.0 * float(trial_eps[i].steps_taken)
            for i in range(n_tasks)
        ]
        scale = float(c_max) if (c_max is not None and c_max > 0) else max([1.0, *parent_costs])
        cost_diff = [
            max(-1.0, min(1.0, (trial_costs[i] - parent_costs[i]) / scale))
            for i in range(n_tasks)
        ]

        verdict = avpsg_evaluate_lexicographic(
            pass_diff,
            cost_diff,
            perm=perm,
            tau_cost=tau_cost,
            alpha=alpha,
            round_idx=round_idx,
            lam_max=lam_max,
        )

        base_passed = {ep.task_id for ep in parent_episodes[:n_tasks] if ep.passed}
        trial_passed = {ep.task_id for ep in trial_eps[:n_tasks] if ep.passed}
        newly_failed = sorted(base_passed - trial_passed)
        forgetting = round(len(newly_failed) / max(1, len(base_passed)), 4) if base_passed else 0.0

        accepted = (verdict.decision in (1, 2)) and (forgetting == 0.0) and (len(trial_passed) > 0)
        record = {
            "candidate_rule": candidate.rule_id,
            "decision": verdict.decision,
            "accept_mode": (
                "accuracy_gain" if verdict.decision == 1
                else ("efficiency_gain" if verdict.decision == 2 else "rejected")
            ),
            "accepted": accepted,
            "forgetting_rate": forgetting,
            "stop_index": verdict.stop_index,
            "stop_reason": verdict.stop_reason,
            "log_wealth_pass": round(verdict.log_wealth_pass, 4),
            "log_wealth_cost": round(verdict.log_wealth_cost, 4),
            "mean_cost_delta": round(verdict.mean_cost_delta, 4),
            "newly_failed_tasks": newly_failed,
        }
        self.gate_log.append(record)
        return record

    def enforce_lexicographic_u5(
        self,
        candidate: PolicyRule,
        current_rules: list[PolicyRule],
        parent_episodes: list[EpisodeResult],
        eval_fn: Callable[[list[PolicyRule]], list[EpisodeResult]],
        *,
        tau_cost: float = 0.05,
        alpha: float = 0.05,
        schedule_mode: str = "hybrid",
        horizon_T: int = 200,
        param: float = 0.05,
        lam_max: float = 0.80,
        c_max: float | None = None,
        perm: list[int] | None = None,
    ) -> dict:
        """U5a strong-FWER lexicographic gate with Stage-A predictable index gating & Bretz wealth recycling."""
        from rsi_engine.native_bridge import avpsg_evaluate_lex_u5

        trial_rules = [*current_rules, candidate]
        trial_eps = eval_fn(trial_rules)
        n_tasks = min(len(parent_episodes), len(trial_eps))

        pass_diff = [
            (1 if trial_eps[i].passed else 0) - (1 if parent_episodes[i].passed else 0)
            for i in range(n_tasks)
        ]

        base_passed = {ep.task_id for ep in parent_episodes[:n_tasks] if ep.passed}
        trial_passed = {ep.task_id for ep in trial_eps[:n_tasks] if ep.passed}
        newly_failed = sorted(base_passed - trial_passed)
        forgetting = round(len(newly_failed) / max(1, len(base_passed)), 4) if base_passed else 0.0

        # Stage-A deterministic zero-forgetting pre-gate: predictable wrt Stage-B filtration,
        # so Stage-A vetoes spend 0 Stage-B alpha and do NOT advance `u5_stage_b_rejections`!
        if forgetting > 0.0 or any(dp < 0 for dp in pass_diff):
            first_bad = next((i + 1 for i, dp in enumerate(pass_diff) if dp < 0), 1)
            record = {
                "candidate_rule": candidate.rule_id,
                "decision": -1,
                "accept_mode": "rejected",
                "accepted": False,
                "forgetting_rate": forgetting,
                "stage_b_round_idx": len(self.u5_stage_b_rejections),
                "delta_j_spent": 0.0,
                "stop_index": first_bad,
                "stop_reason": 3,
                "log_wealth_cost": 0.0,
                "mean_cost_delta": 0.0,
                "newly_failed_tasks": newly_failed,
            }
            self.gate_log.append(record)
            return record

        parent_costs = [
            float(parent_episodes[i].tokens_used or 0) + 100.0 * float(parent_episodes[i].steps_taken)
            for i in range(n_tasks)
        ]
        trial_costs = [
            float(trial_eps[i].tokens_used or 0) + 100.0 * float(trial_eps[i].steps_taken)
            for i in range(n_tasks)
        ]
        scale = float(c_max) if (c_max is not None and c_max > 0) else max([1.0, *parent_costs])
        cost_diff = [
            max(-1.0, min(1.0, (trial_costs[i] - parent_costs[i]) / scale))
            for i in range(n_tasks)
        ]

        stage_b_idx = len(self.u5_stage_b_rejections) + 1
        verdict, delta_j = avpsg_evaluate_lex_u5(
            pass_diff,
            cost_diff,
            perm=perm,
            tau_cost=tau_cost,
            alpha=alpha,
            round_idx=stage_b_idx,
            schedule_mode=schedule_mode,
            horizon_T=horizon_T,
            param=param,
            rejected_prev=self.u5_stage_b_rejections,
            lam_max=lam_max,
        )

        accepted = (verdict.decision in (1, 2)) and (forgetting == 0.0) and (len(trial_passed) > 0)
        # Bretz monotone graphical recycling: record 1 ONLY when H_{0,j} is rejected (accepted == True);
        # never reclaim wealth from an inspected unrejected Stage-B round!
        self.u5_stage_b_rejections.append(1 if accepted else 0)

        record = {
            "candidate_rule": candidate.rule_id,
            "decision": verdict.decision,
            "accept_mode": (
                "accuracy_gain" if verdict.decision == 1
                else ("efficiency_gain" if verdict.decision == 2 else "rejected")
            ),
            "accepted": accepted,
            "forgetting_rate": forgetting,
            "stage_b_round_idx": stage_b_idx,
            "delta_j_spent": delta_j,
            "stop_index": verdict.stop_index,
            "stop_reason": verdict.stop_reason,
            "log_wealth_cost": round(verdict.log_wealth_cost, 4),
            "mean_cost_delta": round(verdict.mean_cost_delta, 4),
            "newly_failed_tasks": newly_failed,
        }
        self.gate_log.append(record)
        return record
