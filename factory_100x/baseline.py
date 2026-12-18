"""Pure-Python baseline engine for Track 4.3 Long-Horizon RSI."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

from tracks.long_horizon_rsi.dataset import LongHorizonRSIDataset


@dataclass
class BaselineRSIResult:
    """Outputs and timings from the pure-Python Long-Horizon RSI baseline."""

    episodes_evaluated: int
    traj_eval_elapsed_s: float
    traj_eval_rate: float
    forgetting_rate: float
    task_pass_rate: float
    memory_lookups: int
    memory_elapsed_s: float
    memory_lookup_rate: float
    memory_matches: list[int]
    ipr_recoveries: int
    ipr_elapsed_s: float
    ipr_recovery_rate: float
    ipr_recovery_hashes: list[str]
    assertions_count: int


class BaselineLongHorizonRSIEngine:
    """Idiomatic pure-Python Long-Horizon RSI reference implementation."""

    def __init__(self, dataset: LongHorizonRSIDataset) -> None:
        self.dataset = dataset

    def evaluate_trajectories(self) -> tuple[int, float, float]:
        """Evaluate all coalitions across generations & tasks with ForgettingGate check."""
        ds = self.dataset
        episodes = 0
        gen_outcomes: list[dict[str, bool]] = []

        # Progressive rule sets across generations G_0..G_{T-1}
        rule_shapley = {r: 0.0 for r in range(ds.num_rules)}
        for g in range(ds.num_generations):
            active_count = min(ds.num_rules, g)
            active_set = set(range(active_count))
            outcomes: dict[str, bool] = {}

            # Evaluate all 64 coalitions x num_rollouts for Shapley/Pareto attribution
            for _r in range(ds.num_rollouts):
                for coal in ds.coalitions:
                    coal_set = set(coal)
                    coal_pass_cnt = 0
                    coal_steps = 0
                    for task in ds.tasks:
                        episodes += 1
                        if task.required_rule_idx == -1:
                            passed = True
                        else:
                            passed = task.required_rule_idx in coal_set
                        if passed:
                            coal_pass_cnt += 1
                            coal_steps += task.base_steps // 2
                        else:
                            coal_steps += task.base_steps
                        if coal_set == active_set:
                            outcomes[task.task_id] = passed
                    for r_idx in coal:
                        rule_shapley[r_idx] += coal_pass_cnt / ds.num_tasks
            gen_outcomes.append(outcomes)

        # Compute forgetting rate across G_0..G_{T-1}
        prior_passed: set[str] = set()
        regressed_count = 0
        for g_idx, outcomes in enumerate(gen_outcomes):
            if g_idx > 0 and prior_passed:
                for tid in prior_passed:
                    if not outcomes.get(tid, False):
                        regressed_count += 1
            for tid, ok in outcomes.items():
                if ok:
                    prior_passed.add(tid)

        forgetting_rate = regressed_count / max(1, len(prior_passed))
        final_outcomes = gen_outcomes[-1]
        task_pass_rate = sum(1 for v in final_outcomes.values() if v) / max(1, len(final_outcomes))
        return episodes, forgetting_rate, task_pass_rate

    def lookup_hypergraph_memory(self) -> list[int]:
        """Pure-Python linear scan over hypergraph memory rules."""
        rules = self.dataset.memory_rules
        best_indices: list[int] = []
        for q_preds in self.dataset.memory_queries:
            best_idx = -1
            best_prio = -1.0
            for idx, rule in enumerate(rules):
                if rule.predicates.issubset(q_preds) and rule.priority > best_prio:
                    best_prio = rule.priority
                    best_idx = idx
            best_indices.append(best_idx)
        return best_indices

    def recover_faulted_trajectories(self) -> list[str]:
        """Full trajectory restart from step 0 on fault injection (baseline)."""
        recovered_hashes: list[str] = []
        for traj in self.dataset.trajectories:
            acc = "0" * 16
            for step_idx in range(traj.num_steps):
                cost = traj.step_costs[step_idx]
                step_tag = traj.step_hashes[step_idx]
                acc = hashlib.sha256(f"{acc}:{step_idx}:{step_tag}:{cost:.4f}".encode("ascii")).hexdigest()[:16]
            recovered_hashes.append(acc)
        return recovered_hashes

    def run(self) -> BaselineRSIResult:
        t0 = time.perf_counter()
        episodes, forgetting_rate, pass_rate = self.evaluate_trajectories()
        traj_elapsed = time.perf_counter() - t0

        t1 = time.perf_counter()
        mem_matches = self.lookup_hypergraph_memory()
        mem_elapsed = time.perf_counter() - t1

        t2 = time.perf_counter()
        ipr_hashes = self.recover_faulted_trajectories()
        ipr_elapsed = time.perf_counter() - t2

        return BaselineRSIResult(
            episodes_evaluated=episodes,
            traj_eval_elapsed_s=traj_elapsed,
            traj_eval_rate=episodes / max(1e-12, traj_elapsed),
            forgetting_rate=forgetting_rate,
            task_pass_rate=pass_rate,
            memory_lookups=self.dataset.num_memory_queries,
            memory_elapsed_s=mem_elapsed,
            memory_lookup_rate=self.dataset.num_memory_queries / max(1e-12, mem_elapsed),
            memory_matches=mem_matches,
            ipr_recoveries=self.dataset.num_trajectories,
            ipr_elapsed_s=ipr_elapsed,
            ipr_recovery_rate=self.dataset.num_trajectories / max(1e-12, ipr_elapsed),
            ipr_recovery_hashes=ipr_hashes,
            assertions_count=1,
        )
