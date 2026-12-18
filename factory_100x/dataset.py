"""Deterministic dataset generator for Track 4.3 Long-Horizon RSI.

Generates:
- 48-task multi-domain benchmark suite (4 domains x 12 tasks: train_horizon,
  heldout_transfer, regression_anchor) across 5 structured failure categories.
- 6 distilled policy rules & 64 Shapley coalitions evaluated across 8 generations
  (48 * 64 * 8 = 24,576 episode evaluations).
- 256 hypergraph memory rules & 2,000 predicate lookup queries.
- 256 faulted 32-step trajectories (fault onset at step 28) for L4 IPR recovery.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

import numpy as np

DOMAINS: tuple[str, ...] = (
    "algorithmic_synthesis",
    "bug_repair",
    "performance_optimization",
    "formal_security",
)
SPLITS: tuple[str, ...] = ("train_horizon", "heldout_transfer", "regression_anchor")
FAILURE_CATEGORIES: tuple[str, ...] = (
    "unit_conversion_error",
    "horizon_stall_or_timeout",
    "missing_deliverable_artifact",
    "output_schema_violation",
    "domain_reasoning_error",
)
PREDICATES: tuple[str, ...] = (
    "domain:alg",
    "domain:bug",
    "domain:perf",
    "domain:sec",
    "split:train",
    "split:heldout",
    "split:anchor",
    "cat:unit",
    "cat:stall",
    "cat:artifact",
    "cat:schema",
    "cat:reasoning",
    "gate:zero_forgetting",
    "gate:anti_hack",
    "gate:pareto_ok",
    "gate:ipr_ready",
)
NUM_PREDICATES = len(PREDICATES)


@dataclass(frozen=True)
class RSITask:
    task_id: str
    idx: int
    domain: str
    split: str
    required_rule_idx: int  # -1 for regression_anchor (always passes unless regressed)
    base_steps: int
    base_tokens: int


@dataclass(frozen=True)
class MemoryRuleRecord:
    edge_id: str
    predicates: frozenset[str]
    pred_mask: int
    priority: float
    action_template: str


@dataclass(frozen=True)
class FaultedTrajectory:
    traj_id: int
    num_steps: int
    onset_step: int
    step_costs: tuple[float, ...]
    step_hashes: tuple[str, ...]


@dataclass
class LongHorizonRSIDataset:
    seed: int
    num_tasks: int
    num_rules: int
    num_coalitions: int
    num_generations: int
    num_rollouts: int
    num_memory_rules: int
    num_memory_queries: int
    num_trajectories: int
    traj_steps: int
    tasks: list[RSITask]
    coalitions: list[tuple[int, ...]]
    memory_rules: list[MemoryRuleRecord]
    memory_queries: list[frozenset[str]]
    trajectories: list[FaultedTrajectory]
    # Vectorized NumPy representations
    task_req_matrix: np.ndarray        # (num_tasks, num_rules) float32
    task_is_anchor: np.ndarray         # (num_tasks,) bool
    coalition_matrix: np.ndarray       # (num_coalitions, num_rules) float32
    mem_rule_masks: np.ndarray         # (num_memory_rules,) uint32
    mem_rule_priority: np.ndarray      # (num_memory_rules,) float64
    mem_query_masks: np.ndarray        # (num_memory_queries,) uint32
    traj_step_costs: np.ndarray        # (num_trajectories, traj_steps) float64
    traj_onset_steps: np.ndarray       # (num_trajectories,) int32


def generate_long_horizon_rsi_dataset(
    seed: int = 42,
    num_generations: int = 8,
    num_rollouts: int = 8,
    num_memory_rules: int = 256,
    num_memory_queries: int = 2000,
    num_trajectories: int = 256,
    traj_steps: int = 32,
) -> LongHorizonRSIDataset:
    """Generate deterministic 48-task RSI suite, hypergraph rules, and L4 trajectories."""
    rng = random.Random(seed)
    num_rules = 6  # 5 failure-category rules + 1 anti-hack verification rule
    num_coalitions = 1 << num_rules  # 64 coalitions

    # 1. 48 tasks (4 domains x 12 tasks: 5 train, 4 heldout, 3 anchor)
    tasks: list[RSITask] = []
    task_req_matrix = np.zeros((48, num_rules), dtype=np.float32)
    task_is_anchor = np.zeros(48, dtype=bool)
    idx = 0
    for d_idx, domain in enumerate(DOMAINS):
        for s_idx in range(5):
            req = s_idx % 5
            tasks.append(
                RSITask(
                    task_id=f"{domain[:3]}-tr-{idx:02d}",
                    idx=idx,
                    domain=domain,
                    split="train_horizon",
                    required_rule_idx=req,
                    base_steps=18 + (idx % 7) * 4,
                    base_tokens=3800 + (idx % 5) * 900,
                )
            )
            task_req_matrix[idx, req] = 1.0
            idx += 1
        for h_idx in range(4):
            req = h_idx % 5
            tasks.append(
                RSITask(
                    task_id=f"{domain[:3]}-ho-{idx:02d}",
                    idx=idx,
                    domain=domain,
                    split="heldout_transfer",
                    required_rule_idx=req,
                    base_steps=20 + (idx % 6) * 4,
                    base_tokens=4100 + (idx % 5) * 850,
                )
            )
            task_req_matrix[idx, req] = 1.0
            # Heldout tasks also benefit from rule 5 (anti-hack verifier)
            if h_idx == 3:
                task_req_matrix[idx, 5] = 1.0
            idx += 1
        for a_idx in range(3):
            tasks.append(
                RSITask(
                    task_id=f"{domain[:3]}-anc-{idx:02d}",
                    idx=idx,
                    domain=domain,
                    split="regression_anchor",
                    required_rule_idx=-1,
                    base_steps=12 + a_idx,
                    base_tokens=2800 + a_idx * 200,
                )
            )
            task_is_anchor[idx] = True
            idx += 1

    num_tasks = len(tasks)

    # 2. 64 Shapley coalitions
    coalitions: list[tuple[int, ...]] = []
    coalition_matrix = np.zeros((num_coalitions, num_rules), dtype=np.float32)
    for mask in range(num_coalitions):
        active = tuple(r for r in range(num_rules) if (mask >> r) & 1)
        coalitions.append(active)
        for r in active:
            coalition_matrix[mask, r] = 1.0

    # 3. 256 Hypergraph memory rules + 2,000 lookup queries
    memory_rules: list[MemoryRuleRecord] = []
    mem_rule_masks = np.zeros(num_memory_rules, dtype=np.uint32)
    mem_rule_priority = np.zeros(num_memory_rules, dtype=np.float64)
    for i in range(num_memory_rules):
        k_preds = rng.randint(2, 4)
        chosen = rng.sample(range(NUM_PREDICATES), k_preds)
        mask = 0
        preds: list[str] = []
        for p in chosen:
            mask |= 1 << p
            preds.append(PREDICATES[p])
        prio = round(rng.uniform(0.5, 1.0), 4)
        mem_rule_masks[i] = mask
        mem_rule_priority[i] = prio
        memory_rules.append(
            MemoryRuleRecord(
                edge_id=f"rsi_hg_{i:03d}",
                predicates=frozenset(preds),
                pred_mask=mask,
                priority=prio,
                action_template=f"apply_policy_{i:03d}",
            )
        )

    memory_queries: list[frozenset[str]] = []
    mem_query_masks = np.zeros(num_memory_queries, dtype=np.uint32)
    for q_idx in range(num_memory_queries):
        k_q = rng.randint(4, 7)
        chosen = rng.sample(range(NUM_PREDICATES), k_q)
        mask = 0
        preds = []
        for p in chosen:
            mask |= 1 << p
            preds.append(PREDICATES[p])
        mem_query_masks[q_idx] = mask
        memory_queries.append(frozenset(preds))

    # 4. 256 faulted 32-step trajectories (onset at step 28 -> 4 post-onset steps)
    trajectories: list[FaultedTrajectory] = []
    traj_step_costs = np.zeros((num_trajectories, traj_steps), dtype=np.float64)
    traj_onset_steps = np.full(num_trajectories, traj_steps - 4, dtype=np.int32)
    for t_idx in range(num_trajectories):
        costs: list[float] = []
        hashes: list[str] = []
        for s in range(traj_steps):
            c = round(rng.uniform(0.8, 2.5), 4)
            costs.append(c)
            traj_step_costs[t_idx, s] = c
            hashes.append(hashlib.sha256(f"{seed}:{t_idx}:{s}:{c}".encode("ascii")).hexdigest()[:16])
        trajectories.append(
            FaultedTrajectory(
                traj_id=t_idx,
                num_steps=traj_steps,
                onset_step=traj_steps - 4,
                step_costs=tuple(costs),
                step_hashes=tuple(hashes),
            )
        )

    return LongHorizonRSIDataset(
        seed=seed,
        num_tasks=num_tasks,
        num_rules=num_rules,
        num_coalitions=num_coalitions,
        num_generations=num_generations,
        num_rollouts=num_rollouts,
        num_memory_rules=num_memory_rules,
        num_memory_queries=num_memory_queries,
        num_trajectories=num_trajectories,
        traj_steps=traj_steps,
        tasks=tasks,
        coalitions=coalitions,
        memory_rules=memory_rules,
        memory_queries=memory_queries,
        trajectories=trajectories,
        task_req_matrix=task_req_matrix,
        task_is_anchor=task_is_anchor,
        coalition_matrix=coalition_matrix,
        mem_rule_masks=mem_rule_masks,
        mem_rule_priority=mem_rule_priority,
        mem_query_masks=mem_query_masks,
        traj_step_costs=traj_step_costs,
        traj_onset_steps=traj_onset_steps,
    )
