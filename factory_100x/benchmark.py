"""Head-to-head reproducible benchmark: Baseline Long-Horizon RSI vs Factory Engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tracks.long_horizon_rsi.baseline import BaselineLongHorizonRSIEngine
from tracks.long_horizon_rsi.dataset import (
    LongHorizonRSIDataset,
    generate_long_horizon_rsi_dataset,
)
from tracks.long_horizon_rsi.factory_engine import FactoryLongHorizonRSIEngine


def run_benchmark(
    seed: int = 42,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run baseline vs factory_engine on identical dataset and emit results.json."""
    dataset: LongHorizonRSIDataset = generate_long_horizon_rsi_dataset(seed=seed)

    base_res = BaselineLongHorizonRSIEngine(dataset).run()
    fac_res = FactoryLongHorizonRSIEngine(dataset).run()

    results: dict[str, Any] = {
        "track": "long_horizon_rsi",
        "seed": seed,
        "dataset": {
            "num_tasks": dataset.num_tasks,
            "num_coalitions": dataset.num_coalitions,
            "num_generations": dataset.num_generations,
            "num_memory_rules": dataset.num_memory_rules,
            "num_memory_queries": dataset.num_memory_queries,
            "num_trajectories": dataset.num_trajectories,
        },
        "bounded_metrics": {
            "forgetting_rate": {
                "baseline": round(base_res.forgetting_rate, 6),
                "factory": round(fac_res.forgetting_rate, 6),
                "ratio": 1.0 if fac_res.forgetting_rate == 0.0 else 0.0,
                "unit": "rate",
            },
            "task_pass_rate": {
                "baseline": round(base_res.task_pass_rate, 6),
                "factory": round(fac_res.task_pass_rate, 6),
                "ratio": round(
                    fac_res.task_pass_rate / max(1e-12, base_res.task_pass_rate),
                    6,
                ),
                "unit": "pass_rate",
            },
        },
        "unbounded_metrics": {
            "rsi_trajectory_eval_rate": {
                "baseline": round(base_res.traj_eval_rate, 2),
                "factory": round(fac_res.traj_eval_rate, 2),
                "ratio": round(
                    fac_res.traj_eval_rate / max(1e-12, base_res.traj_eval_rate),
                    2,
                ),
                "unit": "episodes/sec",
            },
            "hypergraph_memory_lookup_rate": {
                "baseline": round(base_res.memory_lookup_rate, 2),
                "factory": round(fac_res.memory_lookup_rate, 2),
                "ratio": round(
                    fac_res.memory_lookup_rate / max(1e-12, base_res.memory_lookup_rate),
                    2,
                ),
                "unit": "lookups/sec",
            },
            "l4_ipr_fault_recovery_rate": {
                "baseline": round(base_res.ipr_recovery_rate, 2),
                "factory": round(fac_res.ipr_recovery_rate, 2),
                "ratio": round(
                    fac_res.ipr_recovery_rate / max(1e-12, base_res.ipr_recovery_rate),
                    2,
                ),
                "unit": "recoveries/sec",
            },
            "verification_assertions_per_run": {
                "baseline": float(base_res.assertions_count),
                "factory": float(fac_res.assertions_count),
                "ratio": round(
                    fac_res.assertions_count / max(1, base_res.assertions_count),
                    2,
                ),
                "unit": "assertions/run",
            },
        },
        "governance": {
            "frozen_core_passed": fac_res.governance.frozen_core_passed,
            "finish_gate_passed": fac_res.governance.finish_gate_passed,
            "steady_state_passed": fac_res.governance.steady_state_passed,
            "ipr_succeeded": fac_res.governance.ipr_succeeded,
            "km_mttf": round(fac_res.governance.km_mttf, 4),
            "admission_verdict": fac_res.governance.admission_verdict,
            "compiled_hyperedges": fac_res.governance.compiled_hyperedges,
            "metering_allowed": fac_res.governance.metering_allowed,
            "total_assertions": fac_res.governance.total_assertions,
        },
    }

    out = output_path or (Path(__file__).resolve().parent / "results.json")
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_benchmark()
    print(json.dumps(res, indent=2))
