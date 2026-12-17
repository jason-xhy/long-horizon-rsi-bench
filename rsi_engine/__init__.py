"""Long-Horizon RSI Bench package."""
from rsi_engine.attribution import (
    EpisodeResult,
    ParetoPoint,
    PolicyRule,
    RSIGovernor,
    compute_pareto_frontier,
    leave_one_out_attribution,
    shapley_attribution,
)
from rsi_engine.benchmark import (
    DEFAULT_SUITE,
    DOMAINS,
    HorizonTask,
    run_multi_round_rsi_benchmark,
)
from rsi_engine.forgetting import ForgettingGate, GenerationSnapshot
from rsi_engine.live_code_tasks import LIVE_TASKS, LiveCodeTask, run_live_code_rsi_benchmark
from rsi_engine.report import generate_html_report, write_json_report
from rsi_engine.sandbox import SandboxResult, run_in_sandbox, verify_with_holdout

__all__ = [
    "DEFAULT_SUITE",
    "DOMAINS",
    "EpisodeResult",
    "ForgettingGate",
    "GenerationSnapshot",
    "HorizonTask",
    "LIVE_TASKS",
    "LiveCodeTask",
    "ParetoPoint",
    "PolicyRule",
    "RSIGovernor",
    "SandboxResult",
    "compute_pareto_frontier",
    "generate_html_report",
    "leave_one_out_attribution",
    "run_in_sandbox",
    "run_live_code_rsi_benchmark",
    "run_multi_round_rsi_benchmark",
    "shapley_attribution",
    "verify_with_holdout",
    "write_json_report",
]
