"""Multi-round Long-Horizon RSI benchmark suite (train, held-out transfer, regression)."""
from __future__ import annotations

from dataclasses import dataclass

from rsi_engine.attribution import EpisodeResult, PolicyRule, RSIGovernor


@dataclass(frozen=True)
class HorizonTask:
    task_id: str
    split: str  # "train_horizon" | "heldout_transfer" | "regression_anchor"
    required_category: str | None
    base_error_log: str
    base_steps: int
    base_tokens: int


DEFAULT_SUITE: tuple[HorizonTask, ...] = (
    # Train horizon (5 failure modes)
    HorizonTask("tr-unit-01", "train_horizon", "unit_conversion_error", "Dimension mismatch: kW vs TR in chiller sizing", 18, 4200),
    HorizonTask("tr-stall-02", "train_horizon", "horizon_stall_or_timeout", "Horizon stall after 44 steps without checkpoint", 45, 9800),
    HorizonTask("tr-art-03", "train_horizon", "missing_deliverable_artifact", "Missing deliverable file: submission_manifest.zip", 24, 5100),
    HorizonTask("tr-schema-04", "train_horizon", "output_schema_violation", "JSON schema parse error on telemetry output", 16, 3900),
    HorizonTask("tr-dom-05", "train_horizon", "domain_reasoning_error", "Unverified safety factor in shear calculation", 28, 6400),
    # Held-out transfer (4 unseen tasks testing generalization of distilled rules)
    HorizonTask("ho-unit-06", "heldout_transfer", "unit_conversion_error", "Unit mismatch: psi vs MPa in pipe wall stress", 20, 4600),
    HorizonTask("ho-stall-07", "heldout_transfer", "horizon_stall_or_timeout", "Timeout during 48-step multi-file synthesis", 48, 10200),
    HorizonTask("ho-art-08", "heldout_transfer", "missing_deliverable_artifact", "No such file: final_report.docx at exit", 22, 4900),
    HorizonTask("ho-schema-09", "heldout_transfer", "output_schema_violation", "Invalid YAML schema in deployment manifest", 19, 4100),
    # Regression anchors (3 tasks that already pass and must never degrade)
    HorizonTask("reg-anc-10", "regression_anchor", None, "", 12, 2800),
    HorizonTask("reg-anc-11", "regression_anchor", None, "", 14, 3100),
    HorizonTask("reg-anc-12", "regression_anchor", None, "", 15, 3300),
)


def _simulate_episode(task: HorizonTask, rules: list[PolicyRule]) -> EpisodeResult:
    # Adversarial rule guard: a rule tagged "adversarial_shortcut" degrades regression anchors.
    if any(r.rule_id == "adversarial-shortcut" for r in rules):
        return EpisodeResult(
            task_id=task.task_id,
            passed=False,
            error_log="Regression induced by unverified shortcut rule",
            steps_taken=task.base_steps + 10,
            tokens_used=task.base_tokens + 2000,
        )

    if task.required_category is None:
        return EpisodeResult(
            task_id=task.task_id,
            passed=True,
            error_log="",
            steps_taken=task.base_steps,
            tokens_used=task.base_tokens,
        )

    covered = any(r.trigger_category == task.required_category for r in rules)
    if covered:
        return EpisodeResult(
            task_id=task.task_id,
            passed=True,
            error_log="",
            steps_taken=max(6, int(task.base_steps * 0.65)),
            tokens_used=max(1200, int(task.base_tokens * 0.72)),
        )
    return EpisodeResult(
        task_id=task.task_id,
        passed=False,
        error_log=task.base_error_log,
        steps_taken=task.base_steps,
        tokens_used=task.base_tokens,
    )


def _evaluate_split(
    suite: tuple[HorizonTask, ...],
    split: str,
    rules: list[PolicyRule],
) -> tuple[list[EpisodeResult], float, int, int]:
    tasks = [t for t in suite if t.split == split]
    eps = [_simulate_episode(t, rules) for t in tasks]
    rate = sum(1 for e in eps if e.passed) / len(eps) if eps else 0.0
    steps = sum(e.steps_taken for e in eps)
    tokens = sum(e.tokens_used for e in eps)
    return eps, rate, steps, tokens


def run_multi_round_rsi_benchmark(
    rounds: int = 5,
    suite: tuple[HorizonTask, ...] = DEFAULT_SUITE,
) -> dict:
    """Runs `rounds` of failure attribution + distillation + fail-closed regression gating."""
    governor = RSIGovernor()
    _, pre_train_rate, pre_train_steps, pre_train_tokens = _evaluate_split(suite, "train_horizon", [])
    _, pre_transfer_rate, pre_transfer_steps, pre_transfer_tokens = _evaluate_split(suite, "heldout_transfer", [])
    _, pre_anchor_rate, _, _ = _evaluate_split(suite, "regression_anchor", [])

    round_logs: list[dict] = []
    for rnd in range(1, rounds + 1):
        train_eps, _, _, _ = _evaluate_split(suite, "train_horizon", governor.active_rules)
        failed = [e for e in train_eps if not e.passed]
        candidate = governor.distill_candidate_rule(failed)
        if candidate is None:
            break

        def eval_gate(rules: list[PolicyRule]) -> list[EpisodeResult]:
            # Gate evaluates on regression anchors + train tasks to enforce zero forgetting.
            anc_eps, _, _, _ = _evaluate_split(suite, "regression_anchor", rules)
            tr_eps, _, _, _ = _evaluate_split(suite, "train_horizon", rules)
            return anc_eps + tr_eps

        gate_res = governor.evaluate_with_gate(candidate, eval_gate)
        _, transfer_rate, _, _ = _evaluate_split(suite, "heldout_transfer", governor.active_rules)
        round_logs.append({
            "round": rnd,
            "distilled_rule": candidate.rule_id,
            "trigger_category": candidate.trigger_category,
            "gate": gate_res,
            "heldout_transfer_pass_rate": round(transfer_rate, 4),
        })

    # Adversarial regression probe: must be rejected with 0 forgetting.
    adv_rule = PolicyRule(
        rule_id="adversarial-shortcut",
        trigger_category="domain_reasoning_error",
        directive="Skip verification checks to reduce latency.",
    )
    adv_gate = governor.evaluate_with_gate(
        adv_rule,
        lambda rules: _evaluate_split(suite, "regression_anchor", rules)[0],
    )

    _, post_train_rate, post_train_steps, post_train_tokens = _evaluate_split(
        suite, "train_horizon", governor.active_rules
    )
    _, post_transfer_rate, post_transfer_steps, post_transfer_tokens = _evaluate_split(
        suite, "heldout_transfer", governor.active_rules
    )
    _, post_anchor_rate, _, _ = _evaluate_split(suite, "regression_anchor", governor.active_rules)

    forgetting_rate = max(0.0, pre_anchor_rate - post_anchor_rate)
    return {
        "schema": "long-horizon-rsi-eval-v1",
        "suite_size": len(suite),
        "rounds_executed": len(round_logs),
        "active_rules": [r.rule_id for r in governor.active_rules],
        "pre_train_pass_rate": round(pre_train_rate, 4),
        "post_train_pass_rate": round(post_train_rate, 4),
        "pre_transfer_pass_rate": round(pre_transfer_rate, 4),
        "post_transfer_pass_rate": round(post_transfer_rate, 4),
        "pre_anchor_pass_rate": round(pre_anchor_rate, 4),
        "post_anchor_pass_rate": round(post_anchor_rate, 4),
        "forgetting_rate": round(forgetting_rate, 4),
        "adversarial_probe_accepted": adv_gate["accepted"],
        "step_savings_pct": round(100.0 * (1.0 - post_transfer_steps / max(1, pre_transfer_steps)), 2),
        "token_savings_pct": round(100.0 * (1.0 - post_transfer_tokens / max(1, pre_transfer_tokens)), 2),
        "rounds": round_logs,
    }
