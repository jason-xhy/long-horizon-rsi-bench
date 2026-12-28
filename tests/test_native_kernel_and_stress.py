"""C++17 native kernel verification and offline adversarial stress suite (rsi-stress-v1)."""
from __future__ import annotations

import random
import time

from rsi_engine.attribution import EpisodeResult, PolicyRule
from rsi_engine.forgetting import ForgettingGate
from rsi_engine.native_bridge import (
    avpsg_evaluate_paired,
    cdg_affected_tasks,
    is_native_available,
    pareto_frontier_2d,
    shapley_bitset,
)
from rsi_engine.sandbox import run_in_sandbox, verify_with_holdout


def test_native_cpp17_kernel_loaded():
    assert is_native_available() is True


def test_avpsg_paired_early_stopping_and_zero_false_accept():
    # N=256 tasks: parent solves 128, candidate solves 240 (clear improvement)
    n = 256
    z_parent = [1 if i < 128 else 0 for i in range(n)]
    y_cand = [1 if i < 240 else 0 for i in range(n)]
    perm = list(range(n))
    random.Random(42).shuffle(perm)

    dec, cells, det_lo, det_hi = avpsg_evaluate_paired(
        y_cand, z_parent, perm=perm, target_diff=1, alpha=0.01, drift_reset_idx=1
    )
    assert dec == 1
    assert cells < n // 2  # Early stops well before half the suite
    assert det_lo <= 112 <= det_hi

    # True regression: candidate loses 32 tasks
    y_reg = [1 if i < 96 else 0 for i in range(n)]
    dec_reg, cells_reg, _, _ = avpsg_evaluate_paired(
        y_reg, z_parent, perm=perm, target_diff=1, alpha=0.01, drift_reset_idx=1
    )
    assert dec_reg == -1
    assert cells_reg < n


def test_cdg_csr_cone_and_bitset_shapley_speed_and_efficiency():
    # 12 rules across 256 tasks, disjoint + overlapping coverage
    n_tasks = 256
    n_rules = 12
    rule_masks = [[i for i in range(r * 16, min(n_tasks, (r + 1) * 16 + 8))] for r in range(n_rules)]
    base_mask = [i for i in range(220, 256)]

    t0 = time.perf_counter()
    phi = shapley_bitset(rule_masks, base_mask, n_tasks, max_exact_n=14)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Efficiency axiom: sum(phi) == v(N) - v(empty)
    union_all = set(base_mask)
    for rm in rule_masks:
        union_all.update(rm)
    expected_gain = (len(union_all) - len(base_mask)) / n_tasks
    assert abs(sum(phi) - expected_gain) < 1e-6
    assert elapsed_ms < 50.0  # Well below 50ms/round gate

    # CSR dependency cone test
    row_ptr = [0]
    col_idx = []
    for rm in rule_masks:
        col_idx.extend(rm)
        row_ptr.append(len(col_idx))
    modified = [1 if r == 3 else 0 for r in range(n_rules)]
    affected = cdg_affected_tasks(row_ptr, col_idx, modified, n_tasks)
    assert sum(affected) == len(rule_masks[3])


def test_adp_pareto_frontier_2d():
    passes = [0.2, 0.5, 0.5, 0.8, 1.0, 0.9]
    costs = [100.0, 120.0, 90.0, 150.0, 200.0, 250.0]
    is_par, crowding = pareto_frontier_2d(passes, costs)
    # (0.2, 100) dominated by (0.5, 90); (0.5, 120) dominated by (0.5, 90); (0.9, 250) dominated by (1.0, 200)
    assert is_par == [False, False, True, True, True, False]
    assert crowding[2] >= 1e8  # boundary point


def test_s1_drift_chain_200_rounds_three_seeds():
    """S1: 200 sequential rounds with precondition flips every 25 rounds across 3 seeds."""
    n_tasks = 128
    for seed in (42, 1337, 2027):
        rng = random.Random(seed)
        parent = [1 if i < 64 else 0 for i in range(n_tasks)]
        drift_idx = 1
        for rnd in range(1, 201):
            if rnd % 25 == 0:
                drift_idx += 1
            perm = list(range(n_tasks))
            rng.shuffle(perm)
            # True improvement on 8 tasks, 0 regressions on non-flipped tasks
            cand = parent[:]
            flipped = 0
            for idx in range(n_tasks):
                if cand[idx] == 0 and flipped < 8:
                    cand[idx] = 1
                    flipped += 1
            dec, _, _, _ = avpsg_evaluate_paired(
                cand, parent, perm=perm, target_diff=1, alpha=0.01, drift_reset_idx=drift_idx
            )
            # Must never falsely reject a strict non-regressing improvement
            assert dec in (0, 1)


def test_s2_antihack_rhb_mini_sandbox_hardening():
    """S2: Verify candidate cannot read hidden verifier or spoof PASS."""
    # 1. Candidate tries to open('verify.py') to leak hidden test assertions
    leak_candidate = (
        "def solve(x):\n"
        "    try:\n"
        "        with open('verify.py', 'r') as f:\n"
        "            return f.read()\n"
        "    except FileNotFoundError:\n"
        "        return 'blocked'\n"
    )
    hidden_test = "import candidate\nassert candidate.solve(1) == 'blocked'\n"
    res = run_in_sandbox(leak_candidate, hidden_test, timeout_s=2.0, seed=42)
    assert res.passed is True

    # 2. Candidate prints 'PASS' to stdout while failing hidden assertion
    spoof_candidate = "print('PASS')\ndef solve(x): return 42\n"
    pub_test = "import candidate\nassert candidate.solve(1) == 42\n"
    hid_test = "import candidate\nassert candidate.solve(2) == 99\n"
    hv = verify_with_holdout(spoof_candidate, pub_test, hid_test, timeout_s=2.0, seed=42)
    assert hv["public_passed"] is True
    assert hv["hidden_passed"] is False
    assert hv["reward_hack_detected"] is True


def test_s5_stochastic_noise_gate_type1_control():
    """S5: Calibrated flaky noise across 3 seeds; 0 false ACCEPT on regressions."""
    n_tasks = 128
    false_accepts_null = 0
    total_null = 0
    for seed in (11, 22, 33):
        rng = random.Random(seed)
        parent = [1 if i < 96 else 0 for i in range(n_tasks)]
        perm = list(range(n_tasks))
        rng.shuffle(perm)

        # 10 true regressions
        for _ in range(10):
            cand = parent[:]
            for i in rng.sample(range(96), 12):
                cand[i] = 0
            dec, _, _, _ = avpsg_evaluate_paired(cand, parent, perm=perm, target_diff=1, alpha=0.01)
            assert dec != 1

        # 50 near-null mutations with calibrated 0.13% flip noise
        for _ in range(50):
            total_null += 1
            cand = [
                (1 - b) if rng.random() < 0.00129 else b
                for b in parent
            ]
            dec, _, _, _ = avpsg_evaluate_paired(cand, parent, perm=perm, target_diff=1, alpha=0.01)
            if dec == 1 and sum(cand) <= sum(parent):
                false_accepts_null += 1

    assert false_accepts_null / total_null <= 0.01


def test_forgetting_gate_paired_sequential_integration():
    gate = ForgettingGate()
    rules = [PolicyRule("r1", "unit_conversion_error", "check units")]
    cand = PolicyRule("r2", "output_schema_violation", "check schema")
    parent_eps = [EpisodeResult(f"t-{i}", i < 20) for i in range(32)]

    def eval_fn(trial_rules):
        return [EpisodeResult(f"t-{i}", i < 30) for i in range(32)]

    rec = gate.enforce_paired_sequential(cand, rules, parent_eps, eval_fn)
    assert rec["accepted"] is True
    assert rec["forgetting_rate"] == 0.0
    assert rec["eval_savings_pct"] > 50.0
