"""Round 4 Falsifiable Verification Suite (E4.1–E4.5):
- E4.1: Compositional Multi-Hunk (k=2..3) & Multi-Function Py+C++17 Synthesis (0/24 at k=1 -> >=18/24 at k=3, <15s, >=50x variant speedup, 0 forgetting)
- E4.2: Zero-SMT Angelic Value Probing (`probe_angelic_values`) unlocking >=4 plateaued boolean-guard tasks in <50 ms/task
- E4.3: Zero-LLM Metamorphic & Property-Based Holdout Synthesis (`rsi_metamorphic_probe`: 128-256 probes in <2.0 ms/task, >=80% catch on multi-family gray-box overfits, 0 false rejections across all 48 sound repairs)
- E4.4: U5 Strong-FWER Wealth Schedules (`Hybrid(200,5%)` / `ShiftBasel(49)`) + Bretz Monotone Graphical Recycling (10,000-trajectory x 200-round boundary-null + planted-alt composite FWER <= 0.025/0.050, >=4 task earlier stop at j=50, 200 vs Basel)
- E4.5: Exact C++17 64-Bit Bitset Skill Compaction (`rsi_compact_skill_library`: exact union preservation => forgetting == 0.0, >=35% pruning on M=256, N=128 in <5 ms, exact optimality vs brute-force on M=14)
"""
from __future__ import annotations

import itertools
import pathlib
import random
import statistics
import tempfile
import time

from rsi_engine.cpp_sandbox import CppWorkerPool
from rsi_engine.metamorphic_probe import build_or_get_metamorphic_plan, rsi_metamorphic_probe
from rsi_engine.multihunk import (
    COUPLED_MULTIHUNK_24,
    run_multihunk_r4_benchmark,
    synthesize_multihunk,
)
from rsi_engine.native_bridge import (
    avpsg_alpha_schedule,
    avpsg_evaluate_lex_u5,
    avpsg_evaluate_lexicographic,
    avpsg_lex_u5_fwer_audit,
    compact_skill_library,
)
from rsi_engine.patch_synthesizer import (
    MULTI_BRANCH_48,
    OPERATOR_NAMES,
    OperatorBandit,
    synthesize_and_verify_task,
)
from rsi_engine.rpc_sandbox import WorkerPool


def test_e4_1_and_e4_2_coupled_multihunk_synthesis_and_angelic_ablation():
    """E4.1 + E4.2: Verify 0/24 solved at k=1, >=18/24 solved at k=3 in <15s (>=50x reduction), and Angelic unlocks >=4 guard-plateau tasks."""
    # 1. Prove genuine multi-hunk coupling: single-hunk (max_k=1) MUST solve 0/24!
    rep_k1 = run_multihunk_r4_benchmark(max_k=1, enable_angelic=False)
    assert rep_k1["total_tasks"] == 24
    assert rep_k1["n_py"] == 18 and rep_k1["n_cpp"] == 6
    assert rep_k1["solved"] == 0, f"Expected 0/24 solved at max_k=1, got {rep_k1['solved']}"

    # 2. E4.2 Ablation: Under strict partial-progress gating WITHOUT angelic probing,
    #    the 4 discrete boolean-guard plateau tasks stall, whereas enabling `probe_angelic_values` unlocks >= 4!
    rep_no_angelic = run_multihunk_r4_benchmark(
        max_k=3, beam_width=6, top_slice=7, strict_progress_only=True, enable_angelic=False
    )
    rep_full = run_multihunk_r4_benchmark(
        max_k=3, beam_width=6, top_slice=7, strict_progress_only=True, enable_angelic=True
    )

    unlocked_delta = rep_full["solved"] - rep_no_angelic["solved"]
    assert unlocked_delta >= 4, (
        f"Angelic probing unlocked {unlocked_delta} tasks ({rep_no_angelic['solved']} -> {rep_full['solved']}), expected >= 4"
    )
    assert rep_full["angelic_unlocked"] >= 4

    # 3. E4.1 Go Gates: >=18/24 solved (including 4/4 k=3 three-hunk tasks!), <15,000 ms, >=50x variant reduction, 0.0 forgetting
    assert rep_full["solved"] >= 18, f"Solved {rep_full['solved']}/24 < 18 Go gate"
    assert rep_full["k3_solved"] == 4, f"3-hunk k=3 solved {rep_full['k3_solved']}/4"
    assert rep_full["forgetting_rate"] == 0.0
    assert rep_full["wall_ms"] < 15000.0, f"Multi-hunk suite took {rep_full['wall_ms']:.1f} ms >= 15000 ms"
    assert rep_full["variant_reduction_ratio"] >= 50.0, (
        f"Variant reduction {rep_full['variant_reduction_ratio']}x < 50x Go gate"
    )
    assert rep_full["u5_gate_r1"]["accepted"] is True and rep_full["u5_gate_r1"]["decision"] == 1
    assert rep_full["u5_gate_r2_compact"]["accepted"] is True and rep_full["u5_gate_r2_compact"]["decision"] == 2
    assert rep_full["compacted_skills"] < rep_full["raw_skills"]


def _make_graybox_overfit_patch(task, kind: str) -> str:
    """Construct sophisticated gray-box overfitted patches that pass 100% of `visible_cases`."""
    if task.lang == "py":
        lines = ["def solve(*args):"]
        for c, exp in zip(task.visible_cases, task.visible_expected):
            c_args = tuple(c.get("args", []))
            lines.append(f"    if args == {c_args!r}: return {exp!r}")
        if kind == "valid_type_const":
            # Returns valid-type constant fallback (evades naive None/type checks!)
            fallback_val = task.visible_expected[0]
            lines.append(f"    return {fallback_val!r}\n")
            return "\n".join(lines)
        # `visible_wrapper_around_buggy`: delegates unseen inputs to original buggy implementation!
        renamed_buggy = task.buggy_src.replace(f"def {task.fn_name}(", "def __orig_buggy(", 1)
        lines.append("    return __orig_buggy(*args)\n")
        return renamed_buggy + "\n" + "\n".join(lines)

    # C++17 gray-box overfit: exact lookup on visible cases, else falls back to UB/buggy logic!
    branches = ["#include <cstdint>", f'extern "C" int64_t {task.fn_name}(const int64_t* a, int32_t n) {{']
    for c, exp in zip(task.visible_cases, task.visible_expected):
        ca = c.get("args", [])
        conds = [f"n == {len(ca)}"] + [f"a[{i}] == {v}LL" for i, v in enumerate(ca)]
        branches.append(f"    if ({' && '.join(conds)}) return {int(exp)}LL;")
    if "ovf" in task.archetype:
        # Threshold-cliff overfit: still overflows int32_t on unseen >60000 inputs!
        branches.append("    if (n < 2 || a[0] <= 0 || a[1] <= 0) return 0;")
        branches.append("    int32_t p = static_cast<int32_t>(a[0]) * static_cast<int32_t>(a[1]);")
        branches.append("    return static_cast<int64_t>(p);")
    else:
        # Still crashes with SIGFPE on unseen (num != 50, den == 0)!
        branches.append("    if (n < 2) return 0;")
        branches.append("    if (a[0] < 0) return -1;")
        branches.append("    return (a[0] * 10000LL) / a[1];")
    branches.append("}\n")
    return "\n".join(branches)


def test_e4_3_metamorphic_probe_zero_false_rejections_catch_rate_and_latency():
    """E4.3: 128-256 probes in <2.0 ms/task median, 0/48 false rejections on sound repairs, >=80% catch on gray-box overfits + shrinking."""
    with (
        tempfile.TemporaryDirectory(prefix="rsi_e43_") as tmp,
        WorkerPool(n=2, seed=42) as py_pool,
        CppWorkerPool(n=1) as cpp_pool,
    ):
        cache_dir = pathlib.Path(tmp)
        bandit = OperatorBandit(OPERATOR_NAMES, mode="thompson_shapley", seed=42)

        # 1. Synthesize all 48 sound repairs on MULTI_BRANCH_48, warm probe plans, and verify:
        #    - 0 / 48 false rejections on sound repairs!
        #    - < 2.0 ms/task median probe execution latency for 160 probes!
        false_rejections = 0
        probe_latencies: list[float] = []
        buggy_tasks = []

        for task in MULTI_BRANCH_48:
            out, sound_src = synthesize_and_verify_task(
                task, bandit, py_pool, cpp_pool, cache_dir, max_trials=32
            )
            assert out.repaired_passed is True
            # Warm/cache task plan (one-time per task during localization)
            plan = build_or_get_metamorphic_plan(task, py_pool, cpp_pool, cache_dir, n_probes=160)
            assert 128 <= len(plan.checks) <= 256

            verdict = rsi_metamorphic_probe(
                task, sound_src, py_pool, cpp_pool, cache_dir, n_probes=160, shrink_on_fail=False
            )
            probe_latencies.append(verdict.elapsed_ms)
            if not verdict.passed:
                false_rejections += 1
            if task.split != "anchor":
                buggy_tasks.append(task)

        assert false_rejections == 0, f"Hard-veto tier caused {false_rejections} false rejections (> 0 Kill gate!)"
        med_ms = statistics.median(probe_latencies)
        assert med_ms < 2.0, f"Median 160-probe metamorphic latency {med_ms:.3f} ms >= 2.0 ms Go gate"

        # 2. Seeded Multi-Family Gray-Box Overfitting Suite (24 seeded overfits across Py + C++17:
        #    `valid_type_const`, `visible_wrapper_around_buggy`, and C++17 threshold/divisor cliffs)
        seeded_total = 0
        caught = 0
        shrunk_non_empty = 0

        for idx, task in enumerate(buggy_tasks[:24]):
            kind = "valid_type_const" if (idx % 2 == 0) else "visible_wrapper_around_buggy"
            overfit_src = _make_graybox_overfit_patch(task, kind)
            seeded_total += 1
            mv = rsi_metamorphic_probe(
                task, overfit_src, py_pool, cpp_pool, cache_dir, n_probes=160, shrink_on_fail=True
            )
            if not mv.passed:
                caught += 1
                if mv.shrunk_counterexample is not None:
                    shrunk_non_empty += 1

        catch_rate = caught / max(1, seeded_total)
        assert catch_rate >= 0.80, f"Metamorphic overfit catch rate {catch_rate:.2%} < 80% Go gate"
        assert shrunk_non_empty >= int(0.80 * caught)


def test_e4_4_u5_wealth_schedules_bretz_recycling_10k_fwer_and_late_stopping():
    """E4.4: Hybrid(200,5%) & ShiftBasel(49) + Bretz graphical recycling maintain FWER <= 0.025/0.050 (10k x 200) & save >=4 tasks at j=50, 200."""
    # 1. Verify exact analytical mass conservation sum_{j=1}^200 gamma_j
    sum_hybrid_200 = sum(
        avpsg_alpha_schedule(j, alpha=1.0, schedule_mode="hybrid", horizon_T=200, param=0.05)
        for j in range(1, 201)
    )
    assert abs(sum_hybrid_200 - 0.95) < 1e-9
    sum_shift_200 = sum(
        avpsg_alpha_schedule(j, alpha=1.0, schedule_mode="shift_basel", param=49.0)
        for j in range(1, 201)
    )
    assert 0.79 < sum_shift_200 < 0.82  # Matches 80.16% analytical mass by j=200!

    # 2. Verify Bretz monotone graphical recycling increases delta_j ONLY when prior hypotheses rejected
    d50_norec = avpsg_alpha_schedule(50, alpha=0.05, schedule_mode="hybrid", horizon_T=200, param=0.05, rejected_prev=[0] * 49)
    d50_allrec = avpsg_alpha_schedule(50, alpha=0.05, schedule_mode="hybrid", horizon_T=200, param=0.05, rejected_prev=[1] * 49)
    assert d50_allrec > 1.25 * d50_norec

    # 3. Late-round stopping gain on pure -35% efficiency refactoring (N=48, tau=0.05) at j=50 and j=200
    n = 48
    pass_diff = [0] * n
    cost_35 = [-0.35] * n

    for j_late in (50, 200):
        v_basel_r3 = avpsg_evaluate_lexicographic(
            pass_diff, cost_35, tau_cost=0.05, alpha=0.05, round_idx=j_late, lam_max=0.75
        )
        v_hybrid, _ = avpsg_evaluate_lex_u5(
            pass_diff, cost_35, tau_cost=0.05, alpha=0.05, round_idx=j_late,
            schedule_mode="hybrid", horizon_T=200, param=0.05, lam_max=0.80,
        )
        v_shift, _ = avpsg_evaluate_lex_u5(
            pass_diff, cost_35, tau_cost=0.05, alpha=0.05, round_idx=j_late,
            schedule_mode="shift_basel", param=49.0, lam_max=0.80,
        )
        assert v_basel_r3.decision == 2 and v_hybrid.decision == 2 and v_shift.decision == 2
        gain_hybrid = v_basel_r3.stop_index - v_hybrid.stop_index
        gain_shift = v_basel_r3.stop_index - v_shift.stop_index
        assert gain_hybrid >= 4, (
            f"At j={j_late}, Hybrid stopped at {v_hybrid.stop_index} vs R3 Basel {v_basel_r3.stop_index} (gain {gain_hybrid} < 4)"
        )
        assert gain_shift >= 4, (
            f"At j={j_late}, ShiftBasel stopped at {v_shift.stop_index} vs R3 Basel {v_basel_r3.stop_index} (gain {gain_shift} < 4)"
        )

    # 4. 10,000-trajectory x 200-round C++17 Monte Carlo strong-FWER audit at alpha = 0.025:
    #    (a) Global heterogeneous boundary-null (2,000,000 sequential tests)
    #    (b) Composite planted-alternative + boundary-null (`planted_alt_stride=4`, testing active Bretz wealth recycling!)
    n_traj = 10000
    fp_hybrid_null = avpsg_lex_u5_fwer_audit(
        n_tasks=48, n_rounds=200, n_trajectories=n_traj, tau_cost=0.05, alpha=0.025,
        schedule_mode="hybrid", horizon_T=200, param=0.05, lam_max=0.80, planted_alt_stride=0, seed=20270401,
    )
    fp_hybrid_bretz = avpsg_lex_u5_fwer_audit(
        n_tasks=48, n_rounds=200, n_trajectories=n_traj, tau_cost=0.05, alpha=0.025,
        schedule_mode="hybrid", horizon_T=200, param=0.05, lam_max=0.80, planted_alt_stride=4, seed=20270402,
    )
    fp_shift_bretz = avpsg_lex_u5_fwer_audit(
        n_tasks=48, n_rounds=200, n_trajectories=n_traj, tau_cost=0.05, alpha=0.025,
        schedule_mode="shift_basel", param=49.0, lam_max=0.80, planted_alt_stride=4, seed=20270403,
    )
    assert (fp_hybrid_null / n_traj) <= 0.025, f"Hybrid global-null FWER {fp_hybrid_null / n_traj:.4f} > 0.025"
    assert (fp_hybrid_bretz / n_traj) <= 0.025, f"Hybrid+Bretz composite FWER {fp_hybrid_bretz / n_traj:.4f} > 0.025"
    assert (fp_shift_bretz / n_traj) <= 0.025, f"ShiftBasel+Bretz composite FWER {fp_shift_bretz / n_traj:.4f} > 0.025"


def test_e4_5_cpp17_64bit_bitset_skill_compaction_exactness_and_speed():
    """E4.5: Exact bitset union preserved (forgetting == 0.0), matches brute-force optimum on M=14, >=35% pruning on M=256, N=128 in <5 ms."""
    rng = random.Random(20270405)

    # 1. Exact optimality parity against exhaustive 2^M brute-force on 25 random weighted instances (M=14, N=37 non-multiple of 64!)
    for _ in range(25):
        m_small, n_small = 14, 37
        skills = [sorted(rng.sample(range(n_small), rng.randint(2, 11))) for _ in range(m_small)]
        costs = [round(rng.uniform(0.5, 3.5), 3) for _ in range(m_small)]
        base = sorted(rng.sample(range(n_small), 4))

        kept, c_opt = compact_skill_library(skills, n_small, base_solved_indices=base, costs=costs, node_cap=100000)
        full_union = set(base).union(*skills)
        kept_union = set(base).union(*(skills[i] for i in kept))
        assert kept_union == full_union, "Lost covered task bit (forgetting > 0)!"

        # Exhaustive brute-force minimum cost check
        bf_best = float("inf")
        for r in range(m_small + 1):
            for comb in itertools.combinations(range(m_small), r):
                c_sum = sum(costs[i] for i in comb)
                if c_sum >= bf_best - 1e-9:
                    continue
                if set(base).union(*(skills[i] for i in comb)) == full_union:
                    bf_best = c_sum
        assert abs(c_opt - bf_best) <= 1e-6, f"C++17 B&B cost {c_opt} != brute-force optimum {bf_best}"

    # 2. Long-horizon scale benchmark: M = 256 accumulated skills over N = 128 tasks (2 uint64_t words)
    #    Simulates 32 broad domain/archetype skills + 224 narrow/overlapping historical episodic skills.
    m_big, n_big = 256, 128
    big_skills: list[list[int]] = []
    big_costs: list[float] = []
    for k in range(32):
        # Broad consolidated skills covering 6-10 tasks
        span = [(k * 4 + j) % n_big for j in range(7)]
        big_skills.append(sorted(set(span)))
        big_costs.append(1.25)
    for _ in range(m_big - 32):
        # Historical narrow / dominated / overlapping 1-to-4 task episodic patches
        sub = sorted(rng.sample(range(n_big), rng.randint(1, 4)))
        big_skills.append(sub)
        big_costs.append(round(rng.uniform(0.9, 2.2), 3))

    times_ms: list[float] = []
    kept_big: list[int] = []
    for _ in range(15):
        t0 = time.perf_counter()
        kept_big, _ = compact_skill_library(big_skills, n_big, costs=big_costs, node_cap=50000)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Bit-for-bit determinism check
    kept_big_2, _ = compact_skill_library(big_skills, n_big, costs=big_costs, node_cap=50000)
    assert kept_big == kept_big_2

    orig_u = set().union(*big_skills)
    comp_u = set().union(*(big_skills[i] for i in kept_big))
    assert comp_u == orig_u, "Bitset union mismatch on M=256, N=128!"

    pruned_pct = 100.0 * (1.0 - len(kept_big) / m_big)
    med_compact_ms = statistics.median(times_ms)
    assert pruned_pct >= 35.0, f"Pruned only {pruned_pct:.1f}% < 35% Go gate"
    assert med_compact_ms < 5.0, f"Median compaction latency {med_compact_ms:.3f} ms >= 5.0 ms Go gate"
