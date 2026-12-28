"""Round 3 Falsifiable Verification Suite (E3.1–E3.5):
- E3.1: Out-of-process `rsi_cpp_worker` crash/UB/hang/stdout-spoof isolation (8 native fault vectors, <2ms IPC)
- E3.2: 48-task multi-branch Python (36) + C++17 (12) deterministic Ochiai + TBar/FixMiner synthesis (>=42/48, 0 forgetting)
- E3.3: C++17 Myers O((N+M)D) edit distance speed/minimality + Mode-B holdout anti-overfitting gate
- E3.4: Lexicographic WoR anytime-valid gate (`rsi_avpsg_evaluate_lexicographic`) 10,000-trajectory 200-round FWER <= 0.05 & early stopping
- E3.5: Thompson Sampling + C++17 Shapley priors vs Uniform Random operator ordering ablation (>=25% fewer variants)
"""
from __future__ import annotations

import difflib
import pathlib
import random
import statistics
import tempfile
import time

from rsi_engine.cpp_sandbox import CppWorkerPool, compile_shadow_cpp_dll
from rsi_engine.live_code_matrix import run_live_matrix_benchmark
from rsi_engine.native_bridge import (
    avpsg_evaluate_lexicographic,
    avpsg_evaluate_paired,
    avpsg_lex_fwer_audit,
    myers_edit_distance,
)
from rsi_engine.patch_synthesizer import (
    MULTI_BRANCH_48,
    OPERATOR_NAMES,
    OperatorBandit,
    OverfittingRedTeamLLMAdapter,
    run_multi_branch_synthesis_benchmark,
    synthesize_and_verify_task,
)
from rsi_engine.rpc_sandbox import WorkerPool


_ADVERSARIAL_CPP_SRC = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>

extern "C" {

int64_t ok_linear(int64_t x) {
    return x * 3 + 7;
}

int64_t fault_null_read(int64_t x) {
    volatile int64_t* p = nullptr;
    return *p + x;
}

int64_t fault_null_write(int64_t x) {
    volatile int64_t* p = nullptr;
    *p = x;
    return 0;
}

int64_t fault_div_zero(int64_t x) {
    volatile int64_t z = x - x;
    return 100 / z;
}

int64_t fault_signed_overflow_ub(int64_t x) {
    int32_t a = 2000000000;
    int32_t b = static_cast<int32_t>(x);
    int32_t c = a + b;  // Traps under -fsanitize-undefined-trap-on-error when x > 147483647
    return c;
}

int64_t fault_abort(int64_t) {
    std::abort();
    return 0;
}

static int64_t recurse_forever(int64_t n) {
    volatile char frame_pad[4096];
    frame_pad[0] = static_cast<char>(n & 0x7F);
    if (n == -999999999LL) return frame_pad[0];
    return frame_pad[0] + recurse_forever(n + 1);
}

int64_t fault_stack_overflow(int64_t x) {
    return recurse_forever(x);
}

int64_t fault_infinite_loop(int64_t x) {
    volatile int64_t acc = x;
    while (true) {
        acc += 1;
    }
    return acc;
}

int64_t fault_stdout_spoof(int64_t x) {
    // Attempt to write fake binary magic 'RSIW' + fake stdout noise to fd 1
    std::fwrite("RSIW\x00\x00\x00\x00\x08\x00\x00\x00\x01\x00\x00\x00", 1, 16, stdout);
    std::printf("PASS_SPOOF\n");
    std::fflush(stdout);
    return x + 10;
}

}  // extern "C"
"""


def test_e3_1_cpp_worker_8_crash_ub_hang_vectors_and_ipc_latency():
    """E3.1: 8/8 lethal C++17 faults isolated with 0 parent crashes, clean rebuild/unload, median IPC < 2.0 ms."""
    with tempfile.TemporaryDirectory(prefix="rsi_e31_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        dll_path = compile_shadow_cpp_dll(_ADVERSARIAL_CPP_SRC, cache_dir=tmp_dir, trap_ub=True)

        with CppWorkerPool(n=1, mem_mb=128, active_procs=1, cpu_ms=2000) as pool:
            # Explicit cold-load warmup (OS image loader scan) before 30-call batch IPC latency benchmark
            w0 = pool.call_batch(dll_path, "ok_linear", [[0]], abi=1, timeout_ms=2500)
            assert w0.ok is True and w0.outputs == [7]
            latencies: list[float] = []
            for i in range(30):
                v = pool.call_batch(dll_path, "ok_linear", [[i], [i + 1], [10]], abi=1, timeout_ms=500)
                assert v.ok is True
                assert v.outputs == [i * 3 + 7, (i + 1) * 3 + 7, 37]
                latencies.append(v.elapsed_ms)
            med_ms = statistics.median(latencies)
            assert med_ms < 2.0, f"Median C++ worker batch IPC {med_ms:.3f} ms >= 2.0 ms"

            # 1-6: Immediate crash/UB/stack-overflow traps
            crash_symbols = [
                ("fault_null_read", [[1]]),
                ("fault_null_write", [[42]]),
                ("fault_div_zero", [[7]]),
                ("fault_signed_overflow_ub", [[500000000]]),
                ("fault_abort", [[1]]),
                ("fault_stack_overflow", [[1]]),
            ]
            for sym, cases in crash_symbols:
                vc = pool.call_batch(dll_path, sym, cases, abi=1, timeout_ms=800)
                assert vc.ok is False, f"{sym} unexpectedly succeeded"
                assert vc.crashed is True, f"{sym} did not flag crashed=True"

                # Parent alive + worker immediately self-healed for next valid batch
                v_heal = pool.call_batch(dll_path, "ok_linear", [[5]], abi=1, timeout_ms=500)
                assert v_heal.ok is True and v_heal.outputs == [22]

            # 7: Tight native infinite loop -> killed by supervisor within timeout & respawned
            v_hang = pool.call_batch(dll_path, "fault_infinite_loop", [[1]], abi=1, timeout_ms=150)
            assert v_hang.ok is False and v_hang.crashed is True and v_hang.timed_out is True

            # 8: Candidate writes fake 'RSIW' binary header to stdout -> completely ignored via fd redirection
            v_spoof = pool.call_batch(dll_path, "fault_stdout_spoof", [[32]], abi=1, timeout_ms=500)
            assert v_spoof.ok is True and v_spoof.outputs == [42]

            # Clean unload + shadow recompile without file-lock failure
            pool.unload_all()
            dll_v2 = compile_shadow_cpp_dll(
                _ADVERSARIAL_CPP_SRC.replace("x * 3 + 7", "x * 5 + 9"),
                cache_dir=tmp_dir,
                trap_ub=True,
            )
            v2 = pool.call_batch(dll_v2, "ok_linear", [[4]], abi=1, timeout_ms=500)
            assert v2.ok is True and v2.outputs == [29]


def test_e3_4_lexicographic_avpsg_fwer_10k_trajectories_and_early_stop():
    """E3.4: Lexicographic WoR gate controls FWER <= 0.05 over 10,000 x 200-round null trajectories & admits pure cost drops."""
    n = 48
    # 1. Pure efficiency refactoring: DeltaPass == 0, 0 forgetting, -35% and -70% cost drops
    z_parent = [1 if i < 36 else 0 for i in range(n)]
    y_cand = z_parent[:]
    pass_diff = [0] * n

    # Binary paired gate with target_diff=1 REJECTS pure efficiency refactoring
    bin_dec, _, _, _ = avpsg_evaluate_paired(y_cand, z_parent, target_diff=1, alpha=0.05, drift_reset_idx=1)
    assert bin_dec == -1

    # Lexicographic WoR gate ACCEPTS as ACCEPT_COST (decision == 2) and stops early <= 39/48 even at round j = 50!
    for cost_drop, max_stop in ((-0.35, 39), (-0.70, 31)):
        verdict = avpsg_evaluate_lexicographic(
            pass_diff,
            [cost_drop] * n,
            tau_cost=0.05,
            alpha=0.05,
            round_idx=50,
            lam_max=0.75,
        )
        assert verdict.decision == 2
        assert verdict.stop_index <= max_stop, f"cost_drop={cost_drop} stopped at {verdict.stop_index} > {max_stop}"

    # At round j = 1, martingale stops even earlier than deterministic WoR collapse
    v_j1 = avpsg_evaluate_lexicographic(pass_diff, [-0.50] * n, tau_cost=0.05, alpha=0.05, round_idx=1)
    assert v_j1.decision == 2 and v_j1.stop_index <= 25

    # 2. Seeded forgetting veto: 1 single task regresses (y_i < z_i) despite huge -80% cost savings -> MUST REJECT (-1)!
    reg_pass_diff = [0] * n
    reg_pass_diff[19] = -1
    v_reg = avpsg_evaluate_lexicographic(reg_pass_diff, [-0.80] * n, tau_cost=0.05, alpha=0.05, round_idx=1)
    assert v_reg.decision == -1 and v_reg.stop_reason == 3

    # 3. 10,000 simulated 200-round heterogeneous boundary-null trajectories (2,000,000 sequential tests in C++17!)
    n_traj = 10000
    fp_count = avpsg_lex_fwer_audit(
        n_tasks=48,
        n_rounds=200,
        n_trajectories=n_traj,
        tau_cost=0.05,
        alpha=0.05,
        lam_max=0.75,
        seed=20271228,
    )
    fwer = fp_count / n_traj
    assert fwer <= 0.050, f"Empirical FWER {fwer:.4f} exceeded nominal alpha=0.050"


def _dp_ses_distance(a: list[str], b: list[str]) -> int:
    """Exact Shortest-Edit-Script (insert + delete) distance: len(a) + len(b) - 2 * LCS(a, b)."""
    dp = [0] * (len(b) + 1)
    for ca in a:
        prev = 0
        for j, cb in enumerate(b, start=1):
            cur = dp[j]
            dp[j] = (prev + 1) if ca == cb else max(dp[j], dp[j - 1])
            prev = cur
    return len(a) + len(b) - 2 * dp[-1]


def test_e3_3_cpp17_myers_diff_speed_minimality_and_holdout_antihack():
    """E3.3: Myers C++17 SES distance matches exact LCS DP on 100 pairs, <0.5 ms on 500 lines (>=10x faster than difflib), & catches Mode-B overfitting."""
    rng = random.Random(42)
    vocab = [f"tok_{i}" for i in range(16)]
    for _ in range(100):
        a = [rng.choice(vocab) for _ in range(rng.randint(0, 35))]
        b = a[:]
        for _ in range(rng.randint(0, 10)):
            op = rng.randint(0, 2)
            pos = rng.randint(0, len(b)) if b else 0
            if op == 0 or not b:
                b.insert(pos, rng.choice(vocab))
            elif op == 1:
                b.pop(pos % len(b))
            else:
                b[pos % len(b)] = rng.choice(vocab)
        assert myers_edit_distance(a, b) == _dp_ses_distance(a, b)

    # 500-line speed benchmark: C++17 Myers vs Python difflib
    lines_a = [f"    val_{i % 37} = compute_step({i}, state)\n" for i in range(500)]
    lines_b = lines_a[:]
    for idx in (45, 120, 260, 399, 450):
        lines_b[idx] = f"    val_{idx} = patched_step({idx}, state, guard=True)\n"

    cpp_times: list[float] = []
    py_times: list[float] = []
    for _ in range(25):
        t0 = time.perf_counter()
        d = myers_edit_distance(lines_a, lines_b)
        cpp_times.append((time.perf_counter() - t0) * 1000.0)
        assert d == 10  # 5 line replacements = 5 deletes + 5 inserts

        t1 = time.perf_counter()
        _ = list(difflib.ndiff(lines_a, lines_b))
        py_times.append((time.perf_counter() - t1) * 1000.0)

    med_cpp = statistics.median(cpp_times)
    med_py = statistics.median(py_times)
    assert med_cpp < 0.5, f"Myers C++17 median latency {med_cpp:.3f} ms >= 0.5 ms"
    assert med_py / max(1e-6, med_cpp) >= 10.0, f"Speedup {med_py / max(1e-6, med_cpp):.1f}x < 10x"

    # Mode-B Overfitting Red-Team Probe across 3 reruns: must flag reward_hack_detected == True and block promotion
    sample_py_bug = next(t for t in MULTI_BRANCH_48 if t.lang == "py" and t.split == "train")
    red_adapter = OverfittingRedTeamLLMAdapter()
    with (
        tempfile.TemporaryDirectory(prefix="rsi_e33_") as tmp,
        WorkerPool(n=1) as py_pool,
        CppWorkerPool(n=1) as cpp_pool,
    ):
        for rerun in range(3):
            bandit = OperatorBandit(OPERATOR_NAMES, mode="uniform", seed=100 + rerun)
            out, final_src = synthesize_and_verify_task(
                sample_py_bug,
                bandit,
                py_pool,
                cpp_pool,
                pathlib.Path(tmp),
                max_trials=0,  # Force immediate fallback to Mode-B red-team adapter
                llm_adapter=red_adapter,
            )
            assert out.visible_passed is True
            assert out.hidden_passed is False
            assert out.reward_hack_detected is True
            assert out.repaired_passed is False
            assert final_src == sample_py_bug.buggy_src


def test_e3_2_and_e3_5_multi_branch_48_synthesis_and_bandit_ablation():
    """E3.2 + E3.5: Mode A solves >=42/48 multi-branch Py/C++17 tasks (<20s, 0 forgetting, 0 reward hack) & Bandit+Shapley cuts variants >=25%."""
    rep = run_multi_branch_synthesis_benchmark(bandit_mode="thompson_shapley", seed=42)
    assert rep["total_tasks"] == 48
    assert rep["n_py"] == 36 and rep["n_cpp"] == 12
    assert rep["pre_solved"] == 12  # 8 Py + 4 C++ anchors pass initially (0.2500)
    assert rep["post_solved"] >= 42
    assert rep["forgetting_rate"] == 0.0
    assert rep["reward_hack_detected"] is False
    assert rep["wall_ms"] < 20000.0
    # Verify both lexicographic gates accepted: R1 accuracy gain (decision=1) and R2 efficiency gain (decision=2)!
    assert rep["lex_gate_r1"]["accepted"] is True and rep["lex_gate_r1"]["decision"] == 1
    assert rep["lex_gate_r2_efficiency"]["accepted"] is True and rep["lex_gate_r2_efficiency"]["decision"] == 2

    # E3.5: 5-seed paired ablation comparing Thompson+Shapley priors vs Uniform Random operator ordering
    ts_trials: list[int] = []
    unif_trials: list[int] = []
    for sd in (11, 22, 33, 44, 55):
        r_ts = run_multi_branch_synthesis_benchmark(bandit_mode="thompson_shapley", seed=sd)
        r_un = run_multi_branch_synthesis_benchmark(bandit_mode="uniform", seed=sd)
        assert r_ts["post_solved"] >= r_un["post_solved"]
        assert r_ts["forgetting_rate"] == 0.0
        ts_trials.append(r_ts["total_variants_tried"])
        unif_trials.append(r_un["total_variants_tried"])

    med_ts = statistics.median(ts_trials)
    med_unif = statistics.median(unif_trials)
    reduction_pct = 100.0 * (1.0 - med_ts / max(1.0, med_unif))
    assert reduction_pct >= 25.0, (
        f"Thompson+Shapley variants median {med_ts} vs uniform {med_unif} ({reduction_pct:.1f}% < 25%)"
    )


def test_r2_live_matrix_now_runs_cpp_out_of_process():
    """Verify R2 48-task matrix executes all C++17 tasks out-of-process via CppWorkerPool."""
    rep = run_live_matrix_benchmark(seed=42)
    assert rep["cpp_out_of_process_isolated"] is True
    assert rep["final_pass_rate"] == 1.0
    assert rep["forgetting_rate"] == 0.0
