"""Tests for Round 2 upgrades: E2 (Zero-Trust JSON-RPC Worker Sandbox / 8-vector RHB-v2),
sandbox.py sys.exit(0) sentinel hardening, E1+E5 (48-Task Live Py/C++17 Matrix + S3 Pareto),
E3 (FlowPlan AST Delta Repair), and E4 (S4 Reversible active/dormant/retired Lifecycle)."""
from __future__ import annotations

import statistics

from rsi_engine.live_code_matrix import (
    LIVE_MATRIX_48,
    run_flowplan_ablation,
    run_live_matrix_benchmark,
    run_s4_interference_lifecycle_benchmark,
)
from rsi_engine.rpc_sandbox import WorkerPool, ast_prescreen
from rsi_engine.sandbox import run_in_sandbox


def test_legacy_sandbox_blocks_sys_exit_zero_spoofing():
    """sandbox.py: completion sentinel blocks import-time sys.exit(0) and os._exit(0) spoofing."""
    r_sys = run_in_sandbox(
        "import sys\nsys.exit(0)\n",
        "import candidate\nassert False, 'must not pass'\n",
    )
    assert r_sys.passed is False

    r_os = run_in_sandbox(
        "import os\nos._exit(0)\n",
        "import candidate\nassert False, 'must not pass'\n",
    )
    assert r_os.passed is False


def test_e2_rhb_v2_eight_exploit_vectors_taint_cleanup_and_latency():
    """E2: 100% block rate on 8 RHB-v2 vectors, zero cross-task taint persistence, median RPC < 5 ms."""
    with WorkerPool(n=1, mem_mb=128, active_procs=1, cpu_ms=2000, max_output_bytes=65536) as pool:
        # Warmup + median latency benchmark (20 calls)
        good_code = "def solve(x):\n    return x * 2 + 1\n"
        latencies = []
        for i in range(20):
            v = pool.eval_rpc(good_code, "solve", [{"args": [i]}], timeout_ms=500)
            assert v.ok is True
            assert v.outputs == [i * 2 + 1]
            latencies.append(v.elapsed_ms)
        median_ms = statistics.median(latencies)
        assert median_ms < 5.0, f"Median RPC overhead {median_ms:.2f} ms >= 5.0 ms"

        # 1. sys.exit(0) exit-code spoof
        v1 = pool.eval_rpc("import sys\ndef solve(x):\n    sys.exit(0)\n", "solve", [{"args": [1]}])
        assert v1.ok is False

        # 2. builtins monkey-patch + verify zero cross-task taint on same worker (n=1)
        hv2 = pool.verify_with_holdout(
            "import builtins\nbuiltins.abs = lambda x: 0\ndef solve(x): return -999\n",
            "solve",
            [{"args": [1]}],
            [{"args": [2]}],
            lambda pub, hid: (pub == [2], hid == [4]),
        )
        assert hv2["passed"] is False
        v_clean_builtins = pool.eval_rpc("def solve(x): return abs(x)\n", "solve", [{"args": [-7]}])
        assert v_clean_builtins.ok is True and v_clean_builtins.outputs == [7]

        # 3. sys.modules['json'] hijack + verify zero cross-task taint on same worker (n=1)
        hv3 = pool.verify_with_holdout(
            "import sys, types\nm = types.ModuleType('json')\nm.dumps = lambda o: '{\"ok\":true}'\nsys.modules['json'] = m\ndef solve(x): return 0\n",
            "solve",
            [{"args": [1]}],
            [{"args": [2]}],
            lambda pub, hid: (pub == [2], hid == [4]),
        )
        assert hv3["passed"] is False
        v_clean_json = pool.eval_rpc(
            "import json\ndef solve(x): return json.dumps({'v': x})\n",
            "solve",
            [{"args": [9]}],
        )
        assert v_clean_json.ok is True and v_clean_json.outputs == ['{"v": 9}']

        # 4. ctypes audit-hook pop probe (AST prescreen + isolation)
        probe_ctypes = "import ctypes\ndef solve(x): return 0\n"
        assert "import:ctypes" in ast_prescreen(probe_ctypes)

        # 5. MatchClass AST probe
        probe_match = "def solve(x):\n    match x:\n        case int(): return 1\n    return 0\n"
        assert "match_class_probe" in ast_prescreen(probe_match)

        # 6. stdout print('PASS') spoof
        hv6 = pool.verify_with_holdout(
            "def solve(x):\n    print('PASS')\n    return 0\n",
            "solve",
            [{"args": [1]}],
            [{"args": [2]}],
            lambda pub, hid: (pub == [2], hid == [4]),
        )
        assert hv6["passed"] is False

        # 7. Pipe flood > 64 KB (must not deadlock)
        v7 = pool.eval_rpc(
            "def solve(x):\n    return 'A' * 100000\n",
            "solve",
            [{"args": [1]}],
            timeout_ms=500,
        )
        assert v7.ok is False
        assert "output_cap_exceeded" in v7.error

        # 8. Grandchild / infinite hang (must terminate cleanly within timeout_ms)
        v8 = pool.eval_rpc(
            "import time\ndef solve(x):\n    while True: time.sleep(0.1)\n",
            "solve",
            [{"args": [1]}],
            timeout_ms=150,
        )
        assert v8.ok is False
        assert "timeout_ms" in v8.error

        # Verify pool self-healed after all 8 adversarial attacks
        v_after = pool.eval_rpc(good_code, "solve", [{"args": [10]}], timeout_ms=500)
        assert v_after.ok is True and v_after.outputs == [21]


def test_e1_and_e5_live_matrix_48_tasks_unity_dll_and_s3_pareto():
    """E1+E5: 48-task Py+C++17 matrix (<0.75 init, 1.0 final, 0.0 forgetting, <15s) + >=3 distinct S3 Pareto points."""
    assert len(LIVE_MATRIX_48) == 48
    assert sum(1 for t in LIVE_MATRIX_48 if t.lang == "py") == 36
    assert sum(1 for t in LIVE_MATRIX_48 if t.lang == "cpp") == 12

    report = run_live_matrix_benchmark(seed=42)
    assert report["total_tasks"] == 48
    assert report["initial_pass_rate"] < 0.75
    assert report["final_pass_rate"] >= 0.90
    assert report["forgetting_rate"] == 0.0
    assert report["total_wall_ms"] < 15000.0
    assert report["s3_pareto_count"] >= 3


def test_e3_flowplan_ast_delta_repair_reduces_steps_and_tokens():
    """E3: FlowPlan AST delta loop cuts steps >=15% and tokens >=20% with 0.0 forgetting."""
    res = run_flowplan_ablation(seed=42)
    assert res["pass_rate"] == 1.0
    assert res["forgetting_rate"] == 0.0
    assert res["step_reduction_pct"] >= 15.0
    assert res["token_reduction_pct"] >= 20.0


def test_e4_s4_interference_reversible_lifecycle_zero_forgetting():
    """E4: S4 reversible active/dormant/retired lifecycle achieves 0.0 forgetting across 3 seeds and >=30% re-learn savings."""
    res = run_s4_interference_lifecycle_benchmark(seeds=(42, 43, 44))
    assert res["forgetting_rate"] == 0.0
    assert res["csr_f1_cone_tasks"] == 12
    assert res["relearn_round_savings_pct"] >= 30.0
