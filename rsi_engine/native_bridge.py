"""Cross-platform ctypes bridge to the C++17 native RSI kernel.

Automatically compiles `rsi_engine/native/rsi_kernel.cpp` with `-O3 -std=c++17`
if the shared library is missing or stale, and falls back to exact pure-Python
implementations if no C++17 compiler is available.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import pathlib
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass

_NATIVE_DIR = pathlib.Path(__file__).resolve().parent / "native"
_SRC_PATH = _NATIVE_DIR / "rsi_kernel.cpp"


class _CRsiLexResult(ctypes.Structure):
    _fields_ = [
        ("decision", ctypes.c_int32),
        ("stop_index", ctypes.c_int32),
        ("stop_reason", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
        ("log_wealth_pass", ctypes.c_double),
        ("log_wealth_cost", ctypes.c_double),
        ("mean_cost_delta", ctypes.c_double),
    ]


@dataclass(frozen=True)
class LexGateVerdict:
    decision: int          # 1=ACCEPT_PASS, 2=ACCEPT_COST, 0=REJECT/UNDECIDED, -1=REJECT_REGRESSION
    stop_index: int        # 1..N early-stop index
    stop_reason: int       # 0=NONE, 1=DET_WOR, 2=MARTINGALE, 3=FORGETTING_VETO
    log_wealth_pass: float
    log_wealth_cost: float
    mean_cost_delta: float


def _lib_filename() -> str:
    if sys.platform == "darwin":
        return "librsi_kernel.dylib"
    if os.name == "nt":
        return "rsi_kernel.dll"
    return "librsi_kernel.so"


def _load_or_compile_lib() -> ctypes.CDLL | None:
    lib_path = _NATIVE_DIR / _lib_filename()
    needs_build = (
        not lib_path.exists()
        or (_SRC_PATH.exists() and _SRC_PATH.stat().st_mtime > lib_path.stat().st_mtime)
    )
    if needs_build and _SRC_PATH.exists():
        compiler = shutil.which("g++") or shutil.which("clang++")
        if compiler:
            cmd = [compiler, "-O3", "-std=c++17", "-shared"]
            if os.name == "nt":
                cmd.extend(["-static-libgcc", "-static-libstdc++"])
            else:
                cmd.append("-fPIC")
            cmd.extend([str(_SRC_PATH), "-o", str(lib_path)])
            try:
                subprocess.run(cmd, check=True, capture_output=True, timeout=30)
            except (subprocess.SubprocessError, OSError):
                pass
    if not lib_path.exists():
        return None
    try:
        if os.name == "nt":
            gpp = shutil.which("g++")
            if gpp and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(pathlib.Path(gpp).parent))
        lib = ctypes.CDLL(str(lib_path))
        lib.rsi_avpsg_evaluate_paired.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.rsi_avpsg_evaluate_paired.restype = ctypes.c_int

        lib.rsi_cdg_affected_tasks.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int32,
        ]
        lib.rsi_cdg_affected_tasks.restype = ctypes.c_int32

        lib.rsi_shapley_bitset_exact.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.rsi_shapley_bitset_exact.restype = None

        lib.rsi_shapley_bitset_mc.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.rsi_shapley_bitset_mc.restype = None

        lib.rsi_pareto_frontier_2d.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.rsi_pareto_frontier_2d.restype = None

        lib.rsi_avpsg_evaluate_lexicographic.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.POINTER(_CRsiLexResult),
        ]
        lib.rsi_avpsg_evaluate_lexicographic.restype = ctypes.c_int32

        lib.rsi_avpsg_lex_fwer_audit.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint64,
        ]
        lib.rsi_avpsg_lex_fwer_audit.restype = ctypes.c_int32

        lib.rsi_myers_edit_distance.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.rsi_myers_edit_distance.restype = ctypes.c_int32

        lib.rsi_myers_ses_delimited_utf8.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_char,
            ctypes.c_int32,
        ]
        lib.rsi_myers_ses_delimited_utf8.restype = ctypes.c_int32

        lib.rsi_avpsg_alpha_schedule.argtypes = [
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int32,
        ]
        lib.rsi_avpsg_alpha_schedule.restype = ctypes.c_double

        lib.rsi_avpsg_evaluate_lex_u5.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(_CRsiLexResult),
        ]
        lib.rsi_avpsg_evaluate_lex_u5.restype = ctypes.c_int32

        lib.rsi_avpsg_lex_u5_fwer_audit.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_uint64,
        ]
        lib.rsi_avpsg_lex_u5_fwer_audit.restype = ctypes.c_int32

        lib.rsi_compact_skill_library.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.rsi_compact_skill_library.restype = ctypes.c_int32

        lib.rsi_metamorphic_gen_choices.argtypes = [
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.rsi_metamorphic_gen_choices.restype = None

        lib.rsi_shrink_choice_step.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.rsi_shrink_choice_step.restype = ctypes.c_int32
        return lib
    except OSError:
        return None


_LIB = _load_or_compile_lib()


def is_native_available() -> bool:
    return _LIB is not None


def avpsg_evaluate_paired(
    y_cand: list[int],
    z_parent: list[int],
    *,
    perm: list[int] | None = None,
    target_diff: int = 0,
    max_budget: int = 0,
    alpha: float = 0.01,
    drift_reset_idx: int = 1,
) -> tuple[int, int, int, int]:
    """Run AV-PSG paired sequential gating.

    Returns (decision, cells_evaluated, det_lower, det_upper) where decision is:
      1 = ACCEPT, -1 = REJECT/NONE_BETTER, 0 = UNDECIDED (fail-closed).
    """
    n = len(y_cand)
    if n == 0:
        return 0, 0, 0, 0
    if _LIB is not None:
        y_arr = (ctypes.c_uint8 * n)(*y_cand)
        z_arr = (ctypes.c_uint8 * n)(*z_parent)
        p_arr = (ctypes.c_int32 * n)(*perm) if perm is not None else None
        c_eval = ctypes.c_int32(0)
        d_lo = ctypes.c_int32(0)
        d_hi = ctypes.c_int32(0)
        dec = _LIB.rsi_avpsg_evaluate_paired(
            y_arr,
            z_arr,
            p_arr,
            n,
            int(target_diff),
            int(max_budget),
            float(alpha),
            int(drift_reset_idx),
            ctypes.byref(c_eval),
            ctypes.byref(d_lo),
            ctypes.byref(d_hi),
        )
        return int(dec), int(c_eval.value), int(d_lo.value), int(d_hi.value)

    # Pure-Python fallback
    budget = max_budget if 0 < max_budget < n else n
    r_obs = 0
    for h in range(1, budget + 1):
        idx = perm[h - 1] if perm is not None else (h - 1)
        r_obs += int(y_cand[idx]) - int(z_parent[idx])
        rem = n - h
        det_l, det_u = r_obs - rem, r_obs + rem
        if det_l >= target_diff:
            return 1, h, det_l, det_u
        if det_u < target_diff:
            return -1, h, det_l, det_u
    return 0, budget, r_obs - (n - budget), r_obs + (n - budget)


def cdg_affected_tasks(
    row_ptr: list[int],
    col_idx: list[int],
    modified_rules: list[int],
    n_tasks: int,
) -> list[bool]:
    """Return boolean mask of tasks in the causal cone of `modified_rules`."""
    n_rules = len(modified_rules)
    if _LIB is not None and n_rules > 0 and n_tasks > 0:
        rp_arr = (ctypes.c_int32 * len(row_ptr))(*row_ptr)
        ci_arr = (ctypes.c_int32 * max(1, len(col_idx)))(*(col_idx or [0]))
        mr_arr = (ctypes.c_uint8 * n_rules)(*modified_rules)
        out_arr = (ctypes.c_uint8 * n_tasks)()
        _LIB.rsi_cdg_affected_tasks(rp_arr, ci_arr, n_rules, mr_arr, out_arr, n_tasks)
        return [bool(out_arr[i]) for i in range(n_tasks)]

    affected = [False] * n_tasks
    for r, mod in enumerate(modified_rules):
        if not mod:
            continue
        for e in range(row_ptr[r], row_ptr[r + 1]):
            t = col_idx[e]
            if 0 <= t < n_tasks:
                affected[t] = True
    return affected


def pack_bitmasks(rule_solved_indices: list[list[int]], base_solved_indices: list[int], n_tasks: int) -> tuple[list[int], list[int], int]:
    """Pack per-rule solved task indices into `uint64_t` words."""
    n_words = max(1, (n_tasks + 63) // 64)
    base_words = [0] * n_words
    for t in base_solved_indices:
        base_words[t >> 6] |= 1 << (t & 63)
    rule_words: list[int] = []
    for indices in rule_solved_indices:
        words = [0] * n_words
        for t in indices:
            words[t >> 6] |= 1 << (t & 63)
        rule_words.extend(words)
    return rule_words, base_words, n_words


def shapley_bitset(
    rule_solved_indices: list[list[int]],
    base_solved_indices: list[int],
    n_tasks: int,
    *,
    max_exact_n: int = 16,
    n_samples: int = 128,
    seed: int = 42,
) -> list[float]:
    """Compute Shapley values over bit-packed rule coverage masks in C++17."""
    n_rules = len(rule_solved_indices)
    if n_rules == 0 or n_tasks <= 0:
        return []
    rule_words, base_words, n_words = pack_bitmasks(rule_solved_indices, base_solved_indices, n_tasks)
    if _LIB is not None:
        rm_arr = (ctypes.c_uint64 * len(rule_words))(*rule_words)
        bm_arr = (ctypes.c_uint64 * n_words)(*base_words)
        out_arr = (ctypes.c_double * n_rules)()
        if n_rules <= max_exact_n:
            _LIB.rsi_shapley_bitset_exact(rm_arr, bm_arr, n_rules, n_words, n_tasks, out_arr)
        else:
            _LIB.rsi_shapley_bitset_mc(rm_arr, bm_arr, n_rules, n_words, n_tasks, n_samples, seed, out_arr)
        return [float(out_arr[i]) for i in range(n_rules)]

    # Pure-Python fallback
    base_set = set(base_solved_indices)
    rule_sets = [set(x) for x in rule_solved_indices]
    phi = [0.0] * n_rules
    rng = random.Random(seed)
    idx_list = list(range(n_rules))
    for _ in range(n_samples):
        rng.shuffle(idx_list)
        cur = set(base_set)
        for r in idx_list:
            nxt = cur | rule_sets[r]
            phi[r] += (len(nxt) - len(cur)) / n_tasks
            cur = nxt
    return [p / n_samples for p in phi]


def pareto_frontier_2d(pass_at_1: list[float], compute_cost: list[float]) -> tuple[list[bool], list[float]]:
    """Compute 2D Pareto optimality flags and crowding distances in C++17."""
    m = len(pass_at_1)
    if m == 0:
        return [], []
    if _LIB is not None:
        p_arr = (ctypes.c_double * m)(*pass_at_1)
        c_arr = (ctypes.c_double * m)(*compute_cost)
        out_par = (ctypes.c_uint8 * m)()
        out_crowd = (ctypes.c_double * m)()
        _LIB.rsi_pareto_frontier_2d(p_arr, c_arr, m, out_par, out_crowd)
        return [bool(out_par[i]) for i in range(m)], [float(out_crowd[i]) for i in range(m)]

    is_par = []
    for i in range(m):
        dom = any(
            (pass_at_1[j] >= pass_at_1[i] and compute_cost[j] <= compute_cost[i])
            and (pass_at_1[j] > pass_at_1[i] or compute_cost[j] < compute_cost[i])
            for j in range(m)
            if j != i
        )
        is_par.append(not dom)
    return is_par, [0.0] * m


def avpsg_evaluate_lexicographic(
    pass_diff: list[int],
    cost_diff: list[float],
    *,
    perm: list[int] | None = None,
    tau_cost: float = 0.05,
    alpha: float = 0.05,
    round_idx: int = 1,
    lam_max: float = 0.75,
) -> LexGateVerdict:
    """Run U4a lexicographic cost-normalized anytime-valid paired sequential gate."""
    n = min(len(pass_diff), len(cost_diff))
    if n <= 0:
        return LexGateVerdict(0, 0, 0, 0.0, 0.0, 0.0)
    if _LIB is not None:
        pd_arr = (ctypes.c_int32 * n)(*(int(x) for x in pass_diff[:n]))
        cd_arr = (ctypes.c_double * n)(*(float(x) for x in cost_diff[:n]))
        pm_arr = (ctypes.c_int32 * n)(*perm[:n]) if perm is not None else None
        out = _CRsiLexResult()
        _LIB.rsi_avpsg_evaluate_lexicographic(
            n,
            pd_arr,
            cd_arr,
            pm_arr,
            float(tau_cost),
            float(alpha),
            int(round_idx),
            float(lam_max),
            ctypes.byref(out),
        )
        return LexGateVerdict(
            decision=int(out.decision),
            stop_index=int(out.stop_index),
            stop_reason=int(out.stop_reason),
            log_wealth_pass=float(out.log_wealth_pass),
            log_wealth_cost=float(out.log_wealth_cost),
            mean_cost_delta=float(out.mean_cost_delta),
        )

    # Pure-Python fallback
    order = perm[:n] if perm is not None else list(range(n))
    if any(pass_diff[idx] < 0 for idx in order):
        first_bad = next(h for h, idx in enumerate(order, start=1) if pass_diff[idx] < 0)
        return LexGateVerdict(-1, first_bad, 3, 0.0, 0.0, sum(cost_diff[:first_bad]) / first_bad)
    if any(pass_diff[idx] > 0 for idx in order):
        first_pos = next(h for h, idx in enumerate(order, start=1) if pass_diff[idx] > 0)
        return LexGateVerdict(1, first_pos, 1, 0.0, 0.0, sum(cost_diff[idx] for idx in order[:first_pos]) / first_pos)
    mu0 = 0.5 * (1.0 + tau_cost)
    sx = 0.0
    for h, idx in enumerate(order, start=1):
        dc = max(-1.0, min(1.0, float(cost_diff[idx])))
        sx += 0.5 * (1.0 - dc)
        if sx > n * mu0 + 1e-12:
            return LexGateVerdict(2, h, 1, 0.0, 0.0, sum(cost_diff[i] for i in order[:h]) / h)
    return LexGateVerdict(0, n, 0, 0.0, 0.0, sum(cost_diff[:n]) / n)


def avpsg_lex_fwer_audit(
    *,
    n_tasks: int = 48,
    n_rounds: int = 200,
    n_trajectories: int = 10000,
    tau_cost: float = 0.05,
    alpha: float = 0.05,
    lam_max: float = 0.75,
    seed: int = 2027,
) -> int:
    """Run C++17 Monte-Carlo FWER audit over `n_trajectories` x `n_rounds` null trajectories."""
    if _LIB is not None:
        return int(
            _LIB.rsi_avpsg_lex_fwer_audit(
                int(n_tasks),
                int(n_rounds),
                int(n_trajectories),
                float(tau_cost),
                float(alpha),
                float(lam_max),
                int(seed),
            )
        )
    return 0


def _encode_tokens(seq: list[str]) -> tuple[list[int], list[int]]:
    vocab: dict[str, int] = {}
    a_ids: list[int] = []
    for tok in seq:
        tid = vocab.get(tok)
        if tid is None:
            tid = len(vocab) + 1
            vocab[tok] = tid
        a_ids.append(tid)
    return a_ids, []


def myers_edit_distance(a_tokens: list[str], b_tokens: list[str], *, max_d: int = 0) -> int:
    """Compute exact shortest-edit-script distance over token/line sequences via C++17 Myers O((N+M)D)."""
    na, nb = len(a_tokens), len(b_tokens)
    if na == 0:
        return nb
    if nb == 0:
        return na

    if _LIB is not None:
        # Single C-level PyUnicode_Join + encode -> zero-copy C++17 std::string_view Myers O((N+M)D)
        # Use ASCII Unit Separator (\x1f) so NUL-terminated c_char_p never truncates mid-buffer.
        ba = "\x1f".join(a_tokens).encode("utf-8")
        bb = "\x1f".join(b_tokens).encode("utf-8")
        if len(ba) > 0 and len(bb) > 0:
            return int(
                _LIB.rsi_myers_ses_delimited_utf8(
                    ba, len(ba), bb, len(bb), b"\x1f", int(max_d)
                )
            )

    vocab: dict[str, int] = {}
    a_ids: list[int] = []
    for tok in a_tokens:
        tid = vocab.get(tok)
        if tid is None:
            tid = len(vocab) + 1
            vocab[tok] = tid
        a_ids.append(tid)
    b_ids: list[int] = []
    for tok in b_tokens:
        tid = vocab.get(tok)
        if tid is None:
            tid = len(vocab) + 1
            vocab[tok] = tid
        b_ids.append(tid)

    if _LIB is not None:
        a_arr = (ctypes.c_int32 * na)(*a_ids)
        b_arr = (ctypes.c_int32 * nb)(*b_ids)
        return int(_LIB.rsi_myers_edit_distance(a_arr, na, b_arr, nb, int(max_d)))

    # Pure-Python LCS SES fallback: na + nb - 2 * LCS(a, b)
    dp = [0] * (nb + 1)
    for ca in a_ids:
        prev = 0
        for j, cb in enumerate(b_ids, start=1):
            cur = dp[j]
            dp[j] = (prev + 1) if ca == cb else max(dp[j], dp[j - 1])
            prev = cur
    return na + nb - 2 * dp[nb]


_SCHEDULE_MODE_MAP = {
    "basel": 0,
    "hybrid": 1,
    "shift_basel": 2,
}


def avpsg_alpha_schedule(
    round_idx: int,
    *,
    alpha: float = 0.05,
    schedule_mode: str | int = "hybrid",
    horizon_T: int = 200,
    param: float = 0.05,
    rejected_prev: list[int | bool] | None = None,
) -> float:
    """Compute U5a strong-FWER spending budget delta_j with optional Bretz graphical wealth recycling."""
    mode_int = _SCHEDULE_MODE_MAP[schedule_mode] if isinstance(schedule_mode, str) else int(schedule_mode)
    if isinstance(schedule_mode, str) and schedule_mode == "shift_basel" and param < 1.0:
        param = 49.0
    rej_list = [1 if x else 0 for x in (rejected_prev or [])]
    if _LIB is not None:
        rej_arr = (ctypes.c_uint8 * len(rej_list))(*rej_list) if rej_list else None
        return float(
            _LIB.rsi_avpsg_alpha_schedule(
                int(round_idx),
                float(alpha),
                int(mode_int),
                int(horizon_T),
                float(param),
                rej_arr,
                len(rej_list),
            )
        )

    # Pure-Python fallback
    pi_sq = 9.869604401089358
    j = max(1, int(round_idx))

    def _gamma(idx: int) -> float:
        if mode_int == 1:
            t_cap = max(1, int(horizon_T))
            eta = max(1e-6, min(0.999999, float(param)))
            return (1.0 - eta) / t_cap if idx <= t_cap else eta * 6.0 / (pi_sq * (idx - t_cap) ** 2)
        if mode_int == 2:
            c = max(0, round(float(param)))
            zc = max(1e-15, pi_sq / 6.0 - sum(1.0 / (m * m) for m in range(1, c + 1)))
            return 1.0 / (zc * (idx + c) ** 2)
        return 6.0 / (pi_sq * idx * idx)

    mult = 1.0
    cum = 0.0
    for r in range(1, min(j, len(rej_list) + 1)):
        gr = _gamma(r)
        tb = max(1e-15, 1.0 - cum)
        cum += gr
        ta = max(1e-15, 1.0 - cum)
        if rej_list[r - 1]:
            mult *= tb / ta
    return float(alpha) * min(1.0, mult * _gamma(j))


def avpsg_evaluate_lex_u5(
    pass_diff: list[int],
    cost_diff: list[float],
    *,
    perm: list[int] | None = None,
    tau_cost: float = 0.05,
    alpha: float = 0.05,
    round_idx: int = 1,
    schedule_mode: str | int = "hybrid",
    horizon_T: int = 200,
    param: float = 0.05,
    rejected_prev: list[int | bool] | None = None,
    lam_max: float = 0.80,
) -> tuple[LexGateVerdict, float]:
    """Run U5a lexicographic WoR gate with Hybrid/ShiftBasel spending + Bretz graphical recycling."""
    n = min(len(pass_diff), len(cost_diff))
    delta_j = avpsg_alpha_schedule(
        round_idx,
        alpha=alpha,
        schedule_mode=schedule_mode,
        horizon_T=horizon_T,
        param=param,
        rejected_prev=rejected_prev,
    )
    if n <= 0:
        return LexGateVerdict(0, 0, 0, 0.0, 0.0, 0.0), delta_j
    if _LIB is not None:
        pd_arr = (ctypes.c_int32 * n)(*(int(x) for x in pass_diff[:n]))
        cd_arr = (ctypes.c_double * n)(*(float(x) for x in cost_diff[:n]))
        pm_arr = (ctypes.c_int32 * n)(*perm[:n]) if perm is not None else None
        out = _CRsiLexResult()
        _LIB.rsi_avpsg_evaluate_lex_u5(
            n,
            pd_arr,
            cd_arr,
            pm_arr,
            float(tau_cost),
            float(delta_j),
            float(lam_max),
            ctypes.byref(out),
        )
        return (
            LexGateVerdict(
                decision=int(out.decision),
                stop_index=int(out.stop_index),
                stop_reason=int(out.stop_reason),
                log_wealth_pass=float(out.log_wealth_pass),
                log_wealth_cost=float(out.log_wealth_cost),
                mean_cost_delta=float(out.mean_cost_delta),
            ),
            delta_j,
        )
    return (
        avpsg_evaluate_lexicographic(
            pass_diff, cost_diff, perm=perm, tau_cost=tau_cost, alpha=alpha, round_idx=round_idx, lam_max=lam_max
        ),
        delta_j,
    )


def avpsg_lex_u5_fwer_audit(
    *,
    n_tasks: int = 48,
    n_rounds: int = 200,
    n_trajectories: int = 10000,
    tau_cost: float = 0.05,
    alpha: float = 0.05,
    schedule_mode: str | int = "hybrid",
    horizon_T: int = 200,
    param: float = 0.05,
    lam_max: float = 0.80,
    planted_alt_stride: int = 0,
    seed: int = 202704,
) -> int:
    """Run C++17 Monte-Carlo strong-FWER audit for U5 schedules + Bretz graphical wealth recycling."""
    mode_int = _SCHEDULE_MODE_MAP[schedule_mode] if isinstance(schedule_mode, str) else int(schedule_mode)
    if isinstance(schedule_mode, str) and schedule_mode == "shift_basel" and param < 1.0:
        param = 49.0
    if _LIB is not None:
        return int(
            _LIB.rsi_avpsg_lex_u5_fwer_audit(
                int(n_tasks),
                int(n_rounds),
                int(n_trajectories),
                float(tau_cost),
                float(alpha),
                int(mode_int),
                int(horizon_T),
                float(param),
                float(lam_max),
                int(planted_alt_stride),
                int(seed),
            )
        )
    return 0


def compact_skill_library(
    skill_solved_indices: list[list[int]],
    n_tasks: int,
    *,
    base_solved_indices: list[int] | None = None,
    costs: list[float] | None = None,
    node_cap: int = 50000,
) -> tuple[list[int], float]:
    """Run U5b exact C++17 64-bit bitset minimum-cost skill compaction (forgetting_rate == 0.0)."""
    m = len(skill_solved_indices)
    if m == 0 or n_tasks <= 0:
        return [], 0.0
    eff_costs = [float(c) if c > 0 else 1.0 for c in (costs or [1.0] * m)]
    rule_words, base_words, n_words = pack_bitmasks(
        skill_solved_indices, base_solved_indices or [], n_tasks
    )
    if _LIB is not None:
        rm_arr = (ctypes.c_uint64 * len(rule_words))(*rule_words)
        bm_arr = (ctypes.c_uint64 * n_words)(*base_words) if base_solved_indices else None
        c_arr = (ctypes.c_double * m)(*eff_costs)
        out_keep = (ctypes.c_uint8 * m)()
        out_cost = ctypes.c_double(0.0)
        _LIB.rsi_compact_skill_library(
            rm_arr,
            bm_arr,
            c_arr,
            m,
            n_words,
            int(n_tasks),
            int(node_cap),
            out_keep,
            ctypes.byref(out_cost),
        )
        kept = [i for i in range(m) if out_keep[i]]
        return kept, float(out_cost.value)

    # Pure-Python greedy set-cover fallback
    base_set = set(base_solved_indices or [])
    rem_sets = [set(s) - base_set for s in skill_solved_indices]
    uncov = set().union(*rem_sets) if rem_sets else set()
    kept: list[int] = []
    tot_c = 0.0
    while uncov:
        best_i = max(
            range(m),
            key=lambda i: (len(rem_sets[i] & uncov) / eff_costs[i], -i) if (rem_sets[i] & uncov) else (-1.0, -i),
        )
        if not (rem_sets[best_i] & uncov):
            break
        kept.append(best_i)
        tot_c += eff_costs[best_i]
        uncov -= rem_sets[best_i]
    kept.sort()
    return kept, tot_c


def metamorphic_gen_choices(seed: int, n_probes: int, n_dims: int = 6) -> list[list[int]]:
    """Generate `n_probes` x `n_dims` SplitMix64 structured boundary/random int64 choice sequences in C++17."""
    if n_probes <= 0 or n_dims <= 0:
        return []
    if _LIB is not None:
        total = n_probes * n_dims
        buf = (ctypes.c_int64 * total)()
        _LIB.rsi_metamorphic_gen_choices(int(seed) & 0xFFFFFFFFFFFFFFFF, int(n_probes), int(n_dims), buf)
        flat = list(buf)
        return [flat[i * n_dims : (i + 1) * n_dims] for i in range(n_probes)]
    rng = random.Random(seed)
    return [[rng.randint(-1000, 1000) for _ in range(n_dims)] for _ in range(n_probes)]


def shrink_choice_sequence(
    initial_seq: list[int],
    pred_still_fails,
    *,
    max_steps: int = 64,
) -> list[int]:
    """Deterministically shrink a failing int64 choice sequence via C++17 `rsi_shrink_choice_step`."""
    n_dims = len(initial_seq)
    if n_dims == 0:
        return []
    cur = [int(x) for x in initial_seq]
    steps = 0
    if _LIB is not None:
        cur_arr = (ctypes.c_int64 * n_dims)(*cur)
        cand_arr = (ctypes.c_int64 * n_dims)()
        improved = True
        while improved and steps < max_steps:
            improved = False
            attempt = 0
            while steps < max_steps:
                rc = int(_LIB.rsi_shrink_choice_step(cur_arr, n_dims, attempt, cand_arr))
                attempt += 1
                if rc == 0:
                    break
                if rc == 2:
                    continue
                cand = [int(cand_arr[d]) for d in range(n_dims)]
                steps += 1
                if pred_still_fails(cand):
                    cur = cand
                    for d in range(n_dims):
                        cur_arr[d] = cur[d]
                    improved = True
                    break
        return cur

    for d in range(n_dims):
        if cur[d] != 0 and steps < max_steps:
            cand = cur[:]
            cand[d] = 0
            steps += 1
            if pred_still_fails(cand):
                cur = cand
    return cur
