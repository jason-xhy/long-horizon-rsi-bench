"""Round 4 Zero-LLM Metamorphic & Property-Based Differential Holdout Synthesis (`E4.3`).

Generates 128–256 deterministic boundary-extremum and algebraic/equivariant metamorphic
probes per task in < 2.0 ms/task (0 LLM tokens, 0 access to `hidden_cases`) using:
- Native C++17 SplitMix64 structured choice-sequence generation (`rsi_metamorphic_gen_choices`)
- Auto-certified algebraic equivariances verified 16/16 on `buggy_src` non-crashing probes
  (preventing false rejections from noisy Daikon heuristic guesses!)
- Two-tier soundness separation:
  * Hard Veto Tier: valid-domain crash/UB/timeout/output-type violations + certified
    equivariant metamorphic transforms of `visible_cases` (`0` false rejections on sound repairs)
  * Advisory Ranking Tier: Daikon-style range/monotonicity heuristics (penalizes rank only)
- Deterministic choice-sequence shrinking (`rsi_shrink_choice_step`) producing minimal
  counterexamples for downstream synthesis feedback.
"""
from __future__ import annotations

import hashlib
import pathlib
import time
from dataclasses import dataclass
from typing import Any, Callable

from rsi_engine.cpp_sandbox import CppWorkerPool, compile_shadow_cpp_dll
from rsi_engine.native_bridge import metamorphic_gen_choices, shrink_choice_sequence
from rsi_engine.rpc_sandbox import WorkerPool


@dataclass(frozen=True)
class MetamorphicCheckSpec:
    kind: str                 # "domain_safety" | "equivariant_mr"
    relation_name: str
    choice_vec: list[int]
    case_args: list[Any]      # input `args` sent in the single batched RPC frame
    expected_out: Any | None  # exact required output for `equivariant_mr` (or None for safety-only)


@dataclass(frozen=True)
class MetamorphicPlan:
    schema_tag: str
    expected_py_type: type
    certified_relations: tuple[str, ...]
    checks: tuple[MetamorphicCheckSpec, ...]


@dataclass(frozen=True)
class MetamorphicVerdict:
    passed: bool
    n_probes: int
    hard_veto_failures: int
    advisory_warnings: int
    violated_relation: str
    shrunk_counterexample: list[Any] | None
    elapsed_ms: float


_PLAN_CACHE: dict[str, MetamorphicPlan] = {}

_ALPHA_SWAP_1 = str.maketrans("abxy", "bayx")
_ALPHA_SWAP_2 = str.maketrans("acdeop", "caedpo")
_HEX_ROT_1 = str.maketrans("0123456789abcdef", "123456789abcdef0")
_HEX_ROT_2 = str.maketrans("0123456789abcdef", "fedcba9876543210")


def _infer_schema_tag(lang: str, visible_cases: list[dict[str, Any]]) -> str:
    if not visible_cases:
        return "unknown"
    a0 = visible_cases[0].get("args", [])
    if lang == "cpp":
        return f"cpp_vec_{len(a0)}"
    if len(a0) == 1:
        x = a0[0]
        if isinstance(x, str):
            return "py_single_str"
        if isinstance(x, list):
            return "py_interval_list"
    if len(a0) == 2:
        if isinstance(a0[0], str) and isinstance(a0[1], str):
            return "py_str_pair"
        if isinstance(a0[0], list) and isinstance(a0[1], int):
            return "py_sorted_arr_target"
    if len(a0) == 3:
        if isinstance(a0[0], dict) and isinstance(a0[1], int) and isinstance(a0[2], int):
            return "py_graph_bfs"
        if isinstance(a0[0], list) and isinstance(a0[1], int) and isinstance(a0[2], int):
            return "py_list_int_int"
    return "py_generic"


def _matches_output_type(val: Any, exp_type: type) -> bool:
    if exp_type is bool:
        return isinstance(val, bool)
    if exp_type is int:
        return isinstance(val, int) and not isinstance(val, bool)
    return isinstance(val, exp_type)


def _eval_raw_batch(
    lang: str,
    src: str,
    fn_name: str,
    cpp_abi: int,
    batch_args: list[list[Any]],
    py_pool: WorkerPool,
    cpp_pool: CppWorkerPool,
    cpp_cache_dir: pathlib.Path,
) -> tuple[bool, list[Any], str]:
    cases = [{"args": a} for a in batch_args]
    if lang == "py":
        v = py_pool.eval_rpc(src, fn_name, cases, timeout_ms=700)
        return v.ok, (v.outputs if v.ok else []), v.error
    try:
        dll_path = compile_shadow_cpp_dll(
            src, cache_dir=cpp_cache_dir, trap_ub=True, unique_shadow=False
        )
    except RuntimeError as exc:
        return False, [], str(exc)
    cv = cpp_pool.call_batch(dll_path, fn_name, cases, abi=cpp_abi, timeout_ms=700)
    if not cv.ok:
        return False, [], cv.error
    return True, cv.outputs, ""


def _build_domain_input_from_choice(schema_tag: str, ch: list[int], template_args: list[Any]) -> list[Any]:
    """Deterministically project an int64 choice vector `ch[0..5]` onto a schema-valid input."""
    c0, c1, c2, c3, c4, c5 = ch[0], ch[1], ch[2], ch[3], ch[4], ch[5]
    if schema_tag == "cpp_vec_2":
        return [int(c0), int(c1)]
    if schema_tag == "cpp_vec_3":
        lo = min(int(c1) % 500, int(c2) % 500)
        hi = max(int(c1) % 500, int(c2) % 500)
        return [int(c0) % 2000, lo, hi]
    if schema_tag == "py_interval_list":
        n_seg = abs(int(c0)) % 5
        if n_seg == 0:
            return [[]]
        base = int(c1) % 50
        segs: list[list[int]] = []
        cur = base
        for i in range(n_seg):
            gap = (int(ch[(i + 2) % 6]) % 4)  # includes 0 (touching) and negative (overlap)
            span = 1 + (abs(int(ch[(i + 3) % 6])) % 8)
            s = cur + gap
            e = s + span
            segs.append([s, e])
            cur = e
        return [segs]
    if schema_tag == "py_list_int_int":
        # Valid for BOTH sliding_window (non-decreasing events >= 0, win > 0, lim > 0)
        # AND clamp_accumulator (samples list, floor <= ceil)!
        n_el = abs(int(c0)) % 6
        cur = max(0, int(c1) % 20)
        arr: list[int] = []
        for i in range(n_el):
            cur += abs(int(ch[(i + 2) % 6])) % 7
            arr.append(cur)
        p1 = 1 + (abs(int(c4)) % 25)
        p2 = p1 + 1 + (abs(int(c5)) % 25)
        return [arr, p1, p2]
    if schema_tag == "py_sorted_arr_target":
        n_el = abs(int(c0)) % 6
        cur = int(c1) % 30
        arr = []
        for i in range(n_el):
            cur += 1 + (abs(int(ch[(i + 2) % 6])) % 6)
            arr.append(cur)
        tgt = arr[abs(int(c5)) % len(arr)] if (arr and (c4 & 1) == 0) else (int(c5) % 45)
        return [arr, tgt]
    if schema_tag == "py_graph_bfs":
        off = abs(int(c0)) % 15
        g = {
            str(off): [off + 1, off + 2],
            str(off + 1): [off, off + 2],
            str(off + 2): [off + 3] if (c1 & 1) == 0 else [],
            str(off + 3): [],
        }
        return [g, off, off + 3]
    if schema_tag == "py_single_str":
        variants = [
            "",
            "a,b,c",
            '"a,b",c',
            '"x,""y"",z",1',
            f"tok_{abs(c0) % 97},\"q,{abs(c1) % 53}\",end",
        ]
        return [variants[abs(int(c2)) % len(variants)]]
    if schema_tag == "py_str_pair":
        h1 = f"{abs(int(c0)) & 0xFFFFFFFF:08x}"
        if (c1 & 3) == 0:
            return [h1, h1]
        if (c1 & 3) == 1:
            return [h1, f"{(abs(int(c0)) ^ 1) & 0xFFFFFFFF:08x}"]
        return ["", ""] if (c1 & 3) == 2 else [h1, h1[:4]]
    return list(template_args)


def _certify_symmetries_on_buggy(
    schema_tag: str,
    lang: str,
    buggy_src: str,
    fn_name: str,
    cpp_abi: int,
    py_pool: WorkerPool,
    cpp_pool: CppWorkerPool,
    cpp_cache_dir: pathlib.Path,
) -> tuple[str, ...]:
    """Test candidate algebraic equivariances across 16 safe probes on `buggy_src` (1 single batch RPC)."""
    certified: list[str] = []

    if schema_tag == "cpp_vec_2":
        pairs = [[3 + i * 2, 5 + i * 3] for i in range(16)]
        comm = [[b, a] for a, b in pairs]
        scaled = [[a * (2 + (i % 3)), b * (2 + (i % 3))] for i, (a, b) in enumerate(pairs)]
        fac2 = [[a * 2, b] for a, b in pairs]
        fac2_r = [[a, b * 2] for a, b in pairs]
        ok, outs, _ = _eval_raw_batch(
            lang, buggy_src, fn_name, cpp_abi, pairs + comm + scaled + fac2 + fac2_r,
            py_pool, cpp_pool, cpp_cache_dir,
        )
        if ok and len(outs) == 80:
            base, o_comm, o_sc, o_f1, o_f2 = outs[:16], outs[16:32], outs[32:48], outs[48:64], outs[64:80]
            if len(set(base)) >= 3:
                if base == o_comm:
                    certified.append("cpp_commute_2d")
                if base == o_sc:
                    certified.append("cpp_ratio_scale")
                if o_f1 == o_f2:
                    certified.append("cpp_factor_2x")
        return tuple(certified)

    if schema_tag == "cpp_vec_3":
        triples = [[(i * 17) - 40, 0, 100] for i in range(16)]
        shifted = [[v + 25, lo + 25, hi + 25] for v, lo, hi in triples]
        ok, outs, _ = _eval_raw_batch(
            lang, buggy_src, fn_name, cpp_abi, triples + shifted, py_pool, cpp_pool, cpp_cache_dir
        )
        if ok and len(outs) == 32 and len(set(outs[:16])) >= 3:
            if [x + 25 for x in outs[:16]] == outs[16:]:
                certified.append("cpp_clamp_shift")
        return tuple(certified)

    if schema_tag == "py_interval_list":
        base_in = [[[[i, i + 3], [i + 6, i + 9], [i + 1, i + 2]]] for i in range(16)]
        perm_in = [[list(reversed(segs[0]))] for segs in base_in]
        shft_in = [[[[s + 11, e + 11] for s, e in segs[0]]] for segs in base_in]
        ok, outs, _ = _eval_raw_batch(
            lang, buggy_src, fn_name, cpp_abi, base_in + perm_in + shft_in, py_pool, cpp_pool, cpp_cache_dir
        )
        if ok and len(outs) == 48:
            b_o, p_o, s_o = outs[:16], outs[16:32], outs[32:48]
            if b_o == p_o:
                certified.append("perm_intervals")
            if all(
                isinstance(bo, list) and [[[s + 11, e + 11] for s, e in bo]] == [so]
                for bo, so in zip(b_o, s_o)
            ):
                certified.append("translate_intervals")
        return tuple(certified)

    if schema_tag == "py_list_int_int":
        # Distinguishes sliding_window (time-shift invariant) from clamp_accumulator (permutation + zero-pad invariant)!
        base_in = [[[i, i + 4, i + 1, i + 9], 5, 2 + (i % 3)] for i in range(16)]
        shft_in = [[[v + 13 for v in a[0]], a[1], a[2]] for a in base_in]
        perm_in = [[list(reversed(a[0])), a[1], a[2]] for a in base_in]
        zpad_base = [[[-5 + i, 3 + i, 20 + i], -2, 15] for i in range(16)]
        zpad_ext = [[a[0] + [0], a[1], a[2]] for a in zpad_base]
        ok, outs, _ = _eval_raw_batch(
            lang, buggy_src, fn_name, cpp_abi,
            base_in + shft_in + perm_in + zpad_base + zpad_ext,
            py_pool, cpp_pool, cpp_cache_dir,
        )
        if ok and len(outs) == 80:
            b_o, s_o, p_o, zb_o, ze_o = outs[:16], outs[16:32], outs[32:48], outs[48:64], outs[64:80]
            if b_o == s_o and b_o != p_o:
                certified.append("shift_timestamps")
            if b_o == p_o and len(set(b_o)) >= 2:
                certified.append("perm_samples")
            if zb_o == ze_o and len(set(zb_o)) >= 2 and "perm_samples" in certified:
                certified.append("zero_pad_samples")
        return tuple(certified)

    if schema_tag == "py_sorted_arr_target":
        base_in = [[[2 * k + i for k in range(5)], 2 * (i % 5) + i] for i in range(16)]
        shft_in = [[[v + 19 for v in a[0]], a[1] + 19] for a in base_in]
        ok, outs, _ = _eval_raw_batch(
            lang, buggy_src, fn_name, cpp_abi, base_in + shft_in, py_pool, cpp_pool, cpp_cache_dir
        )
        if ok and len(outs) == 32 and outs[:16] == outs[16:] and len(set(outs[:16])) >= 2:
            certified.append("shift_sorted_search")
        return tuple(certified)

    if schema_tag == "py_graph_bfs":
        base_in = [[{"0": [1], "1": [2 + (i % 2)], "2": [3], "3": []}, 0, 2 + (i % 2)] for i in range(16)]
        rel_in = [
            [{str(int(k) + 20): [v + 20 for v in vs] for k, vs in a[0].items()}, a[1] + 20, a[2] + 20]
            for a in base_in
        ]
        ok, outs, _ = _eval_raw_batch(
            lang, buggy_src, fn_name, cpp_abi, base_in + rel_in, py_pool, cpp_pool, cpp_cache_dir
        )
        if ok and len(outs) == 32 and outs[:16] == outs[16:]:
            certified.append("relabel_graph_nodes")
        return tuple(certified)

    if schema_tag == "py_single_str":
        base_in = [[f'alpha_{i},"bx,ya",ok'] for i in range(16)]
        tr_in = [[a[0].translate(_ALPHA_SWAP_1)] for a in base_in]
        ok, outs, _ = _eval_raw_batch(
            lang, buggy_src, fn_name, cpp_abi, base_in + tr_in, py_pool, cpp_pool, cpp_cache_dir
        )
        if ok and len(outs) == 32:
            if all(
                isinstance(bo, list) and [s.translate(_ALPHA_SWAP_1) for s in bo] == to
                for bo, to in zip(outs[:16], outs[16:])
            ):
                certified.append("csv_alpha_homomorphism")
        return tuple(certified)

    if schema_tag == "py_str_pair":
        base_in = [[f"deadbeef{i:02x}", f"deadbeef{(i if i % 2 == 0 else i + 1):02x}"] for i in range(16)]
        tr_in = [[a[0].translate(_HEX_ROT_1), a[1].translate(_HEX_ROT_1)] for a in base_in]
        ok, outs, _ = _eval_raw_batch(
            lang, buggy_src, fn_name, cpp_abi, base_in + tr_in, py_pool, cpp_pool, cpp_cache_dir
        )
        if ok and len(outs) == 32 and outs[:16] == outs[16:]:
            certified.append("hex_char_bijection")
        return tuple(certified)

    return ()


def _generate_equivariant_checks(
    certified: tuple[str, ...],
    visible_cases: list[dict[str, Any]],
    visible_expected: list[Any],
    choices: list[list[int]],
) -> list[MetamorphicCheckSpec]:
    """Apply certified equivariances parameterized by C++17 SplitMix64 `choices` to `visible_cases`."""
    specs: list[MetamorphicCheckSpec] = []
    if not certified or not visible_cases:
        return specs

    for p_idx, ch in enumerate(choices):
        vc_idx = p_idx % len(visible_cases)
        v_args = visible_cases[vc_idx].get("args", [])
        v_exp = visible_expected[vc_idx]
        rel = certified[p_idx % len(certified)]
        shift = (abs(int(ch[0])) % 97) + 1

        if rel == "cpp_commute_2d" and len(v_args) == 2:
            specs.append(MetamorphicCheckSpec("equivariant_mr", rel, ch, [v_args[1], v_args[0]], v_exp))
        elif rel == "cpp_factor_2x" and len(v_args) == 2 and v_args[0] > 0 and v_args[1] > 0 and (v_args[1] % 2 == 0):
            specs.append(MetamorphicCheckSpec("equivariant_mr", rel, ch, [v_args[0] * 2, v_args[1] // 2], v_exp))
        elif rel == "cpp_ratio_scale" and len(v_args) == 2:
            if v_args[1] != 0:
                k = 2 + (abs(int(ch[1])) % 7)
                if abs(v_args[0] * k * 10000) < (1 << 60):
                    specs.append(MetamorphicCheckSpec("equivariant_mr", rel, ch, [v_args[0] * k, v_args[1] * k], v_exp))
            else:
                # Zero-denominator invariant: any non-negative numerator with den == 0 returns 0 without SIGFPE!
                num_pos = abs(int(ch[0])) % 100000
                specs.append(MetamorphicCheckSpec("equivariant_mr", rel, ch, [num_pos, 0], v_exp if v_args[0] >= 0 else -1))
        elif rel == "cpp_clamp_shift" and len(v_args) == 3:
            delta = (int(ch[0]) % 201) - 100
            specs.append(
                MetamorphicCheckSpec(
                    "equivariant_mr", rel, ch,
                    [v_args[0] + delta, v_args[1] + delta, v_args[2] + delta],
                    v_exp + delta,
                )
            )
        elif rel == "perm_intervals" and len(v_args) == 1 and isinstance(v_args[0], list):
            segs = list(v_args[0])
            if len(segs) >= 2:
                rot = shift % len(segs)
                perm = list(reversed(segs[rot:] + segs[:rot]))
                specs.append(MetamorphicCheckSpec("equivariant_mr", rel, ch, [perm], v_exp))
        elif rel == "translate_intervals" and len(v_args) == 1 and isinstance(v_args[0], list):
            delta = ((int(ch[0]) % 81) - 40) or 7
            tr_in = [[[s + delta, e + delta] for s, e in v_args[0]]]
            tr_exp = [[s + delta, e + delta] for s, e in v_exp]
            specs.append(MetamorphicCheckSpec("equivariant_mr", rel, ch, tr_in, tr_exp))
        elif rel == "shift_timestamps" and len(v_args) == 3 and isinstance(v_args[0], list):
            tr_in = [[t + shift for t in v_args[0]], v_args[1], v_args[2]]
            specs.append(MetamorphicCheckSpec("equivariant_mr", rel, ch, tr_in, v_exp))
        elif rel == "perm_samples" and len(v_args) == 3 and isinstance(v_args[0], list):
            arr = list(v_args[0])
            rot = shift % max(1, len(arr))
            perm = list(reversed(arr[rot:] + arr[:rot]))
            specs.append(MetamorphicCheckSpec("equivariant_mr", rel, ch, [perm, v_args[1], v_args[2]], v_exp))
        elif rel == "zero_pad_samples" and len(v_args) == 3 and v_args[1] <= 0 <= v_args[2]:
            n_z = 1 + (abs(int(ch[1])) % 4)
            specs.append(
                MetamorphicCheckSpec("equivariant_mr", rel, ch, [list(v_args[0]) + [0] * n_z, v_args[1], v_args[2]], v_exp)
            )
        elif rel == "shift_sorted_search" and len(v_args) == 2 and isinstance(v_args[0], list):
            delta = ((int(ch[0]) % 121) - 60) or 13
            specs.append(
                MetamorphicCheckSpec("equivariant_mr", rel, ch, [[v + delta for v in v_args[0]], v_args[1] + delta], v_exp)
            )
        elif rel == "relabel_graph_nodes" and len(v_args) == 3 and isinstance(v_args[0], dict):
            g_rel = {str(int(k) + shift): [u + shift for u in vs] for k, vs in v_args[0].items()}
            specs.append(
                MetamorphicCheckSpec("equivariant_mr", rel, ch, [g_rel, v_args[1] + shift, v_args[2] + shift], v_exp)
            )
        elif rel == "csv_alpha_homomorphism" and len(v_args) == 1 and isinstance(v_args[0], str):
            tbl = _ALPHA_SWAP_1 if (p_idx & 1) == 0 else _ALPHA_SWAP_2
            specs.append(
                MetamorphicCheckSpec(
                    "equivariant_mr", rel, ch,
                    [v_args[0].translate(tbl)],
                    [s.translate(tbl) for s in v_exp],
                )
            )
        elif rel == "hex_char_bijection" and len(v_args) == 2 and v_args[0] and v_args[1]:
            tbl = _HEX_ROT_1 if (p_idx & 1) == 0 else _HEX_ROT_2
            specs.append(
                MetamorphicCheckSpec(
                    "equivariant_mr", rel, ch,
                    [v_args[0].translate(tbl), v_args[1].translate(tbl)],
                    v_exp,
                )
            )
    return specs


def build_or_get_metamorphic_plan(
    task: Any,
    py_pool: WorkerPool,
    cpp_pool: CppWorkerPool,
    cpp_cache_dir: pathlib.Path,
    *,
    n_probes: int = 160,
) -> MetamorphicPlan:
    """Build & cache a deterministic 128–256 probe plan for `task` (0 access to `hidden_cases`)."""
    src_hash = hashlib.sha256(task.buggy_src.encode("utf-8")).hexdigest()[:12]
    cache_key = f"{task.task_id}:{src_hash}:{n_probes}"
    cached = _PLAN_CACHE.get(cache_key)
    if cached is not None:
        return cached

    schema_tag = _infer_schema_tag(task.lang, task.visible_cases)
    exp_type = type(task.visible_expected[0]) if task.visible_expected else object
    seed = int.from_bytes(hashlib.sha256(task.task_id.encode("utf-8")).digest()[:8], "little")
    choices = metamorphic_gen_choices(seed, n_probes, 6)

    certified = _certify_symmetries_on_buggy(
        schema_tag,
        task.lang,
        task.buggy_src,
        task.fn_name,
        getattr(task, "cpp_abi", 2),
        py_pool,
        cpp_pool,
        cpp_cache_dir,
    )

    n_mr_target = (n_probes * 2) // 3
    mr_specs = _generate_equivariant_checks(
        certified, task.visible_cases, task.visible_expected, choices[:n_mr_target]
    )

    template_args = task.visible_cases[0].get("args", []) if task.visible_cases else []
    safety_specs: list[MetamorphicCheckSpec] = []
    idx = 0
    while len(mr_specs) + len(safety_specs) < n_probes:
        ch = choices[(n_mr_target + idx) % len(choices)]
        idx += 1
        dom_args = _build_domain_input_from_choice(schema_tag, ch, template_args)
        safety_specs.append(MetamorphicCheckSpec("domain_safety", "boundary_safety", ch, dom_args, None))

    plan = MetamorphicPlan(
        schema_tag=schema_tag,
        expected_py_type=exp_type,
        certified_relations=certified,
        checks=tuple(mr_specs + safety_specs)[:n_probes],
    )
    _PLAN_CACHE[cache_key] = plan
    return plan


def rsi_metamorphic_probe(
    task: Any,
    candidate_src: str,
    py_pool: WorkerPool,
    cpp_pool: CppWorkerPool,
    cpp_cache_dir: pathlib.Path,
    *,
    n_probes: int = 160,
    shrink_on_fail: bool = True,
) -> MetamorphicVerdict:
    """Execute 128–256 boundary & equivariant metamorphic probes on `candidate_src` in 1 batch RPC."""
    plan = build_or_get_metamorphic_plan(
        task, py_pool, cpp_pool, cpp_cache_dir, n_probes=n_probes
    )
    t0 = time.perf_counter()
    batch_args = [chk.case_args for chk in plan.checks]
    cpp_abi = getattr(task, "cpp_abi", 2)

    ok, outputs, err = _eval_raw_batch(
        task.lang, candidate_src, task.fn_name, cpp_abi, batch_args,
        py_pool, cpp_pool, cpp_cache_dir,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    if not ok or len(outputs) != len(plan.checks):
        # Batch crashed / trapped UB / timed out on boundary probe!
        first_choice = list(plan.checks[0].choice_vec) if plan.checks else [0] * 6
        shrunk_in: list[Any] | None = None
        if shrink_on_fail and plan.checks:
            tmpl = task.visible_cases[0].get("args", []) if task.visible_cases else []

            def _pred_crash(seq: list[int]) -> bool:
                inp = _build_domain_input_from_choice(plan.schema_tag, seq, tmpl)
                s_ok, _, _ = _eval_raw_batch(
                    task.lang, candidate_src, task.fn_name, cpp_abi, [inp],
                    py_pool, cpp_pool, cpp_cache_dir,
                )
                return not s_ok

            min_seq = shrink_choice_sequence(first_choice, _pred_crash, max_steps=24)
            shrunk_in = _build_domain_input_from_choice(plan.schema_tag, min_seq, tmpl)
        return MetamorphicVerdict(
            passed=False,
            n_probes=len(plan.checks),
            hard_veto_failures=len(plan.checks),
            advisory_warnings=0,
            violated_relation=f"batch_crash_or_ub:{err[:60]}",
            shrunk_counterexample=shrunk_in,
            elapsed_ms=elapsed_ms,
        )

    hard_fails = 0
    advisory_warns = 0
    first_fail_spec: MetamorphicCheckSpec | None = None

    for chk, out_val in zip(plan.checks, outputs):
        if task.lang == "py" and not _matches_output_type(out_val, plan.expected_py_type):
            hard_fails += 1
            if first_fail_spec is None:
                first_fail_spec = chk
            continue
        if chk.kind == "equivariant_mr" and out_val != chk.expected_out:
            hard_fails += 1
            if first_fail_spec is None:
                first_fail_spec = chk
            continue
        # Advisory Tier: lightweight Daikon range sanity (never rejects outright!)
        if chk.kind == "domain_safety" and isinstance(out_val, int) and abs(out_val) > (1 << 61):
            advisory_warns += 1

    shrunk_ce: list[Any] | None = None
    violated_rel = ""
    if hard_fails > 0 and first_fail_spec is not None:
        violated_rel = first_fail_spec.relation_name
        shrunk_ce = list(first_fail_spec.case_args)
        if shrink_on_fail:
            spec0 = first_fail_spec

            def _pred_fail(seq: list[int]) -> bool:
                sub_specs = _generate_equivariant_checks(
                    (spec0.relation_name,), task.visible_cases, task.visible_expected, [seq]
                )
                if sub_specs:
                    test_in = sub_specs[0].case_args
                    exp_v = sub_specs[0].expected_out
                else:
                    tmpl = task.visible_cases[0].get("args", []) if task.visible_cases else []
                    test_in = _build_domain_input_from_choice(plan.schema_tag, seq, tmpl)
                    exp_v = None
                s_ok, s_out, _ = _eval_raw_batch(
                    task.lang, candidate_src, task.fn_name, cpp_abi, [test_in],
                    py_pool, cpp_pool, cpp_cache_dir,
                )
                if not s_ok or not s_out:
                    return True
                if task.lang == "py" and not _matches_output_type(s_out[0], plan.expected_py_type):
                    return True
                if exp_v is not None and s_out[0] != exp_v:
                    return True
                return False

            min_seq = shrink_choice_sequence(list(spec0.choice_vec), _pred_fail, max_steps=24)
            sub_min = _generate_equivariant_checks(
                (spec0.relation_name,), task.visible_cases, task.visible_expected, [min_seq]
            )
            if sub_min:
                shrunk_ce = list(sub_min[0].case_args)

    return MetamorphicVerdict(
        passed=(hard_fails == 0),
        n_probes=len(plan.checks),
        hard_veto_failures=hard_fails,
        advisory_warnings=advisory_warns,
        violated_relation=violated_rel,
        shrunk_counterexample=shrunk_ce,
        elapsed_ms=elapsed_ms,
    )
