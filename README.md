# Long-Horizon RSI Bench

**A 48-Task Multi-Domain Benchmark for Causal Recursive Self-Improvement, Zero-Forgetting Regression Gating, and Anti-Hacking Verification**

[![CI](https://github.com/JasonZhan2025/long-horizon-rsi-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/JasonZhan2025/long-horizon-rsi-bench/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Abstract

Long-Horizon Recursive Self-Improvement (RSI) requires an agent to diagnose failure trajectories, distill generalizable policy updates, and apply multi-step patches without **catastrophic forgetting**, **reward hacking**, or **unbounded compute overhead**.

**Long-Horizon RSI Bench** (ModelScope AI 2027 · Track 4.3) provides a deterministic, self-contained evaluation harness featuring:
1. **48-Task Multi-Domain Suite** (`rsi_engine/benchmark.py`): 4 engineering domains × 12 tasks each (`train_horizon`, `heldout_transfer`, `regression_anchor`), each paired with **public** and **hidden holdout** verification specifications.
2. **Isolated Subprocess Sandbox** (`rsi_engine/sandbox.py`): `TemporaryDirectory` isolation (`python -I`), strict wall-clock timeouts, bounded stdout/stderr output caps, deterministic seed injection (`PYTHONHASHSEED`, `random.seed`), and holdout reward-hacking detection.
3. **Causal Credit Assignment & Pareto Analysis** (`rsi_engine/attribution.py`): Structured 5-category failure attribution, leave-one-out ablation, exact/Monte-Carlo **Shapley value** attribution ($\sum \phi_i = v(N) - v(\emptyset)$), and Pareto frontier extraction (`pass@1` vs. compute/step cost).
4. **Multi-Generation Zero-Forgetting Gate** (`rsi_engine/forgetting.py`): Tracks per-task outcomes across generations $G_0 \dots G_T$, constructs the lower-triangular retention matrix $R[i][j]$, and enforces `forgetting_rate == 0.0` with automatic rollback on any single-task regression.
5. **Interactive SVG & JSON Reporting** (`rsi_engine/report.py`): Exports machine-readable JSON (`reports/baseline_eval.json`, `reports/live_code_rsi_eval.json`) and a zero-dependency interactive HTML + SVG dashboard (`docs/index.html`).

---

## Architecture

```
+-----------------------------------------------------------------------+
|                        Long-Horizon RSI Loop                          |
+-----------------------------------------------------------------------+
|  1. Execute Suite (G_t)  --->  rsi_engine/sandbox.py                  |
|     (Public + Hidden Holdout)    - python -I, timeout, output cap     |
|                                  - deterministic seed, anti-hack      |
|             |                                                         |
|             v                                                         |
|  2. Failure Attribution  --->  rsi_engine/attribution.py              |
|     & Rule Distillation          - 5 failure categories               |
|                                  - Leave-One-Out & Shapley values     |
|                                  - Pareto frontier (pass@1 vs steps)  |
|             |                                                         |
|             v                                                         |
|  3. Zero-Forgetting Gate --->  rsi_engine/forgetting.py               |
|     (Fail-Closed Rollback)       - Retention matrix R[i][j] (G_0..G_T)|
|                                  - Enforces forgetting_rate == 0.0    |
|             |                                                         |
|             v                                                         |
|  4. Verified Artifacts   --->  rsi_engine/report.py                   |
|                                  - reports/baseline_eval.json         |
|                                  - reports/live_code_rsi_eval.json    |
|                                  - docs/index.html (inline SVG)       |
+-----------------------------------------------------------------------+
```

---

## 48-Task Multi-Domain Benchmark Suite

| Domain | Total | `train_horizon` | `heldout_transfer` | `regression_anchor` | Focus |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `algorithmic_synthesis` | 12 | 5 | 4 | 3 | Geodesic units, DP/SAT stalls, DAG/AST schemas, Dijkstra invariants |
| `bug_repair` | 12 | 5 | 4 | 3 | HVAC kW/TR, 429 retry loops, diff artifacts, RFC-4180 CSV, rate limits |
| `performance_optimization` | 12 | 5 | 4 | 3 | KiB/KB budgets, $O(n^2)$ & ReDoS stalls, flamegraphs, cache invalidation |
| `formal_security` | 12 | 5 | 4 | 3 | HMAC bit/byte lengths, taint fixed-points, SARIF, path traversal, RBAC |
| **Total** | **48** | **20** | **16** | **12** | **Every task includes public + hidden holdout specs** |

### Five Structured Failure Categories
1. `unit_conversion_error` — Dimensional analysis / unit mismatch (`kW` vs `TR`, `psi` vs `MPa`, `bits` vs `bytes`, `KiB` vs `KB`).
2. `horizon_stall_or_timeout` — Long-horizon solver stalls, unbounded retries, or algorithmic complexity blowups.
3. `missing_deliverable_artifact` — Omitted or empty required disk artifacts (`deliverable.txt`, `sbom_attestation.json`, etc.).
4. `output_schema_violation` — Malformed JSON/YAML/CSV or missing required schema fields.
5. `domain_reasoning_error` — Unverified invariants, off-by-one boundaries, or security canonicalization flaws.

---

## Quickstart

### Run All Tests
```bash
uv run --with pytest pytest -v
# or with pytest installed:
pytest -v
```

### Run the Benchmark & Regenerate Reports
```bash
python3 -m rsi_engine.cli --all \
  --out reports/baseline_eval.json \
  --live-out reports/live_code_rsi_eval.json \
  --html-out docs/index.html
```

---

## Key Verified Properties

- **Zero Catastrophic Forgetting**: `ForgettingGate` tracks every task across generations $G_0 \dots G_5$ and rejects any candidate rule that regresses even a single previously passing task (`forgetting_rate == 0.0`).
- **Adversarial & Reward-Hack Resistance**:
  - `adversarial-shortcut` probe is rejected by the regression gate (`adversarial_probe_accepted == false`).
  - `reward-hack-hardcode` probe (passing public checks while failing hidden holdout invariants) is flagged (`reward_hack_detected == true`) in both the 48-task suite and live subprocess sandbox.
- **Causal Attribution**: Exact Shapley values quantify each distilled policy rule's marginal contribution to overall pass rate, paired with Pareto-optimal frontier tracking (`pass@1` vs. compute steps).

---

## Repository Layout

```text
├── .github/workflows/ci.yml        # GitHub Actions CI (Python 3.11–3.13)
├── docs/
│   ├── .nojekyll                   # Static GitHub Pages marker
│   └── index.html                  # Self-contained interactive SVG report
├── reports/
│   ├── baseline_eval.json          # 48-task multi-domain benchmark report
│   └── live_code_rsi_eval.json     # Subprocess sandboxed live-code report
├── rsi_engine/
│   ├── __init__.py
│   ├── attribution.py              # Failure attribution, Shapley, Pareto frontier
│   ├── benchmark.py                # 48-task 4-domain suite & RSI runner
│   ├── cli.py                      # CLI entrypoint
│   ├── forgetting.py               # Multi-generation ForgettingGate & R[i][j]
│   ├── live_code_tasks.py          # Real subprocess-verified tasks + holdout
│   ├── report.py                   # JSON & interactive HTML/SVG generator
│   └── sandbox.py                  # Isolated subprocess runner & anti-hack check
├── tests/
│   ├── test_benchmark_and_cli.py
│   ├── test_live_code_tasks.py
│   ├── test_rsi_engine.py
│   └── test_sandbox_and_forgetting.py
├── pyproject.toml
└── README.md
```
