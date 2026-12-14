# Long-Horizon RSI Bench (ModelScope AI 公开赛 2027 · 课题 4.3)

Reproducible baseline for **Track 4.3: Long-Horizon RSI (Recursive Self-Improvement)** featuring:
- Structured failure attribution (`rsi_engine/attribution.py`) across 5 engineering failure modes
- Experience distillation into versioned policy rules
- Fail-closed regression gate (`evaluate_with_gate`) preventing catastrophic forgetting or self-degradation across unseen long-horizon tasks
- 12-task multi-round evaluation suite (`rsi_engine/benchmark.py`) splitting `train_horizon` (5), `heldout_transfer` (4), and `regression_anchor` (3) plus adversarial shortcut-rule rollback probe
- Reproducible CLI & JSON report exporter (`rsi_engine/cli.py`)

## Run Benchmark & Tests

```bash
python3 -m rsi_engine.cli --out reports/baseline_eval.json
uv run --with pytest pytest -v tests/
```
