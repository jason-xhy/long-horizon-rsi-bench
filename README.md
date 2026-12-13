# Long-Horizon RSI Bench (ModelScope AI 公开赛 2027 · 课题 4.3)

Reproducible baseline for **Track 4.3: Long-Horizon RSI (Recursive Self-Improvement)** featuring:
- Structured failure attribution (`rsi_engine/attribution.py`)
- Experience distillation into versioned policy rules
- Fail-closed regression gate (`evaluate_with_gate`) preventing catastrophic forgetting or self-degradation across unseen long-horizon tasks

## Run Tests

```bash
pytest -v tests/test_rsi_engine.py
```
