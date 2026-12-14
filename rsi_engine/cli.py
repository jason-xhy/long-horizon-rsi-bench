"""CLI runner for Long-Horizon RSI Bench."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from rsi_engine.benchmark import run_multi_round_rsi_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Long-Horizon RSI multi-round benchmark")
    parser.add_argument("--rounds", type=int, default=5, help="Maximum RSI distillation rounds")
    parser.add_argument("--out", type=pathlib.Path, default=None, help="Optional JSON report path")
    parser.add_argument("--json", action="store_true", help="Print full JSON report to stdout")
    args = parser.parse_args(argv)

    report = run_multi_round_rsi_benchmark(rounds=args.rounds)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"RSI_BENCH rounds={report['rounds_executed']} "
            f"train={report['pre_train_pass_rate']}->{report['post_train_pass_rate']} "
            f"transfer={report['pre_transfer_pass_rate']}->{report['post_transfer_pass_rate']} "
            f"forgetting={report['forgetting_rate']} "
            f"adv_accepted={report['adversarial_probe_accepted']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
