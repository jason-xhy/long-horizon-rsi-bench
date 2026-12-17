"""CLI runner for Long-Horizon RSI Bench."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from rsi_engine.benchmark import run_multi_round_rsi_benchmark
from rsi_engine.live_code_tasks import run_live_code_rsi_benchmark
from rsi_engine.report import generate_html_report, write_json_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Long-Horizon RSI multi-round benchmark")
    parser.add_argument("--rounds", type=int, default=5, help="Maximum RSI distillation rounds")
    parser.add_argument("--out", type=pathlib.Path, default=None, help="Optional JSON report path")
    parser.add_argument("--live-out", type=pathlib.Path, default=None, help="Optional live-code JSON report path")
    parser.add_argument("--html-out", type=pathlib.Path, default=None, help="Optional interactive HTML report path")
    parser.add_argument("--all", action="store_true", help="Run both 48-task benchmark and live sandbox benchmark")
    parser.add_argument("--json", action="store_true", help="Print full JSON report to stdout")
    args = parser.parse_args(argv)

    report = run_multi_round_rsi_benchmark(rounds=args.rounds)
    if args.out is not None:
        write_json_report(report, args.out)

    live_report = None
    if args.all or args.live_out is not None or args.html_out is not None:
        live_report = run_live_code_rsi_benchmark(out_path=args.live_out)

    if args.html_out is not None:
        generate_html_report(report, live_report, out_path=args.html_out)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"RSI_BENCH suite={report['suite_size']} rounds={report['rounds_executed']} "
            f"train={report['pre_train_pass_rate']}->{report['post_train_pass_rate']} "
            f"transfer={report['pre_transfer_pass_rate']}->{report['post_transfer_pass_rate']} "
            f"forgetting={report['forgetting_rate']} "
            f"adv_accepted={report['adversarial_probe_accepted']} "
            f"hack_caught={report['reward_hack_probe']['reward_hack_detected']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
