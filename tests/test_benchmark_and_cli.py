"""Tests for 48-task multi-domain RSI benchmark, CLI, and HTML/SVG report generation."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rsi_engine.benchmark import DEFAULT_SUITE, DOMAINS, run_multi_round_rsi_benchmark
from rsi_engine.cli import main as cli_main
from rsi_engine.report import generate_html_report


def test_suite_has_48_tasks_across_4_domains():
    assert len(DEFAULT_SUITE) == 48
    assert len(DOMAINS) == 4
    for dom in DOMAINS:
        dom_tasks = [t for t in DEFAULT_SUITE if t.domain == dom]
        assert len(dom_tasks) == 12
        assert sum(1 for t in dom_tasks if t.split == "train_horizon") == 5
        assert sum(1 for t in dom_tasks if t.split == "heldout_transfer") == 4
        assert sum(1 for t in dom_tasks if t.split == "regression_anchor") == 3


def test_all_48_tasks_have_public_and_hidden_holdout_specs():
    ids = [t.task_id for t in DEFAULT_SUITE]
    assert len(set(ids)) == 48
    for t in DEFAULT_SUITE:
        assert t.public_test_spec.strip() != ""
        assert t.hidden_holdout_spec.strip() != ""


def test_multi_round_transfer_and_zero_forgetting():
    report = run_multi_round_rsi_benchmark(rounds=5)
    assert report["schema"] == "long-horizon-rsi-eval-v2"
    assert report["suite_size"] == 48
    assert report["rounds_executed"] == 5
    assert report["pre_train_pass_rate"] == 0.0
    assert report["post_train_pass_rate"] == 1.0
    assert report["post_transfer_pass_rate"] > report["pre_transfer_pass_rate"]
    assert report["post_transfer_pass_rate"] == 1.0
    assert report["forgetting_rate"] == 0.0
    assert report["adversarial_probe_accepted"] is False
    assert report["reward_hack_probe"]["reward_hack_detected"] is True
    assert report["step_savings_pct"] > 0.0
    assert report["token_savings_pct"] > 0.0


def test_domain_breakdown_all_four_domains_reach_100_pct():
    report = run_multi_round_rsi_benchmark(rounds=5)
    breakdown = report["domain_breakdown"]
    assert set(breakdown.keys()) == set(DOMAINS)
    for dom, stats in breakdown.items():
        assert stats["task_count"] == 12
        assert stats["post_train_pass_rate"] == 1.0
        assert stats["post_transfer_pass_rate"] == 1.0
        assert stats["post_anchor_pass_rate"] == 1.0


def test_forgetting_gate_and_attribution_in_benchmark_report():
    report = run_multi_round_rsi_benchmark(rounds=5)
    fg = report["forgetting_gate"]
    assert fg["generations_tracked"] == 6
    assert fg["max_forgetting_rate"] == 0.0
    assert len(fg["retention_matrix"]) == 6

    shap = report["attribution"]["shapley_values"]
    assert len(shap) == 5
    assert all(v > 0 for v in shap.values())
    assert len(report["pareto_frontier"]) >= 1


def test_cli_writes_json_report(tmp_path: pathlib.Path):
    out_file = tmp_path / "eval.json"
    rc = cli_main(["--out", str(out_file), "--json"])
    assert rc == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["suite_size"] == 48
    assert data["forgetting_rate"] == 0.0
    assert data["post_transfer_pass_rate"] == 1.0


def test_cli_all_generates_json_and_html_with_svg(tmp_path: pathlib.Path):
    base_json = tmp_path / "reports" / "baseline.json"
    live_json = tmp_path / "reports" / "live.json"
    html_file = tmp_path / "docs" / "index.html"
    rc = cli_main([
        "--all",
        "--out", str(base_json),
        "--live-out", str(live_json),
        "--html-out", str(html_file),
    ])
    assert rc == 0
    assert base_json.is_file()
    assert live_json.is_file()
    assert html_file.is_file()
    assert (tmp_path / "docs" / ".nojekyll").is_file()
    html_text = html_file.read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "48-Task Multi-Domain Suite" in html_text


def test_generate_html_report_standalone(tmp_path: pathlib.Path):
    bench = run_multi_round_rsi_benchmark(rounds=5)
    out = tmp_path / "report.html"
    generate_html_report(bench, out_path=out)
    content = out.read_text(encoding="utf-8")
    assert "Shapley Causal Credit Attribution" in content
    assert "Pareto Frontier" in content
