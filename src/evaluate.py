"""20-scenario AI Agent evaluation runner producing CSV, JSON summary, and PNG charts."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd

from src.agent import run_eval_agent
from src.config import get_settings


def _check_answer(sc: Dict[str, Any], res: Dict[str, Any]) -> bool:
    ans_low = (res.get("answer") or "").lower()
    exp_val = sc.get("expected_value")
    if exp_val is not None:
        out = res.get("tool_output")
        if not isinstance(out, dict) or "value" not in out:
            return False
        if abs(float(out["value"]) - float(exp_val)) > 1e-2:
            return False
    for kw in sc.get("expected_keywords", []):
        if str(kw).lower() not in ans_low:
            return False
    return True


def _generate_charts(df: pd.DataFrame, summary: Dict[str, Any], assets_dir: Path) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)

    cats = list(summary["per_category"].keys())
    pass_rates = [summary["per_category"][c]["pass_rate_pct"] for c in cats]
    tool_accs = [summary["per_category"][c]["tool_accuracy_pct"] for c in cats]

    fig, ax = plt.subplots(figsize=(8.8, 4.7), dpi=180)
    x = range(len(cats))
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], pass_rates, width=w, label="Overall Pass Rate (%)", color="#1E3A5F")
    b2 = ax.bar([i + w / 2 for i in x], tool_accs, width=w, label="Tool-Use Accuracy (%)", color="#4B8BBE")

    ax.set_title(
        f"AI Agent Benchmark by Category ({summary['provider']} baseline, N={summary['total_scenarios']})",
        fontsize=11,
        fontweight="bold",
        pad=26,
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel("Percentage (%)", fontsize=9.5)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=True)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.0f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(assets_dir / "benchmark_by_category.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=180)
    colors = ["#2E7D32" if ok else "#C62828" for ok in df["overall_pass"]]
    ax.bar(df["id"], df["latency_ms"], color=colors)
    mean_line = ax.axhline(
        summary["mean_latency_ms"],
        color="#1E3A5F",
        linestyle="--",
        linewidth=1.3,
        label=f"Mean Latency: {summary['mean_latency_ms']:.2f} ms",
    )
    ax.set_title("Per-Scenario Execution Latency & Pass/Fail Outcomes", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Scenario ID", fontsize=9.5)
    ax.set_ylabel("Latency (ms)", fontsize=9.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(
        handles=[
            Patch(facecolor="#2E7D32", label="Pass"),
            Patch(facecolor="#C62828", label="Fail (RCA Target)"),
            mean_line,
        ],
        loc="upper right",
        frameon=True,
    )
    fig.tight_layout()
    fig.savefig(assets_dir / "latency_and_failures.png")
    plt.close(fig)


def run_benchmark(generate_plots: bool = True) -> Dict[str, Any]:
    settings = get_settings()
    scenarios: List[Dict[str, Any]] = json.loads(settings.eval_dataset_path.read_text(encoding="utf-8"))

    rows: List[Dict[str, Any]] = []
    for sc in scenarios:
        res = run_eval_agent(query=sc["query"], context=sc.get("context"))
        tool_ok = res["tool_used"] == sc["expected_tool"]
        outcome_ok = res["outcome"] == sc["expected_outcome"]
        ans_ok = _check_answer(sc, res)
        overall = bool(tool_ok and outcome_ok and ans_ok)

        reasons: List[str] = []
        if not tool_ok:
            reasons.append(f"wrong_tool({res['tool_used']}!={sc['expected_tool']})")
        if not outcome_ok:
            reasons.append(f"wrong_outcome({res['outcome']}!={sc['expected_outcome']})")
        if not ans_ok:
            reasons.append("answer_mismatch_or_low_rag_score")

        rows.append(
            {
                "id": sc["id"],
                "category": sc["category"],
                "query": sc["query"],
                "expected_tool": sc["expected_tool"],
                "actual_tool": res["tool_used"],
                "tool_correct": tool_ok,
                "expected_outcome": sc["expected_outcome"],
                "actual_outcome": res["outcome"],
                "outcome_correct": outcome_ok,
                "answer_correct": ans_ok,
                "overall_pass": overall,
                "confidence": res["confidence"],
                "latency_ms": res["latency_ms"],
                "failure_mode": "; ".join(reasons) if reasons else "none",
            }
        )

    df = pd.DataFrame(rows)
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(settings.results_dir / "benchmark_results.csv", index=False)

    latencies = sorted(df["latency_ms"].tolist())
    p95_idx = min(len(latencies) - 1, int(0.95 * len(latencies)))

    per_category = {}
    for cat, grp in df.groupby("category"):
        per_category[str(cat)] = {
            "count": int(len(grp)),
            "pass_rate_pct": round(float(grp["overall_pass"].mean() * 100.0), 2),
            "tool_accuracy_pct": round(float(grp["tool_correct"].mean() * 100.0), 2),
            "outcome_accuracy_pct": round(float(grp["outcome_correct"].mean() * 100.0), 2),
            "avg_latency_ms": round(float(grp["latency_ms"].mean()), 2),
        }

    summary = {
        "provider": settings.llm_provider,
        "total_scenarios": int(len(df)),
        "passed_scenarios": int(df["overall_pass"].sum()),
        "failed_scenarios": int((~df["overall_pass"]).sum()),
        "overall_accuracy_pct": round(float(df["overall_pass"].mean() * 100.0), 2),
        "tool_use_accuracy_pct": round(float(df["tool_correct"].mean() * 100.0), 2),
        "outcome_accuracy_pct": round(float(df["outcome_correct"].mean() * 100.0), 2),
        "answer_accuracy_pct": round(float(df["answer_correct"].mean() * 100.0), 2),
        "mean_latency_ms": round(float(statistics.mean(latencies)), 2),
        "median_latency_ms": round(float(statistics.median(latencies)), 2),
        "p95_latency_ms": round(float(latencies[p95_idx]), 2),
        "per_category": per_category,
    }
    (settings.results_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if generate_plots:
        _generate_charts(df, summary, settings.assets_dir)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI agent evaluation benchmark.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating matplotlib charts.")
    args = parser.parse_args()
    print(json.dumps(run_benchmark(generate_plots=not args.no_plots), indent=2))


if __name__ == "__main__":
    main()
