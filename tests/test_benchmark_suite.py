"""Automated pytest verification for tools, LangGraph agent, and benchmark suite."""

import pytest

from src.agent import run_eval_agent
from src.evaluate import run_benchmark
from src.tools import calculate_metric, search_knowledge_base, validate_record_format


def test_knowledge_base_search_and_validation():
    hits = search_knowledge_base("LangGraph StateGraph conditional edges")
    assert len(hits) >= 1
    assert hits[0]["id"] == "KB01"
    with pytest.raises(ValueError):
        search_knowledge_base("   ")
    with pytest.raises(ValueError):
        search_knowledge_base("LangGraph", top_k=0)


@pytest.mark.parametrize(
    "metric,values,expected",
    [
        ("percentage_change", {"old": 120, "new": 150}, 25.0),
        ("percentage_change", {"old": 100, "new": 0}, -100.0),
        ("mean", {"numbers": [10, 20, 30, 40]}, 25.0),
        ("accuracy_pct", {"passed": 17, "total": 20}, 85.0),
        ("p95_latency", {"latencies": [12, 18, 22, 35, 95]}, 95.0),
    ],
)
def test_calculate_metric_valid(metric, values, expected):
    assert calculate_metric(metric, values)["value"] == expected


def test_calculate_metric_errors():
    with pytest.raises(ValueError):
        calculate_metric("percentage_change", {"old": 0, "new": 50})
    with pytest.raises(ValueError):
        calculate_metric("mean", {"numbers": []})
    with pytest.raises(ValueError):
        calculate_metric("unknown", {"x": 1})


def test_validate_record_format_valid_and_invalid():
    ok = validate_record_format(
        {
            "record_id": "REC-1",
            "email": "qa@example.com",
            "date_iso": "2026-12-10",
            "priority": "low",
            "score": 0,
        }
    )
    assert ok == {"valid": True, "missing_fields": [], "errors": []}

    bad = validate_record_format(
        {"record_id": "REC-2", "email": "bad", "date_iso": "10-12-2026", "priority": "urgent", "score": 120}
    )
    assert bad["valid"] is False
    assert len(bad["errors"]) == 4


def test_agent_routing_and_abstention():
    rag = run_eval_agent("How does LangGraph StateGraph manage agent state?")
    assert rag["tool_used"] == "search_knowledge_base"
    assert rag["outcome"] == "answered"

    div_zero = run_eval_agent(
        "Compute percentage change from 0 to 50.",
        context={"metric": "percentage_change", "values": {"old": 0, "new": 50}},
    )
    assert div_zero["tool_used"] == "calculate_metric"
    assert div_zero["outcome"] == "abstained"

    oos = run_eval_agent("What is the weather forecast in Tokyo tomorrow?")
    assert oos["tool_used"] == "none"
    assert oos["outcome"] == "abstained"

    with pytest.raises(ValueError):
        run_eval_agent("   ")


def test_benchmark_runner_produces_summary():
    summary = run_benchmark(generate_plots=False)
    assert summary["total_scenarios"] == 20
    assert summary["provider"] == "offline"
