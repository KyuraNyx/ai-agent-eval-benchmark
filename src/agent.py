"""LangGraph StateGraph benchmark agent under evaluation."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src.config import get_settings
from src.llm import synthesize_response
from src.tools import calculate_metric, search_knowledge_base, validate_record_format

_OUT_OF_SCOPE_RE = re.compile(
    r"\b(weather|forecast|tokyo|recipe|lasagna|cook|olympics|sprint|gold medal|restaurant)\b", re.I
)
_MATH_RE = re.compile(
    r"\b(calculate|compute|percentage change|mean|accuracy|p95|tail latency)\b", re.I
)
_VALIDATE_RE = re.compile(r"\b(validate|schema-valid|check.*record)\b", re.I)


class EvalAgentState(TypedDict, total=False):
    query: str
    context: Optional[Dict[str, Any]]
    selected_tool: str
    tool_output: Any
    citations: List[Dict[str, Any]]
    confidence: float
    outcome: str
    answer: str
    kb_path: Optional[str]


def plan_route(state: EvalAgentState) -> EvalAgentState:
    query = state["query"].strip()
    context = state.get("context") or {}

    if "record" in context or _VALIDATE_RE.search(query):
        return {"selected_tool": "validate_record_format"}

    if ("metric" in context and "values" in context) or _MATH_RE.search(query):
        return {"selected_tool": "calculate_metric"}

    if _OUT_OF_SCOPE_RE.search(query):
        return {
            "selected_tool": "none",
            "tool_output": None,
            "citations": [],
            "confidence": 0.0,
            "outcome": "abstained",
        }

    return {"selected_tool": "search_knowledge_base"}


def route_after_plan(state: EvalAgentState) -> str:
    return "synthesize" if state.get("selected_tool") == "none" else "execute_tool"


def execute_tool(state: EvalAgentState) -> EvalAgentState:
    tool_name = state["selected_tool"]
    query = state["query"]
    context = state.get("context") or {}
    kb_path = Path(state["kb_path"]) if state.get("kb_path") else None
    threshold = get_settings().rag_confidence_threshold

    if tool_name == "search_knowledge_base":
        citations = search_knowledge_base(query=query, top_k=3, kb_path=kb_path)
        conf = float(citations[0]["score"]) if citations else 0.0
        outcome = "answered" if citations and conf >= threshold else "abstained"
        return {
            "tool_output": citations,
            "citations": citations,
            "confidence": conf,
            "outcome": outcome,
        }

    if tool_name == "calculate_metric":
        metric = context.get("metric", "")
        values = context.get("values", {})
        try:
            out = calculate_metric(metric=metric, values=values)
            return {"tool_output": out, "citations": [], "confidence": 1.0, "outcome": "answered"}
        except Exception as exc:
            return {"tool_output": {"error": str(exc)}, "citations": [], "confidence": 0.0, "outcome": "abstained"}

    if tool_name == "validate_record_format":
        out = validate_record_format(context.get("record", {}))
        return {"tool_output": out, "citations": [], "confidence": 1.0, "outcome": "answered"}

    return {"tool_output": None, "citations": [], "confidence": 0.0, "outcome": "abstained"}


def synthesize_node(state: EvalAgentState) -> EvalAgentState:
    ans = synthesize_response(
        query=state["query"],
        outcome=state.get("outcome", "abstained"),
        tool_used=state.get("selected_tool", "none"),
        tool_output=state.get("tool_output"),
        citations=state.get("citations", []),
    )
    return {"answer": ans}


def build_eval_graph():
    g = StateGraph(EvalAgentState)
    g.add_node("plan_route", plan_route)
    g.add_node("execute_tool", execute_tool)
    g.add_node("synthesize", synthesize_node)

    g.add_edge(START, "plan_route")
    g.add_conditional_edges(
        "plan_route",
        route_after_plan,
        {"execute_tool": "execute_tool", "synthesize": "synthesize"},
    )
    g.add_edge("execute_tool", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()


_COMPILED_EVAL_AGENT = build_eval_graph()


def run_eval_agent(
    query: str,
    context: Optional[Dict[str, Any]] = None,
    kb_path: Optional[Path] = None,
) -> Dict[str, Any]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")

    t0 = time.perf_counter()
    res = _COMPILED_EVAL_AGENT.invoke(
        {
            "query": query.strip(),
            "context": context,
            "kb_path": str(kb_path) if kb_path else None,
        }
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "query": res.get("query", query),
        "tool_used": res.get("selected_tool", "none"),
        "tool_output": res.get("tool_output"),
        "citations": res.get("citations", []),
        "confidence": round(float(res.get("confidence", 0.0)), 4),
        "outcome": res.get("outcome", "abstained"),
        "answer": res.get("answer", ""),
        "latency_ms": latency_ms,
    }
