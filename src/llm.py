"""Dual-mode response synthesizer (deterministic offline baseline + optional Gemini/Groq)."""

from __future__ import annotations

from typing import Any, Dict, List

from src.config import get_settings


def _synthesize_offline(
    query: str,
    outcome: str,
    tool_used: str,
    tool_output: Any,
    citations: List[Dict[str, Any]],
) -> str:
    if outcome == "abstained":
        if tool_used == "calculate_metric" and isinstance(tool_output, dict) and "error" in tool_output:
            return f"Abstained due to tool error: {tool_output['error']}"
        if tool_used == "none":
            return "Request is out of scope for the benchmarked knowledge base and tools."
        return "Abstained because retrieval confidence fell below the grounding threshold."

    if tool_used == "calculate_metric":
        return f"Computed {tool_output['metric']}: {tool_output['formatted']}."

    if tool_used == "validate_record_format":
        if tool_output.get("valid"):
            return "Record schema validation passed: all 5 required fields are valid."
        parts: List[str] = ["Record schema validation failed."]
        if tool_output.get("missing_fields"):
            parts.append("Missing fields: " + ", ".join(tool_output["missing_fields"]) + ".")
        if tool_output.get("errors"):
            parts.append("Errors: " + "; ".join(tool_output["errors"]))
        return " ".join(parts)

    if tool_used == "search_knowledge_base" and citations:
        top = citations[0]
        return f"[{top['id']} - {top['topic']}] {top['content']}"

    return "Request is out of scope."


def synthesize_response(
    query: str,
    outcome: str,
    tool_used: str,
    tool_output: Any,
    citations: List[Dict[str, Any]],
) -> str:
    provider = get_settings().llm_provider
    if provider == "offline":
        return _synthesize_offline(
            query=query,
            outcome=outcome,
            tool_used=tool_used,
            tool_output=tool_output,
            citations=citations,
        )

    from langchain_core.messages import HumanMessage, SystemMessage

    settings = get_settings()
    if provider == "gemini":
        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY is required when LLM_PROVIDER=gemini.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0.0,
        )
    elif provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
        from langchain_groq import ChatGroq

        llm = ChatGroq(
            model=settings.groq_model,
            groq_api_key=settings.groq_api_key,
            temperature=0.0,
        )
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")

    sys_msg = (
        "Answer strictly from tool_output and citations. If outcome is 'abstained', "
        "clearly explain why you abstained without fabricating facts."
    )
    user_msg = f"Query: {query}\nOutcome: {outcome}\nTool: {tool_used}\nOutput: {tool_output}\nCitations: {citations}"
    resp = llm.invoke([SystemMessage(content=sys_msg), HumanMessage(content=user_msg)])
    return str(resp.content).strip()
