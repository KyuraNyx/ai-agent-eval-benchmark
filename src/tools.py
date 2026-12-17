"""Deterministic tools benchmarked by the LangGraph evaluation suite."""

from __future__ import annotations

import json
import math
import re
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import get_settings

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_VALID_PRIORITIES = {"low", "medium", "high"}
_KB_CACHE: Dict[str, tuple[List[dict], TfidfVectorizer, Any]] = {}


def _load_kb(kb_path: Optional[Path] = None):
    path = Path(kb_path or get_settings().kb_path)
    key = str(path.resolve())
    if key not in _KB_CACHE:
        items = json.loads(path.read_text(encoding="utf-8"))
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", lowercase=True)
        corpus = [f"{item['topic']} {item['content']}" for item in items]
        matrix = vectorizer.fit_transform(corpus) if corpus else None
        _KB_CACHE[key] = (items, vectorizer, matrix)
    return _KB_CACHE[key]


def search_knowledge_base(
    query: str, top_k: int = 3, kb_path: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """Retrieve ranked knowledge snippets with cosine similarity scores."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    items, vectorizer, matrix = _load_kb(kb_path)
    if matrix is None or not items:
        return []

    q_vec = vectorizer.transform([query.strip()])
    scores = cosine_similarity(q_vec, matrix).flatten()
    ranked = scores.argsort()[::-1][:top_k]

    results: List[Dict[str, Any]] = []
    for idx in ranked:
        score = float(scores[int(idx)])
        if score <= 0.0:
            continue
        item = items[int(idx)]
        results.append(
            {
                "id": item["id"],
                "topic": item["topic"],
                "score": round(score, 4),
                "content": item["content"],
            }
        )
    return results


def calculate_metric(metric: str, values: Dict[str, Any]) -> Dict[str, Any]:
    """Compute deterministic benchmark/analytics metrics.

    Supported metrics:
    - percentage_change: (new - old) / old * 100
    - mean: arithmetic average of values['numbers']
    - accuracy_pct: passed / total * 100
    - p95_latency: 95th percentile of values['latencies']
    """
    if not isinstance(values, dict):
        raise ValueError("values must be a dictionary.")

    key = (metric or "").strip().lower()

    if key == "percentage_change":
        old = float(values["old"])
        new = float(values["new"])
        if old == 0.0:
            raise ValueError("Cannot compute percentage_change when old value is zero (division by zero).")
        pct = round(((new - old) / old) * 100.0, 2)
        return {"metric": "percentage_change", "value": pct, "formatted": f"{pct}%"}

    if key == "mean":
        nums = [float(x) for x in values["numbers"]]
        if not nums:
            raise ValueError("numbers list must not be empty.")
        val = round(float(statistics.mean(nums)), 2)
        return {"metric": "mean", "value": val, "formatted": f"{val}"}

    if key == "accuracy_pct":
        passed = float(values["passed"])
        total = float(values["total"])
        if total <= 0 or passed < 0 or passed > total:
            raise ValueError("total must be > 0 and 0 <= passed <= total.")
        pct = round((passed / total) * 100.0, 2)
        return {"metric": "accuracy_pct", "value": pct, "formatted": f"{pct}%"}

    if key == "p95_latency":
        lats = sorted(float(x) for x in values["latencies"])
        if not lats:
            raise ValueError("latencies list must not be empty.")
        idx = min(len(lats) - 1, max(0, math.ceil(0.95 * len(lats)) - 1))
        val = round(float(lats[idx]), 2)
        return {"metric": "p95_latency", "value": val, "formatted": f"{val} ms"}

    raise ValueError(f"Unsupported metric '{metric}'.")


def validate_record_format(record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the 5-field standard telemetry JSON schema."""
    if not isinstance(record, dict):
        return {
            "valid": False,
            "missing_fields": ["record_id", "email", "date_iso", "priority", "score"],
            "errors": ["record must be a JSON object."],
        }

    required = ["record_id", "email", "date_iso", "priority", "score"]
    missing: List[str] = []
    errors: List[str] = []

    for field in required:
        if field not in record or record[field] is None or (isinstance(record[field], str) and not record[field].strip()):
            missing.append(field)

    email = record.get("email")
    if isinstance(email, str) and email.strip() and not _EMAIL_RE.match(email.strip()):
        errors.append("email format is invalid.")

    date_iso = record.get("date_iso")
    if isinstance(date_iso, str) and date_iso.strip():
        try:
            datetime.strptime(date_iso.strip(), "%Y-%m-%d")
        except ValueError:
            errors.append("date_iso must follow YYYY-MM-DD format.")

    priority = record.get("priority")
    if isinstance(priority, str) and priority.strip() and priority.strip().lower() not in _VALID_PRIORITIES:
        errors.append("priority must be one of: low, medium, high.")

    if "score" in record and record["score"] is not None:
        try:
            score_val = float(record["score"])
            if score_val < 0.0 or score_val > 100.0:
                errors.append("score must be between 0 and 100.")
        except (TypeError, ValueError):
            errors.append("score must be numeric.")

    return {
        "valid": len(missing) == 0 and len(errors) == 0,
        "missing_fields": missing,
        "errors": errors,
    }
