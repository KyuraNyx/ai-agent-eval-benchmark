# AI Agent Evaluation & Tool-Calling Benchmark Suite

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KyuraNyx/ai-agent-eval-benchmark/blob/main/notebooks/benchmark_and_rca.ipynb)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1E3A5F)
![Tests](https://img.shields.io/badge/pytest-10%20passed-2E7D32)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A reproducible evaluation and benchmarking harness for a **LangGraph `StateGraph` Multi-Tool Agent** across **20 curated scenarios** covering tool selection accuracy, numerical correctness, schema validation, tail latency, abstention behavior, and **Root-Cause Analysis (RCA)** in an executed Jupyter Notebook.

> **Companion Repository:** Looking for the production-style Compliance RAG + Human-in-the-Loop (HITL) + FastAPI REST API implementation? See [`compliance-rag-hitl-agent`](https://github.com/KyuraNyx/compliance-rag-hitl-agent).

> **Evaluation Transparency:** Committed baseline metrics below run on the deterministic **`offline` baseline** (`LLM_PROVIDER=offline`, zero API keys required) so every test and benchmark table reproduces identically in CI and Google Colab. Live free-tier **Google Gemini** (`langchain-google-genai`) and **Groq** (`langchain-groq`) synthesis plus optional **LangSmith** tracing are supported via `.env` or Colab Secrets.

---

## Architecture & Evaluation Pipeline

```mermaid
flowchart LR
    D["20-Scenario Eval Dataset (data/eval_dataset.json)"] --> R["plan_route (LangGraph Node)"]
    R -->|"Tool Selected"| T["execute_tool (KB Search / Metric Math / Record Validator)"]
    R -->|"Out of Scope"| S["synthesize (Offline Baseline or Gemini/Groq)"]
    T --> S
    S --> E["src/evaluate.py -> CSV, JSON Summary, Charts & RCA Notebook"]
```

### Key Files
| Component | Path | Purpose |
| :--- | :--- | :--- |
| **LangGraph Benchmark Agent** | [`src/agent.py`](src/agent.py) | `StateGraph` routing across KB lookup, metric math, record validation, and abstention |
| **Deterministic Tools** | [`src/tools.py`](src/tools.py) | `search_knowledge_base`, `calculate_metric`, and `validate_record_format` |
| **Benchmark Runner** | [`src/evaluate.py`](src/evaluate.py) | Evaluates all 20 scenarios, outputs `results/benchmark_results.csv`, `results/benchmark_summary.json`, and charts |
| **RCA Notebook (Colab)** | [`notebooks/benchmark_and_rca.ipynb`](notebooks/benchmark_and_rca.ipynb) | Executed notebook with metrics, charts, RCA breakdown, and precondition-aware fix ablation |
| **Automated Tests** | [`tests/test_benchmark_suite.py`](tests/test_benchmark_suite.py) | 10 `pytest` unit/integration checks for tool schemas, edge errors, and benchmark runner |

---

## Benchmark Results (`offline` Deterministic Baseline, `N = 20`)

Reproduced from [`results/benchmark_summary.json`](results/benchmark_summary.json) and [`results/benchmark_results.csv`](results/benchmark_results.csv):

| Metric | Result |
| :--- | :--- |
| **Overall Pass Rate** | **85.0%** (`17 / 20`) |
| **Tool-Use Accuracy** | **90.0%** (`18 / 20`) |
| **Outcome / Abstention Accuracy** | **85.0%** (`17 / 20`) |
| **Answer Accuracy** | **85.0%** (`17 / 20`) |
| **Latency** | Mean **2.12 ms** \| Median **1.77 ms** \| P95 **3.90 ms** |
| **Automated `pytest` Suite** | **10 / 10 passed** |

### Per-Category Breakdown

| Category | Scenarios | Overall Pass Rate | Tool-Use Accuracy | Outcome Accuracy | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `format_validation` | 4 | 100.0% | 100.0% | 100.0% | 1.48 ms |
| `metric_math` | 4 | 100.0% | 100.0% | 100.0% | 1.83 ms |
| `out_of_scope` | 3 | 100.0% | 100.0% | 100.0% | 1.35 ms |
| `knowledge_lookup` | 5 | 80.0% | 80.0% | 80.0% | 3.10 ms |
| `ambiguous_or_tricky` | 4 | 50.0% | 75.0% | 50.0% | 2.39 ms |

![Benchmark Metrics by Category](assets/benchmark_by_category.png)

![Per-Scenario Execution Latency and Pass/Fail Status](assets/latency_and_failures.png)

---

## Root-Cause Analysis (RCA) Summary

The baseline benchmark surfaced **two genuine failure modes** across 3 failed scenarios, analyzed in detail inside [`notebooks/benchmark_and_rca.ipynb`](notebooks/benchmark_and_rca.ipynb):

1. **Heuristic Router Collision (`S04`, `S14`):** Documentation questions containing metric keywords (`p95`, `accuracy`, `tail latency`) matched `_MATH_RE` even when `context` had no `metric`/`values` payload, misrouting lookup questions into `calculate_metric`.
2. **Lexical TF-IDF Synonym Miss (`S15`):** The paraphrased query *"How should a system keep bad external text from hijacking model rules?"* routed to the right tool and ranked `KB10` (`Prompt Injection Defense`), yet scored `0.1016` (< `0.16` threshold), causing false abstention.

The notebook includes a verified **ablation experiment** showing how precondition-aware routing + synonym query expansion resolve `S04`, `S14`, and `S15`.

---

## Quickstart (Local & Google Colab)

```bash
git clone https://github.com/KyuraNyx/ai-agent-eval-benchmark.git
cd ai-agent-eval-benchmark
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Run automated tests
pytest -v

# Run 20-scenario benchmark & regenerate charts
python -m src.evaluate
```

To run with live **Google Gemini** or **Groq** free-tier APIs (and optional **LangSmith** tracing), copy `.env.example` to `.env`, uncomment the provider dependency in `requirements.txt`, and set `LLM_PROVIDER=gemini` (or `groq`) with your API key.

## Author
**Hayqal Husein Alhabsyi** — Computer Engineering, Universitas Brawijaya
GitHub: [@KyuraNyx](https://github.com/KyuraNyx) | LinkedIn: [Hayqal Husein Alhabsyi](https://www.linkedin.com/in/hayqal-husein-alhabsyi-68995a322/)
