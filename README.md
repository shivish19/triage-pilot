# TriagePilot — MCP-Grounded GitHub Issue Triage & Bug Locator Agent

- **Track:** Standalone Agent Track — Project #2 (*GitHub Issue Triage & Bug Locator Agent*)
- **Local LLM:** Ollama `qwen3:4b` (`num_ctx=8192`, `temperature=0.0`)
- **Orchestration:** LangGraph Conditional Router + Retry Graph (`recursion_limit=6`)
- **MCP Tooling:** `langchain-mcp-adapters` over `stdio` (`mcp-server-git` + custom FastMCP server, capped at **4 tools total**)
- **Observability & Evaluation:** Langfuse v5 (`CallbackHandler`, Prompt Management, Datasets & Experiments)
- **Demo Video:** *(Add recorded 10-minute walkthrough link here)*

---

## Problem Statement

Passing raw, vague bug reports directly to a lightweight local `~4B` LLM frequently leads to hallucinated file paths, inconsistent severity labels, and broken JSON outputs. **TriagePilot** grounds bug triage in actual repository state:

1. Classifies incoming bug reports (`regression`, `runtime_logic`, `ui_api`, `config_build`) and extracts a targeted symbol/keyword query.
2. Conditionally inspects recent Git commits and diffs via **`mcp-server-git`** when a regression is suspected.
3. Queries TypeScript/JavaScript AST symbols extracted via the TypeScript Compiler API (`src/agent/ts_indexer.ts`) through a custom **FastMCP** server (`src/agent/mcp_server.py`), automatically retrying once with a broadened domain keyword if initial lookup returns zero hits.
4. Produces a strictly validated Pydantic JSON triage report (`severity`, `component`, `target_file`, `summary`, `rationale`) verified against actual files in `data/sample_repo/`.

---

## Architecture

```mermaid
flowchart TD
    A["START: Bug Report"] --> B["classify_and_extract"]
    B -->|regression / commit hint| C["inspect_git_history (git_log, git_diff)"]
    B -->|non-regression| D["lookup_symbol (search_code_symbol)"]
    C --> D
    D -->|hits == 0 AND retry_count < 1 AND budget| E["broaden_search"]
    E --> D
    D -->|hits found OR retry exhausted| F["draft_issue (draft_issue_json)"]
    F --> G["END: Validated Issue JSON"]
```

### Active MCP Toolset (4 Tools Total)

| MCP Server (`stdio`) | Exposed Active Tools | Purpose |
| :--- | :--- | :--- |
| `mcp-server-git` | `git_log`, `git_diff` | Inspect recent commits and diffs in `data/sample_repo/` for regression reports |
| `src/agent/mcp_server.py` (FastMCP) | `search_code_symbol`, `draft_issue_json` | Query AST-indexed TS/TSX/JS symbols (`src/agent/ts_indexer.ts`) and validate issue JSON against `TriageIssueReport` |

---

## Repository Structure

```text
shivish-agent-capstone/
├── README.md
├── .env.example
├── pyproject.toml
├── data/
│   ├── sample_repo/                 # Git-initialized TS/JS e-commerce target repo (11 files, 10 commits)
│   └── sample_queries.json          # 6 interactive sample bug reports
├── src/
│   ├── config.py                    # Ollama LLM (num_ctx=8192) + Langfuse CallbackHandler & connectivity check
│   ├── prompts.py                   # Versioned prompts mirrored in Langfuse Prompt Management
│   ├── agent/
│   │   ├── ts_indexer.ts            # TypeScript Compiler API AST symbol extractor (Node >= 22.6)
│   │   ├── mcp_server.py            # FastMCP stdio server (search_code_symbol, draft_issue_json)
│   │   └── graph.py                 # LangGraph Conditional Router + Retry Graph + MultiServerMCPClient
│   └── app.py                       # Streamlit demo UI + headless --cli mode
├── eval/
│   ├── dataset.json                 # 15 ground-truth bug reports across all 11 target files & 4 severities
│   ├── run_eval.py                  # Langfuse Datasets experiment runner & deterministic field evaluators
│   └── failure_case.md              # Root-cause & before/after post-mortem for 4B model fixes
└── docs/
    └── langfuse_traces/             # Baseline/improved eval JSONs & exported Langfuse trace span trees
```

---

## Quickstart (One-Command Setup & Run)

### Prerequisites
- Python `>=3.11` & [`uv`](https://docs.astral.sh/uv/)
- Node.js `>=22.6` (tested on `v24.9.0`, runs `src/agent/ts_indexer.ts` directly)
- Local [Ollama](https://ollama.com/) with `qwen3:4b` pulled (`ollama pull qwen3:4b`)
- Langfuse Cloud (or self-hosted Langfuse) API keys

### 1. Install & Configure
```bash
uv sync
cp .env.example .env
# Fill in LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, and LANGFUSE_HOST in .env
```

### 2. Verify Ollama, Langfuse & Target Repo
```bash
uv run python -m src.config
```

### 3. Launch Live Demo App (Streamlit UI or CLI)
```bash
# Interactive Streamlit UI
uv run streamlit run src/app.py

# Headless CLI mode on a sample query
uv run python src/app.py --cli --sample q-01 --json
```

### 4. Run Deterministic Evaluation (Langfuse Datasets)
```bash
uv run python eval/run_eval.py --run-name eval-v3
```

---

## Evaluation Results & Langfuse Trace Summary

Evaluated across all **15 curated bug reports** in [`eval/dataset.json`](eval/dataset.json) via Langfuse Dataset `triagepilot-eval-15` using `qwen3:4b` (`num_ctx=8192`, `recursion_limit=6`):

| Metric | Baseline (`eval-v1`, Prompt v2) | Final (`eval-v3`, Prompt v4) |
| :--- | :---: | :---: |
| **JSON Schema Validity** (`avg_schema_valid`) | `100.0%` (15/15) | **`100.0%` (15/15)** |
| **Component Exact Match** (`avg_component_exact`) | `100.0%` (15/15) | **`100.0%` (15/15)** |
| **Target File Exact Match** (`avg_target_file_exact`) | `100.0%` (15/15) | **`100.0%` (15/15)** |
| **Severity Exact Match** (`avg_severity_exact`) | `73.3%` (11/15) | **`93.3%` (14/15)** |
| **All-Fields Exact Match** (`avg_all_fields_exact`) | `73.3%` (11/15) | **`93.3%` (14/15)** |

- **Langfuse Experiment Links:**
  - Baseline (`eval-v1`): `https://us.cloud.langfuse.com/project/cmxlcyop80gosad0k0dmn5wey/experiments/results?baseline=c87400d58a9618f8`
  - Improved (`eval-v3`): `https://us.cloud.langfuse.com/project/cmxlcyop80gosad0k0dmn5wey/experiments/results?baseline=75eed6b8e9b326e8`
- **Exported Trace & Eval Artifacts (`docs/langfuse_traces/`):**
  - [`docs/langfuse_traces/eval_results.json`](docs/langfuse_traces/eval_results.json) & [`docs/langfuse_traces/eval_results_baseline.json`](docs/langfuse_traces/eval_results_baseline.json)
  - [`docs/langfuse_traces/trace_regression_eval01.json`](docs/langfuse_traces/trace_regression_eval01.json) — Regression route (`18` spans, `2,445` tokens, includes `git_log` + `git_diff` + `search_code_symbol` + `draft_issue_json`)
  - [`docs/langfuse_traces/trace_direct_eval05.json`](docs/langfuse_traces/trace_direct_eval05.json) — Direct symbol route (`15` spans, `1,134` tokens)
  - [`docs/langfuse_traces/trace_retry_eval08.json`](docs/langfuse_traces/trace_retry_eval08.json) — Retry loop route (`22` spans, `1,646` tokens, `broaden_search` recovered `OrderAPI` -> `order` -> `src/orders/orderRoutes.ts`)
  - [`docs/langfuse_traces/trace_v1_eval14_before.json`](docs/langfuse_traces/trace_v1_eval14_before.json) vs. [`docs/langfuse_traces/trace_v3_eval14_after.json`](docs/langfuse_traces/trace_v3_eval14_after.json) — Severity fix trace comparison (`low` -> `medium`)
- **Failure Post-Mortem:** See [`eval/failure_case.md`](eval/failure_case.md) for the full root-cause analysis and before/after trace comparison.

---

## 10-Minute Demo Outline
1. **Problem Statement & Target Repo:** Show `data/sample_repo/` (`NovaCart` TypeScript/JS modules + seeded commits).
2. **Repo & MCP Architecture:** Walk through `src/agent/ts_indexer.ts`, `src/agent/mcp_server.py`, and `src/agent/graph.py` (≤ 4 tools, `recursion_limit=6`).
3. **Live Demo (`src/app.py`):** Run regression (`q-01`), direct (`q-03`), and retry (`q-05`) queries in Streamlit and inspect the session ID & validated JSON.
4. **Automated Eval (`eval/run_eval.py`):** Review the 15-item Langfuse Dataset run (`100%` target file & component accuracy, `93.3%` all-fields exact).
5. **Langfuse Trace Walkthrough & Post-Mortem:** Inspect span trees in Langfuse and walk through `eval/failure_case.md`.
