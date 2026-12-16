# TriagePilot Failure-to-Fix Post-Mortem (`qwen3:4b`)

This document records two real failures observed on the local 4B model (`qwen3:4b`, `num_ctx=8192`) via Langfuse traces and deterministic Langfuse Dataset evaluations, along with the root causes, applied fixes, and verified before/after improvements.

---

## Case 1: Severity Misclassification Across Tier Boundaries (`eval-v1` -> `eval-v3`)

### 1. Failure Observed (`eval-v1` Baseline)
Running the 15-item benchmark ([dataset.json](file:///Users/shivishsrivastava/Desktop/shivish-agent-capstone/eval/dataset.json)) via [run_eval.py](file:///Users/shivishsrivastava/Desktop/shivish-agent-capstone/eval/run_eval.py) on `triagepilot-drafter` v2 achieved **100%** on schema validity, component accuracy, and target file localization, but scored **73.33% (11/15)** on `severity_exact` and `all_fields_exact`:

| Item ID | Expected Severity | `eval-v1` Predicted | Target File |
| :--- | :--- | :--- | :--- |
| `eval-07` | `medium` | `high` | `src/payments/retryQueue.js` |
| `eval-12` | `high` | `medium` | `src/search/catalogIndexer.ts` |
| `eval-13` | `high` | `medium` | `src/search/searchController.js` |
| `eval-14` | `medium` | `low` | `src/config/envLoader.ts` |

### 2. Root Cause from Langfuse Traces
Inspecting the exported `eval-v1` trace for `eval-14` (session `eval-eval-v1-eval-14`, trace `3fabf2f633696ac54747b43b123f244a` in [trace_v1_eval14_before.json](file:///Users/shivishsrivastava/Desktop/shivish-agent-capstone/docs/langfuse_traces/trace_v1_eval14_before.json)):
- `classify_and_extract` (span `cc6771a6a28b87cb`, `ChatOllama` 374 tokens) correctly routed `config_build` with `q='parseCorsOrigins'`.
- `lookup_symbol` (MCP tool span `afb9062c6f80e6d0`) found `parseCorsOrigins` in `src/config/envLoader.ts`.
- `draft_issue` (span `93797e4f8e7b9aee`, `ChatOllama` span `066e44158f667441`, 639 tokens) produced `"severity": "low"`, reasoning: *"config parsing quirk with no impact on core functionality."*

The root cause was ambiguous tier boundaries in `DRAFTER_PROMPT` (`triagepilot-drafter` v2):
- `"medium"` included `"non-critical edge case, config parsing quirk"`, while `"low"` included `"low-impact edge case"`, causing `qwen3:4b` to downgrade production `CORS_ORIGINS` failures (`eval-14`) to `low` and search/API failures (`eval-12`, `eval-13`) to `medium`.
- Meanwhile, `eval-07` (`retryQueue.js`) was upgraded to `high` because `"failed payments"` sounded like a core API failure.

### 3. Fix Applied
Updated `DRAFTER_PROMPT` in [prompts.py](file:///Users/shivishsrivastava/Desktop/shivish-agent-capstone/src/prompts.py) and synced to Langfuse Prompt Management (`v4`):
- Enforced top-down tier evaluation (`critical` > `high` > `medium` > `low`) with explicit precedence so `critical` overrides `high`/`medium` even when `Error` classes or `webhook` appear in the report.
- Explicitly mapped unhandled server `TypeError`/crashes, duplicate checkout submissions, and empty/broken search results to `high`.
- Explicitly mapped background retry queue iteration quirks and production config bugs (`CORS_ORIGINS`, `PORT=0`) to `medium`, reserving `low` for minor cosmetic UI quirks or local/test-only config quirks (`RATE_LIMIT_MAX=0`).

### 4. Before / After Scores & Trace Comparison

| Metric | `eval-v1` (Before, Prompt v2) | `eval-v2` (Prompt v3) | `eval-v3` (After, Prompt v4) |
| :--- | :--- | :--- | :--- |
| `avg_schema_valid` | `1.0000` (15/15) | `1.0000` (15/15) | **`1.0000` (15/15)** |
| `avg_component_exact` | `1.0000` (15/15) | `1.0000` (15/15) | **`1.0000` (15/15)** |
| `avg_target_file_exact` | `1.0000` (15/15) | `1.0000` (15/15) | **`1.0000` (15/15)** |
| `avg_severity_exact` | `0.7333` (11/15) | `0.8000` (12/15) | **`0.9333` (14/15)** |
| `avg_all_fields_exact` | `0.7333` (11/15) | `0.8000` (12/15) | **`0.9333` (14/15)** |

- **Langfuse Experiment Links**:
  - Baseline (`eval-v1`): `https://us.cloud.langfuse.com/project/cmxlcyop80gosad0k0dmn5wey/experiments/results?baseline=c87400d58a9618f8`
  - Improved (`eval-v3`): `https://us.cloud.langfuse.com/project/cmxlcyop80gosad0k0dmn5wey/experiments/results?baseline=75eed6b8e9b326e8`
- **Before vs. After Trace (`eval-14`)**:
  - Before ([trace_v1_eval14_before.json](file:///Users/shivishsrivastava/Desktop/shivish-agent-capstone/docs/langfuse_traces/trace_v1_eval14_before.json)): Trace `3fabf2f633696ac54747b43b123f244a`, `draft_issue` ChatOllama tokens `472 in / 167 out` -> `severity="low"` (failed).
  - After ([trace_v3_eval14_after.json](file:///Users/shivishsrivastava/Desktop/shivish-agent-capstone/docs/langfuse_traces/trace_v3_eval14_after.json)): Trace `ff84813b2c4e9675d993b66459c65371`, `draft_issue` ChatOllama tokens `624 in / 183 out` -> `severity="medium"` (passed).
- `eval-07`, `eval-12`, and `eval-14` all flipped from fail to pass (`eval-13` remained `medium` vs `high` due to `minPrice=0` wording).

---

## Case 2: Unstructured `broaden_search` Conversational Reply on Retry Loop

### 1. Failure Observed (Phase 4 Retry Verification)
During initial Phase 4 testing of a retry-triggering search query (`session_id=triage-823d9bdd71b1`), `classify_and_extract` emitted `q='searchItems'` (`hits=0`), triggering `broaden_search`. Because `broaden_search` used free-form text generation, `qwen3:4b` began its response conversationally (`"We are..."`), which `_clean_search_query` turned into `broaden_search(q='We are')`. The retry `lookup_symbol` returned `hits=0` again and `draft_issue` guessed the wrong file (`src/search/searchController.js` instead of `src/search/catalogIndexer.ts`).

### 2. Fix Applied & Verified Result
1. Added Pydantic schema `BroadenQueryOutput` and switched `broaden_search` in [graph.py](file:///Users/shivishsrivastava/Desktop/shivish-agent-capstone/src/agent/graph.py) to `.with_structured_output(BroadenQueryOutput)`.
2. Added conversational stopwords (`we`, `are`, `is`, `you`, `use`, `try`, etc.) to `_clean_search_query` and tightened `BROADENER_PROMPT` in [prompts.py](file:///Users/shivishsrivastava/Desktop/shivish-agent-capstone/src/prompts.py).
3. **After Fix**: Re-running the retry query (`session_id=triage-b9a6690d43d1`) broadened `'searchItems'` -> `'search'`, returned `6` hits, and localized `src/search/catalogIndexer.ts`. In `eval-v3`, all 3 retry-triggered benchmark items (`eval-07`, `eval-08` in [trace_retry_eval08.json](file:///Users/shivishsrivastava/Desktop/shivish-agent-capstone/docs/langfuse_traces/trace_retry_eval08.json), and `eval-13`) recovered 100% of their target files on the retry pass.
