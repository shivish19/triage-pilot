"""Deterministic evaluation runner for TriagePilot using Langfuse Datasets."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langfuse import Evaluation

from src.agent.graph import run_triage_async
from src.agent.mcp_server import TriageIssueReport
from src.config import flush_langfuse, get_langfuse_client, get_settings

DATASET_NAME = "triagepilot-eval-15"
DATASET_PATH = PROJECT_ROOT / "eval" / "dataset.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "docs" / "langfuse_traces" / "eval_results.json"


def load_local_dataset(limit: int | None = None) -> list[dict[str, Any]]:
    """Load curated evaluation items from eval/dataset.json."""
    items = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if limit is not None and limit > 0:
        return items[:limit]
    return items


def sync_langfuse_dataset(items: list[dict[str, Any]]) -> Any:
    """Create or update the Langfuse Dataset and upsert all evaluation items."""
    client = get_langfuse_client()
    if client is None:
        raise RuntimeError("Langfuse is not configured in .env; cannot run Langfuse Dataset eval.")

    client.create_dataset(
        name=DATASET_NAME,
        description="TriagePilot 15-item bug localization & severity classification benchmark",
        metadata={"track": "standalone-agent-2", "target_repo": "data/sample_repo"},
    )
    for row in items:
        client.create_dataset_item(
            id=row["id"],
            dataset_name=DATASET_NAME,
            input={"id": row["id"], "bug_report": row["bug_report"]},
            expected_output=row["expected"],
            metadata={
                "expected_category": row.get("expected_category", "unknown"),
                "eval_id": row["id"],
            },
        )
    client.flush()
    return client.get_dataset(DATASET_NAME)


def _extract_issue(output: Any) -> dict[str, Any] | None:
    if isinstance(output, dict):
        return output.get("issue_report")
    return None


def eval_schema_valid(*, output: Any, **kwargs: Any) -> Evaluation:
    issue = _extract_issue(output)
    if not isinstance(issue, dict):
        return Evaluation(name="schema_valid", value=0.0, comment="No issue_report dict returned")
    try:
        TriageIssueReport.model_validate(issue)
        return Evaluation(name="schema_valid", value=1.0)
    except Exception as exc:
        return Evaluation(name="schema_valid", value=0.0, comment=str(exc))


def eval_severity_exact(
    *, output: Any, expected_output: dict[str, Any] | None = None, **kwargs: Any
) -> Evaluation:
    issue = _extract_issue(output) or {}
    expected = (expected_output or {}).get("severity")
    actual = issue.get("severity")
    ok = bool(expected) and actual == expected
    return Evaluation(
        name="severity_exact",
        value=1.0 if ok else 0.0,
        comment=None if ok else f"expected={expected}, actual={actual}",
    )


def eval_component_exact(
    *, output: Any, expected_output: dict[str, Any] | None = None, **kwargs: Any
) -> Evaluation:
    issue = _extract_issue(output) or {}
    expected = (expected_output or {}).get("component")
    actual = issue.get("component")
    ok = bool(expected) and actual == expected
    return Evaluation(
        name="component_exact",
        value=1.0 if ok else 0.0,
        comment=None if ok else f"expected={expected}, actual={actual}",
    )


def eval_target_file_exact(
    *, output: Any, expected_output: dict[str, Any] | None = None, **kwargs: Any
) -> Evaluation:
    issue = _extract_issue(output) or {}
    expected = (expected_output or {}).get("target_file")
    actual = issue.get("target_file")
    ok = bool(expected) and actual == expected
    return Evaluation(
        name="target_file_exact",
        value=1.0 if ok else 0.0,
        comment=None if ok else f"expected={expected}, actual={actual}",
    )


def eval_all_fields_exact(
    *, output: Any, expected_output: dict[str, Any] | None = None, **kwargs: Any
) -> Evaluation:
    s = eval_schema_valid(output=output).value == 1.0
    sev = eval_severity_exact(output=output, expected_output=expected_output).value == 1.0
    comp = eval_component_exact(output=output, expected_output=expected_output).value == 1.0
    tf = eval_target_file_exact(output=output, expected_output=expected_output).value == 1.0
    ok = s and sev and comp and tf
    return Evaluation(name="all_fields_exact", value=1.0 if ok else 0.0)


def aggregate_run_metrics(*, item_results: list[Any], **kwargs: Any) -> list[Evaluation]:
    total = len(item_results)
    if total == 0:
        return []

    metric_names = [
        "schema_valid",
        "severity_exact",
        "component_exact",
        "target_file_exact",
        "all_fields_exact",
    ]
    averages: list[Evaluation] = []
    for metric in metric_names:
        vals = [
            float(ev.value)
            for res in item_results
            for ev in res.evaluations
            if ev.name == metric and isinstance(ev.value, (int, float))
        ]
        rate = round(sum(vals) / len(vals), 4) if vals else 0.0
        averages.append(Evaluation(name=f"avg_{metric}", value=rate))
    return averages


def run_evaluation(
    *,
    run_name: str | None = None,
    limit: int | None = None,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Run TriagePilot against the Langfuse Dataset and save structured metrics."""
    settings = get_settings()
    all_local_items = load_local_dataset()
    dataset = sync_langfuse_dataset(all_local_items)
    if limit is not None and limit > 0:
        dataset.items = dataset.items[:limit]

    resolved_run_name = run_name or f"qwen3-4b-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    records: list[dict[str, Any]] = []

    async def task_fn(*, item: Any, **kwargs: Any) -> dict[str, Any]:
        inp = item.input if isinstance(item.input, dict) else {"bug_report": str(item.input)}
        eval_id = inp.get("id", getattr(item, "id", "unknown"))
        bug_report = inp["bug_report"]
        expected_cat = (item.metadata or {}).get("expected_category", "unknown")

        started = time.perf_counter()
        result = await run_triage_async(
            bug_report,
            session_id=f"eval-{resolved_run_name}-{eval_id}",
            bug_category=expected_cat,
            trace_name=f"eval:{eval_id}",
            extra_tags=["eval", f"run:{resolved_run_name}", f"item:{eval_id}"],
        )
        elapsed_s = round(time.perf_counter() - started, 2)
        state = result["state"]

        output_payload = {
            "eval_id": eval_id,
            "session_id": result["session_id"],
            "elapsed_seconds": elapsed_s,
            "category": state.get("category"),
            "retry_count": state.get("retry_count", 0),
            "trace_steps": state.get("trace_steps", []),
            "symbol_hits_count": len(state.get("symbol_hits", [])),
            "issue_report": result.get("issue_report"),
            "error": state.get("error"),
        }
        records.append(
            {
                **output_payload,
                "expected": item.expected_output,
                "expected_category": expected_cat,
            }
        )
        return output_payload

    experiment_result = dataset.run_experiment(
        name=f"TriagePilot Eval ({settings.ollama_model})",
        run_name=resolved_run_name,
        description="Deterministic JSON schema and field-level accuracy evaluation",
        task=task_fn,
        evaluators=[
            eval_schema_valid,
            eval_severity_exact,
            eval_component_exact,
            eval_target_file_exact,
            eval_all_fields_exact,
        ],
        run_evaluators=[aggregate_run_metrics],
        max_concurrency=1,
        metadata={"model": settings.ollama_model, "recursion_limit": str(settings.graph_recursion_limit)},
    )
    flush_langfuse()

    summary: dict[str, Any] = {
        "dataset_name": DATASET_NAME,
        "run_name": experiment_result.run_name,
        "model": settings.ollama_model,
        "total_items": len(experiment_result.item_results),
        "experiment_id": experiment_result.experiment_id,
        "experiment_url": experiment_result.experiment_url,
        "aggregate_scores": {
            ev.name: ev.value for ev in experiment_result.run_evaluations
        },
        "items": [],
    }

    for rec, item_res in zip(records, experiment_result.item_results):
        scores = {ev.name: ev.value for ev in item_res.evaluations}
        comments = {ev.name: ev.comment for ev in item_res.evaluations if ev.comment}
        summary["items"].append({**rec, "scores": scores, "mismatches": comments})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TriagePilot Langfuse Dataset evaluation.")
    parser.add_argument("--run-name", type=str, default=None, help="Langfuse experiment run name.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of items.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to write JSON evaluation summary.",
    )
    args = parser.parse_args()

    summary = run_evaluation(run_name=args.run_name, limit=args.limit, output_path=args.output)
    print(f"Dataset: {summary['dataset_name']} | Run: {summary['run_name']}")
    print(f"Langfuse Experiment URL: {summary['experiment_url']}")
    print("Aggregate Scores:", json.dumps(summary["aggregate_scores"], indent=2))
    print(f"Saved report to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
