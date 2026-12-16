"""TriagePilot demo application: Streamlit UI and optional CLI mode."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.graph import run_triage
from src.config import get_settings, verify_connectivity


def load_sample_queries() -> list[dict[str, Any]]:
    """Load sample bug reports from data/sample_queries.json."""
    queries_path = PROJECT_ROOT / "data" / "sample_queries.json"
    if not queries_path.is_file():
        return []
    return json.loads(queries_path.read_text(encoding="utf-8"))


def run_cli(args: argparse.Namespace) -> int:
    """Execute TriagePilot from the command line."""
    samples = load_sample_queries()
    bug_report = args.query
    bug_category = "unknown"

    if args.sample:
        matched = next((q for q in samples if q["id"] == args.sample), None)
        if matched is None:
            valid_ids = ", ".join(q["id"] for q in samples)
            print(f"Unknown sample id '{args.sample}'. Available: {valid_ids}", file=sys.stderr)
            return 1
        bug_report = matched["bug_report"]
        bug_category = matched.get("expected_component", "unknown")

    if not bug_report:
        print("Provide either --query '...' or --sample <id>.", file=sys.stderr)
        return 1

    result = run_triage(
        bug_report,
        bug_category=bug_category,
        trace_name="triagepilot-cli",
    )
    state = result["state"]

    if args.json:
        payload = {
            "session_id": result["session_id"],
            "tools_loaded": result["tools_loaded"],
            "category": state.get("category"),
            "retry_count": state.get("retry_count"),
            "trace_steps": state.get("trace_steps"),
            "issue_report": result["issue_report"],
            "error": state.get("error"),
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"Session ID   : {result['session_id']}")
        print(f"Tools Loaded : {', '.join(result['tools_loaded'])}")
        print(f"Category     : {state.get('category')}")
        print(f"Retry Count  : {state.get('retry_count')}")
        print(f"Routing Path : {' -> '.join(state.get('trace_steps', []))}")
        print("\nValidated Issue Report:")
        print(json.dumps(result["issue_report"], indent=2))
        if state.get("error"):
            print(f"\nError: {state['error']}", file=sys.stderr)
            return 1
    return 0


def render_streamlit_app() -> None:
    """Render the interactive Streamlit TriagePilot UI."""
    import streamlit as st

    st.set_page_config(
        page_title="TriagePilot — MCP Bug Locator",
        page_icon="🛠️",
        layout="wide",
    )

    settings = get_settings()
    samples = load_sample_queries()

    st.title("TriagePilot")
    st.caption(
        "MCP-Grounded GitHub Issue Triage & Bug Locator Agent "
        f"(Ollama `{settings.ollama_model}` · LangGraph `recursion_limit={settings.graph_recursion_limit}` · Langfuse v5)"
    )

    with st.sidebar:
        st.header("Runtime Configuration")
        st.markdown(
            f"- **Model:** `{settings.ollama_model}` (`num_ctx={settings.ollama_num_ctx}`)\n"
            f"- **Target Repo:** `{settings.sample_repo_path.name}`\n"
            f"- **Recursion Limit:** `{settings.graph_recursion_limit}`\n"
            f"- **Langfuse:** `{'Configured' if settings.langfuse_configured else 'Not configured'}`\n"
            "- **Active MCP Tools (≤ 4):** `git_log`, `git_diff`, `search_code_symbol`, `draft_issue_json`"
        )
        if st.button("Verify Connectivity"):
            with st.spinner("Checking Ollama & Langfuse..."):
                st.session_state["connectivity_report"] = verify_connectivity()
        if "connectivity_report" in st.session_state:
            st.json(st.session_state["connectivity_report"])

    sample_labels = ["Custom bug report..."] + [
        f"{q['id']}: {q['title']}" for q in samples
    ]
    selected_label = st.selectbox("Load Sample Bug Report", sample_labels)

    selected_sample: dict[str, Any] | None = None
    if selected_label != "Custom bug report...":
        sample_id = selected_label.split(":", 1)[0]
        selected_sample = next((q for q in samples if q["id"] == sample_id), None)

    default_text = selected_sample["bug_report"] if selected_sample else ""
    bug_report = st.text_area(
        "Incoming Bug Report",
        value=default_text,
        height=110,
        placeholder="Paste a bug report or select a sample query above...",
    )

    if selected_sample:
        with st.expander("Sample Expected Ground Truth", expanded=False):
            st.json(
                {
                    "expected_category": selected_sample.get("expected_category"),
                    "expected_component": selected_sample.get("expected_component"),
                    "expected_target_file": selected_sample.get("expected_target_file"),
                }
            )

    if st.button("Run TriagePilot", type="primary", disabled=not bug_report.strip()):
        bug_cat = selected_sample.get("expected_component", "unknown") if selected_sample else "unknown"
        with st.spinner("Running LangGraph + MCP investigation..."):
            result = run_triage(
                bug_report.strip(),
                bug_category=bug_cat,
                trace_name="triagepilot-streamlit",
            )
            st.session_state["last_result"] = result

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        state = result["state"]
        issue = result.get("issue_report") or {}

        st.divider()
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Category", state.get("category", "—"))
        col2.metric("Severity", issue.get("severity", "—"))
        col3.metric("Component", issue.get("component", "—"))
        col4.metric("Retries", str(state.get("retry_count", 0)))
        col5.metric("Langfuse Session", result.get("session_id", "—"))

        if state.get("error"):
            st.error(f"Triage Error: {state['error']}")

        left, right = st.columns([1.15, 1])
        with left:
            st.subheader("Validated Issue Report JSON")
            if issue:
                st.success(f"Target File: `{issue.get('target_file')}`")
                st.json(issue)
            else:
                st.warning("No validated issue report was produced.")

        with right:
            st.subheader("Routing Steps & Evidence")
            st.markdown("**Graph Trace Steps:**")
            for idx, step in enumerate(state.get("trace_steps", []), start=1):
                st.markdown(f"{idx}. `{step}`")

            st.markdown(f"**Active MCP Tools ({len(result.get('tools_loaded', []))}):** `{', '.join(result.get('tools_loaded', []))}`")

            with st.expander(f"Matched Code Symbols ({len(state.get('symbol_hits', []))})", expanded=True):
                hits = state.get("symbol_hits", [])
                if hits:
                    st.json(hits)
                else:
                    st.info("No symbol hits returned.")

            with st.expander("Git History Context (mcp-server-git)", expanded=bool(state.get("git_context"))):
                git_ctx = state.get("git_context")
                if git_ctx:
                    st.code(git_ctx, language="diff")
                else:
                    st.info("Skipped git history inspection (non-regression route).")


def _parse_cli_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TriagePilot CLI & Streamlit Demo App")
    parser.add_argument("--cli", action="store_true", help="Run in headless CLI mode.")
    parser.add_argument("--query", type=str, default="", help="Bug report text to triage.")
    parser.add_argument("--sample", type=str, default="", help="Sample query ID from data/sample_queries.json (e.g., q-01).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output in CLI mode.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    if "--cli" in sys.argv or "--help" in sys.argv or "-h" in sys.argv:
        cli_args = _parse_cli_args(sys.argv[1:])
        raise SystemExit(run_cli(cli_args))
    render_streamlit_app()
