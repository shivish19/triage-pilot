"""LangGraph Conditional Router + Retry Graph for TriagePilot."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import END, START, StateGraph
from langgraph.managed import RemainingSteps
from pydantic import BaseModel, Field

from src.agent.mcp_server import RepoComponent, SeverityLevel
from src.config import (
    build_langfuse_config,
    flush_langfuse,
    get_llm,
    get_settings,
)
from src.prompts import (
    BROADENER_PROMPT_NAME,
    CLASSIFIER_PROMPT_NAME,
    DRAFTER_PROMPT_NAME,
    get_compiled_prompt,
)

BugCategory = Literal["regression", "runtime_logic", "ui_api", "config_build"]

ALLOWED_GIT_TOOLS = {"git_log", "git_diff"}
ALLOWED_TRIAGE_TOOLS = {"search_code_symbol", "draft_issue_json"}
MAX_ACTIVE_TOOLS = 4

_REGRESSION_HINT_RE = re.compile(
    r"\b(regression|recent commit|yesterday|last commit|after .*refactor|since .*refactor|after .*commit)\b",
    re.IGNORECASE,
)
_SUPPORTED_EXTS = {".ts", ".tsx", ".js", ".jsx"}


class AgentState(TypedDict):
    """Explicit LangGraph state for TriagePilot issue triage."""

    bug_report: str
    category: BugCategory
    search_query: str
    file_ext: str | None
    git_context: str
    symbol_hits: list[dict[str, Any]]
    retry_count: int
    issue_report: dict[str, Any] | None
    error: str | None
    trace_steps: list[str]
    remaining_steps: RemainingSteps


class ClassifyOutput(BaseModel):
    """Structured output schema for classify_and_extract."""

    category: BugCategory = Field(description="Bug category classification.")
    search_query: str = Field(
        description="1-2 concise technical keywords or symbol identifier."
    )
    file_ext: Literal[".ts", ".tsx", ".js", ""] = Field(
        default="",
        description="Optional file extension filter (.ts, .tsx, .js, or empty).",
    )


class DraftIssueOutput(BaseModel):
    """Structured output schema for draft_issue."""

    severity: SeverityLevel
    component: RepoComponent
    target_file: str
    summary: str
    rationale: str


class BroadenQueryOutput(BaseModel):
    """Structured output schema for broaden_search."""

    keyword: str = Field(
        description="Single 1-2 word domain keyword (e.g., 'promo', 'stripe', 'search', 'checkout')."
    )


def _parse_mcp_tool_output(raw_output: Any) -> Any:
    """Extract JSON or plain text from LangChain MCP tool outputs."""
    if isinstance(raw_output, dict):
        return raw_output
    if isinstance(raw_output, list):
        text_parts: list[str] = []
        for item in raw_output:
            if isinstance(item, dict) and "text" in item:
                text_parts.append(str(item["text"]))
            else:
                text_parts.append(str(item))
        joined = "\n".join(text_parts).strip()
        try:
            return json.loads(joined)
        except json.JSONDecodeError:
            return joined
    if isinstance(raw_output, str):
        stripped = raw_output.strip()
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
    return raw_output


def _list_repo_source_files(repo_root: Path) -> list[str]:
    src_dir = repo_root / "src"
    if not src_dir.is_dir():
        return []
    return sorted(
        p.relative_to(repo_root).as_posix()
        for p in src_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTS
    )


def _clean_search_query(raw: str, max_terms: int = 3) -> str:
    tokens = re.findall(r"[A-Za-z0-9_.-]+", raw.strip())
    stopwords = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "after",
        "since",
        "when",
        "we",
        "are",
        "is",
        "you",
        "your",
        "use",
        "try",
        "here",
        "bug",
        "error",
        "issue",
        "commit",
        "recent",
        "refactor",
        "fails",
        "failing",
    }
    filtered = [t for t in tokens if t.lower() not in stopwords]
    chosen = (filtered or tokens)[:max_terms]
    return " ".join(chosen)


def _fallback_domain_keyword(bug_report: str, failed_query: str) -> str:
    domain_terms = [
        "promo",
        "discount",
        "tax",
        "order",
        "jwt",
        "bearer",
        "token",
        "session",
        "stripe",
        "refund",
        "webhook",
        "retry",
        "checkout",
        "cart",
        "catalog",
        "search",
        "cors",
        "port",
        "env",
    ]
    report_lower = bug_report.lower()
    failed_lower = failed_query.lower()
    for term in domain_terms:
        if term in report_lower and term not in failed_lower:
            return term
    for term in domain_terms:
        if term in report_lower:
            return term
    words = [w for w in re.findall(r"[A-Za-z]{3,}", report_lower) if w not in failed_lower]
    return words[0] if words else "order"


def build_triage_graph(tools: dict[str, BaseTool], repo_root: Path) -> Any:
    """Construct and compile the LangGraph Conditional Router + Retry Graph."""
    valid_files = _list_repo_source_files(repo_root)
    valid_files_text = "\n".join(f"- {f}" for f in valid_files)

    async def classify_and_extract(
        state: AgentState, config: RunnableConfig
    ) -> dict[str, Any]:
        prompt_text, _ = get_compiled_prompt(
            CLASSIFIER_PROMPT_NAME, {"bug_report": state["bug_report"]}
        )
        llm = get_llm(temperature=0.0, reasoning=False).with_structured_output(
            ClassifyOutput
        )
        result: ClassifyOutput = await llm.ainvoke(prompt_text, config=config)

        category = result.category
        if category != "regression" and _REGRESSION_HINT_RE.search(state["bug_report"]):
            category = "regression"

        cleaned_query = _clean_search_query(result.search_query, max_terms=3)
        ext = result.file_ext.strip() or None
        return {
            "category": category,
            "search_query": cleaned_query,
            "file_ext": ext,
            "trace_steps": [*state.get("trace_steps", []), f"classify_and_extract({category}, q='{cleaned_query}')"],
        }

    def route_after_classify(state: AgentState) -> Literal["inspect_git_history", "lookup_symbol"]:
        if state["category"] == "regression" or _REGRESSION_HINT_RE.search(state["bug_report"]):
            return "inspect_git_history"
        return "lookup_symbol"

    async def inspect_git_history(
        state: AgentState, config: RunnableConfig
    ) -> dict[str, Any]:
        git_log_raw = await tools["git_log"].ainvoke(
            {"repo_path": str(repo_root), "max_count": 5},
            config=config,
        )
        git_diff_raw = await tools["git_diff"].ainvoke(
            {"repo_path": str(repo_root), "target": "HEAD~4", "context_lines": 2},
            config=config,
        )
        log_text = str(_parse_mcp_tool_output(git_log_raw))[:1400]
        diff_text = str(_parse_mcp_tool_output(git_diff_raw))[:1800]
        combined = f"Recent Commits:\n{log_text}\n\nRecent Diff (vs HEAD~4):\n{diff_text}"
        return {
            "git_context": combined,
            "trace_steps": [*state.get("trace_steps", []), "inspect_git_history"],
        }

    async def lookup_symbol(
        state: AgentState, config: RunnableConfig
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": state["search_query"]}
        if state.get("file_ext"):
            payload["file_ext"] = state["file_ext"]

        raw_out = await tools["search_code_symbol"].ainvoke(payload, config=config)
        parsed = _parse_mcp_tool_output(raw_out)
        hits = parsed.get("hits", []) if isinstance(parsed, dict) else []
        return {
            "symbol_hits": hits,
            "trace_steps": [
                *state.get("trace_steps", []),
                f"lookup_symbol(q='{state['search_query']}', ext={state.get('file_ext')}, hits={len(hits)})",
            ],
        }

    def route_after_lookup(state: AgentState) -> Literal["broaden_search", "draft_issue"]:
        has_budget = state.get("remaining_steps", 0) >= 4
        if not state.get("symbol_hits") and state.get("retry_count", 0) < 1 and has_budget:
            return "broaden_search"
        return "draft_issue"

    async def broaden_search(
        state: AgentState, config: RunnableConfig
    ) -> dict[str, Any]:
        prompt_text, _ = get_compiled_prompt(
            BROADENER_PROMPT_NAME,
            {
                "bug_report": state["bug_report"],
                "failed_query": state["search_query"],
            },
        )
        llm = get_llm(temperature=0.0, reasoning=False).with_structured_output(
            BroadenQueryOutput
        )
        result: BroadenQueryOutput = await llm.ainvoke(prompt_text, config=config)
        broadened = _clean_search_query(result.keyword, max_terms=2)

        if (
            not broadened
            or broadened.lower() == state["search_query"].lower()
            or len(broadened) < 3
        ):
            broadened = _fallback_domain_keyword(state["bug_report"], state["search_query"])

        return {
            "search_query": broadened,
            "file_ext": None,
            "retry_count": state.get("retry_count", 0) + 1,
            "trace_steps": [*state.get("trace_steps", []), f"broaden_search(q='{broadened}')"],
        }

    async def draft_issue(
        state: AgentState, config: RunnableConfig
    ) -> dict[str, Any]:
        hits_summary = json.dumps(state.get("symbol_hits", [])[:6], indent=2)
        git_ctx = state.get("git_context") or "None (non-regression path)."

        prompt_text, _ = get_compiled_prompt(
            DRAFTER_PROMPT_NAME,
            {
                "valid_files": valid_files_text,
                "bug_report": state["bug_report"],
                "category": state["category"],
                "git_context": git_ctx,
                "symbol_hits": hits_summary,
            },
        )
        llm = get_llm(temperature=0.0, reasoning=False).with_structured_output(
            DraftIssueOutput
        )
        candidate: DraftIssueOutput = await llm.ainvoke(prompt_text, config=config)

        tool_args = candidate.model_dump()
        try:
            drafted_raw = await tools["draft_issue_json"].ainvoke(tool_args, config=config)
            drafted = _parse_mcp_tool_output(drafted_raw)
            if not isinstance(drafted, dict):
                raise ValueError(f"Unexpected draft_issue_json output: {drafted}")
            return {
                "issue_report": drafted,
                "error": None,
                "trace_steps": [*state.get("trace_steps", []), "draft_issue"],
            }
        except Exception as exc:
            hits = state.get("symbol_hits", [])
            if hits and hits[0].get("file") in valid_files:
                tool_args["target_file"] = hits[0]["file"]
                try:
                    drafted_raw = await tools["draft_issue_json"].ainvoke(tool_args, config=config)
                    drafted = _parse_mcp_tool_output(drafted_raw)
                    if isinstance(drafted, dict):
                        return {
                            "issue_report": drafted,
                            "error": None,
                            "trace_steps": [*state.get("trace_steps", []), "draft_issue(snapped)"],
                        }
                except Exception as retry_exc:
                    exc = retry_exc

            return {
                "issue_report": None,
                "error": str(exc),
                "trace_steps": [*state.get("trace_steps", []), "draft_issue(error)"],
            }

    builder = StateGraph(AgentState)
    builder.add_node("classify_and_extract", classify_and_extract)
    builder.add_node("inspect_git_history", inspect_git_history)
    builder.add_node("lookup_symbol", lookup_symbol)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("draft_issue", draft_issue)

    builder.add_edge(START, "classify_and_extract")
    builder.add_conditional_edges(
        "classify_and_extract",
        route_after_classify,
        {
            "inspect_git_history": "inspect_git_history",
            "lookup_symbol": "lookup_symbol",
        },
    )
    builder.add_edge("inspect_git_history", "lookup_symbol")
    builder.add_conditional_edges(
        "lookup_symbol",
        route_after_lookup,
        {
            "broaden_search": "broaden_search",
            "draft_issue": "draft_issue",
        },
    )
    builder.add_edge("broaden_search", "lookup_symbol")
    builder.add_edge("draft_issue", END)

    return builder.compile()


def _create_mcp_client() -> tuple[MultiServerMCPClient, Path]:
    settings = get_settings()
    repo_root = settings.sample_repo_path.resolve()
    git_bin = str(Path(sys.executable).parent / "mcp-server-git")

    client = MultiServerMCPClient(
        {
            "git": {
                "transport": "stdio",
                "command": git_bin,
                "args": ["--repository", str(repo_root)],
            },
            "triage_tools": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", "src.agent.mcp_server"],
                "cwd": str(settings.project_root),
            },
        }
    )
    return client, repo_root


async def run_triage_async(
    bug_report: str,
    *,
    session_id: str | None = None,
    bug_category: str = "unknown",
    trace_name: str = "triagepilot-run",
    extra_tags: list[str] | None = None,
) -> dict[str, Any]:
    """Execute TriagePilot over persistent stdio MCP sessions with Langfuse tracing."""
    resolved_session_id, config = build_langfuse_config(
        session_id=session_id,
        bug_category=bug_category,
        trace_name=trace_name,
        extra_tags=extra_tags,
    )
    client, repo_root = _create_mcp_client()

    try:
        async with client.session("git") as git_sess, client.session("triage_tools") as triage_sess:
            git_tools = await load_mcp_tools(git_sess)
            triage_tools = await load_mcp_tools(triage_sess)

            active_tools: dict[str, BaseTool] = {}
            for tool in git_tools:
                if tool.name in ALLOWED_GIT_TOOLS:
                    active_tools[tool.name] = tool
            for tool in triage_tools:
                if tool.name in ALLOWED_TRIAGE_TOOLS:
                    active_tools[tool.name] = tool

            if len(active_tools) > MAX_ACTIVE_TOOLS or len(active_tools) < 4:
                raise RuntimeError(
                    f"Expected <= {MAX_ACTIVE_TOOLS} active tools (all 4 required), got {sorted(active_tools)}"
                )

            graph = build_triage_graph(active_tools, repo_root)
            initial_state: dict[str, Any] = {
                "bug_report": bug_report,
                "category": "runtime_logic",
                "search_query": "",
                "file_ext": None,
                "git_context": "",
                "symbol_hits": [],
                "retry_count": 0,
                "issue_report": None,
                "error": None,
                "trace_steps": [],
            }
            final_state = await graph.ainvoke(initial_state, config=config)

        return {
            "session_id": resolved_session_id,
            "tools_loaded": sorted(active_tools.keys()),
            "issue_report": final_state.get("issue_report"),
            "state": final_state,
        }
    finally:
        flush_langfuse()


def run_triage(
    bug_report: str,
    *,
    session_id: str | None = None,
    bug_category: str = "unknown",
    trace_name: str = "triagepilot-run",
    extra_tags: list[str] | None = None,
) -> dict[str, Any]:
    """Synchronous wrapper around run_triage_async."""
    return asyncio.run(
        run_triage_async(
            bug_report,
            session_id=session_id,
            bug_category=bug_category,
            trace_name=trace_name,
            extra_tags=extra_tags,
        )
    )
