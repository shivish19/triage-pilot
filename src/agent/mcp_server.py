"""Custom local FastMCP stdio server exposing symbol search and strict issue drafting tools."""

from __future__ import annotations

import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastmcp import FastMCP
from pydantic import BaseModel, Field, field_validator

from src.config import get_settings

SeverityLevel = Literal["critical", "high", "medium", "low"]
RepoComponent = Literal["auth", "orders", "payments", "ui-cart", "search", "config"]

_TS_INDEXER_PATH = Path(__file__).resolve().parent / "ts_indexer.ts"
_SUPPORTED_EXTS = {".ts", ".tsx", ".js", ".jsx"}
_SKIP_DIRS = {"node_modules", ".git", "dist", "build", ".next", "coverage"}

mcp = FastMCP(
    name="triagepilot-tools",
    instructions=(
        "Local repository symbol lookup and strict issue report validation tools "
        "for TriagePilot."
    ),
)


class TriageIssueReport(BaseModel):
    """Strictly validated structured issue report returned by draft_issue_json."""

    severity: SeverityLevel = Field(
        description="Issue severity: critical, high, medium, or low."
    )
    component: RepoComponent = Field(
        description="Affected repository component: auth, orders, payments, ui-cart, search, or config."
    )
    target_file: str = Field(
        min_length=1,
        description="Exact relative path inside data/sample_repo, e.g. src/orders/orderCalculator.ts.",
    )
    summary: str = Field(
        min_length=10,
        max_length=300,
        description="Concise one-sentence summary of the bug.",
    )
    rationale: str = Field(
        min_length=10,
        max_length=800,
        description="Evidence-backed rationale citing observed symbols, files, or commits.",
    )

    @field_validator("severity", mode="before")
    @classmethod
    def _normalize_severity(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("component", mode="before")
    @classmethod
    def _normalize_component(cls, value: Any) -> Any:
        if isinstance(value, str):
            cleaned = value.strip().lower()
            aliases = {
                "components": "ui-cart",
                "ui": "ui-cart",
                "cart": "ui-cart",
                "checkout": "ui-cart",
            }
            return aliases.get(cleaned, cleaned)
        return value

    @field_validator("target_file")
    @classmethod
    def _validate_target_file_exists(cls, value: str) -> str:
        normalized = value.strip().replace("\\", "/").lstrip("./")
        if normalized.startswith("data/sample_repo/"):
            normalized = normalized[len("data/sample_repo/") :]

        repo_root = get_settings().sample_repo_path.resolve()
        candidate = (repo_root / normalized).resolve()
        if not str(candidate).startswith(str(repo_root)) or not candidate.is_file():
            valid_files = sorted(
                p.relative_to(repo_root).as_posix()
                for p in (repo_root / "src").rglob("*")
                if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTS
            )
            raise ValueError(
                f"target_file '{value}' does not exist inside sample_repo. "
                f"Valid files: {', '.join(valid_files)}"
            )
        return normalized


def _split_tokens(text: str) -> list[str]:
    """Split identifiers (camelCase, PascalCase, snake_case, kebab-case) into lowercase tokens."""
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return re.findall(r"[a-z0-9]+", expanded.lower())


def _normalize_ext(file_ext: str | None) -> str | None:
    if not file_ext:
        return None
    cleaned = file_ext.strip().lower()
    if not cleaned:
        return None
    return cleaned if cleaned.startswith(".") else f".{cleaned}"


def _regex_fallback_index(repo_root: Path) -> list[dict[str, Any]]:
    """Pure-Python fallback indexer if Node/TypeScript Compiler API is unavailable."""
    src_root = repo_root / "src" if (repo_root / "src").is_dir() else repo_root
    pattern = re.compile(
        r"^(?:export\s+)?(?:async\s+)?(?:function|class|interface|type|enum|const)\s+([A-Za-z_][A-Za-z0-9_]*)"
    )
    symbols: list[dict[str, Any]] = []
    for path in sorted(src_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _SUPPORTED_EXTS:
            continue
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        rel = path.relative_to(repo_root).as_posix()
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            match = pattern.match(line.strip())
            if match:
                symbols.append(
                    {
                        "file": rel,
                        "symbol": match.group(1),
                        "kind": "symbol",
                        "line": idx,
                        "end_line": idx,
                        "exported": line.lstrip().startswith("export "),
                        "signature": line.strip()[:140],
                    }
                )
    return symbols


@lru_cache(maxsize=4)
def _load_symbol_index(repo_root_str: str) -> tuple[dict[str, Any], ...]:
    """Run ts_indexer.ts once per repo path and cache extracted AST symbols."""
    repo_root = Path(repo_root_str)
    try:
        proc = subprocess.run(
            ["node", str(_TS_INDEXER_PATH), "--repo", str(repo_root)],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        payload = json.loads(proc.stdout)
        return tuple(payload.get("symbols", []))
    except Exception:
        return tuple(_regex_fallback_index(repo_root))


def _score_symbol(entry: dict[str, Any], raw_query: str, query_tokens: list[str]) -> int:
    """Return a positive relevance score if all query tokens match, else 0."""
    symbol_text = str(entry.get("symbol", ""))
    file_text = str(entry.get("file", ""))
    signature_text = str(entry.get("signature", ""))

    symbol_lower = symbol_text.lower()
    query_lower = raw_query.strip().lower()

    haystack_tokens = set(
        _split_tokens(symbol_text)
        + _split_tokens(file_text)
        + _split_tokens(signature_text)
    )
    haystack_joined = f"{symbol_text} {file_text} {signature_text}".lower()

    if not all(tok in haystack_tokens or tok in haystack_joined for tok in query_tokens):
        return 0

    score = 10
    if symbol_lower == query_lower:
        score += 100
    elif query_lower in symbol_lower:
        score += 50
    elif query_lower in file_text.lower():
        score += 30

    symbol_tokens = set(_split_tokens(symbol_text))
    file_tokens = set(_split_tokens(file_text))
    score += sum(15 for tok in query_tokens if tok in symbol_tokens)
    score += sum(8 for tok in query_tokens if tok in file_tokens)
    if entry.get("exported"):
        score += 3
    return score


@mcp.tool()
def search_code_symbol(query: str, file_ext: str | None = None) -> dict[str, Any]:
    """Search TypeScript/JavaScript symbols (functions, classes, interfaces, React components).

    Args:
        query: Symbol name, identifier, or keyword (e.g., 'applyPromoDiscount', 'jwt', 'CheckoutButton').
        file_ext: Optional extension filter such as '.ts', '.tsx', or '.js'.

    Returns:
        Dictionary containing the query, match count, and up to 10 ranked symbol hits
        with file paths, symbol names, line numbers, and signatures.
    """
    settings = get_settings()
    repo_root = settings.sample_repo_path.resolve()
    ext_filter = _normalize_ext(file_ext)
    query_tokens = _split_tokens(query)

    if not query_tokens:
        return {"query": query, "file_ext": ext_filter, "count": 0, "hits": []}

    symbols = _load_symbol_index(str(repo_root))
    scored: list[tuple[int, dict[str, Any]]] = []

    for entry in symbols:
        file_path = str(entry.get("file", ""))
        if ext_filter and not file_path.lower().endswith(ext_filter):
            continue
        score = _score_symbol(entry, query, query_tokens)
        if score > 0:
            scored.append((score, entry))

    scored.sort(key=lambda pair: (-pair[0], pair[1]["file"], pair[1]["line"]))
    top_hits = [item for _, item in scored[:10]]
    return {
        "query": query,
        "file_ext": ext_filter,
        "count": len(top_hits),
        "hits": top_hits,
    }


@mcp.tool()
def draft_issue_json(
    severity: str,
    component: str,
    target_file: str,
    summary: str,
    rationale: str,
) -> dict[str, Any]:
    """Validate and emit a structured TriagePilot JSON issue report.

    Args:
        severity: One of 'critical', 'high', 'medium', or 'low'.
        component: One of 'auth', 'orders', 'payments', 'ui-cart', 'search', or 'config'.
        target_file: Existing relative file path inside data/sample_repo (e.g., 'src/auth/jwtVerifier.ts').
        summary: Short one-sentence bug summary (10-300 chars).
        rationale: Evidence-backed explanation citing observed symbols, files, or commits.
    """
    report = TriageIssueReport(
        severity=severity,  # type: ignore[arg-type]
        component=component,  # type: ignore[arg-type]
        target_file=target_file,
        summary=summary.strip(),
        rationale=rationale.strip(),
    )
    return report.model_dump()


if __name__ == "__main__":
    mcp.run(transport="stdio", show_banner=False)
