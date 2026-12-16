"""Central configuration for TriagePilot: Ollama LLM, Langfuse v5 tracing, and paths."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langfuse import Langfuse, get_client
from langfuse.langchain import CallbackHandler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

_PLACEHOLDER_PREFIXES = ("pk-lf-your-", "sk-lf-your-", "")


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    project_root: Path = PROJECT_ROOT
    sample_repo_path: Path = PROJECT_ROOT / os.getenv("SAMPLE_REPO_PATH", "data/sample_repo")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen3:4b")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
    graph_recursion_limit: int = int(os.getenv("GRAPH_RECURSION_LIMIT", "6"))
    langfuse_public_key: str = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    langfuse_secret_key: str = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    langfuse_host: str = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com").strip()

    @property
    def langfuse_configured(self) -> bool:
        """Return True when real Langfuse API keys are present."""
        return (
            bool(self.langfuse_public_key)
            and bool(self.langfuse_secret_key)
            and not self.langfuse_public_key.startswith(_PLACEHOLDER_PREFIXES[:2])
            and not self.langfuse_secret_key.startswith(_PLACEHOLDER_PREFIXES[:2])
        )


def get_settings() -> Settings:
    """Reload .env and return a fresh Settings instance."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings()


def get_llm(
    temperature: float = 0.0,
    reasoning: bool = False,
) -> ChatOllama:
    """Return a configured local Ollama chat model with num_ctx=8192."""
    settings = get_settings()
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        num_ctx=settings.ollama_num_ctx,
        temperature=temperature,
        reasoning=reasoning,
    )


def get_langfuse_client() -> Langfuse | None:
    """Return the shared Langfuse v5 client if credentials are configured."""
    settings = get_settings()
    if not settings.langfuse_configured:
        return None
    return get_client()


def build_langfuse_config(
    *,
    session_id: str | None = None,
    bug_category: str = "unknown",
    trace_name: str = "triagepilot-run",
    extra_tags: list[str] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build a LangChain runnable config with Langfuse CallbackHandler, session_id, and tags."""
    settings = get_settings()
    resolved_session_id = session_id or f"triage-{uuid.uuid4().hex[:12]}"

    tags = ["triagepilot", "standalone-agent", settings.ollama_model]
    if bug_category and bug_category != "unknown":
        tags.append(f"category:{bug_category}")
    if extra_tags:
        tags.extend(extra_tags)

    metadata: dict[str, Any] = {
        "track": "standalone-agent-2",
        "model": settings.ollama_model,
        "bug_category": bug_category,
        "langfuse_session_id": resolved_session_id,
        "langfuse_tags": list(dict.fromkeys(tags)),
        "langfuse_trace_name": trace_name,
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    callbacks = []
    if settings.langfuse_configured:
        callbacks.append(CallbackHandler())

    config: dict[str, Any] = {
        "recursion_limit": settings.graph_recursion_limit,
        "metadata": metadata,
        "tags": list(dict.fromkeys(tags)),
    }
    if callbacks:
        config["callbacks"] = callbacks

    return resolved_session_id, config


def flush_langfuse() -> None:
    """Flush pending Langfuse spans/traces before exiting CLI or eval scripts."""
    client = get_langfuse_client()
    if client is not None:
        client.flush()


def verify_connectivity() -> dict[str, Any]:
    """Check Ollama server, target model presence, and Langfuse Cloud auth."""
    settings = get_settings()
    report: dict[str, Any] = {
        "ollama_url": settings.ollama_base_url,
        "ollama_model": settings.ollama_model,
        "ollama_reachable": False,
        "model_available": False,
        "langfuse_host": settings.langfuse_host,
        "langfuse_configured": settings.langfuse_configured,
        "langfuse_auth_ok": False,
    }

    try:
        resp = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=5.0)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        report["ollama_reachable"] = True
        report["available_models"] = models
        report["model_available"] = any(
            m == settings.ollama_model or m.startswith(f"{settings.ollama_model}:")
            for m in models
        )
    except Exception as exc:
        report["ollama_error"] = str(exc)

    if settings.langfuse_configured:
        try:
            client = get_langfuse_client()
            report["langfuse_auth_ok"] = bool(client and client.auth_check())
        except Exception as exc:
            report["langfuse_error"] = str(exc)
    else:
        report["langfuse_error"] = (
            "LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY not set in .env yet."
        )

    return report


if __name__ == "__main__":
    import json

    print(json.dumps(verify_connectivity(), indent=2))
 