"""Versioned prompts for TriagePilot mirrored in Langfuse Prompt Management."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.config import get_langfuse_client

PROMPT_VERSION = "v1"

CLASSIFIER_PROMPT_NAME = "triagepilot-classifier"
BROADENER_PROMPT_NAME = "triagepilot-broadener"
DRAFTER_PROMPT_NAME = "triagepilot-drafter"

CLASSIFIER_PROMPT = """You are TriagePilot's bug classifier and code-symbol query extractor.

Given a bug report, return:
1. category: one of:
   - "regression": mentions a recent commit, refactor, yesterday's change, "since", or something that used to work.
   - "ui_api": React UI components, button/cart interactions, HTTP routes, or API request/response handling.
   - "config_build": environment variables, CORS, PORT, dotenv, config loading, or build/tsconfig issues.
   - "runtime_logic": calculation, webhook, auth, search, or backend logic bugs without mentioning a recent change.
2. search_query: EXACTLY 1 or 2 short technical keywords or a camelCase/PascalCase symbol name to look up in the codebase.
   DO NOT copy the full sentence or include filler words like "recent", "commit", "error", "bug", "fails".
   Examples:
   - "promo discount inflated after recent commit" -> "promo discount"
   - "expired JWT tokens pass and lowercase bearer returns 401" -> "bearer token"
   - "double-clicking Complete Checkout button submits twice" -> "CheckoutButton"
   - "CORS_ORIGINS with spaces fails and PORT=0 falls back" -> "parseCorsOrigins"
3. file_ext: optional extension filter (".ts", ".tsx", ".js", or "" if unsure).

Bug report:
{{bug_report}}"""

BROADENER_PROMPT = """Your previous code symbol search returned zero hits.
Return a single broader 1-word or 2-word domain keyword to search in a TypeScript/JavaScript e-commerce repository (modules: auth, orders, payments, search, components, config).

Rules:
- Pick ONE core noun or identifier present in or directly implied by the bug report (e.g., "promo", "jwt", "stripe", "refund", "checkout", "cart", "catalog", "search", "cors", "session", "retry", "order").
- Do NOT write a sentence or conversational text.
- Do NOT repeat the failed query verbatim.

Bug report:
{{bug_report}}

Failed query:
{{failed_query}}"""

DRAFTER_PROMPT = """You are TriagePilot's issue report drafter. Produce a strictly grounded triage decision using ONLY the observed repository evidence below.

Allowed severity values (evaluate top-down and pick the HIGHEST matching tier):
- "critical": security/auth bypass (e.g., expired JWT accepted or failing to throw TokenExpiredError, expired/revoked session stays active) OR financial/ledger corruption (e.g., refund adds instead of subtracting, duplicate refund applied). Critical overrides high/medium even when Error classes or webhooks are mentioned.
- "high": duplicate checkout/order submissions, broken checkout or order creation/ownership checks, wrong order totals/tax/discounts, webhook signature verification failure, unhandled server TypeError/crash, or search returning empty/wrong results for valid queries.
- "medium": non-crashing UI display defect (e.g., stale subtotal label), case-sensitive Bearer header rejection (401), background retry queue backoff/iteration bug, or production config parsing bug (e.g., untrimmed CORS_ORIGINS, PORT=0 fallback).
- "low": explicitly minor cosmetic UI quirk (e.g., counter 0/-1) or low-impact local/test-only config quirk (e.g., RATE_LIMIT_MAX=0).

Allowed component values:
- "auth", "orders", "payments", "ui-cart", "search", "config"

Valid repository file paths:
{{valid_files}}

Bug report:
{{bug_report}}

Category: {{category}}

Git history evidence:
{{git_context}}

Matched code symbols:
{{symbol_hits}}

Return:
- severity: one of critical, high, medium, low
- component: one of auth, orders, payments, ui-cart, search, config
- target_file: exact path from the valid repository file paths above (prefer the matched symbol file or changed git file)
- summary: concise one-sentence summary (10-300 chars)
- rationale: evidence-backed explanation citing exact observed symbols, files, or commits (10-800 chars)"""


@dataclass(frozen=True)
class PromptSpec:
    """Metadata and fallback template for a versioned prompt."""

    name: str
    template: str
    version_tag: str = PROMPT_VERSION


PROMPT_REGISTRY: dict[str, PromptSpec] = {
    CLASSIFIER_PROMPT_NAME: PromptSpec(CLASSIFIER_PROMPT_NAME, CLASSIFIER_PROMPT),
    BROADENER_PROMPT_NAME: PromptSpec(BROADENER_PROMPT_NAME, BROADENER_PROMPT),
    DRAFTER_PROMPT_NAME: PromptSpec(DRAFTER_PROMPT_NAME, DRAFTER_PROMPT),
}


def _render_mustache(template: str, variables: dict[str, str]) -> str:
    rendered = template
    for key, value in variables.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", value)
    return rendered


def sync_prompts_to_langfuse(label: str = "production") -> dict[str, int]:
    """Push all versioned local prompt templates to Langfuse Prompt Management."""
    client = get_langfuse_client()
    if client is None:
        raise RuntimeError("Langfuse is not configured in .env.")

    versions: dict[str, int] = {}
    for spec in PROMPT_REGISTRY.values():
        prompt_client = client.create_prompt(
            name=spec.name,
            prompt=spec.template,
            type="text",
            labels=[label],
            tags=["triagepilot", spec.version_tag],
            config={"version_tag": spec.version_tag},
            commit_message=f"Sync {spec.name} ({spec.version_tag})",
        )
        versions[spec.name] = getattr(prompt_client, "version", 1)
    client.flush()
    return versions


def get_compiled_prompt(
    name: str,
    variables: dict[str, str],
    *,
    label: str = "production",
) -> tuple[str, dict[str, Any]]:
    """Fetch a prompt from Langfuse Prompt Management (with local fallback) and compile it."""
    spec = PROMPT_REGISTRY[name]
    client = get_langfuse_client()

    if client is not None:
        try:
            prompt_client = client.get_prompt(
                name,
                label=label,
                type="text",
                cache_ttl_seconds=300,
                fallback=spec.template,
            )
            compiled = prompt_client.compile(**variables)
            meta = {
                "prompt_name": name,
                "prompt_version": getattr(prompt_client, "version", spec.version_tag),
                "prompt_source": "langfuse" if not getattr(prompt_client, "is_fallback", False) else "fallback",
            }
            return compiled, meta
        except Exception:
            pass

    return _render_mustache(spec.template, variables), {
        "prompt_name": name,
        "prompt_version": spec.version_tag,
        "prompt_source": "local_fallback",
    }
