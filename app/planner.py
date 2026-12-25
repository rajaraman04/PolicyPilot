"""Node 1: Planner.

Decomposes a question into the minimal set of self-contained retrieval
sub-queries. Single-topic questions yield exactly one sub-query (so behaviour is
unchanged), while comparison / multi-part questions yield one sub-query per topic
so each can be retrieved independently — the fix for cross-document questions
where a single embedding can't pull balanced evidence for both halves.

One LLM call, temperature 0, JSON out. Kept pure and injectable (the ``llm``
argument) so it can be tested without an API call.
"""

from __future__ import annotations

import json
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.llm import get_llm
from app.schemas import TokenUsage

logger = logging.getLogger("uvicorn")

MAX_SUBQUERIES = 4

PLANNER_SYSTEM = (
    "You are a query planner for a document-retrieval system. Decompose the user's "
    "question into the minimal set of self-contained retrieval sub-queries needed to "
    "gather evidence.\n\n"
    "- If the question is about a single topic, return exactly ONE sub-query (the "
    "question itself, lightly cleaned).\n"
    "- If it compares, contrasts, or combines multiple topics, return one sub-query "
    "per distinct topic, each phrased to stand alone (no 'it'/'the former').\n"
    f"- Return between 1 and {MAX_SUBQUERIES} sub-queries.\n\n"
    'Return JSON only: {"sub_queries": ["...", "..."]}'
)

_planner = None


def _get_planner():
    global _planner
    if _planner is None:
        _planner = get_llm()
    return _planner


def warmup_planner() -> None:
    """Build the planner client ahead of the first request (no API call)."""
    _get_planner()


def _extract_json(text: str) -> dict:
    """Pull a JSON object out of a model response, tolerating ``` fences."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"planner returned unparseable JSON: {text[:200]!r}") from exc


def _parse_sub_queries(content: str, question: str) -> tuple[list[str], bool]:
    """Parse the planner's response into sub-queries, with a safe fallback.

    Returns (sub_queries, fallback_used). We fall back to ``[question]`` (single-
    pass retrieval) with a logged warning and ``fallback_used=True`` whenever the
    planner gives us nothing usable: unparseable JSON, JSON that is not an object,
    a ``sub_queries`` that is not a list, or a list with no non-blank entries. We
    never raise on bad output.
    """
    try:
        data = _extract_json(content)
    except ValueError:
        logger.warning("Planner returned unparseable JSON; falling back to the question.")
        return [question], True

    if not isinstance(data, dict):
        logger.warning("Planner JSON was not an object; falling back to the question.")
        return [question], True

    raw = data.get("sub_queries", [])
    if not isinstance(raw, list):
        logger.warning(
            "Planner 'sub_queries' was %s, not a list; falling back to the question.",
            type(raw).__name__,
        )
        return [question], True

    sub_queries = [s.strip() for s in raw if isinstance(s, str) and s.strip()][:MAX_SUBQUERIES]
    if not sub_queries:
        logger.warning("Planner returned no usable sub-queries; falling back to the question.")
        return [question], True
    return sub_queries, False


def plan_query(question: str, llm=None) -> tuple[list[str], TokenUsage | None, bool]:
    """Return (sub_queries, token_usage, fallback_used) for a question.

    Provider / network / API-key errors from the model call are NOT caught — they
    propagate so real failures are visible. Only malformed model OUTPUT triggers
    the fallback to ``[question]``. Tokens are counted even when the fallback
    fires, so cost accounting stays accurate.
    """
    response = (llm or _get_planner()).invoke(
        [SystemMessage(content=PLANNER_SYSTEM), HumanMessage(content=question)]
    )
    content = response.content if isinstance(response.content, str) else str(response.content)

    usage = None
    meta = getattr(response, "usage_metadata", None)
    if meta:
        usage = TokenUsage(
            input_tokens=meta.get("input_tokens", 0),
            output_tokens=meta.get("output_tokens", 0),
        )

    sub_queries, fallback_used = _parse_sub_queries(content, question)
    return sub_queries, usage, fallback_used
