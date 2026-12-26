"""LangGraph wiring for the 3-node agentic flow.

    Planner  ->  Retriever  ->  Verifier / Decision

This is the only agentic flow in scope. Do not add more nodes/agents here
(no separate risk agent, no separate report agent) — those are v2 roadmap.
"""

from __future__ import annotations

import time
from typing import TypedDict

from langgraph.graph import END, StateGraph

from app.agents.planner import planner_node
from app.agents.retriever_node import retriever_node
from app.agents.verifier import verifier_node
from app.config import settings
from app.pricing import estimate_cost_usd
from app.rag import _dedupe_sources
from app.schemas import Citation, Decision, QueryResponse, TokenUsage, VerificationResult


class GraphState(TypedDict, total=False):
    """State passed between nodes (total=False: each node fills its own keys)."""

    question: str
    top_k: int | None
    dedupe_mode: str | None
    planned_queries: list[str]
    planner_fallback: bool
    citations: list[Citation]
    answer: str
    raw_answer: str  # the generated answer BEFORE the Verifier marked it
    verification: VerificationResult
    decision: Decision
    confidence: float
    # Telemetry, accumulated per node.
    planner_usage: TokenUsage | None
    gen_usage: TokenUsage | None
    model: str | None
    fingerprint: str | None


def build_graph():
    """Construct and compile the Planner -> Retriever -> Verifier/Decision graph."""
    g = StateGraph(GraphState)
    g.add_node("planner", planner_node)
    g.add_node("retriever", retriever_node)
    g.add_node("verifier_decision", verifier_node)
    g.set_entry_point("planner")
    g.add_edge("planner", "retriever")
    g.add_edge("retriever", "verifier_decision")
    g.add_edge("verifier_decision", END)
    return g.compile()


_compiled = None


def _graph():
    global _compiled
    if _compiled is None:
        _compiled = build_graph()
    return _compiled


def run_graph(question: str, top_k: int | None = None, dedupe_mode: str | None = None) -> dict:
    """Run the agentic graph and return its final state, with latency/cost folded in.

    This is the single source of truth for the product flow: both POST /query and
    the evaluation harness call it, so they cannot drift apart. ``top_k`` threads
    into retrieval via the graph state; ``None`` keeps the product default
    (``settings.top_k``). The returned dict is the LangGraph final state plus
    ``latency_ms``, ``cost_usd``, ``usage``, ``model`` and ``system_fingerprint``.
    """
    start = time.perf_counter()
    final = _graph().invoke(
        {"question": question, "top_k": top_k, "dedupe_mode": dedupe_mode})
    final["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)

    # Product cost = Planner + generation tokens (the judge is eval-only). The
    # generation tokens already include any citation-retry call (generate_answer
    # merges both calls' usage).
    in_tokens = out_tokens = 0
    for usage in (final.get("planner_usage"), final.get("gen_usage")):
        if usage:
            in_tokens += usage.input_tokens
            out_tokens += usage.output_tokens
    model = final.get("model") or settings.openai_llm_model
    final["model"] = model
    final["system_fingerprint"] = final.get("fingerprint")
    final["usage"] = (
        TokenUsage(input_tokens=in_tokens, output_tokens=out_tokens)
        if (in_tokens or out_tokens) else None
    )
    final["cost_usd"] = (
        estimate_cost_usd(model, in_tokens, out_tokens) if (in_tokens or out_tokens) else 0.0
    )
    return final


def answer_with_decision(question: str) -> QueryResponse:
    """Run the agentic graph and map its final state to a QueryResponse (the API)."""
    final = run_graph(question)
    return QueryResponse(
        decision=final["decision"],
        answer=final["answer"],
        confidence=final["confidence"],
        citations=_dedupe_sources(final.get("citations", [])),
        latency_ms=final["latency_ms"],
        cost_usd=final["cost_usd"],
    )
