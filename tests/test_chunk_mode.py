"""Task 5: the page/chunk dedupe switch for retrieve_multi().

All fakes, so no paid API is called.
"""

from app.retriever import Retriever
from app.schemas import Citation


def _c(page, text, doc="nist_csf.pdf"):
    return Citation(document=doc, page=page, snippet=text)


class StubRetriever(Retriever):
    """A real Retriever whose retrieve_timed is canned (no vector store needed)."""

    def __init__(self, by_query=None, fixed=None):
        super().__init__()
        self._by_query = by_query or {}
        self._fixed = fixed

    def retrieve_timed(self, query, top_k=None):
        cites = self._fixed if self._fixed is not None else self._by_query.get(query, [])
        return list(cites), {"embed_ms": 0.0, "retrieval_ms": 0.0}


def test_page_mode_keeps_one_chunk_per_page():
    r = StubRetriever(fixed=[_c(8, "First chunk on page 8"), _c(8, "Second chunk on page 8")])
    out, _ = r.retrieve_multi(["q"], total_k=2, mode="page")
    assert len(out) == 1
    assert out[0].snippet == "First chunk on page 8"


def test_chunk_mode_keeps_two_different_chunks_from_same_page():
    r = StubRetriever(fixed=[_c(8, "First chunk on page 8"), _c(8, "Second chunk on page 8")])
    out, _ = r.retrieve_multi(["q"], total_k=2, mode="chunk")
    assert len(out) == 2
    assert {c.snippet for c in out} == {"First chunk on page 8", "Second chunk on page 8"}


def test_chunk_mode_drops_exact_duplicate_across_sub_queries():
    dup = "Identical text on page 8"
    r = StubRetriever(by_query={"q1": [_c(8, dup)], "q2": [_c(8, dup)]})
    out, _ = r.retrieve_multi(["q1", "q2"], total_k=2, mode="chunk")
    assert len(out) == 1  # same doc+page+text => one copy


def test_chunk_mode_keeps_partial_overlap():
    r = StubRetriever(by_query={
        "q1": [_c(8, "Detect covers monitoring and anomaly analysis")],
        "q2": [_c(8, "monitoring and anomaly analysis and events")],  # overlaps, not identical
    })
    out, _ = r.retrieve_multi(["q1", "q2"], total_k=2, mode="chunk")
    assert len(out) == 2


def test_chunk_mode_order_is_stable():
    r = StubRetriever(by_query={"q1": [_c(8, "A")], "q2": [_c(8, "B")]})
    out, _ = r.retrieve_multi(["q1", "q2"], total_k=2, mode="chunk")
    assert [c.snippet for c in out] == ["A", "B"]


def test_unknown_mode_raises():
    r = StubRetriever(fixed=[_c(8, "x")])
    try:
        r.retrieve_multi(["q"], total_k=1, mode="bogus")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown dedupe mode")


def test_default_mode_is_page():
    # No mode argument -> settings.dedupe_mode, which defaults to "page".
    r = StubRetriever(fixed=[_c(8, "A"), _c(8, "B")])
    out, _ = r.retrieve_multi(["q"], total_k=2)
    assert len(out) == 1


# --- product/API invariants (requirement 5) --------------------------------


def test_api_lists_one_source_per_page_even_with_chunk_mode():
    from app.rag import _dedupe_sources
    sources = _dedupe_sources([_c(8, "First chunk"), _c(8, "Second chunk")])
    assert len(sources) == 1  # QueryResponse.citations stays one-per-page


def test_verifier_unaffected_by_multiple_same_page_chunks():
    from app.verifier import verify_citations
    retrieved = [_c(8, "First chunk on page 8"), _c(8, "Second chunk on page 8")]
    result, _marked = verify_citations("Detection is continuous (nist_csf.pdf, p.8).", retrieved)
    assert result.verified and not result.fabricated  # (doc, page) present -> verifies


# --- judge sees the same chunks as the writer, on the graph, in chunk mode --


def test_graph_chunk_mode_judge_gets_writer_chunks(monkeypatch):
    import app.agents.retriever_node as rnode
    import app.planner as planner_mod
    import app.rag as rag
    from app.graph import run_graph
    from app.rag import _format_context
    from eval.judge import format_context as judge_format_context

    class _Gen:
        def invoke(self, messages):
            class R:
                content = "Detect monitors continuously (nist_csf.pdf, p.8)."
                usage_metadata = {"input_tokens": 10, "output_tokens": 4}
            return R()

    class _Planner:
        def invoke(self, messages):
            class R:
                content = '{"sub_queries": ["detect function"]}'
            return R()

    stub = StubRetriever(fixed=[_c(8, "First chunk on page 8"),
                                _c(8, "Second chunk on page 8")])
    monkeypatch.setattr(planner_mod, "_planner", _Planner())
    monkeypatch.setattr(rag, "_llm", _Gen())
    monkeypatch.setattr(rnode, "_retriever", stub)

    final = run_graph("What does Detect do?", top_k=4, dedupe_mode="chunk")
    citations = final["citations"]
    assert len(citations) == 2  # both same-page chunks survived into the writer's context
    assert _format_context(citations) == judge_format_context(citations)
