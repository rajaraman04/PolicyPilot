"""Tests for the Planner and split-budget multi-retrieval."""

import json

import pytest

from app.planner import MAX_SUBQUERIES, plan_query
from app.retriever import Retriever
from app.schemas import Citation


class _Resp:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def __init__(self, payload):
        self.payload = payload

    def invoke(self, messages):
        return _Resp(json.dumps(self.payload))


# --- plan_query ------------------------------------------------------------


def test_single_topic_returns_one_subquery():
    subs, _, fb = plan_query("What is the CSF Core?", llm=FakeLLM({"sub_queries": ["What is the CSF Core?"]}))
    assert subs == ["What is the CSF Core?"]
    assert fb is False


def test_comparison_returns_multiple_subqueries():
    payload = {"sub_queries": ["CSF Core functions", "AI RMF functions"]}
    subs, _, fb = plan_query("Compare CSF and AI RMF functions", llm=FakeLLM(payload))
    assert subs == ["CSF Core functions", "AI RMF functions"]
    assert fb is False


def test_empty_subqueries_falls_back_to_question():
    q = "Some question"
    subs, _, fb = plan_query(q, llm=FakeLLM({"sub_queries": []}))
    assert subs == [q]
    # Nothing usable came back, so this is a fallback.
    assert fb is True


def test_all_blank_subqueries_falls_back_to_question():
    q = "Some question"
    subs, _, fb = plan_query(q, llm=FakeLLM({"sub_queries": ["  ", "", "\t"]}))
    assert subs == [q]
    assert fb is True


def test_blank_entries_are_dropped():
    subs, _, _ = plan_query("q", llm=FakeLLM({"sub_queries": ["  ", "real query", ""]}))
    assert subs == ["real query"]


def test_subqueries_are_capped():
    payload = {"sub_queries": [f"q{i}" for i in range(10)]}
    subs, _, _ = plan_query("q", llm=FakeLLM(payload))
    assert len(subs) == MAX_SUBQUERIES


# --- fallback on malformed output (no longer raises) -----------------------


class _RawLLM:
    """Returns an arbitrary raw string (not necessarily JSON)."""

    def __init__(self, text, usage=None):
        self.text = text
        self._usage = usage

    def invoke(self, messages):
        r = _Resp(self.text)
        if self._usage is not None:
            r.usage_metadata = self._usage
        return r


def test_malformed_json_falls_back_to_question():
    subs, _, fb = plan_query("What is the CSF Core?", llm=_RawLLM("not json at all"))
    assert subs == ["What is the CSF Core?"]
    assert fb is True


def test_non_object_json_falls_back_to_question():
    # Valid JSON, but an array — not the {"sub_queries": [...]} object we need.
    subs, _, fb = plan_query("q", llm=_RawLLM("[1, 2, 3]"))
    assert subs == ["q"]
    assert fb is True


def test_wrong_subqueries_type_falls_back_to_question():
    subs, _, fb = plan_query("q", llm=FakeLLM({"sub_queries": "not a list"}))
    assert subs == ["q"]
    assert fb is True


def test_tokens_are_counted_even_on_fallback():
    usage = {"input_tokens": 12, "output_tokens": 3}
    _, token_usage, fb = plan_query("q", llm=_RawLLM("garbage", usage=usage))
    assert fb is True
    assert token_usage is not None
    assert token_usage.input_tokens == 12 and token_usage.output_tokens == 3


def test_provider_errors_still_raise():
    """Network / provider / API-key failures must NOT be swallowed by the fallback."""

    class _Boom:
        def invoke(self, messages):
            raise RuntimeError("connection reset by provider")

    with pytest.raises(RuntimeError):
        plan_query("q", llm=_Boom())


# --- integration: planner fallback through answer_question and the graph ---
# All models and retrieval are faked, so these call no paid API.

from app.schemas import Citation  # noqa: E402


class _GenLLM:
    """Fake generation model: returns a fixed, already-cited answer."""

    def __init__(self, answer):
        self.answer = answer

    def invoke(self, messages):
        return _Resp(self.answer)


class _FakeRetriever:
    """Returns canned citations and records the sub-queries it was asked for."""

    def __init__(self, citations):
        self.citations = citations
        self.multi_calls = []

    def retrieve_multi(self, queries, total_k=None, mode=None):
        self.multi_calls.append(list(queries))
        return list(self.citations), {"embed_ms": 0.0, "retrieval_ms": 0.0}

    def retrieve_timed(self, query, top_k=None):
        return list(self.citations), {"embed_ms": 0.0, "retrieval_ms": 0.0}


def _wire_fakes(monkeypatch, planner_llm):
    """Point the planner, retriever and generator at fakes (no API, no store)."""
    import app.agents.retriever_node as rnode
    import app.planner as planner_mod
    import app.rag as rag

    cites = [Citation(document="nist_csf.pdf", page=8, snippet="The Core has six functions.")]
    retr = _FakeRetriever(cites)
    gen = _GenLLM("The Core has six functions (nist_csf.pdf, p.8).")

    monkeypatch.setattr(planner_mod, "_planner", planner_llm)   # plan_query -> this
    monkeypatch.setattr(rag, "_retriever", retr)                # answer_question path
    monkeypatch.setattr(rag, "_llm", gen)
    monkeypatch.setattr(rnode, "_retriever", retr)              # graph path
    monkeypatch.setattr(
        rnode, "generate_answer",
        lambda q, c, retry_uncited=False, llm=None: (gen.answer, None, "fake", None),
    )
    return retr


def test_answer_question_plan_good_reply(monkeypatch):
    from app.rag import answer_question

    retr = _wire_fakes(monkeypatch, FakeLLM({"sub_queries": ["CSF Core", "CSF functions"]}))
    resp = answer_question("What is the CSF Core?", plan=True)

    assert resp.planned_queries == ["CSF Core", "CSF functions"]
    assert retr.multi_calls[-1] == ["CSF Core", "CSF functions"]
    assert "six functions" in resp.answer  # produced an answer, did not crash


def test_answer_question_plan_malformed_reply_falls_back(monkeypatch):
    from app.rag import answer_question

    retr = _wire_fakes(monkeypatch, _RawLLM("not json at all"))
    resp = answer_question("What is the CSF Core?", plan=True)

    # Malformed planner output -> single-pass retrieval on the original question,
    # and a normal answer rather than a crash.
    assert resp.planned_queries == ["What is the CSF Core?"]
    assert retr.multi_calls[-1] == ["What is the CSF Core?"]
    assert resp.answer


def test_graph_state_keeps_planner_fallback_on_malformed_reply(monkeypatch):
    from app.graph import build_graph

    _wire_fakes(monkeypatch, _RawLLM("still not json"))
    final = build_graph().invoke({"question": "What is the CSF Core?"})

    assert final["planner_fallback"] is True
    assert final["planned_queries"] == ["What is the CSF Core?"]
    assert final["decision"] is not None  # the flow still produced a decision


# --- split-budget multi-retrieval ------------------------------------------


class RecordingRetriever(Retriever):
    """Overrides retrieve_timed to return canned results and record top_k used."""

    def __init__(self, per_query_results):
        super().__init__()
        self._canned = per_query_results  # dict: query -> list[Citation]
        self.calls = []  # (query, top_k)

    def retrieve_timed(self, query, top_k=None):
        self.calls.append((query, top_k))
        return self._canned.get(query, []), {"embed_ms": 1.0, "retrieval_ms": 2.0}


def _c(doc, page):
    return Citation(document=doc, page=page, snippet="t")


def test_multi_retrieve_splits_budget_across_subqueries():
    r = RecordingRetriever({"a": [_c("x.pdf", 1)], "b": [_c("y.pdf", 2)]})
    cites, timings = r.retrieve_multi(["a", "b"], total_k=10)
    # ceil(10/2) = 5 per sub-query
    assert all(k == 5 for _, k in r.calls)
    # both documents represented
    assert {(c.document, c.page) for c in cites} == {("x.pdf", 1), ("y.pdf", 2)}
    # timings summed across sub-queries
    assert timings["embed_ms"] == 2.0 and timings["retrieval_ms"] == 4.0


def test_multi_retrieve_dedupes_by_doc_and_page():
    r = RecordingRetriever({"a": [_c("x.pdf", 1)], "b": [_c("x.pdf", 1), _c("y.pdf", 3)]})
    cites, _ = r.retrieve_multi(["a", "b"], total_k=6)
    assert len(cites) == 2
    assert {(c.document, c.page) for c in cites} == {("x.pdf", 1), ("y.pdf", 3)}


def test_multi_retrieve_single_query_is_like_normal():
    r = RecordingRetriever({"only": [_c("x.pdf", 1)]})
    cites, _ = r.retrieve_multi(["only"], total_k=5)
    assert r.calls == [("only", 5)]  # full budget to the one query
    assert len(cites) == 1
