"""Task 4: evaluate the real product (graph) path, with single/planner alongside.

Everything is faked, so no paid API is called.
"""

import argparse
import json
import types

import pytest

from app.schemas import Citation, Decision


class _Resp:
    def __init__(self, content, usage=None):
        self.content = content
        if usage is not None:
            self.usage_metadata = usage


class _CitedGen:
    """Writer that always returns a grounded, cited answer."""

    def invoke(self, messages):
        return _Resp("The system detects attacks (nist_csf.pdf, p.8).",
                     usage={"input_tokens": 10, "output_tokens": 4})


class _RetryGen:
    """First answer has NO citation; the retry does. Counts tokens per call."""

    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return _Resp("Detection happens continuously.",  # uncited
                         usage={"input_tokens": 10, "output_tokens": 5})
        return _Resp("Detection happens continuously (nist_csf.pdf, p.8).",
                     usage={"input_tokens": 12, "output_tokens": 6})


class _PlannerLLM:
    def invoke(self, messages):
        return _Resp(json.dumps({"sub_queries": ["detect function"]}))


class RecordingRetriever:
    def __init__(self, citations):
        self.citations = citations
        self.last_top_k = "UNSET"
        self.last_total_k = "UNSET"

    def retrieve_timed(self, query, top_k=None):
        self.last_top_k = top_k
        return list(self.citations), {"embed_ms": 0.0, "retrieval_ms": 0.0}

    def retrieve_multi(self, queries, total_k=None, mode=None):
        self.last_total_k = total_k
        self.last_mode = mode
        return list(self.citations), {"embed_ms": 0.0, "retrieval_ms": 0.0}


def _wire(monkeypatch, gen=None, citations=None):
    import app.agents.retriever_node as rnode
    import app.planner as planner_mod
    import app.rag as rag

    cites = citations or [Citation(document="nist_csf.pdf", page=8,
                                   snippet="Detect finds attacks and compromises.")]
    retr = RecordingRetriever(cites)
    gen = gen or _CitedGen()
    monkeypatch.setattr(planner_mod, "_planner", _PlannerLLM())
    monkeypatch.setattr(rag, "_retriever", retr)
    monkeypatch.setattr(rag, "_llm", gen)
    monkeypatch.setattr(rnode, "_retriever", retr)
    return retr, gen


# --- shared function: graph eval == /query ---------------------------------


def test_graph_eval_matches_query_api(monkeypatch):
    from app.graph import answer_with_decision
    from eval.run_eval import _run_case
    _wire(monkeypatch)

    api = answer_with_decision("What does Detect do?")           # POST /query
    case = _run_case("What does Detect do?", "graph", None, True)  # evaluation

    assert case.answer == api.answer
    assert case.decision == api.decision
    assert case.confidence == api.confidence
    assert isinstance(case.decision, Decision)


# --- citation retry: eval gets the retry answer, both calls' tokens counted --


def test_graph_retry_answer_and_token_accounting(monkeypatch):
    from eval.run_eval import _run_case
    _retr, gen = _wire(monkeypatch, gen=_RetryGen())

    case = _run_case("What does Detect do?", "graph", None, True)

    assert gen.calls == 2                       # first uncited -> retried
    assert "(nist_csf.pdf, p.8)" in case.answer  # eval sees the RETRY answer
    # Tokens of BOTH generation calls are counted (10+12 in, 5+6 out).
    assert case.usage.input_tokens == 22
    assert case.usage.output_tokens == 11
    assert case.decision == Decision.APPROVED


# --- writer context == judge context on the graph path ---------------------


def test_graph_writer_context_equals_judge_context(monkeypatch):
    from app.graph import run_graph
    from app.rag import _format_context
    from eval.judge import format_context as judge_format_context
    _wire(monkeypatch)

    final = run_graph("What does Detect do?", top_k=None)
    citations = final["citations"]
    assert _format_context(citations) == judge_format_context(citations)


# --- --top-k reaches the retriever on every path ---------------------------


def test_top_k_reaches_retriever_on_graph_path(monkeypatch):
    from eval.run_eval import _run_case
    retr, _ = _wire(monkeypatch)
    _run_case("q", "graph", 10, True)
    assert retr.last_total_k == 10


def test_top_k_reaches_retriever_on_single_path(monkeypatch):
    from eval.run_eval import _run_case
    retr, _ = _wire(monkeypatch)
    _run_case("q", "single", 7, True)
    assert retr.last_top_k == 7


def test_top_k_reaches_retriever_on_planner_path(monkeypatch):
    from eval.run_eval import _run_case
    retr, _ = _wire(monkeypatch)
    _run_case("q", "planner", 9, True)
    assert retr.last_total_k == 9


def test_default_top_k_is_not_overridden(monkeypatch):
    """Without --top-k, each path forwards None so the retriever uses its default."""
    from eval.run_eval import _run_case
    retr, _ = _wire(monkeypatch)
    _run_case("q", "graph", None, True)
    assert retr.last_total_k is None
    _run_case("q", "single", None, True)
    assert retr.last_top_k is None


# --- conflicting / legacy options ------------------------------------------


def _args(**kw):
    base = dict(path=None, plan=False, no_verifier=False, ablation=False)
    base.update(kw)
    return argparse.Namespace(**base)


def test_resolve_path_defaults_to_graph():
    from eval.run_eval import _resolve_path
    assert _resolve_path(_args()) == ("graph", True)


def test_resolve_path_legacy_plan_maps_to_planner():
    from eval.run_eval import _resolve_path
    assert _resolve_path(_args(plan=True)) == ("planner", True)


def test_resolve_path_single_with_no_verifier():
    from eval.run_eval import _resolve_path
    assert _resolve_path(_args(path="single", no_verifier=True)) == ("single", False)


def test_resolve_path_rejects_graph_with_no_verifier():
    from eval.run_eval import _resolve_path
    with pytest.raises(SystemExit):
        _resolve_path(_args(path="graph", no_verifier=True))


def test_resolve_path_rejects_plan_with_path():
    from eval.run_eval import _resolve_path
    with pytest.raises(SystemExit):
        _resolve_path(_args(path="single", plan=True))


def test_resolve_path_rejects_ablation_with_graph():
    from eval.run_eval import _resolve_path
    with pytest.raises(SystemExit):
        _resolve_path(_args(path="graph", ablation=True))


def test_resolve_path_rejects_chunk_mode_with_single():
    from eval.run_eval import _resolve_path
    with pytest.raises(SystemExit):
        _resolve_path(_args(path="single", chunk_mode="chunk"))


def test_resolve_path_rejects_chunk_mode_with_ablation():
    from eval.run_eval import _resolve_path
    with pytest.raises(SystemExit):
        _resolve_path(_args(ablation=True, chunk_mode="chunk"))


def test_resolve_path_allows_chunk_mode_with_graph_and_planner():
    from eval.run_eval import _resolve_path
    assert _resolve_path(_args(path="graph", chunk_mode="chunk")) == ("graph", True)
    assert _resolve_path(_args(plan=True, chunk_mode="chunk")) == ("planner", True)


# --- ablation mode (its own code path) -------------------------------------

_ABLATION_PROOF = "ABLATION_END_OF_CHUNK_PROOF"
_LONG = ("The Detect function covers continuous monitoring in detail. " * 6) + _ABLATION_PROOF


def _wire_ablation(monkeypatch, capture):
    """Fakes for _run_ablation: no warmup, no real judge, a recording retriever."""
    import app.rag as rag
    import eval.run_eval as re_
    from eval.metrics import CaseResult

    cites = [Citation(document="nist_csf.pdf", page=8, snippet=_LONG)]
    retr = RecordingRetriever(cites)
    monkeypatch.setattr(rag, "_retriever", retr)
    monkeypatch.setattr(rag, "_llm", _CitedGen())
    monkeypatch.setattr(re_, "warmup", lambda: None)

    def fake_eval(q, answer, citations, **kw):
        capture.append(citations)
        return CaseResult(id=q.id, category=q.category,
                          expected_behavior=q.expected_behavior, passed=True)

    monkeypatch.setattr(re_, "evaluate_case", fake_eval)
    return retr


def _single_doc_question():
    from eval.gold_set import load_gold_set
    return next(q for q in load_gold_set().questions if q.id == "q001")


def test_ablation_passes_top_k_to_retriever(monkeypatch):
    from eval.run_eval import _run_ablation
    cap = []
    retr = _wire_ablation(monkeypatch, cap)
    _run_ablation([_single_doc_question()], runs=1, judge_context="full", top_k=10)
    assert retr.last_top_k == 10


def test_ablation_uses_full_evidence_by_default(monkeypatch):
    from eval.run_eval import _run_ablation
    cap = []
    _wire_ablation(monkeypatch, cap)
    _run_ablation([_single_doc_question()], runs=1, judge_context="full", top_k=10)
    # Both arms score the case; the judge gets the full (untruncated) chunk.
    assert cap and all(_ABLATION_PROOF in c.snippet for cites in cap for c in cites)


def test_ablation_respects_preview_judge_context(monkeypatch):
    from eval.run_eval import _run_ablation
    cap = []
    _wire_ablation(monkeypatch, cap)
    _run_ablation([_single_doc_question()], runs=1, judge_context="preview", top_k=10)
    assert cap and all(_ABLATION_PROOF not in c.snippet for cites in cap for c in cites)
    assert all(c.snippet.endswith("...") for cites in cap for c in cites)


def test_ablation_writer_chunk_counts_available(monkeypatch):
    from eval.run_eval import _run_ablation
    cap = []
    _wire_ablation(monkeypatch, cap)
    _c, _v, responses = _run_ablation([_single_doc_question()], runs=1,
                                      judge_context="full", top_k=10)
    # This is exactly what the ablation result file records as writer_chunks_per_case.
    assert [len(r.evidence) for r in responses] == [1]


# --- product vs judge error (Task 6 follow-up) -----------------------------


def test_score_one_product_error_has_no_decision(monkeypatch):
    import eval.run_eval as re_
    from eval.decision_report import ERROR

    def boom(*a, **k):
        raise RuntimeError("graph down")

    monkeypatch.setattr(re_, "_run_case", boom)
    q = types.SimpleNamespace(id="q1", question="?")
    oc = re_._score_one(q, "graph", None, True, None, "full")
    assert oc.decision_entry == ("q1", ERROR)      # counted wrong by the report
    assert oc.product_error and oc.product_error.startswith("RuntimeError")
    assert oc.response is None and oc.case_result is None and oc.judge_error is None


def test_score_one_judge_error_keeps_valid_decision(monkeypatch):
    import eval.run_eval as re_

    resp = types.SimpleNamespace(decision=Decision.APPROVED, answer="a", evidence=[])
    monkeypatch.setattr(re_, "_run_case", lambda *a, **k: resp)

    def boom(*a, **k):
        raise ValueError("bad judge json")

    monkeypatch.setattr(re_, "evaluate_case", boom)
    q = types.SimpleNamespace(id="q1", question="?")
    oc = re_._score_one(q, "graph", None, True, None, "full")
    assert oc.decision_entry == ("q1", Decision.APPROVED)  # decision is still valid
    assert oc.judge_error and "ValueError" in oc.judge_error
    assert oc.response is resp                              # kept
    assert oc.case_result is None and oc.product_error is None  # just no judge metrics
