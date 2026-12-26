"""Task 7: durable per-case saving. Fakes only, no paid API."""

import json
import types

import pytest

from app.schemas import Citation, Decision
from eval.case_store import CaseStore, read_cases


# --------------------------------------------------------------------------
# CaseStore unit behaviour
# --------------------------------------------------------------------------


def test_store_survives_a_crash_in_the_middle(tmp_path):
    """Lines written before a crash (no clean close) are still on disk."""
    store = CaseStore(tmp_path / "eval.cases.jsonl", meta={"runs": 1})
    store.write_answer({"id": "q1", "raw_answer": "a"})
    store.write_grade({"id": "q1", "grade": {"passed": True}})
    # Simulate a crash: never call close(). The .partial file must hold both.
    events = read_cases(store.partial_path)
    kinds = [e["type"] for e in events]
    assert kinds == ["meta", "answer", "grade"]
    assert events[0]["complete"] is False  # clearly marked incomplete


def test_store_refuses_to_overwrite(tmp_path):
    final = tmp_path / "eval.cases.jsonl"
    final.write_text("already here", encoding="utf-8")
    with pytest.raises(FileExistsError):
        CaseStore(final, meta={})


def test_complete_run_drops_partial_suffix(tmp_path):
    store = CaseStore(tmp_path / "eval.cases.jsonl", meta={})
    store.write_answer({"id": "q1"})
    final = store.close(complete=True)
    assert final.name == "eval.cases.jsonl"
    assert final.exists() and not store.partial_path.exists()
    assert read_cases(final)[-1] == {"type": "end", "complete": True}


def test_incomplete_run_keeps_partial_suffix(tmp_path):
    store = CaseStore(tmp_path / "eval.cases.jsonl", meta={})
    store.write_answer({"id": "q1"})
    path = store.close(complete=False)
    assert path.name.endswith(".partial")  # clearly marked incomplete
    assert not (tmp_path / "eval.cases.jsonl").exists()


def test_non_english_text_round_trips(tmp_path):
    """Non-ASCII evidence is stored as real characters, readable back (Windows too)."""
    text = "政策は継続的な監視を要求する — café, naïve, Ω"
    store = CaseStore(tmp_path / "eval.cases.jsonl", meta={})
    store.write_answer({"id": "q1", "raw_answer": text})
    store.close(complete=True)
    raw = (tmp_path / "eval.cases.jsonl").read_text(encoding="utf-8")
    assert text in raw                       # stored, not \uXXXX-escaped
    assert read_cases(tmp_path / "eval.cases.jsonl")[1]["raw_answer"] == text


# --------------------------------------------------------------------------
# run_eval wiring: answer-before-judge, re-judgeable record, ablation, stops
# --------------------------------------------------------------------------


def _fake_resp():
    cite = Citation(document="nist_csf.pdf", page=8, snippet="Detect finds attacks and threats.")
    return types.SimpleNamespace(
        answer="Detection is continuous (nist_csf.pdf, p.8).",
        raw_answer="Detection is continuous (nist_csf.pdf, p.8).",
        evidence=[cite], sources=[cite],
        usage=types.SimpleNamespace(input_tokens=10, output_tokens=4),
        cost_usd=0.001, latency_ms=12.0, timings=None,
        model="gpt-x", system_fingerprint="fp_1",
        planned_queries=["detect"], planner_fallback=False,
        decision=Decision.APPROVED, confidence=0.9, top_k_used=5, writer_chunks=1,
    )


def test_answer_is_saved_before_the_judge_is_called(monkeypatch):
    import eval.run_eval as re_

    order = []
    monkeypatch.setattr(re_, "_run_case", lambda *a, **k: _fake_resp())
    monkeypatch.setattr(re_, "_judge_citations", lambda resp, ctx: resp.evidence)

    def fake_eval(*a, **k):
        order.append("judge")
        return types.SimpleNamespace(model_dump=lambda: {"passed": True})

    monkeypatch.setattr(re_, "evaluate_case", fake_eval)
    q = types.SimpleNamespace(id="q1", question="?")
    re_._score_one(q, "graph", None, True, None, "full",
                   on_answer=lambda resp: order.append("answer"))
    assert order == ["answer", "judge"]  # answer persisted first


def test_saved_answer_record_can_be_rejudged_full_and_preview():
    from eval.run_eval import _answer_record
    rec = _answer_record("q1", 1, "graph", _fake_resp())
    # Full mode re-judges on `evidence`; preview mode on `sources`. Both present.
    assert rec["evidence"] and rec["evidence"][0]["snippet"].startswith("Detect finds")
    assert rec["sources"]
    # Plus everything else needed to understand the case.
    assert rec["raw_answer"] and rec["marked_answer"]
    assert rec["decision"] == "Approved" and rec["planner_fallback"] is False
    assert rec["usage"] == {"input_tokens": 10, "output_tokens": 4}
    assert rec["model"] == "gpt-x" and rec["system_fingerprint"] == "fp_1"


def test_auth_error_stops_the_run(monkeypatch):
    import eval.run_eval as re_

    def boom(*a, **k):
        raise RuntimeError("Incorrect API key provided")

    monkeypatch.setattr(re_, "_run_case", boom)
    q = types.SimpleNamespace(id="q1", question="?")
    with pytest.raises(re_.FatalEvalError):
        re_._score_one(q, "graph", None, True, None, "full")


def test_too_many_product_errors_stops_but_keeps_finished(tmp_path, monkeypatch):
    import eval.run_eval as re_

    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return _fake_resp()          # first case succeeds
        raise RuntimeError("retrieval failed")  # then product errors

    monkeypatch.setattr(re_, "_run_case", flaky)
    monkeypatch.setattr(re_, "_judge_citations", lambda resp, ctx: resp.evidence)
    monkeypatch.setattr(re_, "evaluate_case",
                        lambda *a, **k: types.SimpleNamespace(model_dump=lambda: {"passed": True}))
    store = CaseStore(tmp_path / "eval.cases.jsonl", meta={})
    qs = [types.SimpleNamespace(id=f"q{i}", question="?") for i in range(1, 6)]
    with pytest.raises(re_.FatalEvalError):
        re_._run_cases(qs, 1, "graph", None, True, None, "full", store, max_consecutive=2)
    store.close(complete=False)
    events = read_cases(store.path)
    # The first case's answer+grade survived; errors were logged; file is incomplete.
    assert any(e["type"] == "grade" and e["id"] == "q1" for e in events)
    assert sum(1 for e in events if e["type"] == "error") == 2
    assert events[-1] == {"type": "end", "complete": False}


def test_judge_error_is_recorded_and_run_continues(tmp_path, monkeypatch):
    import eval.run_eval as re_

    monkeypatch.setattr(re_, "_run_case", lambda *a, **k: _fake_resp())
    monkeypatch.setattr(re_, "_judge_citations", lambda resp, ctx: resp.evidence)

    def judge_sometimes_breaks(q, *a, **k):
        if q.id == "q2":
            raise ValueError("bad judge json")
        return types.SimpleNamespace(model_dump=lambda: {"passed": True})

    monkeypatch.setattr(re_, "evaluate_case", judge_sometimes_breaks)
    store = CaseStore(tmp_path / "eval.cases.jsonl", meta={})
    qs = [types.SimpleNamespace(id=f"q{i}", question="?") for i in range(1, 4)]
    out = re_._run_cases(qs, 1, "graph", None, True, None, "full", store, max_consecutive=5)
    (all_runs, responses, decisions, decision_records,
     product_errors, judge_errors, n_product, n_judge) = out
    assert "q2" in judge_errors and not product_errors  # judge failed, not product
    assert n_judge == 1 and n_product == 0
    assert len(responses) == 3                           # run continued through all 3
    # q2 kept its (valid) decision in the decision record, but is not graded.
    assert dict(decision_records[0])["q2"] == Decision.APPROVED
    # q2 is NOT in the pass-rate cases (ungraded); only q1 and q3 are.
    assert len(all_runs[0]) == 2
    store.close(complete=True)
    events = read_cases(store.path)
    assert any(e["type"] == "error" and e["id"] == "q2" and e["error_kind"] == "judge"
               for e in events)
    assert sum(1 for e in events if e["type"] == "grade") == 2  # q1 and q3 only


def test_product_error_counts_as_a_failed_case(monkeypatch):
    """A product error means no answer -> a FAILED case in the pass rate (was dropped)."""
    import eval.run_eval as re_
    from eval.aggregate import aggregate
    from eval.gold_set import Behavior, Category
    from eval.metrics import FailureType

    monkeypatch.setattr(re_, "_run_case",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("retrieval down")))
    q = types.SimpleNamespace(id="q1", question="?",
                              category=Category.SINGLE_DOC, expected_behavior=Behavior.ANSWERABLE)
    out = re_._run_cases([q], 1, "graph", None, True, None, "full", None, max_consecutive=5)
    all_runs, _resp, _dec, _recs, product_errors, _je, n_product, _nj = out
    assert n_product == 1 and "q1" in product_errors
    assert len(all_runs[0]) == 1 and all_runs[0][0].passed is False  # in the pass rate, failed
    assert all_runs[0][0].failure_types() == [FailureType.PRODUCT_ERROR]
    assert aggregate(all_runs).pass_rate.mean == 0.0


class _NamedError(Exception):
    """An exception whose class name we control (to mimic RateLimitError etc.)."""


def _raiser(name, message):
    exc = type(name, (_NamedError,), {})(message)

    def fn(*a, **k):
        raise exc
    return fn


def test_rate_limit_is_retried_then_recorded(monkeypatch):
    import eval.run_eval as re_
    monkeypatch.setattr(re_, "_SLEEP", lambda *_: None)   # no real waiting
    monkeypatch.setattr(re_, "_RATE_LIMIT_RETRIES", 2)
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        raise type("RateLimitError", (_NamedError,), {})("Rate limit reached (429)")

    monkeypatch.setattr(re_, "_run_case", flaky)
    q = types.SimpleNamespace(id="q1", question="?")
    oc = re_._score_one(q, "graph", None, True, None, "full")
    assert calls["n"] == 3                 # 1 try + 2 retries
    assert oc.product_error and "RateLimitError" in oc.product_error  # finally recorded


def test_rate_limit_then_success(monkeypatch):
    import eval.run_eval as re_
    monkeypatch.setattr(re_, "_SLEEP", lambda *_: None)
    monkeypatch.setattr(re_, "_RATE_LIMIT_RETRIES", 3)
    monkeypatch.setattr(re_, "_judge_citations", lambda resp, ctx: resp.evidence)
    monkeypatch.setattr(re_, "evaluate_case",
                        lambda *a, **k: types.SimpleNamespace(model_dump=lambda: {}))
    state = {"n": 0}

    def flaky(*a, **k):
        state["n"] += 1
        if state["n"] == 1:
            raise type("RateLimitError", (_NamedError,), {})("429 Too Many Requests")
        return _fake_resp()

    monkeypatch.setattr(re_, "_run_case", flaky)
    q = types.SimpleNamespace(id="q1", question="?")
    oc = re_._score_one(q, "graph", None, True, None, "full")
    assert oc.product_error is None and oc.response is not None  # recovered


def test_insufficient_quota_stops_during_product(monkeypatch):
    import eval.run_eval as re_
    monkeypatch.setattr(re_, "_run_case",
                        _raiser("RateLimitError", "You exceeded your current quota (insufficient_quota)"))
    q = types.SimpleNamespace(id="q1", question="?")
    with pytest.raises(re_.FatalEvalError):   # no credit -> stop, don't retry
        re_._score_one(q, "graph", None, True, None, "full")


def test_insufficient_quota_stops_during_judge(monkeypatch):
    import eval.run_eval as re_
    monkeypatch.setattr(re_, "_run_case", lambda *a, **k: _fake_resp())
    monkeypatch.setattr(re_, "_judge_citations", lambda resp, ctx: resp.evidence)
    monkeypatch.setattr(re_, "evaluate_case",
                        _raiser("AuthenticationError", "Incorrect API key provided"))
    q = types.SimpleNamespace(id="q1", question="?")
    with pytest.raises(re_.FatalEvalError):   # auth/credit during the judge also stops
        re_._score_one(q, "graph", None, True, None, "full")


def test_prompt_hashes_are_recorded():
    from eval.run_eval import _prompt_hashes
    h = _prompt_hashes()
    assert set(h) == {"writer_system", "planner_system", "judge_verdict", "judge_refusal"}
    assert all(isinstance(v, str) and len(v) == 16 for v in h.values())


def test_git_state_ignores_untracked_files(monkeypatch):
    import eval.run_eval as re_
    seen = {}

    def fake_run(cmd, **kw):
        if "status" in cmd:
            seen["args"] = cmd
        return types.SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(re_.subprocess, "run", fake_run)
    _commit, dirty = re_._git_state()
    assert "--untracked-files=no" in seen["args"]   # untracked files don't mark a run dirty
    assert dirty is False


def test_ablation_saves_one_answer_and_two_grades(tmp_path, monkeypatch):
    import eval.run_eval as re_

    monkeypatch.setattr(re_, "warmup", lambda: None)
    monkeypatch.setattr(re_, "answer_question", lambda *a, **k: _fake_resp())
    monkeypatch.setattr(re_, "_judge_citations", lambda resp, ctx: resp.evidence)
    monkeypatch.setattr(re_, "verify_citations",
                        lambda ans, src: (None, ans))  # marked == raw for the test
    from eval.gold_set import Behavior, Category
    from eval.metrics import CaseResult
    monkeypatch.setattr(re_, "evaluate_case",
                        lambda q, *a, **k: CaseResult(id=q.id, category=Category.SINGLE_DOC,
                                                      expected_behavior=Behavior.ANSWERABLE,
                                                      passed=True))
    store = CaseStore(tmp_path / "ablation.cases.jsonl", meta={"mode": "ablation"})
    q = types.SimpleNamespace(id="q1", question="?")
    re_._run_ablation([q], runs=1, judge_context="full", top_k=5, store=store)
    store.close(complete=True)
    events = read_cases(store.path)
    answers = [e for e in events if e["type"] == "answer"]
    grades = [e for e in events if e["type"] == "grade"]
    assert len(answers) == 1                     # one shared generation
    assert {g["arm"] for g in grades} == {"control", "verifier"}  # two grades
    assert len(grades) == 2
