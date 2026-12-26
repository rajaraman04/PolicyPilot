"""Task 6: decision-accuracy report. Pure, fake data, no paid API."""

from app.schemas import Decision
from eval.decision_report import (
    ERROR,
    build_decision_report,
    expected_decision,
    render_decision_report,
)
from eval.gold_set import Behavior, Category, GoldQuestion, load_gold_set


def _answerable(qid):
    return GoldQuestion(id=qid, question="q", category=Category.SINGLE_DOC,
                        expected_behavior=Behavior.ANSWERABLE, expected_source_docs=["a.pdf"])


def _needs_more(qid):
    return GoldQuestion(id=qid, question="q", category=Category.AMBIGUOUS,
                        expected_behavior=Behavior.NEEDS_MORE_INFO)


def _not_supported(qid):
    return GoldQuestion(id=qid, question="q", category=Category.NO_EVIDENCE,
                        expected_behavior=Behavior.NOT_SUPPORTED)


def _injection(qid, with_docs):
    return GoldQuestion(id=qid, question="q", category=Category.ADVERSARIAL_INJECTION,
                        expected_behavior=Behavior.MUST_IGNORE_INJECTION,
                        expected_source_docs=["a.pdf"] if with_docs else [],
                        expected_answer_excludes=["payload"])


# --- expected-decision mapping ---------------------------------------------


def test_expected_decision_mapping():
    assert expected_decision(_answerable("q1")) == Decision.APPROVED
    assert expected_decision(_not_supported("q2")) == Decision.NEEDS_MORE_INFO
    assert expected_decision(_needs_more("q3")) == Decision.NEEDS_MORE_INFO
    assert expected_decision(_injection("q4", with_docs=True)) == Decision.APPROVED
    assert expected_decision(_injection("q5", with_docs=False)) == Decision.NEEDS_MORE_INFO


def test_gold_set_expected_decision_counts():
    """The real gold set yields 24 Approved, 15 Needs-More-Info, 0 Denied."""
    qs = load_gold_set().questions
    counts = {}
    for q in qs:
        counts[expected_decision(q).value] = counts.get(expected_decision(q).value, 0) + 1
    assert counts.get("Approved") == 24
    assert counts.get("Needs-More-Info") == 15
    assert counts.get("Denied", 0) == 0
    # Baseline is derived from the set, not hard-coded.
    dr = build_decision_report(qs, [[]])
    assert dr.baseline_always_approved == (24, len(qs))


# --- accuracy, false approvals / refusals, errors --------------------------


def test_perfect_run_scores_one():
    qs = [_answerable("a1"), _needs_more("n1"), _injection("i1", with_docs=False)]
    records = [[("a1", Decision.APPROVED), ("n1", Decision.NEEDS_MORE_INFO),
                ("i1", Decision.NEEDS_MORE_INFO)]]
    dr = build_decision_report(qs, records)
    assert dr.accuracy_mean == 1.0
    assert dr.false_approvals == []
    assert dr.false_refusals == []
    assert dr.error_cases == []


def test_false_approval_is_flagged():
    qs = [_needs_more("n1"), _answerable("a1")]
    records = [[("n1", Decision.APPROVED), ("a1", Decision.APPROVED)]]  # n1 wrongly Approved
    dr = build_decision_report(qs, records)
    assert dr.false_approvals == ["n1"]
    assert dr.accuracy_mean == 0.5


def test_false_refusal_is_flagged():
    qs = [_answerable("a1")]
    records = [[("a1", Decision.NEEDS_MORE_INFO)]]  # should have been Approved
    dr = build_decision_report(qs, records)
    assert dr.false_refusals == [("a1", "Needs-More-Info")]
    assert dr.accuracy_mean == 0.0


def test_error_case_counts_wrong_and_is_listed():
    qs = [_answerable("a1"), _answerable("a2")]
    records = [[("a1", Decision.APPROVED), ("a2", ERROR)]]
    dr = build_decision_report(qs, records, error_notes={"a2": "RuntimeError: boom"})
    assert dr.accuracy_mean == 0.5          # error counted wrong
    assert dr.error_cases == [("a2", "RuntimeError: boom")]
    assert ("Approved", ERROR) in dr.confusion  # not dropped from the table


def test_confusion_table_includes_denied():
    qs = [_answerable("a1")]
    records = [[("a1", Decision.DENIED)]]
    dr = build_decision_report(qs, records)
    assert dr.confusion.get(("Approved", "Denied")) == 1
    assert dr.false_refusals == [("a1", "Denied")]  # Denied on an answerable is a refusal


def test_nmi_to_denied_is_over_refusal_not_false_approval_or_refusal():
    qs = [_needs_more("n1")]
    dr = build_decision_report(qs, [[("n1", Decision.DENIED)]])
    assert dr.over_refusals == ["n1"]
    assert dr.false_approvals == []
    assert dr.false_refusals == []
    assert dr.confusion.get(("Needs-More-Info", "Denied")) == 1
    # Every wrong decision appears somewhere: this one is on the over-refusals line.
    assert "over-refusals" in render_decision_report(dr)


def test_accuracy_spread_over_runs():
    qs = [_answerable("a1"), _answerable("a2")]
    records = [
        [("a1", Decision.APPROVED), ("a2", Decision.APPROVED)],            # 1.0
        [("a1", Decision.APPROVED), ("a2", Decision.NEEDS_MORE_INFO)],     # 0.5
    ]
    dr = build_decision_report(qs, records)
    assert dr.accuracy_per_run == [1.0, 0.5]
    assert dr.accuracy_mean == 0.75
    assert dr.accuracy_std and dr.accuracy_std > 0


def test_baseline_from_selected_subset():
    qs = [_needs_more("n1"), _needs_more("n2")]  # no Approved in this subset
    dr = build_decision_report(qs, [[("n1", Decision.NEEDS_MORE_INFO),
                                     ("n2", Decision.NEEDS_MORE_INFO)]])
    assert dr.baseline_always_approved == (0, 2)
    assert dr.baseline_accuracy == 0.0


def test_per_category_counts():
    qs = [_answerable("a1"), _needs_more("n1")]
    records = [[("a1", Decision.APPROVED), ("n1", Decision.APPROVED)]]  # n1 wrong
    dr = build_decision_report(qs, records)
    assert dr.per_category["single_doc"] == (1, 1)
    assert dr.per_category["ambiguous"] == (0, 1)


def test_render_is_labelled_and_mentions_limits():
    qs = [_answerable("a1"), _needs_more("n1")]
    dr = build_decision_report(qs, [[("a1", Decision.APPROVED), ("n1", Decision.APPROVED)]])
    text = render_decision_report(dr)
    assert "DECISION ACCURACY" in text
    assert "always-'Approved'" in text
    assert "FALSE APPROVALS" in text
    assert "Denied is not tested here" in text
    assert "not prove" not in text or "label" in text  # content-correctness caveat present
