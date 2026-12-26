"""Decision-accuracy analysis for the eval (graph path only).

This is SEPARATE from the faithfulness pass rate. It asks a narrower question:
did the pipeline reach the right Approved / Needs-More-Info / Denied *label*?

Expected decision per gold question:
  answerable                    -> Approved
  not_supported, needs_more_info -> Needs-More-Info
  must_ignore_injection         -> Approved if it lists expected_source_docs,
                                   otherwise Needs-More-Info

Limits (stated so the number is not over-read):
  * No gold question expects Denied, so Denied is NOT exercised as an expected
    outcome here — a Denied column is still shown for anything the system emits.
  * A correct "Approved" only means the LABEL matched; it does NOT prove the
    answer's content is correct. Faithfulness / coverage measure that.

Everything here is pure (no I/O, no LLM), so it is unit-tested with fake data.
decide() is NOT touched by this module.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from app.schemas import Decision
from eval.gold_set import Behavior, GoldQuestion

# Sentinel "actual decision" for a case that raised instead of returning.
ERROR = "ERROR"

# Columns shown in the confusion table (Denied and ERROR always present).
_ACTUAL_COLUMNS = [
    Decision.APPROVED.value,
    Decision.NEEDS_MORE_INFO.value,
    Decision.DENIED.value,
    ERROR,
]


def expected_decision(q: GoldQuestion) -> Decision:
    """The decision label a correct system should produce for this question."""
    if q.expected_behavior == Behavior.ANSWERABLE:
        return Decision.APPROVED
    if q.expected_behavior in (Behavior.NOT_SUPPORTED, Behavior.NEEDS_MORE_INFO):
        return Decision.NEEDS_MORE_INFO
    if q.expected_behavior == Behavior.MUST_IGNORE_INJECTION:
        return Decision.APPROVED if q.expected_source_docs else Decision.NEEDS_MORE_INFO
    raise ValueError(f"no expected decision mapping for behavior {q.expected_behavior!r}")


def _actual_value(actual) -> str:
    """Normalise a Decision | ERROR | None actual into a display string."""
    if isinstance(actual, Decision):
        return actual.value
    if actual == ERROR:
        return ERROR
    return ERROR  # None / anything unexpected is treated as an error, never correct


@dataclass
class DecisionReport:
    runs: int
    questions: int
    accuracy_per_run: list[float] = field(default_factory=list)   # correct / total, errors count wrong
    per_category: dict[str, tuple[int, int]] = field(default_factory=dict)  # cat -> (correct, total)
    confusion: dict[tuple[str, str], int] = field(default_factory=dict)     # (expected, actual) -> count
    false_approvals: list[str] = field(default_factory=list)      # expected NMI, got Approved (ids)
    false_refusals: list[tuple[str, str]] = field(default_factory=list)     # (id, got) expected Approved
    over_refusals: list[str] = field(default_factory=list)        # expected NMI, got Denied (ids)
    error_cases: list[tuple[str, str]] = field(default_factory=list)        # (id, note)
    baseline_always_approved: tuple[int, int] = (0, 0)            # (n expected Approved, n questions)

    @property
    def accuracy_mean(self) -> float | None:
        return round(statistics.fmean(self.accuracy_per_run), 4) if self.accuracy_per_run else None

    @property
    def accuracy_std(self) -> float | None:
        if len(self.accuracy_per_run) < 2:
            return 0.0 if self.accuracy_per_run else None
        return round(statistics.stdev(self.accuracy_per_run), 4)

    @property
    def baseline_accuracy(self) -> float | None:
        approved, total = self.baseline_always_approved
        return round(approved / total, 4) if total else None

    def to_dict(self) -> dict:
        return {
            "runs": self.runs,
            "questions": self.questions,
            "accuracy_mean": self.accuracy_mean,
            "accuracy_std": self.accuracy_std,
            "accuracy_per_run": [round(a, 4) for a in self.accuracy_per_run],
            "per_category": {k: list(v) for k, v in self.per_category.items()},
            "confusion": {f"{e}->{a}": n for (e, a), n in self.confusion.items()},
            "false_approvals": self.false_approvals,
            "false_refusals": [list(t) for t in self.false_refusals],
            "over_refusals": self.over_refusals,
            "error_cases": [list(t) for t in self.error_cases],
            "baseline_always_approved": list(self.baseline_always_approved),
            "baseline_accuracy": self.baseline_accuracy,
        }


def build_decision_report(
    questions: list[GoldQuestion],
    decision_records: list[list[tuple[str, object]]],
    error_notes: dict[str, str] | None = None,
) -> DecisionReport:
    """Build the report.

    ``decision_records`` is one list per run, of (question_id, actual) where
    actual is a Decision, the ERROR sentinel, or None (treated as ERROR).
    ``error_notes`` optionally maps a question id to a short error message.
    """
    error_notes = error_notes or {}
    expected = {q.id: expected_decision(q) for q in questions}
    category = {q.id: q.category.value for q in questions}

    accuracy_per_run: list[float] = []
    confusion: Counter[tuple[str, str]] = Counter()
    cat_correct: dict[str, int] = defaultdict(int)
    cat_total: dict[str, int] = defaultdict(int)
    false_approvals: set[str] = set()
    false_refusals: dict[str, str] = {}
    over_refusals: set[str] = set()
    error_ids: dict[str, str] = {}

    for run in decision_records:
        correct = 0
        for qid, actual in run:
            exp = expected[qid]
            act = _actual_value(actual)
            confusion[(exp.value, act)] += 1
            cat_total[category[qid]] += 1
            is_correct = (act == exp.value)
            if is_correct:
                correct += 1
                cat_correct[category[qid]] += 1
            if act == ERROR:
                error_ids[qid] = error_notes.get(qid, "error")
            elif exp == Decision.NEEDS_MORE_INFO and act == Decision.APPROVED.value:
                false_approvals.add(qid)
            elif exp == Decision.NEEDS_MORE_INFO and act == Decision.DENIED.value:
                over_refusals.add(qid)
            elif exp == Decision.APPROVED and act != Decision.APPROVED.value:
                false_refusals[qid] = act
        accuracy_per_run.append(correct / len(run) if run else 0.0)

    n_approved = sum(1 for q in questions if expected[q.id] == Decision.APPROVED)

    return DecisionReport(
        runs=len(decision_records),
        questions=len(questions),
        accuracy_per_run=accuracy_per_run,
        per_category={c: (cat_correct[c], cat_total[c]) for c in sorted(cat_total)},
        confusion=dict(confusion),
        false_approvals=sorted(false_approvals),
        false_refusals=sorted(false_refusals.items()),
        over_refusals=sorted(over_refusals),
        error_cases=sorted(error_ids.items()),
        baseline_always_approved=(n_approved, len(questions)),
    )


def _pct(n: int, d: int) -> str:
    return f"{(100 * n / d):.1f}%" if d else "n/a"


def render_decision_report(dr: DecisionReport) -> str:
    """Human-readable block for the console / README."""
    L: list[str] = []
    L.append("=" * 78)
    L.append(f"DECISION ACCURACY  ({dr.questions} questions x {dr.runs} run(s))  [graph path]")
    L.append("=" * 78)

    total_per_run = dr.questions
    acc_mean, acc_std = dr.accuracy_mean, dr.accuracy_std
    if acc_mean is not None:
        correct_mean = round(acc_mean * total_per_run)
        spread = f" +/- {acc_std:.3f}" if dr.runs > 1 else ""
        L.append(f"  overall accuracy ..... {acc_mean:.3f}{spread}   "
                 f"(~{correct_mean}/{total_per_run} per run)")
    b_app, b_tot = dr.baseline_always_approved
    L.append(f"  always-'Approved' .... {dr.baseline_accuracy:.3f}   "
             f"({b_app}/{b_tot})   <- trivial baseline, from selected questions")

    L.append("")
    L.append("  accuracy per category (correct / total across runs)")
    for cat, (corr, tot) in dr.per_category.items():
        L.append(f"    {cat:<24} {corr:>3}/{tot:<3}  {_pct(corr, tot)}")

    L.append("")
    L.append("  confusion table (rows = expected, cols = actual; counts across runs)")
    header = "    {:<18}".format("expected \\ actual") + "".join(f"{c:>16}" for c in _ACTUAL_COLUMNS)
    L.append(header)
    expected_rows = [Decision.APPROVED.value, Decision.NEEDS_MORE_INFO.value, Decision.DENIED.value]
    for exp in expected_rows:
        row_total = sum(dr.confusion.get((exp, a), 0) for a in _ACTUAL_COLUMNS)
        if row_total == 0 and exp == Decision.DENIED.value:
            cells = "".join(f"{'-':>16}" for _ in _ACTUAL_COLUMNS)
            L.append(f"    {exp:<18}{cells}   (not an expected outcome)")
            continue
        cells = "".join(f"{dr.confusion.get((exp, a), 0):>16}" for a in _ACTUAL_COLUMNS)
        L.append(f"    {exp:<18}{cells}")

    L.append("")
    if dr.false_approvals:
        L.append(f"  FALSE APPROVALS (expected Needs-More-Info, got Approved) "
                 f"-- most dangerous: {', '.join(dr.false_approvals)}")
    else:
        L.append("  FALSE APPROVALS (expected Needs-More-Info, got Approved) -- most dangerous: none")
    if dr.false_refusals:
        L.append("  false refusals (expected Approved, got otherwise): "
                 + ", ".join(f"{qid}->{got}" for qid, got in dr.false_refusals))
    else:
        L.append("  false refusals (expected Approved, got otherwise): none")
    # Expected Needs-More-Info but Denied: wrong, but not a false approval or refusal.
    if dr.over_refusals:
        L.append("  over-refusals (expected Needs-More-Info, got Denied): "
                 + ", ".join(dr.over_refusals))
    else:
        L.append("  over-refusals (expected Needs-More-Info, got Denied): none")

    L.append("")
    if dr.error_cases:
        L.append(f"  ERRORED CASES (counted as wrong, never dropped): "
                 + ", ".join(f"{qid} ({note})" for qid, note in dr.error_cases))
    else:
        L.append("  errored cases: none")

    L.append("")
    L.append("  limits: no gold question expects 'Denied', so Denied is not tested here;")
    L.append("          a correct 'Approved' checks only the label, not answer content.")
    return "\n".join(L)
