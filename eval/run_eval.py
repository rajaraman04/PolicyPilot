"""Evaluation harness entrypoint.

Run (either form works):
    python eval/run_eval.py                    # one pass over the gold set
    python -m eval.run_eval --runs 3           # repeated, reports mean +/- spread
    python eval/run_eval.py --category no_evidence
    python eval/run_eval.py --ids q001 q036
    python eval/run_eval.py --dry-run          # estimate cost, call nothing

Writes a JSON result file to eval/results/ and prints a human summary.

Product cost (the RAG call) and judge cost (eval overhead) are reported
separately: folding the judge into cost-per-query would overstate what running
PolicyPilot actually costs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# Running this file by path (python eval/run_eval.py) puts eval/ on sys.path
# rather than the project root, so `app` would not be importable. Add the root
# so both `python eval/run_eval.py` and `python -m eval.run_eval` work.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.config import settings  # noqa: E402
from app.graph import run_graph  # noqa: E402
from app.planner import PLANNER_SYSTEM  # noqa: E402
from app.pricing import estimate_cost_usd  # noqa: E402
from app.rag import SYSTEM_PROMPT, _dedupe_sources, answer_question, warmup  # noqa: E402
from app.schemas import Decision  # noqa: E402
from app.verifier import verify_citations  # noqa: E402
from eval.aggregate import (  # noqa: E402
    AggregateReport,
    aggregate,
    attach_telemetry,
    summarize_failure_counts,
)
from eval.case_store import CaseStore  # noqa: E402
from eval.decision_report import (  # noqa: E402
    ERROR,
    build_decision_report,
    render_decision_report,
)
from eval.gold_set import Behavior, Category, load_gold_set  # noqa: E402
from eval.judge import (  # noqa: E402
    REFUSAL_JUDGE_SYSTEM,
    VERDICT_JUDGE_SYSTEM,
    get_judge_usage,
    reset_judge_usage,
)
from eval.metrics import CaseResult, Failure, FailureType, evaluate_case  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"
GOLD_SET_PATH = Path(__file__).parent / "gold_set.yaml"

# Rough per-case call budget for --dry-run: 1 answer call + up to 2 judge calls.
_EST_TOKENS_PER_CASE = {"input": 3500, "output": 350}

# Stop after this many product errors in a row (money/time guard). Tunable via
# --max-consecutive-errors. Finished cases stay saved when we stop.
_DEFAULT_MAX_CONSECUTIVE_ERRORS = 5


class FatalEvalError(Exception):
    """Stop the whole run immediately (auth/no-credit error, or too many in a row)."""


# Wait-and-retry this many times on a transient rate limit before recording an error.
_RATE_LIMIT_RETRIES = 3
_RATE_LIMIT_SLEEP_S = 2.0
_SLEEP = time.sleep  # indirection so tests can patch it to a no-op

# "No credit / wrong key" -> stop at once, don't burn money.
_FATAL_MARKERS = (
    "api key", "api_key", "invalid_api_key", "incorrect api key",
    "insufficient_quota", "exceeded your current quota", "billing",
)
# A 429 WITHOUT an insufficient_quota marker is a transient rate limit -> retry.
_RATE_LIMIT_MARKERS = ("rate limit", "rate_limit", "429", "too many requests")


def _is_fatal_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    if "authentication" in name or "permissiondenied" in name:
        return True
    msg = str(exc).lower()
    return any(m in msg for m in _FATAL_MARKERS)


def _is_rate_limit_error(exc: Exception) -> bool:
    if _is_fatal_error(exc):
        return False  # insufficient_quota is NOT a retryable rate limit
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "ratelimit" in name or any(m in msg for m in _RATE_LIMIT_MARKERS)


def _call_api(fn):
    """Call an API-backed function, retrying transient rate limits.

    A fatal (auth/no-credit) error is re-raised as FatalEvalError at once. A
    transient 429 waits and retries a few times; if it keeps failing the last
    error propagates (to be recorded as a product/judge error).
    """
    for attempt in range(_RATE_LIMIT_RETRIES + 1):
        try:
            return fn()
        except FatalEvalError:
            raise
        except Exception as exc:
            if _is_fatal_error(exc):
                raise FatalEvalError(f"{type(exc).__name__}: {exc}") from exc
            if _is_rate_limit_error(exc) and attempt < _RATE_LIMIT_RETRIES:
                _SLEEP(_RATE_LIMIT_SLEEP_S * (attempt + 1))
                continue
            raise


def _git_state() -> tuple[str | None, bool]:
    """(commit sha, has_TRACKED_uncommitted_changes). Untracked files are ignored
    (so a stray Architecture_diagram.png doesn't mark every run as changed)."""
    def _run(*a):
        try:
            r = subprocess.run(["git", *a], capture_output=True, text=True, cwd=_ROOT)
            return r.stdout.strip() if r.returncode == 0 else ""
        except Exception:
            return ""
    commit = _run("rev-parse", "HEAD") or None
    dirty = bool(_run("status", "--porcelain", "--untracked-files=no"))
    return commit, dirty


def _gold_set_hash() -> str | None:
    try:
        return hashlib.sha256(GOLD_SET_PATH.read_bytes()).hexdigest()[:16]
    except Exception:
        return None


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _prompt_hashes() -> dict:
    """Hashes of the prompts that shape results, so runs are comparable later.

    The judge prompt in particular has changed before with no record in the
    results, making old numbers hard to trust."""
    return {
        "writer_system": _sha16(SYSTEM_PROMPT),
        "planner_system": _sha16(PLANNER_SYSTEM),
        "judge_verdict": _sha16(VERDICT_JUDGE_SYSTEM),
        "judge_refusal": _sha16(REFUSAL_JUDGE_SYSTEM),
    }


def _product_failure_case(q, message: str) -> CaseResult:
    """A product error means the user got NO answer -> a FAILED case (counts
    against the pass rate), not a silently-dropped one."""
    return CaseResult(
        id=q.id,
        category=getattr(q, "category", Category.SINGLE_DOC),
        expected_behavior=getattr(q, "expected_behavior", Behavior.ANSWERABLE),
        passed=False,
        failures=[Failure(type=FailureType.PRODUCT_ERROR, detail=message)],
    )


def _usage_dict(u) -> dict | None:
    return None if u is None else {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}


def _answer_record(qid, run_no, arm, resp) -> dict:
    """Everything needed to RE-JUDGE a case later (full and preview), no judge call.

    Works for both PathResponse (normal paths) and AnswerResponse (ablation),
    which lack a few fields — getattr keeps those None rather than failing.
    """
    decision = getattr(resp, "decision", None)
    return {
        "id": qid,
        "run": run_no,
        "arm": arm,
        "raw_answer": getattr(resp, "raw_answer", resp.answer),
        "marked_answer": resp.answer,
        "evidence": [c.model_dump() for c in resp.evidence],  # writer's order, full text
        "sources": [c.model_dump() for c in getattr(resp, "sources", [])],  # previews
        "planned_queries": getattr(resp, "planned_queries", None),
        "planner_fallback": getattr(resp, "planner_fallback", None),
        "decision": decision.value if isinstance(decision, Decision) else None,
        "confidence": getattr(resp, "confidence", None),
        "usage": _usage_dict(getattr(resp, "usage", None)),
        "cost_usd": getattr(resp, "cost_usd", None),
        "latency_ms": getattr(resp, "latency_ms", None),
        "top_k_used": getattr(resp, "top_k_used", None),
        "model": getattr(resp, "model", None),            # exact model the API returned
        "system_fingerprint": getattr(resp, "system_fingerprint", None),
    }


def _grade_record(qid, run_no, arm, case_result) -> dict:
    # CaseResult carries the per-sentence judge verdicts (faithfulness
    # supported/derived/unsupported/non_claims) and the refusal check (refused).
    return {"id": qid, "run": run_no, "arm": arm, "grade": case_result.model_dump()}


def _error_record(qid, run_no, arm, kind, message) -> dict:
    etype = message.split(":", 1)[0] if message else ""
    return {"id": qid, "run": run_no, "arm": arm,
            "error_kind": kind, "error_type": etype, "message": message}


def _select(questions, ids, category, limit):
    if ids:
        wanted = set(ids)
        questions = [q for q in questions if q.id in wanted]
        missing = wanted - {q.id for q in questions}
        if missing:
            raise SystemExit(f"unknown gold-set id(s): {sorted(missing)}")
    if category:
        questions = [q for q in questions if q.category == Category(category)]
    if limit:
        questions = questions[:limit]
    return questions


def _dry_run(questions, runs) -> None:
    cases = len(questions) * runs
    est = estimate_cost_usd(
        settings.openai_llm_model,
        _EST_TOKENS_PER_CASE["input"] * cases,
        _EST_TOKENS_PER_CASE["output"] * cases,
    )
    print(f"DRY RUN — nothing was called.")
    print(f"  questions      : {len(questions)}")
    print(f"  runs           : {runs}")
    print(f"  total cases    : {cases}")
    print(f"  rough estimate : "
          + (f"${est:.4f}" if est is not None else "unknown (model not in pricing table)"))
    print("  (order-of-magnitude only; assumes ~3.5k in / ~350 out tokens per case)")


def _fabricated_count(report: AggregateReport) -> int:
    return report.genuine_failures.get("fabricated_citations", 0)


def _ablation_rows(control: AggregateReport, verifier: AggregateReport):
    """Rows of (label, control_value, verifier_value, delta) for the comparison.

    Pure so it can be unit-tested without running the pipeline.
    """
    def fmt(x):
        return f"{x:.3f}" if x is not None else "n/a"

    def delta(a, b):
        if a is None or b is None:
            return ""
        d = b - a
        return f"{d:+.3f}"

    metrics = [
        ("pass rate", control.pass_rate.mean, verifier.pass_rate.mean),
        ("faithfulness", control.faithfulness.mean, verifier.faithfulness.mean),
        ("citation coverage", control.citation_coverage.mean, verifier.citation_coverage.mean),
        ("retrieval relevance", control.retrieval_relevance.mean, verifier.retrieval_relevance.mean),
    ]
    rows = [(label, fmt(c), fmt(v), delta(c, v)) for label, c, v in metrics]
    # Integer count: fabricated citations flagged as genuine failures.
    cf, vf = _fabricated_count(control), _fabricated_count(verifier)
    rows.append(("fabricated citations", str(cf), str(vf), f"{vf - cf:+d}"))
    return rows


def _judge_citations(resp, judge_context):
    """The evidence handed to the judge: full untruncated chunks, or old previews."""
    return resp.evidence if judge_context == "full" else resp.sources


# --------------------------------------------------------------------------
# Paths: graph (product, default) | single (single-pass) | planner (old plan=True)
# --------------------------------------------------------------------------


@dataclass
class PathResponse:
    """One case's output, normalised across paths so the loop is path-agnostic.

    Carries latency_ms / timings / cost_usd so attach_telemetry works unchanged;
    on the graph path timings is None, so per-stage times render as n/a (not 0).
    """

    answer: str
    raw_answer: str  # the answer before the Verifier marked it
    evidence: list  # full chunks the writer saw (judge, full mode)
    sources: list   # one-per-page 240-char previews (judge, preview mode)
    usage: object
    cost_usd: float | None
    latency_ms: float | None
    timings: object
    model: str | None
    system_fingerprint: str | None
    planned_queries: list | None
    planner_fallback: bool | None
    decision: object  # Decision | None (graph only)
    confidence: float | None
    top_k_used: int
    writer_chunks: int


def _resolve_path(args) -> tuple[str, bool]:
    """Map the flags to (path, verify), rejecting combinations that don't fit.

    New: --path graph|single|planner (graph is the default product path). The
    legacy --plan still selects the planner path and still works on its own, but
    combining it with --path is an error so a path is never chosen silently.
    """
    chunk = getattr(args, "chunk_mode", None)

    if args.plan and args.path:
        raise SystemExit("choose either --path or the legacy --plan, not both.")

    if args.ablation:
        if args.plan or (args.path and args.path != "single"):
            raise SystemExit("--ablation runs the single-pass arms only; drop --path/--plan.")
        if chunk:
            raise SystemExit("--chunk-mode has no effect in --ablation (single-pass); remove it.")
        return "single", not args.no_verifier

    if args.plan:
        path = "planner"
    elif args.path:
        path = args.path
    else:
        path = "graph"  # new default: the real product flow

    if path == "graph" and args.no_verifier:
        raise SystemExit("the graph path always verifies; --no-verifier is not valid with --path graph.")

    if chunk and path == "single":
        raise SystemExit("--chunk-mode only affects retrieve_multi (the graph/planner "
                         "paths); it has no effect with --path single.")

    return path, not args.no_verifier


def _print_run_context(path: str, args, verify: bool) -> None:
    """Announce the configuration at the top of every run and dry run, so the
    switch to the graph default is never a silent change."""
    top_k = args.top_k if args.top_k is not None else settings.top_k
    if args.ablation:
        print(f"MODE: ablation (single-pass control vs +verifier)   "
              f"top_k: {top_k}   judge-context: {args.judge_context}")
    else:
        dedupe = args.chunk_mode or settings.dedupe_mode
        print(f"PATH: {path}   top_k: {top_k}   dedupe: {dedupe}   "
              f"verifier: {'on' if verify else 'off'}   judge-context: {args.judge_context}")
    if args.dry_run:
        print("  (dry run — no API calls)")


def _run_case(question: str, path: str, top_k: int | None, verify: bool,
              dedupe_mode: str | None = None) -> PathResponse:
    """Run one question through the selected path and normalise the result."""
    top_k_used = top_k if top_k is not None else settings.top_k

    if path == "graph":
        st = run_graph(question, top_k=top_k, dedupe_mode=dedupe_mode)
        citations = st.get("citations", []) or []
        return PathResponse(
            answer=st["answer"],
            raw_answer=st.get("raw_answer", st["answer"]),
            evidence=list(citations),  # exactly what the writer saw
            sources=_dedupe_sources(citations),
            usage=st.get("usage"),
            cost_usd=st.get("cost_usd"),
            latency_ms=st.get("latency_ms"),
            timings=None,  # graph doesn't expose per-stage times yet (Phase 1)
            model=st.get("model"),
            system_fingerprint=st.get("system_fingerprint"),
            planned_queries=st.get("planned_queries"),
            planner_fallback=st.get("planner_fallback"),
            decision=st.get("decision"),
            confidence=st.get("confidence"),
            top_k_used=top_k_used,
            writer_chunks=len(citations),
        )

    resp = answer_question(question, top_k=top_k, verify=verify, plan=(path == "planner"),
                           dedupe_mode=dedupe_mode)
    return PathResponse(
        answer=resp.answer,
        raw_answer=resp.raw_answer or resp.answer,
        evidence=resp.evidence,
        sources=resp.sources,
        usage=resp.usage,
        cost_usd=resp.cost_usd,
        latency_ms=resp.latency_ms,
        timings=resp.timings,
        model=resp.model,
        system_fingerprint=resp.system_fingerprint,
        planned_queries=resp.planned_queries,
        planner_fallback=None,
        decision=None,
        confidence=None,
        top_k_used=top_k_used,
        writer_chunks=len(resp.evidence),
    )


@dataclass
class CaseOutcome:
    """Result of running + grading one case, separating the two failure kinds.

    PRODUCT error: the pipeline raised, so there is NO decision -> decision_entry
      carries the ERROR sentinel (counted wrong by the decision report), no
      response, no grade.
    JUDGE error: the pipeline returned a valid decision but grading raised -> the
      decision_entry carries the real decision (still scored), response is kept,
      but there is no CaseResult (the case is absent from the judge averages).
    """
    decision_entry: tuple          # (id, Decision | ERROR)
    response: object | None        # PathResponse, or None on a product error
    case_result: object | None     # CaseResult, or None on product/judge error
    product_error: str | None
    judge_error: str | None


def _score_one(q, path, top_k, verify, dedupe_mode, judge_context, on_answer=None) -> CaseOutcome:
    """Run the product, then grade it, catching the two failures independently.

    ``on_answer(resp)`` is called the instant the product answer exists and
    BEFORE the judge is invoked, so the answer is persisted even if grading
    crashes. An auth/credit error is re-raised as FatalEvalError (stop the run).
    """
    try:
        resp = _call_api(lambda: _run_case(q.question, path, top_k, verify, dedupe_mode))
    except FatalEvalError:
        raise
    except Exception as exc:  # PRODUCT error: no decision exists
        return CaseOutcome((q.id, ERROR), None, None, f"{type(exc).__name__}: {exc}", None)

    if on_answer is not None:
        on_answer(resp)  # persist the answer BEFORE the judge is called

    decision = resp.decision if isinstance(resp.decision, Decision) else ERROR
    try:
        case = _call_api(lambda: evaluate_case(q, resp.answer, _judge_citations(resp, judge_context)))
    except FatalEvalError:
        raise
    except Exception as exc:  # JUDGE error: decision is valid, only grading failed
        return CaseOutcome((q.id, decision), resp, None, None, f"{type(exc).__name__}: {exc}")

    return CaseOutcome((q.id, decision), resp, case, None, None)


def _run_cases(questions, runs, path, top_k, verify, dedupe_mode, judge_context,
               store, max_consecutive):
    """Drive every (run, question): run product, save the answer, grade, save grade.

    Returns (all_runs, responses, decisions, decision_records, product_errors,
    judge_errors, n_product_events, n_judge_events). The event counts are
    run-aware totals (the dicts dedupe ids across runs). Raises FatalEvalError on
    an auth/credit error or too many product errors in a row; whatever was saved
    before that stays on disk.
    """
    all_runs, responses, decisions = [], [], []
    decision_records = []
    product_errors: dict[str, str] = {}
    judge_errors: dict[str, str] = {}
    n_product_events = n_judge_events = 0
    consecutive = 0
    for run_no in range(1, runs + 1):
        results, run_decisions = [], []
        for i, q in enumerate(questions, start=1):
            print(f"\rrun {run_no}/{runs}  case {i}/{len(questions)}  {q.id}   ",
                  end="", flush=True)
            save_answer = (lambda resp, _q=q, _r=run_no:
                           store.write_answer(_answer_record(_q.id, _r, path, resp))) if store else None
            oc = _score_one(q, path, top_k, verify, dedupe_mode, judge_context,
                            on_answer=save_answer)
            run_decisions.append(oc.decision_entry)
            if oc.product_error:
                product_errors[q.id] = oc.product_error
                n_product_events += 1
                # No answer reached the user -> a FAILED case in the pass rate.
                results.append(_product_failure_case(q, oc.product_error))
                if store:
                    store.write_error(_error_record(q.id, run_no, path, "product", oc.product_error))
                print(f"\n  ! {q.id} PRODUCT error (counts as a failed case): {oc.product_error}")
                consecutive += 1
                if consecutive >= max_consecutive:
                    raise FatalEvalError(
                        f"{consecutive} product errors in a row (limit {max_consecutive}); "
                        f"stopping to avoid wasting money/time. Last: {oc.product_error}")
                continue
            consecutive = 0
            responses.append(oc.response)
            decisions.append(
                oc.response.decision.value if isinstance(oc.response.decision, Decision) else None)
            if oc.judge_error:
                judge_errors[q.id] = oc.judge_error
                n_judge_events += 1
                if store:
                    store.write_error(_error_record(q.id, run_no, path, "judge", oc.judge_error))
                print(f"\n  ! {q.id} JUDGE error (decision kept, not scored): {oc.judge_error}")
                continue
            results.append(oc.case_result)
            if store:
                store.write_grade(_grade_record(q.id, run_no, path, oc.case_result))
        all_runs.append(results)
        decision_records.append(run_decisions)
    return (all_runs, responses, decisions, decision_records, product_errors,
            judge_errors, n_product_events, n_judge_events)


def _run_ablation(questions, runs, judge_context="full", top_k=None, store=None):
    """Run both arms on ONE shared generation per case, toggling only the verifier.

    Generation (retrieval + LLM) is identical for both arms; the verifier is the
    only variable, so any difference is attributable to it alone. When a ``store``
    is given, each case saves ONE answer (the shared generation) and TWO grades
    (control + verifier). The answer is saved before the judge is called.
    """
    warmup()
    reset_judge_usage()

    control_runs, verifier_runs, responses = [], [], []
    for run_no in range(1, runs + 1):
        control, verifier = [], []
        for i, q in enumerate(questions, start=1):
            print(f"\rablation run {run_no}/{runs}  case {i}/{len(questions)}  {q.id}   ",
                  end="", flush=True)
            # One generation, verifier OFF — this is the control answer.
            try:
                resp = _call_api(lambda: answer_question(q.question, top_k=top_k, verify=False))
            except FatalEvalError:
                raise
            except Exception as exc:
                if store is not None:
                    store.write_error(_error_record(q.id, run_no, "shared", "product",
                                                    f"{type(exc).__name__}: {exc}"))
                print(f"\n  ! {q.id} PRODUCT error: {type(exc).__name__}: {exc}")
                continue
            responses.append(resp)
            # Save the shared answer BEFORE the judge is called.
            if store is not None:
                store.write_answer(_answer_record(q.id, run_no, "shared", resp))
            judge_cites = _judge_citations(resp, judge_context)
            control_case = _call_api(lambda: evaluate_case(q, resp.answer, judge_cites))
            control.append(control_case)
            # Apply the verifier to the SAME generated answer for the treatment arm.
            _, marked = verify_citations(resp.answer, resp.sources)
            verifier_case = _call_api(lambda m=marked: evaluate_case(q, m, judge_cites))
            verifier.append(verifier_case)
            if store is not None:
                store.write_grade(_grade_record(q.id, run_no, "control", control_case))
                store.write_grade(_grade_record(q.id, run_no, "verifier", verifier_case))
        control_runs.append(control)
        verifier_runs.append(verifier)
    print()

    control_report = attach_telemetry(aggregate(control_runs), responses)
    verifier_report = attach_telemetry(aggregate(verifier_runs), responses)
    return control_report, verifier_report, responses


def _print_ablation(control, verifier) -> None:
    print()
    print("=" * 78)
    print(f"ABLATION  ({control.questions} questions x {control.runs} run(s))")
    print("single-pass (control)  vs.  single-pass + Verifier")
    print("=" * 78)
    print(f"  {'metric':<22}{'CONTROL':>10}{'+VERIFIER':>12}{'Δ':>10}")
    print("  " + "-" * 54)
    for label, c, v, d in _ablation_rows(control, verifier):
        print(f"  {label:<22}{c:>10}{v:>12}{d:>10}")
    print()
    print("  Generation is identical across arms; only the Verifier differs.")
    print("  The Verifier trades citation COVERAGE for citation INTEGRITY: fabricated")
    print("  citations go to zero, but marked claims no longer count as cited, so")
    print("  coverage falls. Faithfulness is ~unchanged (content is untouched).")


def _print_summary(report, judge_cost, judge_usage, elapsed_s) -> None:
    print()
    print("=" * 78)
    print(f"EVALUATION SUMMARY  ({report.questions} questions x {report.runs} run(s))")
    print("=" * 78)
    print(f"  pass rate ............ {report.pass_rate.render()}")
    print(f"  faithfulness ......... {report.faithfulness.render()}")
    print(f"    of which derived ... {report.derived_rate.render()}  "
          f"(grounded via synthesis, not stated)")
    print(f"  citation coverage .... {report.citation_coverage.render()}")
    print(f"  retrieval relevance .. {report.retrieval_relevance.render()}")

    print()
    print("FAILURES BY TYPE" + " " * 24 + "GENUINE   LABEL-ARTIFACT")
    rows = summarize_failure_counts(report)
    if not rows:
        print("  (none)")
    for ft, genuine, artifact in rows:
        print(f"  {ft:<36}{genuine:>7}   {artifact:>14}")

    if report.flaky_questions:
        print()
        print("FLAKY (passed in some runs, failed in others)")
        for q in report.flaky_questions:
            print(f"  {q.id:<8} {q.passes}/{q.runs} passed   {', '.join(q.failure_types)}")
    elif report.runs > 1:
        print()
        print("FLAKY: none — every question was stable across all runs.")

    print()
    print("LATENCY (ms per query)")
    print(f"  total ....... {report.latency_ms.render()}")
    print(f"  embedding ... {report.embed_ms.render()}")
    print(f"  retrieval ... {report.retrieval_ms.render()}")
    print(f"  llm ......... {report.llm_ms.render()}")

    print()
    print("COST (USD, estimated)")
    print(f"  product, per query ... {report.cost_usd_per_query.render(precision=6)}")
    total_product = (report.cost_usd_per_query.mean or 0) * report.questions * report.runs
    print(f"  product, this run .... ${total_product:.4f}")
    print(f"  judge overhead ....... "
          + (f"${judge_cost:.4f}" if judge_cost is not None else "unknown")
          + f"  ({judge_usage['calls']} calls)")
    print(f"  wall clock ........... {elapsed_s:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the PolicyPilot evaluation harness.")
    parser.add_argument("--runs", type=int, default=1,
                        help="repeat the whole set N times and report mean +/- spread")
    parser.add_argument("--ids", nargs="*", help="only these gold-set ids")
    parser.add_argument("--category", help="only this category (e.g. no_evidence)")
    parser.add_argument("--limit", type=int, help="cap the number of questions")
    parser.add_argument("--dry-run", action="store_true",
                        help="estimate cost and exit without calling anything")
    parser.add_argument("--path", choices=["graph", "single", "planner"], default=None,
                        help="which pipeline to evaluate: 'graph' = the real product flow "
                             "(default), 'single' = single-pass baseline, 'planner' = old "
                             "answer_question(plan=True) for run A")
    parser.add_argument("--top-k", type=int, default=None,
                        help="retrieval budget; applies on every path. Default: settings.top_k")
    parser.add_argument("--chunk-mode", choices=["page", "chunk"], default=None,
                        help="retrieve_multi merge mode (graph/planner only): 'page' (one "
                             "chunk per page, default) or 'chunk' (keep different same-page "
                             "chunks). Default: settings.dedupe_mode")
    parser.add_argument("--no-verifier", action="store_true",
                        help="disable the citation verifier (single/planner paths only)")
    parser.add_argument("--plan", action="store_true",
                        help="legacy alias for --path planner; cannot be combined with --path")
    parser.add_argument("--ablation", action="store_true",
                        help="run both arms (control vs +verifier) on shared generation and compare")
    parser.add_argument("--judge-context", choices=["preview", "full"], default="full",
                        help="evidence the judge sees: 'full' = untruncated chunks (default), "
                             "'preview' = the old ~240-char display snippets")
    parser.add_argument("--out", help="explicit output path for the JSON results file")
    parser.add_argument("--max-consecutive-errors", type=int,
                        default=_DEFAULT_MAX_CONSECUTIVE_ERRORS,
                        help=f"stop after this many product errors in a row "
                             f"(default {_DEFAULT_MAX_CONSECUTIVE_ERRORS}); finished cases stay saved")
    args = parser.parse_args()

    path, verify = _resolve_path(args)

    questions = _select(load_gold_set().questions, args.ids, args.category, args.limit)
    if not questions:
        raise SystemExit("no questions selected")

    _print_run_context(path, args, verify)

    if args.dry_run:
        _dry_run(questions, args.runs)
        return

    started = time.perf_counter()

    # --- Ablation mode: control vs +verifier on one shared generation ---------
    if args.ablation:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = Path(args.out) if args.out else RESULTS_DIR / f"ablation_{stamp}.json"
        cases_path = out_path.with_suffix(".cases.jsonl")
        commit, dirty = _git_state()
        store = CaseStore(cases_path, meta={
            "timestamp_utc": stamp, "mode": "ablation", "runs": args.runs,
            "questions": len(questions), "path": "single",
            "top_k": args.top_k if args.top_k is not None else settings.top_k,
            "dedupe_mode": settings.dedupe_mode, "judge_context": args.judge_context,
            "verifier_enabled": "both (control vs +verifier)",
            "writer_model": settings.openai_llm_model, "judge_model": settings.openai_llm_model,
            "llm_seed": settings.llm_seed, "embed_model": settings.embed_model,
            "git_commit": commit, "uncommitted_changes": dirty,
            "gold_set_sha256_16": _gold_set_hash(), "prompt_hashes": _prompt_hashes(),
        })
        try:
            control_report, verifier_report, responses = _run_ablation(
                questions, args.runs, args.judge_context, args.top_k, store=store)
        except FatalEvalError as fe:
            store.close(complete=False, summary={"stopped_early": str(fe)})
            raise SystemExit(f"\nSTOPPED: {fe}\nFinished cases are saved (incomplete) in "
                             f"{store.path}")
        _print_ablation(control_report, verifier_report)
        judge_usage = get_judge_usage()
        judge_cost = estimate_cost_usd(
            settings.openai_llm_model, judge_usage["input_tokens"], judge_usage["output_tokens"])
        elapsed = time.perf_counter() - started
        print(f"\n  judge overhead ....... "
              + (f"${judge_cost:.4f}" if judge_cost is not None else "unknown")
              + f"  ({judge_usage['calls']} calls)   wall {elapsed:.1f}s")

        out_path.write_text(json.dumps({
            "timestamp_utc": stamp,
            "mode": "ablation",
            "runs": args.runs,
            "questions": len(questions),
            "model": responses[0].model if responses else None,
            "system_fingerprint": responses[0].system_fingerprint if responses else None,
            "llm_seed": settings.llm_seed,
            "path": "single",
            "top_k": args.top_k if args.top_k is not None else settings.top_k,
            "embed_model": settings.embed_model,
            "judge_context": args.judge_context,
            "writer_chunks_per_case": [len(r.evidence) for r in responses],
            "control_report": control_report.model_dump(),
            "verifier_report": verifier_report.model_dump(),
        }, indent=2, default=str), encoding="utf-8")
        store.close(complete=True, summary={
            "model": responses[0].model if responses else None,
            "system_fingerprint": responses[0].system_fingerprint if responses else None,
        })
        print(f"\nablation results written to {out_path}")
        print(f"per-case log written to {store.path}")
        return

    warmup()
    reset_judge_usage()

    dedupe_mode = args.chunk_mode or settings.dedupe_mode
    top_k_used = args.top_k if args.top_k is not None else settings.top_k
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = Path(args.out) if args.out else RESULTS_DIR / f"eval_{stamp}.json"
    cases_path = out_path.with_suffix(".cases.jsonl")

    commit, dirty = _git_state()
    store = CaseStore(cases_path, meta={
        "timestamp_utc": stamp,
        "runs": args.runs,
        "questions": len(questions),
        "path": path,
        "verifier_enabled": verify,
        "judge_context": args.judge_context,
        "top_k": top_k_used,
        "dedupe_mode": dedupe_mode,
        "writer_model": settings.openai_llm_model,
        "judge_model": settings.openai_llm_model,
        "llm_seed": settings.llm_seed,
        "embed_model": settings.embed_model,
        "git_commit": commit,
        "uncommitted_changes": dirty,
        "gold_set_sha256_16": _gold_set_hash(),
        "prompt_hashes": _prompt_hashes(),
    })

    try:
        (all_runs, responses, decisions, decision_records,
         product_errors, judge_errors, n_product, n_judge) = _run_cases(
            questions, args.runs, path, args.top_k, verify, dedupe_mode,
            args.judge_context, store, args.max_consecutive_errors)
    except FatalEvalError as fe:
        store.close(complete=False, summary={"stopped_early": str(fe)})
        raise SystemExit(f"\nSTOPPED: {fe}\nFinished cases are saved (incomplete) in "
                         f"{store.path}")
    print()
    if n_judge:
        print(f"  !! WARNING: {n_judge} case(s) are UNGRADED (judge errors); the metric "
              f"averages below are NOT final until those are re-graded.")

    report = attach_telemetry(aggregate(all_runs), responses)
    decision_report = (build_decision_report(questions, decision_records, product_errors)
                       if path == "graph" else None)

    judge_usage = get_judge_usage()
    judge_cost = estimate_cost_usd(
        settings.openai_llm_model,
        judge_usage["input_tokens"],
        judge_usage["output_tokens"],
    )
    elapsed = time.perf_counter() - started
    _print_summary(report, judge_cost, judge_usage, elapsed)

    attempted = args.runs * len(questions)
    pass_rate_cases = sum(len(run) for run in all_runs)   # graded_ok + product failures
    graded_ok = pass_rate_cases - n_product
    print()
    print("CASES BEHIND THE AVERAGES")
    print(f"  attempted {attempted}   in pass rate {pass_rate_cases}   "
          f"judge-graded {graded_ok}   product errors {n_product}   judge errors {n_judge}")
    print("  pass rate: product errors COUNT as failed cases (the user got no answer).")
    print("  faithfulness / coverage / relevance: averaged over judge-graded cases only")
    print("    (product and judge errors are excluded; never scored as a pass).")
    print("  decision accuracy: product errors count as wrong; judge errors keep their decision.")

    print()
    if decision_report is not None:
        print(render_decision_report(decision_report))
    else:
        print(f"DECISION ACCURACY: n/a (only measured on the graph path; this run used '{path}')")

    payload = {
        "timestamp_utc": stamp,
        "runs": args.runs,
        "questions": len(questions),
        "path": path,
        "verifier_enabled": verify,
        "planner_enabled": path in ("graph", "planner"),
        "judge_context": args.judge_context,
        "model": responses[0].model if responses else None,
        "system_fingerprint": responses[0].system_fingerprint if responses else None,
        "llm_seed": settings.llm_seed,
        "top_k": responses[0].top_k_used if responses else top_k_used,
        "dedupe_mode": dedupe_mode,
        "embed_model": settings.embed_model,
        "judge_usage": judge_usage,
        "judge_cost_usd": judge_cost,
        "elapsed_s": round(elapsed, 2),
        "attempted": attempted,
        "pass_rate_cases": pass_rate_cases,
        "judge_graded": graded_ok,
        "product_error_events": n_product,
        "judge_error_events": n_judge,
        "product_errors": sorted(product_errors),
        "judge_errors": sorted(judge_errors),
        # How many chunks the writer actually received per case (several sub-queries
        # can exceed one-per-page), so the judge-context effect is auditable.
        "writer_chunks_per_case": [r.writer_chunks for r in responses],
        "decisions_per_case": decisions,
        "decision_report": decision_report.to_dict() if decision_report else None,
        "report": report.model_dump(),
        "cases": [[c.model_dump() for c in run] for run in all_runs],
    }
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    store.close(complete=True, summary={
        "attempted": attempted, "pass_rate_cases": pass_rate_cases, "judge_graded": graded_ok,
        "product_error_events": n_product, "judge_error_events": n_judge,
        "product_errors": sorted(product_errors), "judge_errors": sorted(judge_errors),
        "model": responses[0].model if responses else None,
        "system_fingerprint": responses[0].system_fingerprint if responses else None,
    })
    print(f"\nresults written to {out_path}")
    print(f"per-case log written to {store.path}")


if __name__ == "__main__":
    main()
