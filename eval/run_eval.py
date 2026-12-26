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
import json
import sys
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
from app.pricing import estimate_cost_usd  # noqa: E402
from app.rag import _dedupe_sources, answer_question, warmup  # noqa: E402
from app.schemas import Decision  # noqa: E402
from app.verifier import verify_citations  # noqa: E402
from eval.aggregate import (  # noqa: E402
    AggregateReport,
    aggregate,
    attach_telemetry,
    summarize_failure_counts,
)
from eval.decision_report import (  # noqa: E402
    ERROR,
    build_decision_report,
    render_decision_report,
)
from eval.gold_set import Category, load_gold_set  # noqa: E402
from eval.judge import get_judge_usage, reset_judge_usage  # noqa: E402
from eval.metrics import evaluate_case  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"

# Rough per-case call budget for --dry-run: 1 answer call + up to 2 judge calls.
_EST_TOKENS_PER_CASE = {"input": 3500, "output": 350}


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


def _score_one(q, path, top_k, verify, dedupe_mode, judge_context) -> CaseOutcome:
    """Run the product, then grade it, catching the two failures independently."""
    try:
        resp = _run_case(q.question, path, top_k, verify, dedupe_mode)
    except Exception as exc:  # PRODUCT error: no decision exists
        return CaseOutcome((q.id, ERROR), None, None, f"{type(exc).__name__}: {exc}", None)

    decision = resp.decision if isinstance(resp.decision, Decision) else ERROR
    try:
        case = evaluate_case(q, resp.answer, _judge_citations(resp, judge_context))
    except Exception as exc:  # JUDGE error: decision is valid, only grading failed
        return CaseOutcome((q.id, decision), resp, None, None, f"{type(exc).__name__}: {exc}")

    return CaseOutcome((q.id, decision), resp, case, None, None)


def _run_ablation(questions, runs, judge_context="full", top_k=None):
    """Run both arms on ONE shared generation per case, toggling only the verifier.

    Generation (retrieval + LLM) is identical for both arms; the verifier is the
    only variable, so any difference is attributable to it alone.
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
            resp = answer_question(q.question, top_k=top_k, verify=False)
            responses.append(resp)
            judge_cites = _judge_citations(resp, judge_context)
            control.append(evaluate_case(q, resp.answer, judge_cites))
            # Apply the verifier to the SAME generated answer for the treatment arm.
            _, marked = verify_citations(resp.answer, resp.sources)
            verifier.append(evaluate_case(q, marked, judge_cites))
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
    args = parser.parse_args()

    path, verify = _resolve_path(args)

    questions = _select(load_gold_set().questions, args.ids, args.category, args.limit)
    if not questions:
        raise SystemExit("no questions selected")

    _print_run_context(path, args, verify)

    if args.dry_run:
        _dry_run(questions, args.runs)
        return

    import time

    started = time.perf_counter()

    # --- Ablation mode: control vs +verifier on one shared generation ---------
    if args.ablation:
        control_report, verifier_report, responses = _run_ablation(
            questions, args.runs, args.judge_context, args.top_k)
        _print_ablation(control_report, verifier_report)
        judge_usage = get_judge_usage()
        judge_cost = estimate_cost_usd(
            settings.openai_llm_model, judge_usage["input_tokens"], judge_usage["output_tokens"])
        elapsed = time.perf_counter() - started
        print(f"\n  judge overhead ....... "
              + (f"${judge_cost:.4f}" if judge_cost is not None else "unknown")
              + f"  ({judge_usage['calls']} calls)   wall {elapsed:.1f}s")

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = Path(args.out) if args.out else RESULTS_DIR / f"ablation_{stamp}.json"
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
        print(f"\nablation results written to {out_path}")
        return

    warmup()
    reset_judge_usage()

    dedupe_mode = args.chunk_mode or settings.dedupe_mode
    all_runs, responses, decisions = [], [], []
    decision_records = []        # per run: [(id, Decision|ERROR)], graph path only
    product_errors: dict[str, str] = {}   # graph failed -> no decision (counts wrong)
    judge_errors: dict[str, str] = {}     # graph ok, grading failed -> decision still valid
    for run_no in range(1, args.runs + 1):
        results = []
        run_decisions = []
        for i, q in enumerate(questions, start=1):
            print(f"\rrun {run_no}/{args.runs}  case {i}/{len(questions)}  {q.id}   ",
                  end="", flush=True)
            oc = _score_one(q, path, args.top_k, verify, dedupe_mode, args.judge_context)
            run_decisions.append(oc.decision_entry)
            if oc.product_error:
                product_errors[q.id] = oc.product_error
                print(f"\n  ! {q.id} PRODUCT error (no decision): {oc.product_error}")
                continue
            responses.append(oc.response)
            decisions.append(
                oc.response.decision.value if isinstance(oc.response.decision, Decision) else None)
            if oc.judge_error:
                judge_errors[q.id] = oc.judge_error
                print(f"\n  ! {q.id} JUDGE error (decision kept, not scored): {oc.judge_error}")
                continue
            results.append(oc.case_result)
        all_runs.append(results)
        decision_records.append(run_decisions)
    print()
    if judge_errors:
        print(f"  judge errors: {len(judge_errors)} case(s) kept their decision but are "
              f"absent from the faithfulness averages: {', '.join(sorted(judge_errors))}")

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

    print()
    if decision_report is not None:
        print(render_decision_report(decision_report))
    else:
        print(f"DECISION ACCURACY: n/a (only measured on the graph path; this run used '{path}')")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = Path(args.out) if args.out else RESULTS_DIR / f"eval_{stamp}.json"
    top_k_used = responses[0].top_k_used if responses else (
        args.top_k if args.top_k is not None else settings.top_k)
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
        "top_k": top_k_used,
        "dedupe_mode": dedupe_mode,
        "embed_model": settings.embed_model,
        "judge_usage": judge_usage,
        "judge_cost_usd": judge_cost,
        "elapsed_s": round(elapsed, 2),
        # How many chunks the writer actually received per case (several sub-queries
        # can exceed one-per-page), so the judge-context effect is auditable.
        "writer_chunks_per_case": [r.writer_chunks for r in responses],
        "decisions_per_case": decisions,
        "decision_report": decision_report.to_dict() if decision_report else None,
        "report": report.model_dump(),
        "cases": [[c.model_dump() for c in run] for run in all_runs],
    }
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nresults written to {out_path}")


if __name__ == "__main__":
    main()
