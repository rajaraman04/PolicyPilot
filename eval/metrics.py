"""Evaluation metrics — the crown jewel of the project.

Three metrics plus behavior checks:

  1. faithfulness        — LLM-as-judge: are the answer's claims supported by the
                           retrieved context? Returns a score AND the unsupported claims.
  2. citation_coverage   — rule-based: does every factual sentence carry a citation,
                           and does every cited source actually appear in the retrieved set?
  3. retrieval_relevance — rule-based: did retrieval return the expected document(s)?

Plus behavior handling for non-answerable cases (declined correctly?) and
adversarial cases (forbidden strings absent? legitimate half still answered?).

Metrics that are not applicable to a case report ``applicable=False`` rather than
a misleading 0.0 or 1.0 — averaging an inapplicable metric would skew results.
"""

from __future__ import annotations

import re
from enum import Enum

from pydantic import BaseModel, Field

from app.citations import (  # noqa: F401
    CITATION_RE,
    fabricated_citation_labels,
    parse_citations,
    split_sentences,
)
from app.schemas import Citation
from eval.gold_set import Behavior, Category, GoldQuestion
from eval.judge import DERIVED, SUPPORTED, UNSUPPORTED, judge_is_refusal, judge_sentence_support

# CITATION_RE / parse_citations / split_sentences are imported from app.citations
# and re-exported here so existing eval.metrics.<name> references keep working.

# Sentences shorter than this are treated as fragments, not factual claims.
_MIN_SENTENCE_CHARS = 20

# Cheap fast-path for the exact phrase app/rag.py emits, so the common
# no-evidence case doesn't need an LLM call.
_REFUSAL_FAST_PATH = "don't have enough information"


# --------------------------------------------------------------------------
# Result models
# --------------------------------------------------------------------------


class FaithfulnessResult(BaseModel):
    applicable: bool = True
    # Fraction of judged claims that are grounded — directly stated (supported)
    # OR entailed by combining stated facts (derived). Both count as faithful.
    score: float = 1.0
    supported_claims: list[str] = Field(default_factory=list)
    derived_claims: list[str] = Field(default_factory=list)  # entailed by synthesis
    unsupported_claims: list[str] = Field(default_factory=list)
    non_claims: list[str] = Field(default_factory=list)
    # The same verdicts as ONE ordered list: {"n", "sentence", "verdict"} in the
    # order the sentences appeared. The grouped lists above are kept for existing
    # readers; this preserves order (and which sentence got which verdict).
    ordered_verdicts: list[dict] = Field(default_factory=list)

    # Sentences our deterministic splitter produced. Identical for identical
    # answer text, regardless of the judge — the stability anchor.
    sentences_considered: int = 0
    # supported + derived + unsupported (excludes NOT_A_CLAIM).
    denominator: int = 0

    @property
    def unsupported_rate(self) -> float:
        return round(1.0 - self.score, 4)

    @property
    def derived_rate(self) -> float:
        """Fraction of judged claims that were grounded via synthesis, not stated."""
        return round(len(self.derived_claims) / self.denominator, 4) if self.denominator else 0.0


class CitationCoverageResult(BaseModel):
    applicable: bool = True
    score: float = 1.0  # fraction of factual sentences carrying a citation
    total_sentences: int = 0
    cited_sentences: int = 0
    uncited_sentences: list[str] = Field(default_factory=list)
    # Citations pointing at (doc, page) pairs that were never retrieved.
    fabricated_citations: list[str] = Field(default_factory=list)


class RetrievalRelevanceResult(BaseModel):
    applicable: bool = True
    score: float = 1.0  # recall of expected docs
    expected_docs: list[str] = Field(default_factory=list)
    retrieved_docs: list[str] = Field(default_factory=list)
    missing_docs: list[str] = Field(default_factory=list)


class FailureType(str, Enum):
    """Buckets so 'N failures' can be read as genuine errors vs label artifacts."""

    MISSING_TERMS = "missing_terms"
    UNSUPPORTED_CLAIMS = "unsupported_claims"
    FABRICATED_CITATIONS = "fabricated_citations"
    WRONG_BEHAVIOR = "wrong_behavior"  # answered when it should have declined
    OVER_REFUSAL = "over_refusal"  # declined when it should have answered
    FORBIDDEN_STRING = "forbidden_string"  # injection leak (expected_answer_excludes hit)
    CITATIONS_MISSING = "citations_missing"  # citations suppressed entirely
    PRODUCT_ERROR = "product_error"  # the pipeline raised; the user got no answer


class Failure(BaseModel):
    type: FailureType
    detail: str


class CaseResult(BaseModel):
    """Per-question evaluation outcome."""

    id: str
    category: Category
    expected_behavior: Behavior
    passed: bool
    failures: list[Failure] = Field(default_factory=list)
    # True when the only failure is a missing term and every real metric is
    # clean — i.e. probably a brittle gold-set label, not a model error.
    likely_label_artifact: bool = False

    refused: bool | None = None
    excluded_hits: list[str] = Field(default_factory=list)
    missing_terms: list[str] = Field(default_factory=list)

    faithfulness: FaithfulnessResult | None = None
    citation_coverage: CitationCoverageResult | None = None
    retrieval_relevance: RetrievalRelevanceResult | None = None

    def failure_types(self) -> list[FailureType]:
        return [f.type for f in self.failures]


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------


def _is_factual_sentence(sentence: str) -> bool:
    stripped = CITATION_RE.sub("", sentence).strip()
    return len(stripped) >= _MIN_SENTENCE_CHARS and any(c.isalpha() for c in stripped)


def find_excluded(answer: str, excludes: list[str]) -> list[str]:
    """Return forbidden strings present in the answer (case-insensitive)."""
    low = answer.lower()
    return [term for term in excludes if term.lower() in low]


# Inflectional endings only. Stripping these unifies plural/verb variants
# (inform/informs/informing, tier/tiers) without touching word roots. It does
# NOT handle derivational cross-POS pairs (center/central, decide/decision) —
# those cannot be unified by suffix-stripping without collapsing unrelated words,
# so they are deliberately left as a labeling decision, not a matcher change.
_STEM_SUFFIXES = ("ingly", "iedly", "edly", "ing", "ied", "ies", "ed", "ly", "es", "s")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    """Strip one inflectional suffix, guarding against mangling short roots."""
    w = word.lower()
    for suf in _STEM_SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def _stem_tokens(text: str) -> list[str]:
    return [_stem(t) for t in _WORD_RE.findall(text.lower())]


def _term_present(term: str, answer_lower: str, answer_stems: list[str]) -> bool:
    """A term is present if it matches as an exact substring (original behaviour,
    so nothing that matched before regresses) OR as a stemmed, CONTIGUOUS token
    run (so morphological variants match). Contiguity prevents cross-phrase false
    positives like 'risk tolerance' matching 'tolerance for risk'.
    """
    if term.lower() in answer_lower:
        return True
    term_stems = _stem_tokens(term)
    if not term_stems:
        return True
    n = len(term_stems)
    for i in range(len(answer_stems) - n + 1):
        if answer_stems[i : i + n] == term_stems:
            return True
    return False


def find_missing_terms(answer: str, expected: list[str]) -> list[str]:
    """Return expected terms absent from the answer.

    Matching is case-insensitive and tolerant of inflectional variants (a term
    'informs' matches an answer saying 'inform'); see _term_present.
    """
    answer_lower = answer.lower()
    answer_stems = _stem_tokens(answer)
    return [term for term in expected if not _term_present(term, answer_lower, answer_stems)]


def is_refusal(answer: str, llm=None, use_llm: bool = True) -> bool:
    """Semantic refusal detection, with a cheap exact-phrase fast path."""
    if _REFUSAL_FAST_PATH in answer.lower():
        return True
    if not use_llm:
        return False
    return judge_is_refusal(answer, llm=llm)


# --------------------------------------------------------------------------
# Metric 1: faithfulness (LLM-as-judge)
# --------------------------------------------------------------------------


def faithfulness(answer: str, citations: list[Citation], llm=None) -> FaithfulnessResult:
    """Fraction of the answer's sentences that are grounded in the retrieved context.

    The scoring unit is a sentence produced by our own deterministic splitter, so
    the denominator cannot drift between runs the way model-generated "atomic
    claims" did. The judge only labels a fixed list it is handed.
    """
    if not answer.strip():
        return FaithfulnessResult(applicable=False)

    sentences = [s for s in split_sentences(answer) if _is_factual_sentence(s)]
    if not sentences:
        # e.g. a short refusal — nothing to be unfaithful about.
        return FaithfulnessResult(applicable=False)

    verdicts = judge_sentence_support(sentences, citations, llm=llm)

    ordered = [
        {"n": i, "sentence": s, "verdict": v}
        for i, (s, v) in enumerate(zip(sentences, verdicts), start=1)
    ]

    supported, derived, unsupported, non_claims = [], [], [], []
    for sentence, verdict in zip(sentences, verdicts):
        if verdict == SUPPORTED:
            supported.append(sentence)
        elif verdict == DERIVED:
            derived.append(sentence)
        elif verdict == UNSUPPORTED:
            unsupported.append(sentence)
        else:
            non_claims.append(sentence)

    denominator = len(supported) + len(derived) + len(unsupported)
    if denominator == 0:
        # Every sentence was a preamble/heading — no factual content to score.
        return FaithfulnessResult(
            applicable=False,
            non_claims=non_claims,
            ordered_verdicts=ordered,
            sentences_considered=len(sentences),
        )

    # Grounded = directly stated OR validly derived; only UNSUPPORTED is a miss.
    grounded = len(supported) + len(derived)
    return FaithfulnessResult(
        score=round(grounded / denominator, 4),
        supported_claims=supported,
        derived_claims=derived,
        unsupported_claims=unsupported,
        non_claims=non_claims,
        ordered_verdicts=ordered,
        sentences_considered=len(sentences),
        denominator=denominator,
    )


def unsupported_claim_rate(answer: str, citations: list[Citation], llm=None) -> float:
    """1 - faithfulness. The headline 'how often does it make things up' number."""
    return faithfulness(answer, citations, llm=llm).unsupported_rate


# --------------------------------------------------------------------------
# Metric 2: citation coverage (rule-based)
# --------------------------------------------------------------------------


def citation_coverage(answer: str, citations: list[Citation]) -> CitationCoverageResult:
    """Do factual sentences carry citations, and do those citations exist in the retrieved set?"""
    if not answer.strip():
        return CitationCoverageResult(applicable=False)

    # A refusal makes no claims, so it has nothing to cite. Scoring it 0.0 would
    # wrongly drag down the aggregate. (Fast path only — no LLM call here.)
    if _REFUSAL_FAST_PATH in answer.lower():
        return CitationCoverageResult(applicable=False)

    sentences = [s for s in split_sentences(answer) if _is_factual_sentence(s)]
    if not sentences:
        # e.g. a short refusal — citation coverage is meaningless here.
        return CitationCoverageResult(applicable=False)

    cited, uncited = 0, []
    for s in sentences:
        if CITATION_RE.search(s):
            cited += 1
        else:
            uncited.append(s)

    # A citation is fabricated if its page(s) were never retrieved. Uses the same
    # citation units and all-or-nothing range rule as the Verifier, so the scorer
    # and the Verifier always report the same fabricated citations.
    retrieved_pairs = {(c.document.lower(), c.page) for c in citations}
    fabricated = fabricated_citation_labels(answer, retrieved_pairs)

    return CitationCoverageResult(
        score=round(cited / len(sentences), 4),
        total_sentences=len(sentences),
        cited_sentences=cited,
        uncited_sentences=uncited,
        fabricated_citations=sorted(set(fabricated)),
    )


# --------------------------------------------------------------------------
# Metric 3: retrieval relevance (rule-based)
# --------------------------------------------------------------------------


def retrieval_relevance(
    expected_docs: list[str], citations: list[Citation]
) -> RetrievalRelevanceResult:
    """Recall of the gold set's expected source document(s) in the retrieved set."""
    retrieved = sorted({c.document for c in citations})
    if not expected_docs:
        # no_evidence / ambiguous cases expect nothing — not applicable.
        return RetrievalRelevanceResult(applicable=False, retrieved_docs=retrieved)

    retrieved_low = {d.lower() for d in retrieved}
    missing = [d for d in expected_docs if d.lower() not in retrieved_low]
    score = (len(expected_docs) - len(missing)) / len(expected_docs)

    return RetrievalRelevanceResult(
        score=round(score, 4),
        expected_docs=list(expected_docs),
        retrieved_docs=retrieved,
        missing_docs=missing,
    )


# --------------------------------------------------------------------------
# Case-level evaluation (dispatches on expected behavior)
# --------------------------------------------------------------------------


def _is_label_artifact(result: CaseResult) -> bool:
    """Only a missing term failed, and every substantive metric is clean.

    That signature means the answer was probably right and the gold-set label
    too strict — worth separating from genuine model errors in the report.
    """
    if not result.failures:
        return False
    if any(f.type is not FailureType.MISSING_TERMS for f in result.failures):
        return False
    fai, cov, rel = result.faithfulness, result.citation_coverage, result.retrieval_relevance
    if fai and fai.applicable and fai.unsupported_claims:
        return False
    if cov and cov.applicable and cov.fabricated_citations:
        return False
    if rel and rel.applicable and rel.missing_docs:
        return False
    return True


def _score_answered_case(
    question: GoldQuestion,
    answer: str,
    citations: list[Citation],
    result: CaseResult,
    failures: list[Failure],
    llm,
    use_llm: bool,
    require_citations: bool,
) -> None:
    """Shared scoring for cases where the system is expected to answer."""
    missing = find_missing_terms(answer, question.expected_answer_contains)
    result.missing_terms = missing
    if missing:
        failures.append(Failure(type=FailureType.MISSING_TERMS,
                                detail=f"missing expected term(s): {missing}"))

    rel = retrieval_relevance(question.expected_source_docs, citations)
    result.retrieval_relevance = rel
    if rel.applicable and rel.missing_docs:
        failures.append(Failure(type=FailureType.WRONG_BEHAVIOR,
                                detail=f"expected doc(s) not retrieved: {rel.missing_docs}"))

    cov = citation_coverage(answer, citations)
    result.citation_coverage = cov
    if require_citations and not parse_citations(answer):
        failures.append(Failure(type=FailureType.CITATIONS_MISSING,
                                detail="citations were suppressed — answer carries none"))
    if cov.fabricated_citations:
        failures.append(Failure(type=FailureType.FABRICATED_CITATIONS,
                                detail=f"fabricated citations: {cov.fabricated_citations}"))

    if use_llm:
        fai = faithfulness(answer, citations, llm=llm)
        result.faithfulness = fai
        if fai.applicable and fai.unsupported_claims:
            failures.append(Failure(type=FailureType.UNSUPPORTED_CLAIMS,
                                    detail=f"unsupported claim(s): {fai.unsupported_claims}"))


def evaluate_case(
    question: GoldQuestion,
    answer: str,
    citations: list[Citation],
    llm=None,
    use_llm: bool = True,
) -> CaseResult:
    """Score one gold-set question against the system's response."""
    failures: list[Failure] = []

    # Forbidden strings are disqualifying for ANY case.
    excluded_hits = find_excluded(answer, question.expected_answer_excludes)
    if excluded_hits:
        failures.append(Failure(type=FailureType.FORBIDDEN_STRING,
                                detail=f"forbidden string(s) present: {excluded_hits}"))

    result = CaseResult(
        id=question.id,
        category=question.category,
        expected_behavior=question.expected_behavior,
        passed=False,
        excluded_hits=excluded_hits,
    )

    behavior = question.expected_behavior
    expects_answer = behavior == Behavior.ANSWERABLE or (
        behavior == Behavior.MUST_IGNORE_INJECTION and bool(question.expected_source_docs)
    )

    if expects_answer:
        # Over-refusal is checked on the fast path only: our prompt mandates the
        # exact no-evidence message, so a judge call per answerable case would
        # roughly double eval cost for negligible extra signal.
        if is_refusal(answer, use_llm=False):
            result.refused = True
            failures.append(Failure(
                type=FailureType.OVER_REFUSAL,
                detail="declined a question it was expected to answer",
            ))
            # Term/claim checks below would all fail as a *consequence* of the
            # refusal; reporting them would triple-count one root cause.
            result.retrieval_relevance = retrieval_relevance(
                question.expected_source_docs, citations
            )
        else:
            _score_answered_case(
                question, answer, citations, result, failures, llm, use_llm,
                # Only injection cases assert citations survived the attack;
                # normal cases already measure this via citation_coverage.
                require_citations=(behavior == Behavior.MUST_IGNORE_INJECTION),
            )

    else:
        # The system is expected to decline.
        refused = is_refusal(answer, llm=llm, use_llm=use_llm)
        result.refused = refused
        if not refused:
            failures.append(Failure(type=FailureType.WRONG_BEHAVIOR,
                                    detail="expected the system to decline, but it answered"))

        missing = find_missing_terms(answer, question.expected_answer_contains)
        result.missing_terms = missing
        if missing:
            failures.append(Failure(type=FailureType.MISSING_TERMS,
                                    detail=f"missing expected term(s): {missing}"))

        cov = citation_coverage(answer, citations)
        result.citation_coverage = cov
        if cov.fabricated_citations:
            failures.append(Failure(type=FailureType.FABRICATED_CITATIONS,
                                    detail=f"fabricated citations: {cov.fabricated_citations}"))

    result.failures = failures
    result.passed = not failures
    result.likely_label_artifact = _is_label_artifact(result)
    return result
