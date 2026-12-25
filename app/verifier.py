"""Citation verifier.

Checks every citation in a generated answer against the (document, page) pairs
that were actually retrieved. A citation pointing at anything not retrieved is
"fabricated" — the model invented (or misremembered) an attribution.

Handling of a fabricated citation (chosen deliberately): the answer is NOT
silently passed through, nor is the claim deleted. The fabricated page is
redacted from the answer text and replaced inline with an [unverified] tag, so
the reader sees the assertion is not backed by retrieved evidence while
correct-but-mis-cited content is preserved. When a citation groups several
pages, the valid pages are kept and only the fabricated ones are dropped, so the
marked text always reads cleanly (no dangling ", p.99)" fragments). The tag text
carries NO page number — it must never reintroduce a page a gold question
forbids (e.g. q031 forbids "p.99").

A page range is one all-or-nothing citation: valid only if every page in it was
retrieved. The fabricated page recorded in the result is the range's first page.

Pure and LLM-free — deterministic and cheap. The LangGraph Verifier/Decision
node wraps this.
"""

from __future__ import annotations

from app.citations import CitationUnit, find_citation_groups, unit_retrieved
from app.schemas import Citation, CitationRef, VerificationResult

UNVERIFIED_TAG = "[unverified — citation not in retrieved sources]"


def _retrieved_pairs(retrieved: list[Citation] | list[tuple[str, int]]) -> set[tuple[str, int]]:
    """Normalise retrieved evidence to a set of (lowercased doc, page) pairs."""
    pairs: set[tuple[str, int]] = set()
    for item in retrieved:
        if isinstance(item, Citation):
            pairs.add((item.document.lower(), item.page))
        else:
            doc, page = item
            pairs.add((str(doc).lower(), int(page)))
    return pairs


def _render_kept(units: list[CitationUnit], has_parens: bool) -> str:
    """Rebuild a citation group from the units that passed, plus the tag.

    With no surviving unit the whole citation becomes just the tag; otherwise the
    kept units are re-emitted cleanly and the tag follows.
    """
    if not units:
        return UNVERIFIED_TAG
    inner = "; ".join(f"{u.document}, {u.ref.render()}" for u in units)
    rendered = f"({inner})" if has_parens else inner
    return f"{rendered} {UNVERIFIED_TAG}"


def verify_citations(
    answer: str,
    retrieved: list[Citation] | list[tuple[str, int]],
) -> tuple[VerificationResult, str]:
    """Verify an answer's citations against the retrieved set.

    Returns (result, marked_answer). The marked answer has each fabricated
    citation redacted and replaced with an [unverified] tag; if nothing was
    fabricated it is the original answer, unchanged. The decision is independent
    of the order pages are cited in, because pass/fabricated membership is
    set-based.
    """
    retrieved_set = _retrieved_pairs(retrieved)

    passed: list[CitationRef] = []
    fabricated: list[CitationRef] = []
    edits: list[tuple[int, int, str]] = []  # (start, end, replacement)

    for group in find_citation_groups(answer):
        kept: list[CitationUnit] = []
        group_has_fabricated = False
        for unit in group.units:
            ref = CitationRef(document=unit.document, page=unit.ref.start)
            if unit_retrieved(unit, retrieved_set):
                passed.append(ref)
                kept.append(unit)
            else:
                fabricated.append(ref)
                group_has_fabricated = True
        if group_has_fabricated:
            edits.append((group.start, group.end, _render_kept(kept, group.has_parens)))

    # Apply edits right-to-left so earlier offsets stay valid.
    marked = answer
    for start, end, replacement in sorted(edits, key=lambda e: e[0], reverse=True):
        marked = marked[:start] + replacement + marked[end:]

    return VerificationResult(
        verified=not fabricated,
        passed=passed,
        fabricated=fabricated,
    ), marked
