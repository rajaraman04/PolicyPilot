"""Citation parsing utilities shared by the app pipeline and the eval harness.

Lives in app/ so app/verifier.py can reuse it without app/ importing from eval/.
eval/metrics.py re-exports these names for backward compatibility.

A citation in an answer looks like ``(nist_csf.pdf, p.8)``. The model may also
group several pages or documents in one parenthesis, and may cite a page range:

    (nist_csf.pdf, p.8, p.99)        -> two citations, each checked on its own
    (nist_csf.pdf, p.8 and p.99)     -> two citations
    (nist_csf.pdf, pp. 8, 99)        -> two citations
    (nist_csf.pdf, pp. 8-10)         -> ONE citation (a range), all-or-nothing
    (nist_csf.pdf, p.4; nist_rmf.pdf, p.31)  -> two citations, different docs

A page range is treated as a single citation: it is valid only if every page in
it was retrieved, so a huge range cannot spawn dozens of fabricated citations.
Ordinary prose such as "see page 4" never matches, because a ``.pdf`` filename
is required.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# The page portion that can follow a filename: an optional "p."/"pp.", a page or
# a range ("8-10", hyphen or en dash), then optionally more items separated by
# ",", "and" or "&". Kept as a fragment so CITATION_RE and tests can share it.
_PAGE_BLOCK = (
    r"(?:pp?\.?\s*)?\d+(?:\s*[-\u2013]\s*\d+)?"
    r"(?:\s*(?:,|and|&)\s*(?:pp?\.?\s*)?\d+(?:\s*[-\u2013]\s*\d+)?)*"
)

# One document-segment of a citation: a ``.pdf`` filename, a comma, then its
# page block. Group 1 = filename, Group 2 = the page block. Requiring the
# ``.pdf`` is what stops "see page 4" from matching. ``.sub``/``.search`` on
# this regex still strip/detect a whole citation (used by decision/metrics),
# so those callers need no change.
CITATION_RE = re.compile(
    r"([\w\-.]+\.pdf)\s*,\s*(" + _PAGE_BLOCK + r")",
    re.IGNORECASE,
)

# One item inside a page block: a range "8-10" (group 1,2) or a single page
# (group 3).
_PAGE_ITEM_RE = re.compile(r"(\d+)\s*[-\u2013]\s*(\d+)|(\d+)")

# A parenthesised run; we only treat it as a citation group if it holds a .pdf.
_PAREN_RE = re.compile(r"\(([^()]*)\)")


@dataclass(frozen=True)
class PageRef:
    """A single page (start == end) or an inclusive page range."""

    start: int
    end: int

    @property
    def is_range(self) -> bool:
        return self.end != self.start

    def pages(self) -> range:
        return range(self.start, self.end + 1)

    def render(self) -> str:
        return f"p.{self.start}" if not self.is_range else f"pp.{self.start}-{self.end}"


@dataclass(frozen=True)
class CitationUnit:
    """One atomic citation: a document plus one page or one range."""

    document: str
    ref: PageRef


@dataclass(frozen=True)
class CitationGroup:
    """A citation occurrence in the text, with the units it contains.

    ``start``/``end`` are character offsets of the whole occurrence (including
    the surrounding parentheses when ``has_parens`` is True), so the verifier can
    rewrite exactly this span when some of its units are fabricated.
    """

    start: int
    end: int
    has_parens: bool
    units: tuple[CitationUnit, ...]


def _page_refs(block: str) -> list[PageRef]:
    """Parse a page block like 'p.8, p.99' or 'pp. 8-10' into PageRefs."""
    refs: list[PageRef] = []
    for m in _PAGE_ITEM_RE.finditer(block):
        if m.group(1) is not None:  # a range "a-b"
            a, b = int(m.group(1)), int(m.group(2))
            refs.append(PageRef(min(a, b), max(a, b)))
        else:
            p = int(m.group(3))
            refs.append(PageRef(p, p))
    return refs


def _units_in(segment: str) -> list[CitationUnit]:
    units: list[CitationUnit] = []
    for m in CITATION_RE.finditer(segment):
        doc = m.group(1)
        for ref in _page_refs(m.group(2)):
            units.append(CitationUnit(document=doc, ref=ref))
    return units


def find_citation_groups(text: str) -> list[CitationGroup]:
    """Locate every citation occurrence in ``text``, in order of appearance.

    Parenthesised groups are found first (so one parenthesis holding several
    documents/pages is one group); any citation outside parentheses is also
    captured as its own group.
    """
    groups: list[CitationGroup] = []
    covered: list[tuple[int, int]] = []

    for pm in _PAREN_RE.finditer(text):
        if ".pdf" not in pm.group(1).lower():
            continue
        units = _units_in(pm.group(1))
        if not units:
            continue
        groups.append(CitationGroup(pm.start(), pm.end(), True, tuple(units)))
        covered.append((pm.start(), pm.end()))

    for m in CITATION_RE.finditer(text):
        if any(cs <= m.start() < ce for cs, ce in covered):
            continue  # already part of a parenthesised group
        units = _units_in(m.group(0))
        if units:
            groups.append(CitationGroup(m.start(), m.end(), False, tuple(units)))

    groups.sort(key=lambda g: g.start)
    return groups


def unit_retrieved(unit: CitationUnit, retrieved: set[tuple[str, int]]) -> bool:
    """A citation unit is backed only if EVERY page it covers was retrieved.

    ``retrieved`` is a set of (lowercased document, page) pairs. This is the one
    all-or-nothing rule both the Verifier and the eval scorer use, so their
    fabricated counts always agree (a range is one citation, not one per page).
    """
    return all((unit.document.lower(), p) in retrieved for p in unit.ref.pages())


def fabricated_citation_labels(answer: str, retrieved: set[tuple[str, int]]) -> list[str]:
    """Clean per-citation labels for units whose pages were not all retrieved.

    Uses the same citation units and all-or-nothing rule as the Verifier, so the
    eval scorer and the Verifier report the same fabricated citations.
    """
    labels: list[str] = []
    for group in find_citation_groups(answer):
        for unit in group.units:
            if not unit_retrieved(unit, retrieved):
                labels.append(f"({unit.document}, {unit.ref.render()})")
    return labels


def parse_citations(answer: str) -> list[tuple[str, int]]:
    """Extract (document, page) pairs cited inline in an answer.

    One pair per citation, in order. A range is represented by its first page,
    so it still counts as a single citation.
    """
    out: list[tuple[str, int]] = []
    for m in CITATION_RE.finditer(answer):
        doc = m.group(1)
        for ref in _page_refs(m.group(2)):
            out.append((doc, ref.start))
    return out


def split_sentences(text: str) -> list[str]:
    """Split into sentences without breaking on the '.' inside '(file.pdf, p.8)'.

    Citations are masked before splitting, then restored.
    """
    spans = list(CITATION_RE.finditer(text))
    masked = text
    for i, m in enumerate(reversed(spans)):
        idx = len(spans) - 1 - i
        masked = masked[: m.start()] + f"\x00C{idx}\x00" + masked[m.end() :]

    parts = re.split(r"(?<=[.!?])\s+", masked)

    out = []
    for part in parts:
        restored = part
        for idx, m in enumerate(spans):
            restored = restored.replace(f"\x00C{idx}\x00", m.group(0))
        if restored.strip():
            out.append(restored.strip())
    return out
