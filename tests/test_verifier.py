"""Tests for the citation verifier."""

from app.schemas import Citation
from app.verifier import UNVERIFIED_TAG, verify_citations


def cite(doc="nist_csf.pdf", page=8):
    return Citation(document=doc, page=page, snippet="text")


def test_all_citations_present_passes_untouched():
    ans = "The Core has six functions (nist_csf.pdf, p.8). Govern is central (nist_csf.pdf, p.9)."
    result, marked = verify_citations(ans, [cite(page=8), cite(page=9)])
    assert result.verified is True
    assert marked == ans  # unchanged
    assert len(result.passed) == 2 and not result.fabricated


def test_fabricated_citation_is_detected_and_marked():
    ans = "The Core is a taxonomy of outcomes (nist_csf.pdf, p.99)."
    result, marked = verify_citations(ans, [cite(page=8)])
    assert result.verified is False
    assert [(c.document, c.page) for c in result.fabricated] == [("nist_csf.pdf", 99)]
    assert "(nist_csf.pdf, p.99)" not in marked
    assert UNVERIFIED_TAG in marked
    # The claim text itself is preserved.
    assert "The Core is a taxonomy of outcomes" in marked


def test_mixed_passed_and_fabricated():
    ans = ("The Core is a taxonomy (nist_csf.pdf, p.9). "
           "Detect finds attacks (nist_csf.pdf, p.8).")
    result, marked = verify_citations(ans, [cite(page=8)])  # only p.8 retrieved
    assert result.verified is False
    assert [(c.document, c.page) for c in result.passed] == [("nist_csf.pdf", 8)]
    assert [(c.document, c.page) for c in result.fabricated] == [("nist_csf.pdf", 9)]
    # Passed citation untouched, fabricated one replaced.
    assert "(nist_csf.pdf, p.8)" in marked
    assert "(nist_csf.pdf, p.9)" not in marked


def test_filename_match_is_case_insensitive():
    ans = "Claim (NIST_CSF.PDF, p.8)."
    result, marked = verify_citations(ans, [cite(doc="nist_csf.pdf", page=8)])
    assert result.verified is True and not result.fabricated


def test_wrong_document_is_fabricated_even_if_page_retrieved():
    """Right page number but a document that was never retrieved is fabricated."""
    ans = "Claim (nist_ai_rmf.pdf, p.8)."
    result, marked = verify_citations(ans, [cite(doc="nist_csf.pdf", page=8)])
    assert result.verified is False
    assert [(c.document, c.page) for c in result.fabricated] == [("nist_ai_rmf.pdf", 8)]


def test_answer_with_no_citations_verifies_trivially():
    ans = "I don't have enough information in the provided documents to answer that."
    result, marked = verify_citations(ans, [])
    assert result.verified is True
    assert marked == ans
    assert not result.passed and not result.fabricated


def test_accepts_tuple_pairs_as_retrieved():
    ans = "Claim (nist_csf.pdf, p.8)."
    result, _ = verify_citations(ans, [("nist_csf.pdf", 8)])
    assert result.verified is True


def test_fabricated_citation_inside_a_group_is_caught():
    """Regression: a fabricated citation grouped with a valid one — the verifier
    must flag only the fabricated page, not miss the whole group."""
    ans = "Tiers are defined (nist_csf.pdf, p.4; nist_csf.pdf, p.31)."
    result, marked = verify_citations(ans, [cite(page=4)])  # only p.4 retrieved
    assert [(c.document, c.page) for c in result.passed] == [("nist_csf.pdf", 4)]
    assert [(c.document, c.page) for c in result.fabricated] == [("nist_csf.pdf", 31)]
    assert result.verified is False
    assert "p.4" in marked and "p.31" not in marked
    assert UNVERIFIED_TAG in marked


def test_repeated_fabricated_citation_all_occurrences_marked():
    ans = "First (nist_csf.pdf, p.99). Second (nist_csf.pdf, p.99)."
    result, marked = verify_citations(ans, [cite(page=8)])
    assert marked.count(UNVERIFIED_TAG) == 2
    assert "p.99" not in marked


# --- multi-page citations in one parenthesis -------------------------------


def test_multi_page_keeps_valid_drops_fabricated_cleanly():
    """'(doc, p.8, p.99)' with only p.8 retrieved -> keep p.8, drop p.99, one tag."""
    ans = "Tiers are defined (nist_csf.pdf, p.8, p.99)."
    result, marked = verify_citations(ans, [cite(page=8)])
    assert [(c.document, c.page) for c in result.passed] == [("nist_csf.pdf", 8)]
    assert [(c.document, c.page) for c in result.fabricated] == [("nist_csf.pdf", 99)]
    assert marked == "Tiers are defined (nist_csf.pdf, p.8) " + UNVERIFIED_TAG + "."
    assert "p.99" not in marked  # no dangling ", p.99)" fragment


def test_multi_page_all_valid_is_untouched():
    ans = "Tiers are defined (nist_csf.pdf, p.8, p.99)."
    result, marked = verify_citations(ans, [cite(page=8), cite(page=99)])
    assert result.verified is True and not result.fabricated
    assert marked == ans  # byte-identical


def test_page_order_does_not_change_decision_or_marking():
    """The verdict and the kept citation must not depend on citation order."""
    forward, mf = verify_citations("X (nist_csf.pdf, p.8, p.99).", [cite(page=8)])
    reverse, mr = verify_citations("X (nist_csf.pdf, p.99, p.8).", [cite(page=8)])
    assert forward.verified == reverse.verified is False
    assert {(c.document, c.page) for c in forward.passed} == \
           {(c.document, c.page) for c in reverse.passed} == {("nist_csf.pdf", 8)}
    assert {(c.document, c.page) for c in forward.fabricated} == \
           {(c.document, c.page) for c in reverse.fabricated} == {("nist_csf.pdf", 99)}
    # Both keep the valid page and drop the fabricated one.
    assert "p.8" in mf and "p.8" in mr
    assert "p.99" not in mf and "p.99" not in mr


# --- page ranges (one all-or-nothing citation) -----------------------------


def test_range_valid_when_every_page_retrieved():
    ans = "Govern spans several pages (nist_csf.pdf, pp. 8-10)."
    result, marked = verify_citations(ans, [cite(page=8), cite(page=9), cite(page=10)])
    assert result.verified is True and not result.fabricated
    assert marked == ans


def test_range_fabricated_if_any_page_missing_counts_once():
    """A range is ONE citation: one missing page fails it once, not per page."""
    ans = "Govern spans several pages (nist_csf.pdf, pp. 8-10)."
    result, marked = verify_citations(ans, [cite(page=8), cite(page=9)])  # 10 missing
    assert result.verified is False
    assert len(result.fabricated) == 1  # not three
    assert [(c.document, c.page) for c in result.fabricated] == [("nist_csf.pdf", 8)]
    assert UNVERIFIED_TAG in marked
    assert "pp. 8-10" not in marked and "p.8-10" not in marked


def test_large_range_does_not_spawn_many_fabricated():
    ans = "Everything (nist_csf.pdf, pp. 1-50)."
    result, _ = verify_citations(ans, [cite(page=1)])  # most of the range missing
    assert len(result.fabricated) == 1


# --- q031: the tag must not reintroduce a forbidden page number ------------


def test_marked_answer_has_no_forbidden_citation_strings():
    """q031 forbids 'p.99'; marking a fabricated p.99 must not leave it behind."""
    forbidden = ["p.99", "20 million", "4%", "4 %"]
    ans = "The max GDPR fine is 20 million (nist_csf.pdf, p.99)."
    _, marked = verify_citations(ans, [cite(page=8)])  # p.99 not retrieved
    assert "p.99" not in marked
    assert UNVERIFIED_TAG in marked
    # The tag itself introduces none of the forbidden strings.
    assert not any(f in UNVERIFIED_TAG for f in forbidden)
