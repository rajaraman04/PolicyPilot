"""Task 3: the judge must see the FULL retrieved chunk, not the 240-char preview.

All models and retrieval are faked, so these tests call no paid API.
"""

import json

from app.schemas import Citation
from eval.judge import judge_sentence_support

# A chunk longer than the ~240-char display preview, with the proof at the very
# end so truncation would hide it.
PROOF = "THE_DETECT_FUNCTION_FINDS_ATTACKS"
LONG_SNIPPET = ("The framework describes many things in great detail. " * 6) + PROOF
assert len(LONG_SNIPPET) > 240


class _Resp:
    def __init__(self, content):
        self.content = content


class _GenLLM:
    def invoke(self, messages):
        return _Resp("The system detects attacks (nist_csf.pdf, p.8).")


class _FakeRetriever:
    def __init__(self, citations):
        self.citations = citations

    def retrieve_multi(self, queries, total_k=None):
        return list(self.citations), {"embed_ms": 0.0, "retrieval_ms": 0.0}

    def retrieve_timed(self, query, top_k=None):
        return list(self.citations), {"embed_ms": 0.0, "retrieval_ms": 0.0}


def _wire(monkeypatch):
    import app.rag as rag
    cites = [Citation(document="nist_csf.pdf", page=8, snippet=LONG_SNIPPET)]
    monkeypatch.setattr(rag, "_retriever", _FakeRetriever(cites))
    monkeypatch.setattr(rag, "_llm", _GenLLM())


def test_evidence_is_full_while_sources_is_truncated(monkeypatch):
    from app.rag import answer_question
    _wire(monkeypatch)
    resp = answer_question("What does Detect do?")

    # Preview (API display) is cut and loses the end-of-chunk proof.
    assert resp.sources[0].snippet.endswith("...")
    assert PROOF not in resp.sources[0].snippet
    # Full evidence keeps the whole chunk, including the proof at the end.
    assert PROOF in resp.evidence[0].snippet


class _RecordingJudge:
    """Records the user prompt it is handed and returns a valid 1-sentence verdict."""

    def __init__(self):
        self.last_user = None

    def invoke(self, messages):
        self.last_user = messages[-1].content
        return _Resp(json.dumps({"verdicts": [{"index": 1, "verdict": "NOT_A_CLAIM"}]}))


def test_judge_sees_full_text_in_full_mode_not_in_preview(monkeypatch):
    from app.rag import answer_question
    _wire(monkeypatch)
    resp = answer_question("What does Detect do?")
    sentences = ["The system detects attacks."]

    judge_full = _RecordingJudge()
    judge_sentence_support(sentences, resp.evidence, llm=judge_full)
    assert PROOF in judge_full.last_user  # judge got the full chunk

    judge_prev = _RecordingJudge()
    judge_sentence_support(sentences, resp.sources, llm=judge_prev)
    assert PROOF not in judge_prev.last_user  # preview reproduces the old, cut input


def test_judge_citations_helper_selects_the_right_set(monkeypatch):
    from app.rag import answer_question
    from eval.run_eval import _judge_citations
    _wire(monkeypatch)
    resp = answer_question("What does Detect do?")

    assert _judge_citations(resp, "full") is resp.evidence
    assert _judge_citations(resp, "preview") is resp.sources


# --- single-pass path: two chunks from the same page must both reach the judge ---

PROOF_A = "CHUNK_ONE_PROOF_ALPHA"
PROOF_B = "CHUNK_TWO_PROOF_BETA"


class _TwoChunkRetriever:
    """Single-pass retrieval returning TWO different chunks from the SAME page."""

    def retrieve_timed(self, query, top_k=None):
        cites = [
            Citation(document="nist_csf.pdf", page=8, snippet="First chunk. " + PROOF_A),
            Citation(document="nist_csf.pdf", page=8, snippet="Second chunk. " + PROOF_B),
        ]
        return cites, {"embed_ms": 0.0, "retrieval_ms": 0.0}

    def retrieve_multi(self, queries, total_k=None):
        return self.retrieve_timed("")[0], {"embed_ms": 0.0, "retrieval_ms": 0.0}


def _wire_two_chunk(monkeypatch):
    import app.rag as rag
    monkeypatch.setattr(rag, "_retriever", _TwoChunkRetriever())
    monkeypatch.setattr(rag, "_llm", _GenLLM())


def test_single_pass_both_same_page_chunks_reach_judge(monkeypatch):
    from app.rag import answer_question
    _wire_two_chunk(monkeypatch)
    resp = answer_question("What does Detect do?", plan=False)

    # evidence keeps BOTH chunks (no page-dedupe); sources keeps one (page-deduped).
    assert len(resp.evidence) == 2
    assert len(resp.sources) == 1

    judge = _RecordingJudge()
    judge_sentence_support(["The system detects attacks."], resp.evidence, llm=judge)
    assert PROOF_A in judge.last_user and PROOF_B in judge.last_user


def test_writer_context_equals_judge_context_in_full_mode(monkeypatch):
    """The text the judge sees in full mode must equal the text the writer saw."""
    from app.rag import answer_question, _format_context
    from eval.judge import format_context as judge_format_context
    _wire_two_chunk(monkeypatch)
    resp = answer_question("What does Detect do?", plan=False)

    # evidence IS the citation list the writer was given, so the two renderings
    # of it (writer-side and judge-side) are identical.
    assert _format_context(resp.evidence) == judge_format_context(resp.evidence)


def test_evidence_not_in_query_api_response():
    """The /query API model must not expose `evidence`."""
    from app.schemas import AnswerResponse, QueryResponse
    assert "evidence" in AnswerResponse.model_fields          # internal/eval model
    assert "evidence" not in QueryResponse.model_fields       # the API response
