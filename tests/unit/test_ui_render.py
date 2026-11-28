from sc_research_agentic_rag.ui.render import answer_markdown, format_source


def source(number: int = 1, **kwargs) -> dict:
    base = {
        "number": number, "title": "Paper One", "authors": ["Ann", "Bob"], "year": 2024,
        "doi": None, "url": "https://x/1", "page": 3, "cited": True,
    }
    return {**base, **kwargs}


def test_format_source() -> None:
    assert format_source(source()) == "[1] Paper One (Ann et al., 2024), p. 3 - https://x/1"
    assert format_source(source(authors=["Solo"], year=None, url=None, doi="10.1/x")) == (
        "[1] Paper One (Solo), p. 3 - https://doi.org/10.1/x"
    )
    assert format_source(source(authors=[], year=None, url=None)) == "[1] Paper One, p. 3"


def test_answer_markdown_lists_only_cited_sources() -> None:
    data = {
        "answer": "Dense retrieval uses a dot product [1].",
        "sources": [source(1), source(2, title="Other", cited=False)],
        "verification": None,
    }
    text = answer_markdown("What  is\nDPR?", data)
    assert text.startswith("# What is DPR?\n\nDense retrieval uses a dot product [1].\n")
    assert "- [1] Paper One (Ann et al., 2024), p. 3 - https://x/1" in text
    assert "Other" not in text and "Verification" not in text and text.endswith("\n")


def test_answer_markdown_with_verification_and_trace() -> None:
    data = {
        "answer": "A [1].",
        "sources": [],
        "verification": {
            "status": "ok",
            "claims": [
                {"status": "supported", "support": 0.91, "text": "A [1]."},
                {"status": "unchecked", "support": None, "text": "B [1]."},
            ],
        },
        "stop_reason": "answered",
        "trace": [{"number": 1, "action": "retrieve_evidence", "args": {"query": "a"}, "summary": "2 passages"}],
    }
    text = answer_markdown("q?", data)
    assert "- citations: ok" in text
    assert "- claim supported (0.91): A [1]." in text
    assert "- claim unchecked: B [1]." in text
    assert "## Agent steps (stopped: answered)" in text
    assert "1. retrieve_evidence {'query': 'a'} -> 2 passages" in text
    assert "## Sources" not in text
