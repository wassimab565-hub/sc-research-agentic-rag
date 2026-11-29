from sc_research_agentic_rag.ui.tables import author_rows, concept_rows, name_count_rows, papers_rows, related_rows


def test_papers_rows_shorten_authors() -> None:
    papers = [
        {"paper_uid": "arxiv:1", "title": "One", "authors": ["A", "B", "C", "D"], "year": 2024, "source": "arxiv", "chunks": 5},
        {"paper_uid": "upload:r", "title": "r", "authors": [], "year": None, "source": "upload", "chunks": 2},
    ]
    rows = papers_rows(papers)
    assert rows[0] == {"title": "One", "authors": "A, B, C et al.", "year": 2024, "source": "arxiv", "chunks": 5, "paper_uid": "arxiv:1"}
    assert (rows[1]["authors"], rows[1]["year"]) == ("", None)
    assert papers_rows([]) == []


def test_concept_rows_use_the_uid_when_there_is_no_title() -> None:
    data = {"papers": [
        {"uid": "arxiv:1", "title": "One", "year": 2020, "authors": ["Ann"], "pages": [3, 7], "chunks": 2},
        {"uid": "upload:x", "title": None, "year": None, "authors": [], "pages": [1], "chunks": 1},
    ]}
    rows = concept_rows(data)
    assert rows[0] == {"uid": "arxiv:1", "title": "One", "year": 2020, "authors": "Ann", "pages": "3, 7", "chunks": 2}
    assert rows[1]["title"] == "upload:x"


def test_author_related_and_name_count_rows() -> None:
    assert author_rows({"papers": [{"uid": "a", "title": None, "year": None, "matched_authors": ["P. Lewis"]}]}) == [
        {"uid": "a", "title": "a", "year": None}
    ]
    related = {"papers": [{"uid": "q", "title": "Q", "year": 2021, "score": 1.2345, "shared": ["BM25", "DPR"]}]}
    assert related_rows(related) == [
        {"uid": "q", "title": "Q", "year": 2021, "score": 1.23, "shared concepts": "BM25, DPR"}
    ]
    assert name_count_rows([{"name": "BM25", "count": 25}]) == [{"concept": "BM25", "chunks": 25}]
