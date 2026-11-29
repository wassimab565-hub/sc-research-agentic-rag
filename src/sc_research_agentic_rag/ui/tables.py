# src\sc_research_agentic_rag\ui\
from typing import Any

AUTHORS_SHOWN = 3


def _authors(authors: list[str]) -> str:
    return ", ".join(authors[:AUTHORS_SHOWN]) + (" et al." if len(authors) > AUTHORS_SHOWN else "")


def papers_rows(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "title": paper["title"], "authors": _authors(paper["authors"]), "year": paper["year"],
            "source": paper["source"], "chunks": paper["chunks"], "paper_uid": paper["paper_uid"],
        }
        for paper in papers
    ]


def concept_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "uid": paper["uid"], "title": paper["title"] or paper["uid"], "year": paper["year"],
            "authors": _authors(paper["authors"]), "pages": ", ".join(str(page) for page in paper["pages"]),
            "chunks": paper["chunks"],
        }
        for paper in data["papers"]
    ]


def author_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"uid": paper["uid"], "title": paper["title"] or paper["uid"], "year": paper["year"]}
        for paper in data["papers"]
    ]


def related_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "uid": paper["uid"], "title": paper["title"] or paper["uid"], "year": paper["year"],
            "score": round(paper["score"], 2), "shared concepts": ", ".join(paper["shared"]),
        }
        for paper in data["papers"]
    ]


def name_count_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Concepts with their number of chunks (similar concepts, main concepts of an author)."""
    return [{"concept": item["name"], "chunks": item["count"]} for item in items]
