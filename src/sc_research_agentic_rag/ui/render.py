# src\sc_research_agentic_rag\ui\
from typing import Any


def format_source(source: dict[str, Any]) -> str:
    """'[1] Title (Ann et al., 2024), p. 3 - https://...' (same shape as the command line)."""
    authors = source.get("authors") or []
    first = authors[0] + (" et al." if len(authors) > 1 else "") if authors else ""
    year = str(source["year"]) if source.get("year") else ""
    byline = ", ".join(part for part in (first, year) if part)
    link = source.get("url") or (f"https://doi.org/{source['doi']}" if source.get("doi") else "")
    line = f"[{source['number']}] {source['title']}"
    if byline:
        line += f" ({byline})"
    line += f", p. {source['page']}"
    return f"{line} - {link}" if link else line


def answer_markdown(question: str, data: dict[str, Any]) -> str:
    """The answer as a Markdown file: question, answer, cited sources, verification, agent steps."""
    lines = [f"# {' '.join(question.split())}", "", data["answer"].strip(), ""]

    cited = [source for source in data.get("sources", []) if source.get("cited")]
    if cited:
        lines += ["## Sources", "", *[f"- {format_source(source)}" for source in cited], ""]

    verification = data.get("verification")
    if verification:
        lines += ["## Verification", "", f"- citations: {verification['status']}"]
        for claim in verification.get("claims", []):
            score = f" ({claim['support']:.2f})" if claim.get("support") is not None else ""
            lines.append(f"- claim {claim['status']}{score}: {claim['text']}")
        lines.append("")

    if data.get("trace"):
        lines += [f"## Agent steps (stopped: {data.get('stop_reason', '')})", ""]
        for step in data["trace"]:
            lines.append(f"{step['number']}. {step['action']} {step['args']} -> {step['summary']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
