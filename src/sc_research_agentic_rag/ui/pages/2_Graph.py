# src\sc_research_agentic_rag\ui\pages\
# Streamlit page "Graph": relational questions answered by the knowledge graph (no LLM).
from collections.abc import Callable
from typing import Any

import streamlit as st

from sc_research_agentic_rag.ui.client import ApiError
from sc_research_agentic_rag.ui.common import get_client
from sc_research_agentic_rag.ui.tables import author_rows, concept_rows, name_count_rows, related_rows

st.set_page_config(page_title="Graph", layout="wide")
st.title("Knowledge graph")
st.caption("Answers come straight from Neo4j (no LLM). Papers uploaded from the UI are not in the graph.")
client = get_client()


def call(request: Callable[[], dict[str, Any]]) -> dict[str, Any] | None:
    try:
        return request()
    except ApiError as exc:
        st.error(str(exc))
        return None


def show_table(rows: list[dict[str, Any]], empty: str) -> None:
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.info(empty)


concept_tab, author_tab, related_tab = st.tabs(["Concept", "Author", "Related papers"])

with concept_tab:
    with st.form("concept"):
        name = st.text_input("Concept (for example BM25)")
        limit = st.slider("Max papers", 1, 50, 10, key="concept_limit")
        submitted = st.form_submit_button("Search")
    if submitted and name.strip():
        data = call(lambda: client.graph_concept(name, limit))
        if data is not None:
            show_table(concept_rows(data), f"No paper mentions '{name}'.")
            if not data["papers"] and data["similar_concepts"]:
                st.caption("Similar concepts:")
                st.dataframe(name_count_rows(data["similar_concepts"]), hide_index=True)

with author_tab:
    with st.form("author"):
        name = st.text_input("Author (partial name allowed)")
        limit = st.slider("Max papers", 1, 50, 10, key="author_limit")
        submitted = st.form_submit_button("Search")
    if submitted and name.strip():
        data = call(lambda: client.graph_author(name, limit))
        if data is not None:
            if data["matched_authors"]:
                st.caption("Matched authors: " + ", ".join(data["matched_authors"]))
            show_table(author_rows(data), f"No author matches '{name}'.")
            if data["concepts"]:
                st.caption("Main concepts:")
                st.dataframe(name_count_rows(data["concepts"]), hide_index=True)

with related_tab:
    with st.form("related"):
        uid = st.text_input("Paper uid (for example arxiv:2305.06983)")
        limit = st.slider("Max papers", 1, 50, 10, key="related_limit")
        submitted = st.form_submit_button("Search")
    if submitted and uid.strip():
        data = call(lambda: client.graph_related(uid, limit))
        if data is not None:
            show_table(related_rows(data), f"No related paper for '{uid}' (unknown uid, or no extracted concepts).")
