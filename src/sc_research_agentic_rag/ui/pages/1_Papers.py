# src\sc_research_agentic_rag\ui\pages\
# Streamlit page "Papers": add a PDF to the corpus and list the indexed papers.
import streamlit as st

from sc_research_agentic_rag.ui.client import ApiError
from sc_research_agentic_rag.ui.common import get_client
from sc_research_agentic_rag.ui.tables import papers_rows

st.set_page_config(page_title="Papers", layout="wide")
st.title("Papers")
client = get_client()

st.subheader("Add a PDF")
st.caption("The PDF is added to the real corpus (vector store and chunk files). It is not added to the knowledge graph.")
uploaded = st.file_uploader("PDF file", type=["pdf"])
if st.button("Upload and index", type="primary", disabled=uploaded is None):
    with st.spinner("Processing and indexing (this can take a minute)..."):
        try:
            result = client.upload(uploaded.name, uploaded.getvalue())
        except ApiError as exc:
            st.error(str(exc))
        else:
            st.success(f"{result['paper_uid']}: {result['chunks']} chunks indexed")
            st.cache_data.clear()  # the paper filter of the Ask page must see the new paper

st.subheader("Indexed papers")
try:
    papers = client.papers()
except ApiError as exc:
    st.error(str(exc))
    st.stop()
st.caption(f"{len(papers)} papers, {sum(paper['chunks'] for paper in papers)} chunks")
st.dataframe(papers_rows(papers), hide_index=True)
