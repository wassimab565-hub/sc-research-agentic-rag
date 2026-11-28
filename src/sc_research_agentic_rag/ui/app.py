# src\sc_research_agentic_rag\ui\
# Streamlit page "Ask". Run with: python scripts/run_ui.py (the API must be running).
# This script re-runs at every click: results are kept in st.session_state, the client is cached.
from typing import Any

import streamlit as st

from sc_research_agentic_rag.ui.client import ApiClient, ApiError
from sc_research_agentic_rag.ui.config import UiSettings
from sc_research_agentic_rag.ui.render import answer_markdown, format_source

CLAIM_ICONS = {
    "supported": "✅", "weak": "⚠️", "misattributed": "🔀",
    "number_missing": "❓", "no_valid_source": "⛔", "unchecked": "➖",
}

st.set_page_config(page_title="SC Research", layout="wide")


@st.cache_resource
def get_client() -> ApiClient:
    settings = UiSettings()
    return ApiClient(settings.api_url, settings.timeout)


@st.cache_data(ttl=15, show_spinner=False)
def load_health() -> dict[str, Any]:
    try:
        return get_client().health(timeout=15)
    except ApiError as exc:
        return {"error": str(exc)}


@st.cache_data(ttl=30, show_spinner=False)
def load_papers() -> list[dict[str, Any]]:
    try:
        return get_client().papers()
    except ApiError:
        return []


def sidebar() -> dict[str, Any]:
    st.sidebar.header("Settings")
    health = load_health()
    if "error" in health:
        st.sidebar.error(health["error"])
    else:
        parts = [f"{name}: {'ok' if health[name].get('ok') else 'down'}" for name in ("qdrant", "ollama", "graph")]
        (st.sidebar.success if health["status"] == "ok" else st.sidebar.warning)(" | ".join(parts))

    modes = ["dense", "hybrid"]
    default = health.get("default_mode", "dense")
    agent = st.sidebar.radio("Pipeline", ["RAG", "Agent"], horizontal=True) == "Agent"
    options: dict[str, Any] = {
        "agent": agent,
        "mode": st.sidebar.selectbox("Retrieval mode", modes, index=modes.index(default) if default in modes else 0),
        "top_k": st.sidebar.slider("Passages (top-k)", 1, 20, 5),
    }
    options["threshold"] = (
        st.sidebar.slider("Score threshold", 0.0, 1.0, 0.4, 0.05)
        if st.sidebar.checkbox("Custom score threshold") else None
    )
    options["verify"] = st.sidebar.checkbox("Verify citations and claims", value=True)
    options["support_threshold"] = (
        st.sidebar.slider("Support threshold", 0.0, 1.0, 0.5, 0.05) if options["verify"] else None
    )
    if agent:
        options["max_steps"] = st.sidebar.slider("Max steps", 1, 10, 4)
        options["max_retrievals"] = st.sidebar.slider("Max retrievals", 1, 10, 3)

    with st.sidebar.expander("Filters"):
        sources = st.multiselect("Source", ["arxiv", "openalex", "upload"])
        year_min = st.number_input("Year min (0 = none)", min_value=0, max_value=2100, value=0)
        year_max = st.number_input("Year max (0 = none)", min_value=0, max_value=2100, value=0)
        papers = load_papers()
        titles = {paper["paper_uid"]: paper["title"] for paper in papers}
        uids = st.multiselect("Papers", list(titles), format_func=lambda uid: titles[uid])
    filters = {
        "sources": sources or None, "paper_uids": uids or None,
        "year_min": int(year_min) or None, "year_max": int(year_max) or None,
    }
    filters = {key: value for key, value in filters.items() if value is not None}
    options["filters"] = filters or None
    return options


def ask(client: ApiClient, question: str, options: dict[str, Any]) -> dict[str, Any]:
    common = {
        "mode": options["mode"], "top_k": options["top_k"], "threshold": options["threshold"],
        "filters": options["filters"], "verify": options["verify"], "support_threshold": options["support_threshold"],
    }
    if options["agent"]:
        return client.agent_ask(
            question, **common, max_steps=options["max_steps"], max_retrievals=options["max_retrievals"]
        )
    return client.ask(question, **common)


def show_verification(verification: dict[str, Any]) -> None:
    st.subheader("Verification")
    status = verification["status"]
    (st.success if status == "ok" else st.warning)(f"Citations: {status}")
    if verification["uncited_sentences"]:
        st.caption(f"{len(verification['uncited_sentences'])} sentence(s) without a citation")
    if verification.get("note"):
        st.info(verification["note"])
    for claim in verification["claims"]:
        score = f" {claim['support']:.2f}" if claim["support"] is not None else ""
        line = f"{CLAIM_ICONS.get(claim['status'], '')} **{claim['status']}**{score}: {claim['text']}"
        if claim["missing_numbers"]:
            where = "".join(f"[{n}]" for n in claim["found_in"])
            line += f" (numbers {', '.join(claim['missing_numbers'])} " + (f"are in {where}" if where else "not found") + ")"
        st.markdown(line)


def show_result(result: dict[str, Any]) -> None:
    data = result["data"]
    st.subheader("Answer")
    st.markdown(data["answer"])
    if data["invalid_citations"]:
        numbers = ", ".join(f"[{n}]" for n in data["invalid_citations"])
        st.warning(f"The answer cites unknown sources: {numbers}")
    if data.get("verification"):
        show_verification(data["verification"])

    if data["sources"]:
        st.subheader("Sources")
        for source in data["sources"]:
            label = format_source(source) + ("  (cited)" if source["cited"] else "")
            with st.expander(label):
                st.caption(f"score {source['score']:.3f} | {source['source']} | {source['paper_uid']}")
                st.text(source["text"])

    if data.get("trace") is not None and result["agent"]:
        st.subheader(f"Agent steps (stopped: {data['stop_reason']})")
        lines = [f"{s['number']}. {s['action']} {s['args']} -> {s['summary']}" for s in data["trace"]]
        st.code("\n".join(lines) or "no step", language=None)

    st.download_button(
        "Export Markdown", answer_markdown(result["question"], data), file_name="answer.md", mime="text/markdown"
    )


def main() -> None:
    st.title("SC Research")
    client = get_client()
    options = sidebar()

    question = st.text_area("Question", height=100)
    if st.button("Ask", type="primary", disabled=not question.strip()):
        with st.spinner("Waiting for the model (the first request after a start can take over a minute)..."):
            try:
                data = ask(client, question, options)
            except ApiError as exc:
                st.session_state.pop("result", None)
                st.session_state["error"] = str(exc)
            else:
                st.session_state.pop("error", None)
                st.session_state["result"] = {"question": question, "agent": options["agent"], "data": data}

    if "error" in st.session_state:
        st.error(st.session_state["error"])
    if "result" in st.session_state:
        show_result(st.session_state["result"])


main()
