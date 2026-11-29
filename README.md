# SC-Research-Agentic-RAG

**A research assistant for scientific literature that answers with citations, and checks its own answers.**

It searches arXiv and OpenAlex, processes PDFs, retrieves evidence with dense + BM25 hybrid search, answers with a local LLM, builds a knowledge graph of papers and concepts, and runs a bounded agent that chooses between evidence retrieval, graph lookup and literature search. Every answer can be verified: citation numbers are validated and each cited claim is checked against the passage it cites.

![Ask page: RAG answer with verification and sources](docs/screenshots/01-ui-ask-rag.png)

---

## Table of contents

- [Why this project](#why-this-project)
- [Features](#features)
- [Architecture](#architecture)
- [Screenshots](#screenshots)
- [Results](#results)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Tests](#tests)
- [Engineering notes](#engineering-notes)
- [Limitations and roadmap](#limitations-and-roadmap)
- [License and acknowledgments](#license-and-acknowledgments)

---

## Why this project

A language model can write a convincing answer that its sources do not support. This project is built around three rules:

1. **Answer only from retrieved passages** and cite them as `[n]`; if nothing relevant is found, say so (the LLM is not even called when retrieval returns nothing).
2. **Verify after answering**: validate the citation numbers, then check every cited sentence. A number that is not in the cited passage is flagged, and a number that exists in *another* source is reported as a wrong citation (`misattributed`).
3. **Measure before optimizing**: retrieval and answer quality are evaluated on manual and synthetic datasets, and a negative result (the graph does not improve ranking) is kept and documented.

Everything runs locally: embeddings (BGE-M3), vector store (Qdrant, local mode), LLM (Ollama, `qwen3:8b`) and graph database (Neo4j in Docker).

## Features

| Area | What it does |
|---|---|
| **Ingestion** | arXiv and OpenAlex clients with retries, rate limiting and DOI/title deduplication |
| **Document processing** | PDF download, text extraction (layout fallback), cleaning (ligatures, hyphenation, repeated headers), chunking with page provenance |
| **Retrieval** | BGE-M3 dense search in Qdrant, internal BM25, hybrid fusion with Reciprocal Rank Fusion, metadata filters (paper, source, year) |
| **Cited RAG** | Grounded prompt, numbered sources, citation extraction, score-threshold gate |
| **GraphRAG** | Neo4j graph (papers, authors, categories, chunks, LLM-extracted concepts) with relational queries that need no LLM |
| **Agentic RAG** | LangGraph loop (decide, act, answer) with three tools: evidence retrieval, graph lookup, read-only paper search; bounded by steps and retrievals |
| **Verification** | Citation validation, exact number matching, BGE-M3 support score, misattributed-citation detection |
| **Evaluation** | Recall@k, MRR, nDCG on manual and synthetic questions; answer evaluation runner for RAG vs agent |
| **API and UI** | FastAPI backend and Streamlit interface: ask, verify, agent trace, PDF upload, graph queries, Markdown export |

## Architecture

```mermaid
flowchart LR
    S[arXiv / OpenAlex search] --> P[PDF download, extraction, cleaning, chunking]
    U[PDF upload] --> P
    P --> E[BGE-M3 embeddings]
    E --> Q[(Qdrant)]
    P --> B[BM25 index]
    Q --> H[Hybrid retrieval - RRF]
    B --> H
    H --> L[Cited answer - qwen3:8b via Ollama]
    L --> V[Verification: citations and claims]
    P --> C[Concept extraction - LLM]
    C --> N[(Neo4j graph)]
    N --> A[Agent tools]
    A --> L
```

The API is a single process that loads the embedding model, Qdrant, the BM25 index, the LLM client and Neo4j once; the Streamlit UI is a thin client that only talks to the API.

## Screenshots

### Ask: RAG and agent

| RAG answer with verification | Agent with its steps |
|---|---|
| ![RAG](docs/screenshots/01-ui-ask-rag.png) | ![Agent](docs/screenshots/02-ui-ask-agent-trace.png) |

Retrieved passages stay inspectable, with their score, page and the `(cited)` mark:

![Sources](docs/screenshots/03-ui-sources-expanded.png)

### Corpus and knowledge graph

| Papers and PDF upload | Graph: papers mentioning a concept |
|---|---|
| ![Papers](docs/screenshots/04-ui-papers.png) | ![Graph](docs/screenshots/05-ui-graph-concept.png) |

The graph in Neo4j Browser (papers, chunks and the concept `BM25`):

![Neo4j](docs/screenshots/06-neo4j-browser-concept.png)

### API and command line

| API documentation (`/docs`) | CLI with verification |
|---|---|
| ![API](docs/screenshots/07-api-docs.png) | ![CLI](docs/screenshots/08-cli-ask-verify.png) |

## Results

Measured on a corpus of 13 arXiv/OpenAlex papers plus 2 uploaded documents (987 chunks), with `qwen3:8b` and BGE-M3. The datasets are small, so read these as indications, not benchmarks.

### Retrieval (no threshold, no filters)

| Dataset | Mode | R@1 | R@5 | R@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|
| manual (12 questions) | dense | 0.667 | 0.917 | 1.000 | 0.792 | 0.843 |
| manual (12 questions) | BM25 | 0.750 | 0.833 | 1.000 | 0.816 | 0.859 |
| manual (12 questions) | **hybrid** | 0.750 | 1.000 | 1.000 | 0.850 | 0.887 |
| synthetic (150 questions) | dense | 0.527 | 0.840 | 0.907 | 0.648 | 0.710 |
| synthetic (150 questions) | BM25 | 0.580 | 0.887 | 0.900 | 0.707 | 0.755 |
| synthetic (150 questions) | **hybrid** | 0.633 | 0.900 | 0.927 | 0.739 | 0.785 |
| synthetic (150 questions) | hybrid + graph | 0.487 | 0.853 | 0.927 | 0.635 | 0.706 |

Hybrid is the best setup. **Adding the graph as a third ranker made ranking worse**, so the graph is used for relational questions and as an agent tool, not for ranking. Top-1 ranking is still the weak point.

### Answers (12 manual questions, hybrid retrieval, one run each)

| Metric | RAG | Agent |
|---|---|---|
| Valid citations (no unknown `[n]`) | 1.000 | 1.000 |
| Gold evidence retrieved | 1.000 | 1.000 |
| Gold evidence cited | 0.833 | 0.750 |
| Claims checked / supported | 17 / 0.824 | 19 / 0.842 |

The RAG and agent differences are within noise (one question or one claim). The number check found a real error: in one question, three figures were cited to the wrong source; the figures were correct but belonged to another passage. Cosine similarity alone would have accepted them. The support threshold (0.5) is provisional.

### Latency (single measurements on an 8 GB GPU laptop)

First request after startup: about 90 s (model loading). Hot: about 3 s for a RAG answer, about 7 s with verification. Uploading and indexing a 12-page PDF: about 15 s.

## Quick start

### Requirements

- Python 3.12
- [Ollama](https://ollama.com) with the model `qwen3:8b`
- Docker (for Neo4j; optional if you skip the graph)
- A GPU is recommended for the LLM; it was tested on Windows with an 8 GB GPU

### Install

```bash
git clone https://github.com/wassimab565-hub/sc-research-agentic-rag.git
cd sc-research-agentic-rag
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1      Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev,api,ui]"
ollama pull qwen3:8b
```

Create a `.env` file at the repo root (see [Configuration](#configuration)):

```env
NEO4J_PASSWORD=choose-a-password
OPENALEX_API_KEY=optional
```

Start Neo4j (example command; use the same password as in `.env`):

```bash
docker run -d --name sc-neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/choose-a-password -v sc_neo4j_data:/data neo4j:5-community
```

## Usage

Run all commands from the repository root with the virtual environment active.

### 1. Build the corpus

```bash
python scripts/search_papers.py "ti:retrieval AND ti:augmented AND ti:generation" --max-results 10 --source arxiv
python scripts/process_papers.py --from-search data/raw/search_results/<results-file>.json
python scripts/index_chunks.py
```

Your own PDFs: put them in `data/raw/uploaded_papers/`, then `python scripts/process_papers.py --uploads` and `python scripts/index_chunks.py`. (The UI can also upload a PDF directly.)

### 2. Build the knowledge graph (optional)

```bash
python scripts/build_graph.py
python scripts/extract_concepts.py          # LLM extraction, resumable
python scripts/extract_concepts.py --load   # write the concepts to Neo4j
```

### 3. Ask questions

```bash
python scripts/ask.py "What is BM25?" --mode hybrid --verify
python scripts/ask_agent.py "Which papers mention BM25?" --mode hybrid --show-trace --verify
python scripts/graph_query.py --concept BM25
python scripts/graph_query.py --related arxiv:2305.06983
```

### 4. API and UI

```bash
python scripts/run_api.py     # http://127.0.0.1:8000  (interactive docs at /docs)
python scripts/run_ui.py      # http://127.0.0.1:8501
```

> The API process owns the local Qdrant directory. Do not run `ask.py`, `index_chunks.py` or the evaluation scripts while the API is running (and the other way round).

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status of Qdrant, Ollama and Neo4j |
| `POST /ask` | Cited RAG answer (`mode`, `top_k`, `threshold`, `filters`, `verify`) |
| `POST /agent/ask` | Agent answer with its `trace` and `stop_reason` |
| `GET /papers` | Indexed papers |
| `POST /papers/upload` | Upload, process and index a PDF |
| `GET /graph/concept`, `/graph/author`, `/graph/related` | Relational graph queries |

### 5. Evaluate

```bash
python scripts/eval_retrieval.py --dataset data/evaluation/manual.jsonl --mode hybrid --k 1 3 5 10
python scripts/generate_eval_questions.py --count 150
python scripts/eval_answers.py --mode hybrid            # plain RAG
python scripts/eval_answers.py --mode hybrid --agent    # agent
```

## Configuration

Settings are read from the environment or `.env`; all are optional except the Neo4j password if you use the graph.

| Variable | Default | Meaning |
|---|---|---|
| `RETRIEVAL_MODE` | `dense` | `dense` or `hybrid` (hybrid scored best) |
| `RAG_SCORE_THRESHOLD` | `0.4` | Minimum dense similarity (blank disables it) |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Embedding model (pinned revision by default) |
| `OLLAMA_MODEL` | `qwen3:8b` | LLM served by Ollama |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama address |
| `QDRANT_PATH` | `data/qdrant` | Local Qdrant directory (`QDRANT_URL` for a server) |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` / `NEO4J_DATABASE` | `bolt://localhost:7687` / `neo4j` / (none) / `neo4j` | Graph database |
| `OPENALEX_API_KEY` | (none) | OpenAlex key (the free budget without it is very small) |
| `AGENT_MAX_STEPS` / `AGENT_MAX_RETRIEVALS` / `AGENT_TOP_K` | `4` / `3` / `5` | Agent limits |
| `API_HOST` / `API_PORT` / `API_MAX_UPLOAD_MB` | `127.0.0.1` / `8000` / `50` | API server and upload limit |
| `UI_API_URL` / `UI_TIMEOUT` | `http://127.0.0.1:8000` / `600` | Where the UI finds the API |

## Project structure

```text
config/                      Application settings
scripts/                     Command-line entry points (one per task)
src/sc_research_agentic_rag/
  ingestion/                 arXiv and OpenAlex clients, deduplication
  document_processing/       Download, extraction, cleaning, chunking
  embeddings/                BGE-M3 embedder
  storage/                   Qdrant vector store and indexer
  retrieval/                 Dense, BM25, hybrid (RRF) retrievers
  llm/                       Ollama client
  rag/                       Context building, prompts, cited answers
  graph/                     Neo4j store, concept extraction, graph queries
  agent/                     LangGraph agent: decisions, tools, control flow
  verification/              Citation validation and claim checks
  evaluation/                Retrieval and answer evaluation
  api/                       FastAPI backend
  ui/                        Streamlit interface
tests/                       Unit and opt-in live tests
docs/                        Milestones and screenshots
data/evaluation/manual.jsonl Manual evaluation questions
```

## Tests

```bash
python -m pytest
```

More than 700 tests run without network, GPU, Ollama or a database (fakes and in-memory stores); 5 live tests are skipped unless `RUN_LIVE_TESTS=1` or `RUN_MODEL_TESTS=1` is set.

## Engineering notes

- **Evaluation first.** Retrieval changes were kept only if the numbers improved: hybrid fusion was adopted, graph-based ranking was measured and rejected.
- **Provenance everywhere.** Every chunk keeps its paper, page and character offsets, so every citation points to a page.
- **Bounded agent.** The planner replies with one JSON object per step; steps, retrievals, repeated actions and empty results are all capped, and only evidence retrieval can produce `[n]` citations. Graph and search results are reported as notes, never cited.
- **Local first.** No external LLM API: the whole pipeline runs on one machine.
- **Honest verification.** The claim support score is a weak signal (cosine similarity measures topic, not truth); the exact number check is the strong one. Both limits are documented.

## Limitations and roadmap

- No authentication; the API is meant to run on `127.0.0.1`.
- One API process and one lock: requests are served one at a time, and local Qdrant allows a single process.
- Papers uploaded from the UI are searchable but are not added to the knowledge graph, and there is no delete endpoint yet.
- The verification covers numbers and topical support only; a wrong claim without numbers can pass.
- Evaluation sets are small (12 manual questions, all in-corpus), so abstention is not measured.
- Planned: Docker packaging, optional reranking (`bge-reranker-v2-m3`).

## License and acknowledgments

Released under the MIT License (see `LICENSE`).

Thanks to arXiv for use of its open access interoperability, to OpenAlex, and to the authors of BGE-M3, Qdrant, Neo4j, Ollama, LangGraph, FastAPI and Streamlit.

Author: Wassim ([wassimab565-hub](https://github.com/wassimab565-hub)).
