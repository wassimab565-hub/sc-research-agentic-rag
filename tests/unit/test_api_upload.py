import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from sc_research_agentic_rag.api import AppServices, create_app
from sc_research_agentic_rag.api.uploads import safe_stem
from sc_research_agentic_rag.document_processing.pipeline import chunks_path
from sc_research_agentic_rag.embeddings import EmbeddingError
from sc_research_agentic_rag.storage import VectorStore

PAGES = ["alpha " * 120, "beta " * 120]


def vector_for(text: str) -> list[float]:
    if "alpha" in text:
        return [1.0, 0.0, 0.0]
    if "beta" in text:
        return [0.0, 1.0, 0.0]
    return [0.0, 0.0, 1.0]


class FakeEmbedder:
    model_name = "fake/model"
    dimension = 3

    def __init__(self) -> None:
        self.fail = False

    def embed_passages(self, texts):
        if self.fail:
            raise EmbeddingError("model exploded")
        return [vector_for(text) for text in texts]

    def embed_query(self, text):
        return vector_for(text)


def make(tmp_path, **kwargs) -> tuple[TestClient, AppServices, FakeEmbedder]:
    embedder = FakeEmbedder()
    store = VectorStore(QdrantClient(":memory:"), "chunks_fake")
    store.ensure_collection(3)
    services = AppServices(
        retrievers={}, llm=None, store=store, embedder=embedder,
        uploads_dir=tmp_path / "uploads", chunks_dir=tmp_path / "chunks", **kwargs,
    )
    services.refresh_retrievers()
    return TestClient(create_app(services)), services, embedder


def upload(client, content: bytes, name: str = "My Report.pdf"):
    return client.post("/papers/upload", files={"file": (name, content, "application/pdf")})


@pytest.fixture
def pdf(write_pdf) -> bytes:
    return write_pdf(PAGES, "source.pdf").read_bytes()


@pytest.mark.parametrize(
    "name,expected",
    [("My Report.pdf", "My_Report"), ("../../evil.pdf", "evil"), ("a b/c.PDF", "c"), ("rapport-v1.2.pdf", "rapport-v1.2")],
)
def test_safe_stem(name, expected) -> None:
    assert safe_stem(name) == expected


@pytest.mark.parametrize("name", ["notes.txt", ".pdf", "***.pdf", "", "report"])
def test_safe_stem_rejects_unusable_names(name) -> None:
    with pytest.raises(ValueError):
        safe_stem(name)


def test_upload_saves_chunks_indexes_and_updates_bm25(tmp_path, pdf) -> None:
    client, services, _ = make(tmp_path)
    response = upload(client, pdf)
    assert response.status_code == 200
    assert response.json() == {"paper_uid": "upload:My_Report", "filename": "My_Report.pdf", "chunks": 2}
    assert (tmp_path / "uploads" / "My_Report.pdf").exists()
    assert chunks_path(tmp_path / "chunks", "upload:My_Report").exists()
    assert services.store.count() == 2

    papers = client.get("/papers").json()
    assert [(p["paper_uid"], p["source"], p["chunks"]) for p in papers] == [("upload:My_Report", "upload", 2)]
    found = services.retriever("hybrid").retrieve("alpha", top_k=1)
    assert [c.paper_uid for c in found] == ["upload:My_Report"]


def test_same_name_twice_is_a_conflict(tmp_path, pdf) -> None:
    client, services, _ = make(tmp_path)
    assert upload(client, pdf).status_code == 200
    again = upload(client, pdf, "My_Report.pdf")
    assert again.status_code == 409
    assert services.store.count() == 2


def test_file_name_cannot_escape_the_uploads_folder(tmp_path, pdf) -> None:
    client, _, _ = make(tmp_path)
    response = upload(client, pdf, "../../evil.pdf")
    assert response.status_code == 200 and response.json()["filename"] == "evil.pdf"
    assert (tmp_path / "uploads" / "evil.pdf").exists()
    assert not (tmp_path.parent / "evil.pdf").exists()


@pytest.mark.parametrize("name,content", [("notes.txt", b"%PDF-1.4 x"), ("a.pdf", b"hello, not a pdf")])
def test_invalid_files_are_422_and_leave_nothing(tmp_path, name, content) -> None:
    client, services, _ = make(tmp_path)
    assert upload(client, content, name).status_code == 422
    assert not (tmp_path / "uploads").exists() or list((tmp_path / "uploads").iterdir()) == []
    assert services.store.count() == 0


def test_too_large_file_is_413(tmp_path, pdf) -> None:
    client, services, _ = make(tmp_path, max_upload_bytes=100)
    assert upload(client, pdf).status_code == 413
    assert services.store.count() == 0


def test_pdf_without_text_is_422_and_cleaned_up(tmp_path, write_pdf) -> None:
    client, services, _ = make(tmp_path)
    response = upload(client, write_pdf(["", ""], "blank.pdf").read_bytes(), "blank.pdf")
    assert response.status_code == 422 and "no extractable text" in response.json()["detail"]
    assert list((tmp_path / "uploads").iterdir()) == []
    assert services.store.count() == 0


def test_failed_indexing_is_503_cleaned_up_and_can_be_retried(tmp_path, pdf) -> None:
    client, services, embedder = make(tmp_path)
    embedder.fail = True
    response = upload(client, pdf)
    assert response.status_code == 503 and "model exploded" in response.json()["detail"]
    assert list((tmp_path / "uploads").iterdir()) == []
    assert not chunks_path(tmp_path / "chunks", "upload:My_Report").exists()
    assert services.store.count() == 0

    embedder.fail = False
    assert upload(client, pdf).status_code == 200
    assert services.store.count() == 2


def test_missing_file_field_is_422(tmp_path) -> None:
    client, _, _ = make(tmp_path)
    assert client.post("/papers/upload").status_code == 422
