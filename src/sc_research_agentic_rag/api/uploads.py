# src\sc_research_agentic_rag\api\
import re
from contextlib import suppress
from pathlib import Path

from sc_research_agentic_rag.api.schemas import UploadOut
from sc_research_agentic_rag.api.services import AppServices
from sc_research_agentic_rag.document_processing import ProcessStatus, process_uploads, upload_uid
from sc_research_agentic_rag.document_processing.pipeline import chunks_path
from sc_research_agentic_rag.storage import Indexer, IndexStatus

MAX_STEM_CHARS = 80


class UploadError(Exception):
    """A refused or failed upload; the API answers with `status_code`."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def safe_stem(filename: str) -> str:
    """'../My Report.pdf' -> 'My_Report'. Only letters, digits, '.', '_' and '-' are kept. ValueError if unusable."""
    name = Path(filename).name
    if not name.lower().endswith(".pdf"):
        raise ValueError("only .pdf files are accepted")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name[:-4]).strip("._-")[:MAX_STEM_CHARS]
    if not stem:
        raise ValueError("invalid file name")
    return stem


def ingest_upload(services: AppServices, filename: str, content: bytes) -> UploadOut:
    """Save the PDF, chunk it (existing pipeline), index it with the API's own embedder and store, then
    rebuild the retrievers so BM25 sees the new chunks. The caller holds `services.lock`.
    On any failure the files and the indexed chunks of this upload are removed, so the upload can be retried."""
    stem = safe_stem(filename)
    if not content.startswith(b"%PDF-"):
        raise UploadError(422, "the file is not a PDF")

    pdf_path = services.uploads_dir / f"{stem}.pdf"
    uid = upload_uid(pdf_path)
    chunk_file = chunks_path(services.chunks_dir, uid)
    if pdf_path.exists() or chunk_file.exists() or services.store.count_paper(uid) > 0:
        raise UploadError(409, f"'{stem}' already exists: rename the file")

    try:
        _write(pdf_path, content)
        results = process_uploads(services.uploads_dir, services.chunks_dir)
        processed = next((result for result in results if result.paper_uid == uid), None)
        if processed is None or processed.status != ProcessStatus.PROCESSED:
            raise UploadError(422, (processed.message if processed else None) or "could not process the PDF")
        indexed = Indexer(services.embedder, services.store).index_file(chunk_file)
        if indexed.status != IndexStatus.INDEXED:
            raise UploadError(500, indexed.message or "indexing failed")
        services.refresh_retrievers()
    except Exception:
        pdf_path.unlink(missing_ok=True)
        chunk_file.unlink(missing_ok=True)
        with suppress(Exception):
            services.store.delete_paper(uid)
        raise
    return UploadOut(paper_uid=uid, filename=pdf_path.name, chunks=indexed.chunks)


def _write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".pdf.part")
    partial.write_bytes(content)
    partial.replace(path)
