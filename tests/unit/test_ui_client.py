import json

import httpx
import pytest

from sc_research_agentic_rag.ui import cli
from sc_research_agentic_rag.ui.client import ApiClient, ApiError


def make(handler) -> ApiClient:
    return ApiClient("http://api:8000/", client=httpx.Client(transport=httpx.MockTransport(handler)))


def recorder(payload=None, status: int = 200):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json={} if payload is None else payload)

    handler.seen = seen
    return handler


def test_ask_sends_only_the_given_options() -> None:
    handler = recorder({"answer": "A [1]."})
    result = make(handler).ask("What?", mode="hybrid", top_k=3, verify=True, filters={"sources": ["arxiv"]})
    request = handler.seen[0]
    assert (request.method, str(request.url)) == ("POST", "http://api:8000/ask")
    assert json.loads(request.content) == {
        "question": "What?", "mode": "hybrid", "top_k": 3, "verify": True, "filters": {"sources": ["arxiv"]},
    }
    assert result == {"answer": "A [1]."}


def test_agent_ask_adds_the_agent_limits_and_keeps_zero_values() -> None:
    handler = recorder({})
    make(handler).agent_ask("q?", threshold=0.0, max_steps=3, max_retrievals=2)
    assert str(handler.seen[0].url) == "http://api:8000/agent/ask"
    assert json.loads(handler.seen[0].content) == {
        "question": "q?", "threshold": 0.0, "verify": False, "max_steps": 3, "max_retrievals": 2,
    }


def test_health_papers_and_graph_requests() -> None:
    handler = recorder([])
    client = make(handler)
    client.health(timeout=5)
    client.papers()
    client.graph_concept("BM25", limit=3)
    client.graph_author("lewis")
    client.graph_related("arxiv:1")
    urls = [str(request.url) for request in handler.seen]
    assert urls == [
        "http://api:8000/health", "http://api:8000/papers",
        "http://api:8000/graph/concept?name=BM25&limit=3",
        "http://api:8000/graph/author?name=lewis&limit=10",
        "http://api:8000/graph/related?uid=arxiv%3A1&limit=10",
    ]


def test_upload_sends_a_multipart_file() -> None:
    handler = recorder({"paper_uid": "upload:x"})
    make(handler).upload("My Report.pdf", b"%PDF-1.4 body")
    request = handler.seen[0]
    assert request.headers["content-type"].startswith("multipart/form-data")
    assert b'filename="My Report.pdf"' in request.content and b"%PDF-1.4 body" in request.content


def test_api_errors_carry_status_and_detail() -> None:
    with pytest.raises(ApiError) as exc:
        make(recorder({"detail": "Ollama is down"}, status=503)).ask("q?")
    assert (exc.value.status_code, str(exc.value)) == (503, "Ollama is down")


def test_validation_errors_are_readable() -> None:
    detail = [{"loc": ["body", "top_k"], "msg": "Input should be greater than or equal to 1"}]
    with pytest.raises(ApiError, match="top_k: Input should be greater than or equal to 1"):
        make(recorder({"detail": detail}, status=422)).ask("q?")


def test_non_json_error_body() -> None:
    client = make(lambda request: httpx.Response(502, text="bad gateway"))
    with pytest.raises(ApiError, match="bad gateway"):
        client.papers()


def test_unreachable_api_and_timeout_have_status_zero() -> None:
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    with pytest.raises(ApiError, match="cannot reach the API at http://api:8000") as exc:
        make(refused).health()
    assert exc.value.status_code == 0
    with pytest.raises(ApiError, match="in time") as exc:
        make(slow).ask("q?")
    assert exc.value.status_code == 0


def test_cli_starts_streamlit_on_the_local_address(monkeypatch) -> None:
    received: list = []
    monkeypatch.setattr(cli.subprocess, "call", lambda command: received.append(command) or 0)
    assert cli.main(["--port", "9000"]) == 0
    command = received[0]
    assert command[1:4] == ["-m", "streamlit", "run"]
    assert command[4] == str(cli.APP_PATH) and cli.APP_PATH.name == "app.py"
    assert "9000" in command and "127.0.0.1" in command


def test_cli_rejects_invalid_port() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--port", "0"])
    assert exc.value.code == 2
