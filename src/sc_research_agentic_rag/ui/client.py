# src\sc_research_agentic_rag\ui\
from typing import Any

import httpx


class ApiError(Exception):
    """The API refused or failed a request (status_code 0: it could not be reached or timed out)."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        return response.text or f"HTTP {response.status_code}"
    if isinstance(detail, list):  # validation errors of FastAPI
        parts = []
        for item in detail:
            where = ".".join(str(part) for part in item.get("loc", [])[1:])
            parts.append(f"{where}: {item.get('msg', '')}" if where else str(item.get("msg", "")))
        return "; ".join(parts)
    return str(detail)


class ApiClient:
    """Thin HTTP client of the research API. The Streamlit pages only talk to the API through it."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 600.0, client: httpx.Client | None = None) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.Client(timeout=timeout)

    def health(self, timeout: float | None = None) -> dict[str, Any]:
        return self._request("GET", "/health", **({"timeout": timeout} if timeout else {}))

    def ask(
        self, question: str, mode: str | None = None, top_k: int | None = None, threshold: float | None = None,
        filters: dict | None = None, verify: bool = False, support_threshold: float | None = None,
    ) -> dict[str, Any]:
        body = _drop_none(
            question=question, mode=mode, top_k=top_k, threshold=threshold, filters=filters,
            verify=verify, support_threshold=support_threshold,
        )
        return self._request("POST", "/ask", json=body)

    def agent_ask(
        self, question: str, mode: str | None = None, top_k: int | None = None, threshold: float | None = None,
        filters: dict | None = None, verify: bool = False, support_threshold: float | None = None,
        max_steps: int | None = None, max_retrievals: int | None = None,
    ) -> dict[str, Any]:
        body = _drop_none(
            question=question, mode=mode, top_k=top_k, threshold=threshold, filters=filters, verify=verify,
            support_threshold=support_threshold, max_steps=max_steps, max_retrievals=max_retrievals,
        )
        return self._request("POST", "/agent/ask", json=body)

    def papers(self) -> list[dict[str, Any]]:
        return self._request("GET", "/papers")

    def upload(self, filename: str, content: bytes) -> dict[str, Any]:
        return self._request("POST", "/papers/upload", files={"file": (filename, content, "application/pdf")})

    def graph_concept(self, name: str, limit: int = 10) -> dict[str, Any]:
        return self._request("GET", "/graph/concept", params={"name": name, "limit": limit})

    def graph_author(self, name: str, limit: int = 10) -> dict[str, Any]:
        return self._request("GET", "/graph/author", params={"name": name, "limit": limit})

    def graph_related(self, uid: str, limit: int = 10) -> dict[str, Any]:
        return self._request("GET", "/graph/related", params={"uid": uid, "limit": limit})

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, self._base_url + path, **kwargs)
        except httpx.TimeoutException as exc:
            raise ApiError(0, "the API did not answer in time") from exc
        except httpx.HTTPError as exc:
            raise ApiError(0, f"cannot reach the API at {self._base_url} ({exc})") from exc
        if response.status_code >= 400:
            raise ApiError(response.status_code, _detail(response))
        return response.json()


def _drop_none(**values: Any) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}
