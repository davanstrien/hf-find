"""Offline client tests: request params, URL override, and error mapping.

Every HTTP call is served by a fake ``httpx.get`` — no network, no clock.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
import pytest

from hf_find import client
from hf_find.client import SearchError

BASE = "https://backend.test"


class FakeBackend:
    """Records requests and replays the responder's response (or raises)."""

    def __init__(self, responder: Callable[[httpx.Request], httpx.Response]) -> None:
        self.responder = responder
        self.calls: list[dict[str, Any]] = []

    def get(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        timeout: httpx.Timeout | None = None,
    ) -> httpx.Response:
        request = httpx.Request("GET", url, params=params)
        self.calls.append({"url": url, "params": params or {}, "timeout": timeout})
        return self.responder(request)

    @property
    def last(self) -> dict[str, Any]:
        return self.calls[-1]


@pytest.fixture(autouse=True)
def _backend_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_FIND_URL", BASE)


def install(monkeypatch: pytest.MonkeyPatch, responder: Callable[[httpx.Request], httpx.Response]) -> FakeBackend:
    backend = FakeBackend(responder)
    monkeypatch.setattr(client.httpx, "get", backend.get)
    return backend


def json_backend(
    monkeypatch: pytest.MonkeyPatch,
    payload: Any,
    status_code: int = 200,
) -> FakeBackend:
    def responder(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json=payload, request=request)

    return install(monkeypatch, responder)


# --------------------------------------------------------------------------- #
# base URL
# --------------------------------------------------------------------------- #
def test_base_url_defaults_to_the_hf_space(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_FIND_URL", raising=False)
    assert client.base_url() == client.DEFAULT_URL


def test_base_url_override_strips_trailing_slash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_FIND_URL", "https://example.test/")
    assert client.base_url() == "https://example.test"


def test_requests_use_the_overridden_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_FIND_URL", "https://example.test/")
    backend = json_backend(monkeypatch, {"results": []})
    client.search("datasets", "q")
    assert backend.last["url"] == "https://example.test/search/datasets"


# --------------------------------------------------------------------------- #
# search()
# --------------------------------------------------------------------------- #
def test_search_datasets_sends_filters_and_omits_none(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = json_backend(monkeypatch, {"results": [{"dataset_id": "org/ds"}]})
    items = client.search(
        "datasets",
        "medieval manuscripts",
        k=5,
        sort_by="downloads",
        min_likes=3,
        min_downloads=10,
        min_param_count=100,
        max_param_count=200,
        task="image-segmentation",
        license="apache-2.0",
        language="en",
        modified_after="2026-01-01",
        created_after="2025-06-01",
    )
    assert items == [{"dataset_id": "org/ds"}]
    call = backend.last
    assert call["url"] == f"{BASE}/search/datasets"
    assert call["params"] == {
        "query": "medieval manuscripts",
        "k": 5,
        "sort_by": "downloads",
        "min_likes": 3,
        "min_downloads": 10,
        "task": "image-segmentation",
        "license": "apache-2.0",
        "language": "en",
        "modified_after": "2026-01-01",
        "created_after": "2025-06-01",
    }
    # Size bounds are model-only; datasets must never send them.
    assert "min_param_count" not in call["params"]
    assert "max_param_count" not in call["params"]
    assert call["timeout"] is not None
    assert call["timeout"].read == 90.0


def test_search_omits_unset_params(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = json_backend(monkeypatch, {"results": []})
    client.search("datasets", "q")
    assert backend.last["params"] == {"query": "q", "k": 10}


def test_search_models_sends_param_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = json_backend(monkeypatch, {"results": [{"model_id": "org/m"}]})
    items = client.search(
        "models",
        "OCR",
        k=3,
        min_param_count=100_000_000,
        max_param_count=2_000_000_000,
        license="apache-2.0",
    )
    assert items == [{"model_id": "org/m"}]
    call = backend.last
    assert call["url"] == f"{BASE}/search/models"
    assert call["params"]["min_param_count"] == 100_000_000
    assert call["params"]["max_param_count"] == 2_000_000_000
    assert call["params"]["license"] == "apache-2.0"


def test_search_models_omits_unset_param_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = json_backend(monkeypatch, {"results": []})
    client.search("models", "q")
    assert backend.last["params"] == {"query": "q", "k": 10}


def test_search_models_sends_exclude_quantized_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = json_backend(monkeypatch, {"results": []})
    client.search("models", "Qwen3.8", exclude_quantized=True)
    assert backend.last["params"]["exclude_quantized"] is True


def test_search_models_omits_exclude_quantized_when_false(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = json_backend(monkeypatch, {"results": []})
    client.search("models", "Qwen3.8", exclude_quantized=False)
    assert "exclude_quantized" not in backend.last["params"]


def test_search_datasets_never_sends_exclude_quantized(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = json_backend(monkeypatch, {"results": []})
    client.search("datasets", "q", exclude_quantized=True)
    assert "exclude_quantized" not in backend.last["params"]


# --------------------------------------------------------------------------- #
# similarity()
# --------------------------------------------------------------------------- #
def test_similarity_datasets_sends_all_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = json_backend(monkeypatch, {"results": [{"dataset_id": "org/similar"}]})
    items = client.similarity(
        "datasets",
        "org/base",
        k=4,
        sort_by="updated",
        min_likes=2,
        min_downloads=50,
        task="text-classification",
        license="mit",
        language="en",
        modified_after="2026-01-01",
    )
    assert items == [{"dataset_id": "org/similar"}]
    call = backend.last
    assert call["url"] == f"{BASE}/similarity/datasets"
    assert call["params"] == {
        "dataset_id": "org/base",
        "k": 4,
        "sort_by": "updated",
        "min_likes": 2,
        "min_downloads": 50,
        "task": "text-classification",
        "license": "mit",
        "language": "en",
        "modified_after": "2026-01-01",
    }


def test_similarity_models_uses_model_id_and_omits_none(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = json_backend(monkeypatch, {"results": []})
    client.similarity("models", "org/base", min_likes=0)
    call = backend.last
    assert call["url"] == f"{BASE}/similarity/models"
    assert call["params"] == {"model_id": "org/base", "k": 10, "min_likes": 0}


# --------------------------------------------------------------------------- #
# lookup()
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", ["dataset", "model"])
def test_lookup_returns_type(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    backend = json_backend(monkeypatch, {"type": kind})
    assert client.lookup("org/repo") == kind
    assert backend.last["url"] == f"{BASE}/lookup/org/repo"


def test_lookup_returns_none_on_html_404(monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="<html>Not Found</html>", request=request)

    install(monkeypatch, responder)
    assert client.lookup("org/repo") is None


def test_lookup_returns_none_on_generic_json_404(monkeypatch: pytest.MonkeyPatch) -> None:
    # FastAPI's default 404 means the /lookup route isn't deployed (older backend).
    json_backend(monkeypatch, {"detail": "Not Found"}, status_code=404)
    assert client.lookup("org/repo") is None


def test_lookup_raises_not_found_on_structured_404(monkeypatch: pytest.MonkeyPatch) -> None:
    json_backend(monkeypatch, {"detail": "'org/repo' is not in the index"}, status_code=404)
    with pytest.raises(SearchError) as exc_info:
        client.lookup("org/repo")
    err = exc_info.value
    assert err.not_found is True
    assert "in the index" in err.message
    assert err.remedy is not None and "hf find datasets" in err.remedy


def test_lookup_maps_500_to_retryable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    json_backend(monkeypatch, {"detail": "boom"}, status_code=500)
    with pytest.raises(SearchError) as exc_info:
        client.lookup("org/repo")
    err = exc_info.value
    assert err.not_found is False
    assert "HTTP 500" in err.message and "boom" in err.message
    assert err.remedy is not None and "retry" in err.remedy


# --------------------------------------------------------------------------- #
# trending() and health()
# --------------------------------------------------------------------------- #
def test_trending_sends_limit_and_floors(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = json_backend(monkeypatch, {"results": [{"dataset_id": "org/hot"}]})
    items = client.trending("datasets", limit=7, min_likes=5, min_downloads=100)
    assert items == [{"dataset_id": "org/hot"}]
    call = backend.last
    assert call["url"] == f"{BASE}/trending/datasets"
    assert call["params"] == {"limit": 7, "min_likes": 5, "min_downloads": 100}


def test_trending_omits_unset_floors(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = json_backend(monkeypatch, {"results": []})
    client.trending("models", limit=3)
    assert backend.last["url"] == f"{BASE}/trending/models"
    assert backend.last["params"] == {"limit": 3}


def test_health_gets_health_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = json_backend(monkeypatch, {"ready": True, "counts": {"dataset_cards": 1}})
    info = client.health()
    assert info == {"ready": True, "counts": {"dataset_cards": 1}}
    assert backend.last["url"] == f"{BASE}/health"
    assert backend.last["params"] == {}


# --------------------------------------------------------------------------- #
# error mapping
# --------------------------------------------------------------------------- #
def test_timeout_maps_to_remedied_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    install(monkeypatch, responder)
    with pytest.raises(SearchError) as exc_info:
        client.search("datasets", "q")
    err = exc_info.value
    assert err.message == f"backend timed out after 90s ({BASE})"
    assert err.remedy is not None
    assert "-dev Space" not in err.remedy
    assert err.remedy.startswith("the Space is free-tier and may be cold-starting; retry once in ~60s")
    assert err.remedy.endswith("hf find status")


def test_lookup_timeout_uses_same_remedy(monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("slow connect", request=request)

    install(monkeypatch, responder)
    with pytest.raises(SearchError) as exc_info:
        client.lookup("org/repo")
    assert "timed out" in exc_info.value.message
    assert exc_info.value.remedy is not None and "-dev Space" not in exc_info.value.remedy


def test_connect_error_maps_to_unreachable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    install(monkeypatch, responder)
    with pytest.raises(SearchError) as exc_info:
        client.health()
    err = exc_info.value
    assert "cannot reach backend" in err.message
    assert "connection refused" in err.message
    assert err.remedy == "check the URL (HF_FIND_URL) or the Space status: hf find status"


def test_api_404_raises_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    json_backend(monkeypatch, {"detail": "'org/x' not found in the index"}, status_code=404)
    with pytest.raises(SearchError) as exc_info:
        client.similarity("datasets", "org/x")
    err = exc_info.value
    assert err.not_found is True
    assert err.message == "'org/x' not found in the index"
    assert err.remedy is None


def test_html_404_raises_wrong_url_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="<html>404</html>", request=request)

    install(monkeypatch, responder)
    with pytest.raises(SearchError) as exc_info:
        client.search("datasets", "q")
    err = exc_info.value
    assert err.not_found is False
    assert "no API body" in err.message
    assert err.remedy is not None and "HF_FIND_URL" in err.remedy


def test_422_maps_to_argument_remedy(monkeypatch: pytest.MonkeyPatch) -> None:
    json_backend(monkeypatch, {"detail": "bad"}, status_code=422)
    with pytest.raises(SearchError) as exc_info:
        client.search("datasets", "q", k=1000)
    err = exc_info.value
    assert "rejected an argument" in err.message
    assert err.remedy == (
        "check the argument values (e.g. -k 1-100, --min-likes >= 0, valid --sort-by); this is not a transient error"
    )


def test_500_maps_to_retryable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    json_backend(monkeypatch, {"detail": "internal"}, status_code=500)
    with pytest.raises(SearchError) as exc_info:
        client.search("models", "q")
    err = exc_info.value
    assert err.message == "backend returned HTTP 500: internal"
    assert err.remedy == "retry; if it persists, check the Space: hf find status"


def test_500_with_non_dict_json_body_does_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    # A JSON list has no `.get`; `_detail` must treat it as "no detail", not raise.
    json_backend(monkeypatch, ["not", "a", "dict"], status_code=500)
    with pytest.raises(SearchError) as exc_info:
        client.search("datasets", "q")
    assert "HTTP 500" in exc_info.value.message


def test_500_with_non_json_body_falls_back_to_text(monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="Bad Gateway", request=request)

    install(monkeypatch, responder)
    with pytest.raises(SearchError) as exc_info:
        client.search("datasets", "q")
    assert "HTTP 502: Bad Gateway" in exc_info.value.message
