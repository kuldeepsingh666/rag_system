import json
import logging
from collections.abc import Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from rag_system.api import RateLimiter, create_app
from rag_system.errors import ModelUnavailable, RagError
from rag_system.settings import Settings

Make = Callable[..., Settings]
REPORT = {"file": ("report.txt", b"Annual report\n\nRevenue was $45M in 2022.")}


@pytest.fixture
def client(make_settings: Make) -> Iterator[TestClient]:
    with TestClient(create_app(make_settings(max_upload_mb=1))) as client:
        yield client


def test_add_ask_read_and_delete(client: TestClient) -> None:
    created = client.post("/v1/documents", files=REPORT)
    assert created.status_code == 201
    document_id = created.json()["document"]["id"]
    assert client.post("/v1/documents", files=REPORT).status_code == 200

    answer = client.post("/v1/ask", json={"question": "What was revenue in 2022?"}).json()
    citation = answer["statements"][0]["citations"][0]
    text = client.get(f"/v1/documents/{document_id}/text").json()["text"]
    assert text[citation["start"] : citation["end"]] == citation["quote"]

    assert client.delete(f"/v1/documents/{document_id}").status_code == 204
    assert client.get("/v1/documents").json() == []


def test_search_returns_passages(client: TestClient) -> None:
    client.post("/v1/documents", files=REPORT)
    found = client.post("/v1/search", json={"query": "revenue", "mode": "keyword"}).json()
    assert found[0]["document"] == "report.txt"


@pytest.mark.parametrize(
    ("files", "status", "code"),
    [
        ({"file": ("a.exe", b"MZ")}, 415, "unsupported_file_type"),
        ({"file": ("a.pdf", b"nope")}, 422, "unreadable_document"),
        ({"file": ("a.txt", b"x" * (1024 * 1024 + 1))}, 413, "request_refused"),
    ],
)
def test_bad_uploads_get_a_clear_error(
    client: TestClient, files: dict[str, tuple[str, bytes]], status: int, code: str
) -> None:
    response = client.post("/v1/documents", files=files)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]


@pytest.mark.parametrize("question", ["", "  ", "hi", "x" * 1001])
def test_bad_questions_are_refused(client: TestClient, question: str) -> None:
    response = client.post("/v1/ask", json={"question": question})
    assert response.status_code == 422
    assert response.json()["error"]["message"].startswith("question: ")


def test_models_can_be_listed_and_chosen(make_settings: Make) -> None:
    with TestClient(create_app(make_settings(chat_models="offline/quoting"))) as client:
        models = client.get("/v1/models").json()
        assert [model["id"] for model in models] == ["offline/quoting"]
        client.post("/v1/documents", files=REPORT)
        body = {"question": "What was revenue in 2022?", "model": "offline/quoting"}
        assert client.post("/v1/ask", json=body).json()["model"] == "offline/quoting"
        refused = client.post("/v1/ask", json={**body, "model": "openai/gpt-6-luna"})
        assert refused.status_code == 422
        assert refused.json()["error"]["code"] == "unknown_model"


def test_unknown_document_is_404(client: TestClient) -> None:
    assert client.get("/v1/documents/none/text").json()["error"]["code"] == "document_not_found"
    assert client.delete("/v1/documents/none").status_code == 404


def test_key_is_required_everywhere_but_health_and_the_page(make_settings: Make) -> None:
    app = create_app(
        make_settings(
            environment="production", api_keys="first, second", chat_models="offline/quoting"
        )
    )
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/").status_code == 200
        for path in ("/v1/documents", "/metrics"):
            assert client.get(path).status_code == 401
            assert client.get(path, headers={"Authorization": "Bearer no"}).status_code == 401
            assert client.get(path, headers={"Authorization": "second"}).status_code == 401
            assert client.get(path, headers={"Authorization": "Bearer second"}).status_code == 200


def test_production_refuses_to_start_without_keys(make_settings: Make) -> None:
    with pytest.raises(RagError, match="RAG_API_KEYS"):
        create_app(make_settings(environment="production"))


def test_production_refuses_to_start_without_a_model(make_settings: Make) -> None:
    app = create_app(make_settings(environment="production", api_keys="k"))
    with pytest.raises(RagError, match="No model is set up"), TestClient(app):
        pass


def test_rate_limit(make_settings: Make) -> None:
    with TestClient(create_app(make_settings(requests_per_minute=2))) as client:
        codes = [client.get("/v1/documents").status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        assert int(client.get("/v1/documents").headers["retry-after"]) >= 1


def test_rate_limiter_refills_and_forgets_old_callers(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr("rag_system.api.time.monotonic", lambda: now[0])
    limiter = RateLimiter(60, max_callers=2)
    assert [limiter.wait_seconds("a") for _ in range(60)] == [0.0] * 60
    assert limiter.wait_seconds("a") == pytest.approx(1.0)
    now[0] = 1.0
    assert limiter.wait_seconds("a") == 0.0
    limiter.wait_seconds("b")
    limiter.wait_seconds("c")
    assert len(limiter._buckets) == 2


def test_model_outage_is_503_and_other_failures_hide_details(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_with(error: Exception) -> Callable[..., None]:
        def fail(*_: object) -> None:
            raise error

        return fail

    service = client.app.state.service
    monkeypatch.setattr(service, "ask", fail_with(ModelUnavailable("Try again.")))
    assert client.post("/v1/ask", json={"question": "What now?"}).status_code == 503

    monkeypatch.setattr(service, "ask", fail_with(RuntimeError("password=hunter2")))
    response = client.post("/v1/ask", json={"question": "What now?"})
    assert response.status_code == 500
    assert "hunter2" not in response.text


def test_logs_are_json_and_leave_out_the_question(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    handler = logging.getLogger("rag_system").handlers[0]
    lines: list[str] = []
    monkeypatch.setattr(handler, "emit", lambda record: lines.append(handler.format(record)))
    response = client.post("/v1/ask", json={"question": "What is the secret plan?"})
    entry = json.loads(lines[-1])
    assert entry["route"] == "/v1/ask"
    assert entry["request_id"] == response.headers["x-request-id"]
    assert "secret plan" not in "".join(lines)


def test_metrics_use_routes_not_ids(client: TestClient) -> None:
    client.get("/v1/documents/some-id/text")
    client.post("/v1/ask", json={"question": "Anything at all?"})
    body = client.get("/metrics").text
    assert 'rag_answers_total{model="offline/quoting",status="insufficient_evidence"}' in body
    assert 'route="/v1/documents/{document_id}/text"' in body
    assert "some-id" not in body


def test_page_has_a_strict_content_policy(client: TestClient) -> None:
    page = client.get("/")
    assert "default-src 'self'" in page.headers["content-security-policy"]
    for file in ("app.js", "connection.js", "dialog.js", "style.css", "icon.svg"):
        assert client.get(f"/static/{file}").status_code == 200
    assert 'src="static/app.js"' in page.text
