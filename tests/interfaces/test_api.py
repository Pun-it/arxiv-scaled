import json

import anyio
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from arxiv_scaled.core.errors import ConfigError
from arxiv_scaled.core.models import AgentEvent
from arxiv_scaled.core.settings import ApiSettings
from arxiv_scaled.interfaces.api import _events, create_app
from arxiv_scaled.interfaces.http_guard import RateLimiter

LOCAL = "http://127.0.0.1:8000"


def client(library, **api) -> TestClient:
    library.settings.api = ApiSettings(**api)
    return TestClient(create_app(library), base_url=LOCAL)


def test_question_routes(library):
    with client(library) as http:
        hits = http.post("/search", json={"query": "sparse attention"}).json()
        assert hits[0]["chunk"]["arxiv_id"] == "2601.00001"
        answer = http.post("/ask", json={"question": "What reduces memory use?"}).json()
        assert answer["status"] == "answered" and answer["citations"]
        stream = http.post("/ask/stream", json={"question": "What reduces memory use?"})
        events = [x.split("\n") for x in stream.text.strip().split("\n\n")]
        assert events[-1][0] == "event: answer"
        assert json.loads(events[-1][1][6:])["answer"]["status"] == "answered"
        assert http.get("/papers/2601.00003").json()["paper"]["primary_category"] == "hep-th"
        old = http.get("/papers/hep-th/9901001").json()["error"]
        assert "hep-th/9901001 is not in the library" in old["message"]
        assert http.get("/papers/2601.00001/similar").status_code == 200
        assert "arxiv_scaled_http_requests_total" in http.get("/metrics").text


def test_errors_use_one_format(library):
    with client(library) as http:
        missing = http.get("/papers/2601.99999")
        invalid = http.post("/search", json={"query": ""})
        unknown = http.get("/nope")
        for response, status in ((missing, 404), (invalid, 422), (unknown, 404)):
            assert response.status_code == status
            body = response.json()["error"]
            assert body["message"] and body["action"]
            assert body["request_id"] == response.headers["x-request-id"]


def test_ingest_job_reports_its_status(library):
    with client(library) as http:
        job = http.post("/ingest", json={"force": True})
        assert job.status_code == 202
        for _ in range(200):
            state = http.get(f"/ingest/{job.json()['job_id']}").json()
            if state["status"] not in ("queued", "running"):
                break
        assert state["status"] == "done", state


def test_the_key_is_required_and_health_is_open(library):
    with client(library, token=SecretStr("secret-key-1")) as http:
        assert http.get("/health").status_code == 200
        assert http.get("/papers").status_code == 401
        assert http.get("/papers", headers={"x-api-key": "wrong"}).status_code == 401
        good = {"authorization": "Bearer secret-key-1"}
        assert http.get("/papers", headers=good).status_code == 200


def test_requests_from_other_sites_and_large_bodies_are_refused(library):
    with client(library, max_body_bytes=1024) as http:
        assert http.get("/papers", headers={"host": "evil.test"}).status_code == 403
        cross = http.post("/model/probe", headers={"origin": "https://evil.test"})
        assert cross.status_code == 403
        assert http.post("/search", json={"query": "x" * 3000}).status_code == 413
        chunked = http.post(
            "/search",
            content=iter([b"x" * 800, b"x" * 800]),
            headers={"content-type": "application/json"},
        )
        assert chunked.status_code == 413


def test_the_rate_limit_is_a_sliding_window():
    now = [0.0]
    limiter = RateLimiter(2, lambda: now[0])
    assert [limiter.wait("a"), limiter.wait("a")] == [0, 0]
    assert limiter.wait("a") == 61 and limiter.wait("b") == 0
    now[0] = 60.0
    assert limiter.wait("a") == 0


def test_a_public_address_needs_a_key(library):
    with pytest.raises(ConfigError):
        client(library, host="0.0.0.0")  # noqa: S104


def test_a_reader_that_stops_closes_the_agent_stream():
    closed = []

    def agent_stream():
        try:
            while True:
                yield AgentEvent(kind="step", text="one")
        finally:
            closed.append(True)

    async def read_one() -> None:
        events = _events(agent_stream())
        await anext(events)
        await events.aclose()

    anyio.run(read_one)
    assert closed == [True]
