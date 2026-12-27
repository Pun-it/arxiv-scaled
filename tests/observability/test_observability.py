import json
import logging

from pydantic import SecretStr

from arxiv_scaled.core.settings import LLMSettings, Settings
from arxiv_scaled.observability.doctor import run_checks
from arxiv_scaled.observability.logs import (
    RedactingFormatter,
    configure,
    redact,
    request_id,
    secret_values,
)
from arxiv_scaled.observability.metrics import PrometheusTelemetry


def test_secrets_are_redacted_by_value_and_by_shape():
    settings = Settings(
        llm=LLMSettings(openai_api_key=SecretStr("my-own-value"), api_keys={"groq": "g-value-123"})
    )
    secrets = tuple(secret_values(settings))
    assert set(secrets) == {"my-own-value", "g-value-123"}
    text = (
        "key my-own-value, Authorization: Bearer abc.def-ghijk, "
        "url?api_key=zzz999&x=1 sk-proj-abcdefghijklmnop1234"
    )
    clean = redact(text, secrets)
    for leaked in ("my-own-value", "abc.def", "zzz999", "abcdefghijklmnop"):
        assert leaked not in clean
    assert "x=1" in clean and "max_tokens=1024" in redact("max_tokens=1024")


def test_json_logs_redact_tracebacks_and_carry_the_request_id():
    formatter = RedactingFormatter(("hidden-value",), as_json=True)
    try:
        raise RuntimeError("failed with hidden-value")
    except RuntimeError:
        import sys

        record = logging.LogRecord("a", logging.ERROR, "", 0, "boom %s", ("x",), sys.exc_info())
    token = request_id.set("req-1")
    try:
        entry = json.loads(formatter.format(record))
    finally:
        request_id.reset(token)
    assert entry["message"] == "boom x" and entry["request_id"] == "req-1"
    assert "hidden-value" not in entry["exception"]


def test_metrics_are_created_from_their_first_use():
    telemetry = PrometheusTelemetry()
    telemetry.count("ingest_papers_total", 2, outcome="indexed")
    with telemetry.span("retrieval.stage", stage="graph"):
        pass
    text = telemetry.render().decode()
    assert 'arxiv_scaled_ingest_papers_total{outcome="indexed"} 2.0' in text
    assert 'arxiv_scaled_span_seconds_count{span="retrieval.stage",stage="graph"} 1.0' in text


def test_doctor_reports_an_index_that_does_not_agree(container, make_paper):
    from arxiv_scaled.core.models import Chunk

    container.lexical_index().upsert([Chunk.build(make_paper(), 0, "only in one index")])
    checks = {c.name: c for c in run_checks(container)}
    assert checks["database"].ok
    assert not checks["index"].ok and "rebuild" in checks["index"].detail


def test_library_info_lines_stay_out(settings, capsys):
    configure(settings)
    logging.getLogger("httpx2").info("GET https://example.org")
    logging.getLogger("arxiv_scaled.x").info("own line")
    error = capsys.readouterr().err
    assert "own line" in error and "example.org" not in error
