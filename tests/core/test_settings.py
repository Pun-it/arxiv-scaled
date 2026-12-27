from pathlib import Path

import pytest

from arxiv_scaled.core.errors import ConfigError
from arxiv_scaled.core.settings import load_settings


def test_local_profile_needs_no_server_or_key():
    settings = load_settings()
    assert settings.vector.backend == "sqlite"
    assert settings.llm.configured_providers() == ()
    settings.check_api_exposure()


def test_server_profile_fills_gaps_and_environment_wins(monkeypatch):
    monkeypatch.setenv("ARXIV_SCALED_PROFILE", "server")
    monkeypatch.setenv("ARXIV_SCALED_VECTOR__BACKEND", "pinecone")
    monkeypatch.setenv("ARXIV_SCALED_VECTOR__COLLECTION", "mine")
    settings = load_settings()
    assert settings.vector.backend == "pinecone"
    assert settings.vector.collection == "mine"
    assert settings.retrieval.reranker == "cross_encoder"
    with pytest.raises(ConfigError, match="no token"):
        settings.check_api_exposure()
    monkeypatch.setenv("ARXIV_SCALED_API__TOKEN", "test-token")
    load_settings().check_api_exposure()


def test_dotenv_is_read():
    Path(".env").write_text("ARXIV_SCALED_INGEST__MAX_PAPERS=7\n", encoding="utf-8")
    assert load_settings().ingest.max_papers == 7


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ARXIV_SCALED_INGEST__REQUEST_INTERVAL_SECONDS", "0.5"),
        ("ARXIV_SCALED_INGEST__CATEGORIES", '["cs.NOPE"]'),
        ("ARXIV_SCALED_INGEST__CHUNK_SIZ", "900"),
        ("ARXIV_SCALED_INGEST__CHUNK_OVERLAP", "1200"),
    ],
)
def test_invalid_values_are_reported(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError):
        load_settings()


def test_configuration_error_does_not_print_the_value(monkeypatch):
    monkeypatch.setenv("ARXIV_SCALED_LLM__MAX_RETRIES", "sk-secret-value")
    with pytest.raises(ConfigError) as caught:
        load_settings()
    assert "sk-secret-value" not in str(caught.value)


def test_provider_selection(monkeypatch):
    monkeypatch.setenv("ARXIV_SCALED_LLM__ANTHROPIC_API_KEY", "test-key")
    assert load_settings().llm.configured_providers() == ("anthropic",)
    monkeypatch.setenv("ARXIV_SCALED_LLM__PROVIDER", "openai")
    monkeypatch.setenv("ARXIV_SCALED_LLM__FALLBACKS", '["anthropic"]')
    assert load_settings().llm.configured_providers() == ("openai", "anthropic")
    monkeypatch.setenv("ARXIV_SCALED_LLM__PROVIDER", "none")
    assert load_settings().llm.configured_providers() == ()
