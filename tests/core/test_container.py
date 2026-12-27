import pytest

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ComponentUnavailableError, UnknownComponentError
from arxiv_scaled.core.registry import Registry


def test_builds_once_and_only_on_demand(settings):
    calls = []
    registry = Registry({})
    registry.register("state", "sqlite", lambda container: calls.append(1) or object())
    built = Container(settings, registry)
    assert calls == []
    assert built.state() is built.state()
    assert calls == [1]
    assert not settings.data_dir.exists()


def test_unknown_name_lists_known_names(settings):
    with pytest.raises(UnknownComponentError, match="hashing"):
        Registry().create("embedder", "nope", Container(settings))


def test_unwritten_module_is_reported(settings):
    registry = Registry({"state": {"sqlite": "nothing_here.state:build"}})
    with pytest.raises(ComponentUnavailableError, match="does not exist"):
        Container(settings, registry).state()


def test_missing_third_party_import_is_not_hidden(settings, tmp_path, monkeypatch):
    (tmp_path / "broken_plugin.py").write_text("import not_a_real_package\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    registry = Registry({})
    registry.register("state", "sqlite", "broken_plugin:build")
    with pytest.raises(ModuleNotFoundError, match="not_a_real_package"):
        Container(settings, registry).state()


def test_llm_is_absent_without_a_key(container):
    assert container.llm() is None


def test_default_telemetry_is_wired(settings):
    built = Container(settings)
    with built.telemetry().span("x"):
        built.telemetry().count("y")


def test_auto_generator_follows_the_provider(settings):
    registry = Registry({})
    registry.register("generator", "extractive", lambda container: "extractive")
    registry.register("generator", "llm", lambda container: "llm")
    assert Container(settings, registry).generator() == "extractive"
    keyed = settings.model_copy(
        update={"llm": settings.llm.model_copy(update={"provider": "openai"})}
    )
    assert Container(keyed, registry).generator() == "llm"


def test_close_reaches_components_before_the_database(settings):
    events = []

    class Closing:
        def __init__(self, database):
            self.database = database

        def close(self):
            with self.database.read() as connection:
                events.append(connection.execute("SELECT 1").fetchone()[0])

    registry = Registry({})
    registry.register("state", "sqlite", lambda container: Closing(container.database()))
    built = Container(settings, registry)
    built.state()
    built.close()
    assert events == [1]
