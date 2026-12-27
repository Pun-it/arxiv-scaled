import json

import pytest
from typer.testing import CliRunner

from arxiv_scaled.core.container import Container
from arxiv_scaled.interfaces import cli

runner = CliRunner()


@pytest.fixture
def run(library, monkeypatch):
    # Each command closes its container, so each one gets a new one on the same data.
    def make() -> Container:
        return Container(
            library.settings,
            library.registry,
            overrides={"embedder": library.embedder(), "clock": library.clock()},
        )

    monkeypatch.setattr(cli, "make_container", make)

    def invoke(*arguments: str):
        return runner.invoke(cli.app, list(arguments))

    return invoke


def test_search_ask_and_threads(run):
    hits = json.loads(run("search", "sparse attention", "--json").stdout)
    assert hits[0]["chunk"]["arxiv_id"] == "2601.00001"
    assert "dense" in run("search", "sparse attention", "--explain").stdout
    asked = run("ask", "What reduces memory use?", "--thread", "t1")
    assert asked.exit_code == 0, asked.output
    assert "[1]" in asked.stdout
    assert "t1" in run("threads", "list").stdout
    assert run("threads", "delete", "t1").exit_code == 0
    assert run("threads", "delete", "t1").exit_code == 1


def test_faults_have_a_next_step_and_exit_code_1(run):
    result = run("paper", "2601.99999")
    assert result.exit_code == 1
    assert "not in the library" in result.stderr and "Next step:" in result.stderr
    assert run("search", "x", "--pipeline", "nope").exit_code == 1
    assert run("search").exit_code == 2


def test_research_features(run, tmp_path):
    assert run("watch", "add", "sparse", "sparse attention").exit_code == 0
    assert "1 new" in run("watch", "run", "sparse").stdout
    assert "0 new" in run("watch", "run", "sparse").stdout
    assert "@misc{arxiv2601_00001," in run("export", "2601.00001").stdout
    ris = run("export", "2601.00001", "--format", "ris").stdout_bytes
    assert b"TY  - UNPB" in ris
    assert run("digest", "graph retrieval", "--output", str(tmp_path / "d")).exit_code == 0
    assert run("trends", "--json").exit_code == 0
    assert "Graph retrieval" in run("research", "graph retrieval").stdout


def test_index_procedures_and_doctor(run, tmp_path):
    assert run("index", "check").exit_code == 0
    assert run("index", "snapshot", str(tmp_path / "s.jsonl")).exit_code == 0
    assert run("index", "rebuild").exit_code == 0
    assert run("index", "restore", str(tmp_path / "s.jsonl")).exit_code == 0
    assert run("dead-letter", "list").exit_code == 0
    assert run("classify", "2601.00001").exit_code == 0
    assert run("doctor").exit_code == 0
    compared = run("compare", "2601.00001", "2601.00002", "--json")
    assert compared.exit_code == 0, compared.output
    assert json.loads(compared.stdout)["arxiv_ids"] == ["2601.00001", "2601.00002"]
