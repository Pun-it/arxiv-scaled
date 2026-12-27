import json
from pathlib import Path

import pytest

import arxiv_scaled.interfaces
from arxiv_scaled.interfaces.mcp_server import create_server

_UI = Path(arxiv_scaled.interfaces.__file__).with_name("ui.py")


def test_mcp_tools_search_and_report_faults(library):
    anyio = pytest.importorskip("anyio")
    memory = pytest.importorskip("mcp.shared.memory")
    server = create_server(library)

    async def talk():
        async with memory.create_connected_server_and_client_session(server._mcp_server) as session:
            names = {t.name for t in (await session.list_tools()).tools}
            found = await session.call_tool("search_papers", {"query": "sparse attention"})
            missing = await session.call_tool("get_paper", {"arxiv_id": "2601.99999"})
            return names, found, missing

    names, found, missing = anyio.run(talk)
    assert {"search_papers", "get_paper", "ask", "similar_papers", "compare_papers"} <= names
    assert json.loads(found.content[0].text)["arxiv_id"] == "2601.00001"
    assert missing.isError and "not in the library" in missing.content[0].text


@pytest.fixture
def page(library, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    streamlit = pytest.importorskip("streamlit")
    settings = library.settings
    monkeypatch.setenv("ARXIV_SCALED_DATA_DIR", str(settings.data_dir))
    monkeypatch.setenv("ARXIV_SCALED_EMBED__BACKEND", "hashing")
    monkeypatch.setenv("ARXIV_SCALED_EMBED__HASHING_DIMENSION", "64")
    # The stored vectors come from the fake embedder, so the page gets its own data.
    library.close()
    monkeypatch.setenv("ARXIV_SCALED_DATA_DIR", str(settings.data_dir / "ui"))
    monkeypatch.setenv("ARXIV_SCALED_BOOST__MODEL", "tiny")
    monkeypatch.setenv("ARXIV_SCALED_INGEST__SOURCE", "local")
    monkeypatch.setenv("ARXIV_SCALED_INGEST__LOCAL_DIR", str(settings.ingest.local_dir))
    streamlit.cache_resource.clear()
    app = testing.AppTest.from_file(str(_UI), default_timeout=30)
    app.run()
    yield app
    streamlit.cache_resource.clear()


def _open(page, name: str) -> None:
    page.sidebar.radio[0].set_value(name).run()
    assert not page.exception and not page.error, [e.value for e in page.error]


def test_each_streamlit_page_renders_and_works(page):
    _open(page, "Library")
    next(b for b in page.button if b.label == "Ingest").click().run()
    assert "New 3" in page.success[0].value
    _open(page, "Search")
    page.text_input[0].set_value("black hole entropy")
    page.button[0].click().run()
    # Markdown from a title must not become a link.
    assert any(r"\[x\]" in s.value for s in page.subheader)
    _open(page, "Ask")
    page.text_area[0].set_value("What reduces memory use?")
    page.button[0].click().run()
    assert any("arxiv" in m.value or "[1]" in m.value or r"\[1\]" in m.value for m in page.markdown)
    for name in ("Research", "Digest", "Trends", "Citations", "Small model"):
        _open(page, name)
