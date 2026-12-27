import pytest

from arxiv_scaled.core.database import Database
from arxiv_scaled.core.errors import ConfigError, MissingDependencyError, UnsafeURLError
from arxiv_scaled.core.optional import require
from arxiv_scaled.core.security import check_url
from arxiv_scaled.core.taxonomy import check_categories, load_taxonomy


def test_nested_transaction_rolls_back_as_one(tmp_path):
    database = Database(tmp_path / "sub" / "t.db")
    with database.transaction() as connection:
        connection.execute("CREATE TABLE t (x INTEGER)")
    with pytest.raises(RuntimeError), database.transaction() as outer:
        outer.execute("INSERT INTO t VALUES (1)")
        with database.transaction() as inner:
            inner.execute("INSERT INTO t VALUES (2)")
        raise RuntimeError
    with database.read() as connection:
        assert connection.execute("SELECT count(*) FROM t").fetchone()[0] == 0
    database.close()


@pytest.mark.parametrize(
    "url",
    [
        "http://arxiv.org/pdf/1",
        "https://evil.test/pdf/1",
        "https://arxiv.org.evil.test/1",
        "https://arxiv.org@evil.test/1",
        "https://user@arxiv.org/1",
        "https://arxiv.org:8080/1",
        "file:///etc/passwd",
    ],
)
def test_unsafe_urls_are_rejected(url):
    with pytest.raises(UnsafeURLError):
        check_url(url, ("arxiv.org",))


def test_allowed_url_passes():
    assert check_url("https://arxiv.org/pdf/1", ("arxiv.org",)) == "https://arxiv.org/pdf/1"


def test_missing_optional_package_names_the_extra():
    with pytest.raises(MissingDependencyError, match="uv sync --extra qdrant"):
        require("not_a_real_package.client", "qdrant")


def test_taxonomy_covers_every_group():
    taxonomy = load_taxonomy()
    assert len(taxonomy) == 155
    assert {"cs.LG", "hep-th", "quant-ph", "physics.optics", "econ.EM"} <= taxonomy.keys()
    assert len({category.group for category in taxonomy.values()}) == 8
    with pytest.raises(ConfigError, match=r"cs\.NOPE"):
        check_categories(("cs.LG", "cs.NOPE"))
