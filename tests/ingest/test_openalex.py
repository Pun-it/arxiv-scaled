import httpx
import pytest

from arxiv_scaled.core.database import Database
from arxiv_scaled.core.errors import CreditBudgetError
from arxiv_scaled.ingest.openalex import OpenAlexClient, parse_work


def work(number, arxiv_id=None, **extra):
    ids = {"arxiv": f"https://arxiv.org/abs/{arxiv_id}"} if arxiv_id else {}
    return {"id": f"https://openalex.org/W{number}", "ids": ids} | extra


def client(tmp_path, clock, handler, daily=100):
    return OpenAlexClient(
        httpx.Client(transport=httpx.MockTransport(handler)),
        "https://api.openalex.org/works",
        Database(tmp_path / "db.sqlite"),
        clock,
        daily,
    )


def test_a_published_doi_does_not_hide_the_arxiv_id():
    data = work(2, "1810.04805", doi="https://doi.org/10.18653/v1/N19-1423")
    parsed = parse_work(data)
    assert (parsed.arxiv_id, parsed.doi) == ("1810.04805", "10.18653/v1/n19-1423")
    assert parsed.cited_by_count is None


def test_arxiv_location_is_the_second_choice():
    places = [{"landing_page_url": "https://doi.org/10.1/x"}, None]
    places.append({"landing_page_url": "http://arxiv.org/abs/1706.03762v5"})
    assert parse_work(work(1, locations=places)).arxiv_id == "1706.03762"


def test_250_papers_need_three_requests(tmp_path, fake_clock):
    filters = []

    def handler(request):
        filters.append(request.url.params["filter"])
        return httpx.Response(200, json={"results": []})

    ids = [f"2601.{n:05d}" for n in range(250)]
    source = client(tmp_path, fake_clock, handler)
    batches = [batch for batch, _ in source.by_arxiv(ids)]
    assert [len(b) for b in batches] == [100, 100, 50]
    assert len(filters) == 3 and filters[0].startswith("arxiv:2601.00000|2601.00001")
    assert source.credits_used_today() == 3


def test_daily_budget_stops_and_opens_again_the_next_day(tmp_path, fake_clock):
    source = client(
        tmp_path, fake_clock, lambda r: httpx.Response(200, json={"results": []}), daily=1
    )
    list(source.by_id(["W1"]))
    with pytest.raises(CreditBudgetError):
        list(source.by_id(["W2"]))
    fake_clock.sleep(86_400)
    list(source.by_id(["W2"]))


def test_no_remaining_credits_stops_before_the_next_request(tmp_path, fake_clock):
    source = client(
        tmp_path,
        fake_clock,
        lambda r: httpx.Response(200, json={"results": []}, headers={"X-RateLimit-Remaining": "0"}),
    )
    list(source.by_id(["W1"]))
    with pytest.raises(CreditBudgetError):
        list(source.by_id(["W2"]))


def test_retry_after_is_honored_and_a_long_one_stops(tmp_path, fake_clock):
    answers = [
        httpx.Response(429, headers={"Retry-After": "7"}),
        httpx.Response(200, json={"results": [work(1)]}),
        httpx.Response(429, headers={"Retry-After": "3600"}),
    ]
    source = client(tmp_path, fake_clock, lambda r: answers.pop(0))
    assert source.citing(["W9"], 10)[0].openalex_id == "W1"
    assert fake_clock.slept == [7.0]
    with pytest.raises(CreditBudgetError):
        source.citing(["W9"], 10)


def test_citing_stops_at_the_limit(tmp_path, fake_clock):
    pages = []

    def handler(request):
        pages.append(request.url.params["page"])
        return httpx.Response(200, json={"results": [work(n) for n in range(1, 101)]})

    assert len(client(tmp_path, fake_clock, handler).citing(["W9"], 150)) == 150
    assert pages == ["1", "2"]
