from datetime import date

import pytest

from arxiv_scaled.citations.benchmark import run, without_leaks
from arxiv_scaled.citations.graph import CitationGraph, Node, percentile, speed


def graph(edges, **nodes):
    return CitationGraph({k: Node(k, **v) for k, v in nodes.items()}, edges)


def test_coupling_and_cocitation_by_hand():
    g = graph([("a", "x"), ("a", "y"), ("b", "x"), ("c", "a"), ("c", "b"), ("d", "a")])
    # a and b share x. a has two references and b has one.
    assert g.coupling("a", "b") == pytest.approx(1 / 2**0.5)
    # c cites both. a has two citers and b has one.
    assert g.cocitation("a", "b") == pytest.approx(1 / 2**0.5)
    assert g.relatedness("a", "b")[3] == pytest.approx(0.8 / 2**0.5)


def test_category_lift_corrects_for_size():
    big = {f"a{n}": {"category": "cs.LG"} for n in range(3)}
    g = graph(
        [("a0", "a1"), ("a0", "a2"), ("a1", "a2"), ("b0", "b1")],
        **big,
        b0={"category": "math.CO"},
        b1={"category": "math.CO"},
    )
    flows = {(f.citing, f.cited): (f.citations, f.lift) for f in g.category_flows()}
    assert flows == {("cs.LG", "cs.LG"): (3, 4 / 3), ("math.CO", "math.CO"): (1, 4.0)}


def test_bridge_needs_two_categories():
    g = graph(
        [("m", "a"), ("m", "b"), ("a", "b")],
        m={"category": "cs.LG"},
        a={"category": "cs.LG"},
        b={"category": "q-bio.NC"},
    )
    assert [b.paper for b in g.bridges(5)] == ["a", "m"]


def test_main_path_follows_the_most_used_route():
    days = {k: {"published": date(2020, 1, n)} for n, k in enumerate("abcde", start=1)}
    # a -> b -> c -> e and a -> d, in the direction of the idea.
    g = graph([("b", "a"), ("c", "b"), ("e", "c"), ("d", "a"), ("a", "e")], **days)
    assert g.main_path(list("abcde")) == ["a", "b", "c", "e"]
    assert g.main_path(["a"]) == []


def test_speed_prefers_snapshots_and_keeps_unknown():
    snapshots = [(date(2026, 1, 1), 100), (date(2026, 1, 1 + 20), 120)]
    assert speed(snapshots, (), None, date(2026, 2, 1)) == 365.0
    today = date(2026, 6, 1)
    assert speed([], ((2025, 40),), date(2020, 1, 1), today) == 40
    assert speed([], ((2024, 40),), date(2020, 1, 1), today) == 0
    assert speed([], (), date(2020, 1, 1), today) is None
    assert speed([], ((2026, 1),), date(2026, 1, 1), today) is None
    assert percentile(5, [1, 5, 5, 9]) == 0.5


def test_the_benchmark_cut_removes_each_leaking_edge():
    g = graph(
        [
            ("p", "h"),
            ("p", "k"),
            ("h", "p"),
            ("citer", "p"),
            ("citer", "h"),
            ("late", "h"),
            ("old", "h"),
        ],
        p={"published": date(2020, 1, 1)},
        old={"published": date(2019, 1, 1)},
        late={"published": date(2021, 1, 1)},
    )
    assert without_leaks(g, "p", {"h"}).edges() == [("old", "h"), ("p", "k")]


def test_benchmark_finds_a_hidden_reference_by_coupling(fake_embedder):
    shared = [f"r{n}" for n in range(5)]
    edges = [(paper, r) for paper in ("p", "peer") for r in shared]
    nodes = {r: {"title": f"reference {r}"} for r in shared}
    g = graph(edges, p={"in_library": True, "title": "paper"}, peer={"title": "other"}, **nodes)
    result = run(g, fake_embedder.embed_documents, k=1, hidden_share=0.2, seed=0)
    scores = {s.method: s.recall for s in result.scores}
    assert (result.cases, result.hidden, scores["coupling"]) == (1, 1, 1.0)
