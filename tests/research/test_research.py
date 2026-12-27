import json
from datetime import timedelta

import numpy as np

from arxiv_scaled.research.digest import rank
from arxiv_scaled.research.exports import bibtex, csl_json, latex, ris, split_name
from arxiv_scaled.research.trends import analyze, z_score
from arxiv_scaled.research.watches import matches


def test_rank_orders_by_score_and_folds_near_duplicates():
    vectors = np.array([[1, 0], [1, 0.001], [0, 1], [0.6, 0.8]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    assert rank([0.5, 0.9, 0.7, 0.1], vectors, 2, 0.99) == [(1, [0]), (2, [])]


def test_names_and_latex_are_escaped():
    assert split_name("Ludwig van der Berg") == ("van der Berg", "Ludwig")
    assert split_name("Sammy Davis Jr.") == ("Davis Jr.", "Sammy")
    assert split_name("Plato") == ("Plato", "")
    assert latex("50% of A_b & $x_1$}") == r"50\% of A\_b \& $x_1$\}"


def test_exports_keep_hostile_text_inside_its_field(make_paper):
    paper = make_paper(
        title="Bad}\n@misc{evil, title = {x", abstract="line one\nER  - \nTY  - BOOK"
    )
    entry = bibtex([paper])
    assert entry.count("\n@misc") == 0 and r"Bad\}" in entry
    record = ris([paper])
    assert record.count("\r\nER  - ") == 1 and "\r\nTY  - BOOK" not in record
    assert json.loads(csl_json([paper]))[0]["author"][0] == {"family": "Example", "given": "Ada"}


def test_trends_use_shares_so_that_volume_is_not_a_trend(make_paper, fake_clock):
    until = fake_clock.now()
    since = until - timedelta(days=20)

    def paper(number, day, title):
        return make_paper(
            f"2601.{number:05d}",
            title=title,
            abstract="",
            published=since + timedelta(days=day),
            categories=("cs.LG",),
        )

    # Volume triples. "diffusion" keeps its share and "agents" rises.
    earlier = [paper(i, 2, "diffusion" if i < 5 else "kernels") for i in range(10)]
    recent = [paper(100 + i, 15, "diffusion agents" if i < 15 else "agents") for i in range(30)]
    report = analyze(earlier + recent, since, until, bucket_days=10)
    assert (report.earlier_papers, report.recent_papers) == (10, 30)
    assert [n for _, n in report.volume] == [10, 30, 0]
    assert report.rising[0].name == "agents"
    assert [t.name for t in report.falling] == ["kernels"]
    assert not {"diffusion", "cs.LG"} & {t.name for t in report.rising + report.falling}
    assert z_score(0, 0, 1, 1) == 0.0


def test_a_watch_word_matches_at_a_word_start(make_paper):
    paper = make_paper(title="Agents in teams", abstract="Reagent use.")
    assert matches("agent team", paper)
    assert not matches("gent", paper)
