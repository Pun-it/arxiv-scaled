"""SciFact claim verification with a small model: closed-book, plain RAG, and boost."""

import html
import io
import json
import random
import tarfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from arxiv_scaled.boost import evidence
from arxiv_scaled.boost.ask import DATA_RULE, choose
from arxiv_scaled.boost.client import Reply, SmallModel
from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ConfigError, SourceError
from arxiv_scaled.core.models import RetrievalRequest, SearchHit
from arxiv_scaled.core.security import check_url
from arxiv_scaled.core.settings import Settings
from arxiv_scaled.evaluation import scifact
from arxiv_scaled.evaluation.metrics import bootstrap_statistic, macro_f1, paired_difference
from arxiv_scaled.evaluation.report import save_result
from arxiv_scaled.evaluation.runner import Progress, configure, index_documents

_HOST = "scifact.s3-us-west-2.amazonaws.com"
_URL = f"https://{_HOST}/release/latest/data.tar.gz"
_MAX_BYTES = 20_000_000
_OLLAMA = "http://127.0.0.1:11434"
SMALL = "qwen3.5:0.8b"
LARGE = "qwen3.5:4b"
SUPPORT, CONTRADICT, NEI = "support", "contradict", "not_enough_information"
LABELS = (SUPPORT, CONTRADICT, NEI)
_OPTIONS = {
    "The evidence shows that the claim is true": SUPPORT,
    "The evidence shows that the claim is false": CONTRADICT,
    "The evidence does not decide the claim": NEI,
}
_MEANING = (
    f"Answer {SUPPORT} if the claim is true, {CONTRADICT} if the claim is false, "
    f"and {NEI} if you cannot decide."
)
_CLOSED = f"Judge a scientific claim from your own knowledge. {_MEANING}"
_PLAIN = f"Judge a scientific claim from the passages only. {_MEANING} {DATA_RULE}"
_BOOST = f"Judge a scientific claim from the evidence only. {DATA_RULE}"
_SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": list(LABELS)}},
    "required": ["label"],
    "additionalProperties": False,
}


class _Counted(SmallModel):
    calls = 0

    def generate(self, *args: Any, **kwargs: Any) -> Reply:
        self.calls += 1
        return super().generate(*args, **kwargs)


def gold_label(claim: Mapping[str, Any]) -> str | None:
    found = {part["label"].lower() for parts in claim["evidence"].values() for part in parts}
    if len(found) > 1:
        return None
    return found.pop() if found else NEI


def parse_label(text: str) -> str:
    try:
        label = json.loads(text)["label"]
    except (ValueError, KeyError, TypeError):
        return NEI
    return label if label in LABELS else NEI


def gated(row: Mapping[str, Any], threshold: float) -> str:
    return str(row["label"]) if row["probability"] >= threshold else NEI


def calibrate(rows: Sequence[Mapping[str, Any]], truth: Sequence[str]) -> float:
    cuts = sorted({0.0, *(float(row["probability"]) for row in rows)})

    def right(cut: float) -> int:
        return sum(gated(row, cut) == gold for row, gold in zip(rows, truth, strict=True))

    # A tie goes to the lower cut, which changes fewer verdicts.
    return max(cuts, key=lambda cut: (right(cut), -cut))


def score(truth: Sequence[str], predicted: Sequence[str]) -> dict[str, float]:
    return {
        "accuracy": float(np.mean([t == p for t, p in zip(truth, predicted, strict=True)])),
        "macro_f1": macro_f1(truth, predicted),
    }


def against(truth: Sequence[str], new: Sequence[str], old: Sequence[str]) -> dict[str, int]:
    pairs = [(n == t, o == t) for t, n, o in zip(truth, new, old, strict=True)]
    return {
        "gained": sum(n and not o for n, o in pairs),
        "lost": sum(o and not n for n, o in pairs),
    }


def compare(
    truth: Sequence[str], new: Sequence[str], old: Sequence[str], seed: int = 0
) -> dict[str, Any]:
    def f1_gap(picks: Any) -> float:
        gold = [truth[i] for i in picks]
        return macro_f1(gold, [new[i] for i in picks]) - macro_f1(gold, [old[i] for i in picks])

    low, high = bootstrap_statistic(len(truth), f1_gap, seed=seed)
    return {
        "accuracy": paired_difference(
            [float(t == p) for t, p in zip(truth, new, strict=True)],
            [float(t == p) for t, p in zip(truth, old, strict=True)],
            seed,
        ),
        "macro_f1": {
            "difference": macro_f1(truth, new) - macro_f1(truth, old),
            "ci_low": low,
            "ci_high": high,
        },
    }


def _claims(work: Path) -> dict[str, list[dict[str, Any]]]:
    path = work / "scifact_claims.tar.gz"
    if not path.exists():
        check_url(_URL, (_HOST,))
        try:
            response = httpx.get(_URL, timeout=60, headers={"User-Agent": "arxiv-scaled/1.0"})
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise SourceError(
                f"The SciFact claim download failed ({type(error).__name__}).",
                "Check the network and run again.",
            ) from error
        if len(response.content) > _MAX_BYTES:
            raise SourceError("The SciFact claim download is too large.", "Check the source URL.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    splits: dict[str, list[dict[str, Any]]] = {}
    # Members are read by name. Nothing is extracted to disk.
    with tarfile.open(fileobj=io.BytesIO(path.read_bytes())) as archive:
        for split in ("train", "dev"):
            member = archive.extractfile(f"data/claims_{split}.jsonl")
            if member is None:
                raise SourceError(f"The {split} claims are missing.", f"Delete {path.name}.")
            lines = member.read().decode("utf-8").splitlines()
            splits[split] = [json.loads(line) for line in lines if line.strip()]
    return splits


def _sample(claims: Sequence[dict[str, Any]], size: int, seed: int) -> list[dict[str, Any]]:
    labelled = sorted((c for c in claims if gold_label(c)), key=lambda c: c["id"])
    return random.Random(seed).sample(labelled, min(size, len(labelled)))  # noqa: S311


def _passage(hit: SearchHit) -> str:
    return f"<passage>{html.escape(f'{hit.chunk.metadata.title}. {hit.chunk.text}')}</passage>"


def _ask(model: SmallModel, system: str, user: str) -> str:
    return parse_label(model.generate(system, user, max_tokens=30, schema=_SCHEMA).text)


def closed_book(model: SmallModel, claim: str, hits: Sequence[SearchHit]) -> dict[str, Any]:
    return {"label": _ask(model, _CLOSED, f"Claim: {html.escape(claim)}")}


def plain_rag(model: SmallModel, claim: str, hits: Sequence[SearchHit]) -> dict[str, Any]:
    text = "\n".join(_passage(hit) for hit in hits)
    return {"label": _ask(model, _PLAIN, f"{text}\nClaim: {html.escape(claim)}")}


# One extraction for each passage, then one forced choice in both option orders.
def boost(model: SmallModel, claim: str, hits: Sequence[SearchHit]) -> dict[str, Any]:
    question = f"Which words show whether this claim is true or false: {claim}"
    numbered = list(enumerate(hits, start=1))
    spans = []
    for number, hit in numbered:
        _, span = evidence.extract(model, question, hit, True)
        if span:
            spans.append(evidence.Line(number, span))
    found = {span.number for span in spans}
    lines = evidence.split([(n, hit) for n, hit in numbered if n in found])
    shaped = evidence.shape(claim, lines, 2400, spans=spans)
    if not shaped:
        return {"label": NEI, "probability": 1.0}
    user = f"<evidence>\n{evidence.render(shaped)}\n</evidence>\nClaim: {html.escape(claim)}"
    option, probability = choose(model, _BOOST, user, list(_OPTIONS))
    return {"label": _OPTIONS[option] if option else NEI, "probability": probability}


Condition = Callable[[SmallModel, str, Sequence[SearchHit]], dict[str, Any]]


def _answer(
    path: Path,
    model: SmallModel,
    condition: Condition,
    claims: Sequence[dict[str, Any]],
    hits: Mapping[int, list[SearchHit]],
    progress: Progress,
) -> list[dict[str, Any]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[int, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["id"]] = row
    todo = [c for c in claims if c["id"] not in done]
    if todo:
        # Loads the model, so that the load time is not a claim time.
        model.generate("Reply with one word.", "Say yes.", max_tokens=1)
    started = time.perf_counter()
    with path.open("a", encoding="utf-8") as handle:
        for number, claim in enumerate(todo, start=1):
            calls, before = getattr(model, "calls", 0), time.perf_counter()
            row = condition(model, claim["claim"], hits[claim["id"]])
            row |= {
                "id": claim["id"],
                "calls": getattr(model, "calls", 0) - calls,
                "seconds": time.perf_counter() - before,
            }
            done[claim["id"]] = row
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            if number % 20 == 0 or number == len(todo):
                each = (time.perf_counter() - started) / number
                progress(f"{path.stem}: {number}/{len(todo)} claims, {each:.2f} s each")
    return [done[c["id"]] for c in claims]


def _unload(model: str) -> None:
    try:
        httpx.post(f"{_OLLAMA}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
    except httpx.HTTPError as error:
        raise SourceError(f"Ollama did not unload {model}.", f"Run: ollama stop {model}") from error


def run(
    base: Settings,
    work: Path,
    output: Path,
    command: str,
    seed: int = 0,
    claims: int = 100,
    calibration: int = 40,
    progress: Progress = print,
) -> Path:
    if calibration < 1 or claims < 0:
        raise ConfigError("The sample sizes are not valid.", "Give --calibration above 0.")
    data = scifact.load(work)
    splits = _claims(work)
    test = _sample(splits["dev"], claims, seed)
    tune = _sample(splits["train"], calibration, seed)
    settings = configure(
        base,
        work / "scifact",
        classify={"min_score": 0.0},
        retrieval={"class_aware": False, "mmr": False},
    )
    hits: dict[int, list[SearchHit]] = {}
    directory = work / "smallmodel"
    runs: dict[str, list[dict[str, Any]]] = {}
    container = Container(settings)
    try:
        papers = [
            scifact.paper_of(number, *data.documents[key])
            for number, key in enumerate(sorted(data.documents), start=1)
        ]
        index_documents(container, [(p, p.abstract) for p in papers], progress)
        back = {p.arxiv_id: key for p, key in zip(papers, sorted(data.documents), strict=True)}
        for claim in (*tune, *test):
            request = RetrievalRequest(query=claim["claim"], top_k=5)
            hits[claim["id"]] = container.retriever().retrieve(request)

        def model(name: str) -> _Counted:
            return _Counted(
                "ollama",
                name,
                _OLLAMA,
                None,
                settings.llm,
                container.usage(),
                container.clock(),
            )

        def answer(name: str, key: str, condition: Condition, used: _Counted, group: Any) -> None:
            path = directory / f"{name.replace(':', '-')}-{key}.jsonl"
            runs[f"{name} {key}"] = _answer(path, used, condition, group, hits, progress)

        small = model(SMALL)
        conditions: dict[str, Condition] = {
            "closed": closed_book,
            "plain": plain_rag,
            "boost": boost,
        }
        try:
            answer(SMALL, "boost", boost, small, tune)
            runs["calibration"] = runs[f"{SMALL} boost"]
            if not claims:
                for key in ("closed", "plain"):
                    answer(SMALL, key, conditions[key], small, tune)
            else:
                for key, condition in conditions.items():
                    path = directory / f"{SMALL.replace(':', '-')}-{key}.jsonl"
                    runs[f"{SMALL} {key}"] = _answer(path, small, condition, test, hits, progress)
            digests = {SMALL: small.digest()}
        finally:
            _unload(SMALL)
            small.close()
        large = model(LARGE)
        try:
            answer(LARGE, "plain", plain_rag, large, test if claims else tune)
            digests[LARGE] = large.digest()
        finally:
            _unload(LARGE)
            large.close()
    finally:
        container.close()
    if not claims:
        progress("Trial only. No result file.")
        return directory

    threshold = calibrate(runs.pop("calibration"), [str(gold_label(c)) for c in tune])
    truth = [str(gold_label(c)) for c in test]
    predicted = {
        name: [gated(r, threshold) if "probability" in r else r["label"] for r in rows]
        for name, rows in runs.items()
    }
    closed = predicted[f"{SMALL} closed"]
    results: dict[str, Any] = {}
    for name, rows in runs.items():
        results[name] = {
            **score(truth, predicted[name]),
            "against_closed_book": against(truth, predicted[name], closed),
            "calls_per_claim": float(np.mean([r["calls"] for r in rows])),
            "seconds_per_claim": float(np.mean([r["seconds"] for r in rows])),
            "predicted": {label: predicted[name].count(label) for label in LABELS},
        }
    plain, boosted = predicted[f"{SMALL} plain"], predicted[f"{SMALL} boost"]
    results["boost_minus_plain"] = compare(truth, boosted, plain, seed)
    results["boost_against_plain"] = against(truth, boosted, plain)
    results["boost_without_threshold"] = score(truth, [r["label"] for r in runs[f"{SMALL} boost"]])
    results["threshold"] = threshold
    gold_found = [
        any(back[h.chunk.arxiv_id] in c["evidence"] for h in hits[c["id"]])
        for c in test
        if c["evidence"]
    ]
    results["evidence_document_in_top5"] = float(np.mean(gold_found))
    return save_result(
        output,
        "small_model_scifact",
        command=command,
        seed=seed,
        dataset={
            "name": "SciFact claim verification",
            "license": scifact.LICENSE,
            "test_split": "dev",
            "test_claims": len(test),
            "test_labels": {label: truth.count(label) for label in LABELS},
            "calibration_split": "train",
            "calibration_claims": len(tune),
            "documents": len(data.documents),
            "models": digests,
            "temperature": 0,
            "thinking": False,
            "limits": [
                "The sample is small, so the intervals are wide.",
                "The boost condition uses the boost parts for a claim task, not the agent loop.",
                "Claims with both support and contradict evidence are left out.",
                "Seconds are model time on one laptop GPU. Retrieval time is left out.",
            ],
        },
        results=results,
    )
