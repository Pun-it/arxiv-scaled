"""External checks of a candidate answer. None of them asks the answering model."""

import math
import re
import threading
from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Any

from arxiv_scaled.agent.text import numbers, terms
from arxiv_scaled.core.errors import ArxivScaledError
from arxiv_scaled.core.models import SearchHit
from arxiv_scaled.core.ports import Reranker

# Takes question, answer, and one sentence of evidence. Returns support from 0 to 1.
Checker = Callable[[str, str, SearchHit], float]

_NEGATION = re.compile(r"\b(no|not|never|without|cannot|fails?|neither|nor)\b|n't\b", re.I)
_LEADING_AUXILIARY = re.compile(
    r"^(is|are|was|were|does|do|did|can|could|has|have|will|would|should)\s+", re.I
)


class CheckerError(ArxivScaledError):
    pass


def coverage(wanted: str, text: str) -> float:
    words = set(terms(wanted))
    return len(words & set(terms(text))) / len(words) if words else 0.0


def is_yes_no(answer: str) -> bool:
    return answer.strip().casefold() in ("yes", "no")


# A word test. It cannot see a swapped subject or a wrong relation.
def lexical(question: str, answer: str, evidence: SearchHit) -> float:
    text = f"{evidence.chunk.metadata.title} {evidence.chunk.text}"
    topic = min(1.0, 2 * coverage(question, text))
    if is_yes_no(answer):
        negated = bool(_NEGATION.search(evidence.chunk.text))
        return topic if negated == (answer.casefold() == "no") else 0.0
    if not numbers(answer) <= numbers(text):
        return 0.0
    return coverage(answer, text) * (0.5 + 0.5 * topic)


# The cross-encoder measures relevance only, so the word test must also pass.
def rerank_checker(reranker: Reranker) -> Checker:
    def check(question: str, answer: str, evidence: SearchHit) -> float:
        words = lexical(question, answer, evidence)
        if not words:
            return 0.0
        ranked = reranker.rerank(f"{question} {answer}", [evidence], 1)
        return words * ranked[0].score if ranked else 0.0

    return check


def hypothesis(question: str, answer: str) -> str:
    if is_yes_no(answer):
        return _LEADING_AUXILIARY.sub("", question.strip().rstrip("?")) + "."
    return f"The answer to the question '{question}' is {answer}."


# Takes premise and hypothesis. Returns (contradiction, entailment, neutral) probabilities.
NliModel = Callable[[str, str], Sequence[float]]


def nli_checker(model: NliModel) -> Checker:
    def check(question: str, answer: str, evidence: SearchHit) -> float:
        if not is_yes_no(answer) and not numbers(answer) <= numbers(evidence.chunk.text):
            return 0.0
        premise = f"{evidence.chunk.metadata.title}. {evidence.chunk.text}"
        scores = model(premise, hypothesis(question, answer))
        return float(scores[0 if answer.strip().casefold() == "no" else 1])

    return check


# Label order of the cross-encoder NLI models: contradiction, entailment, neutral.
def onnx_nli(repo: str, filename: str, cache_dir: str, threads: int = 1) -> NliModel:
    loaded: list[Any] = []
    lock = threading.Lock()

    def load() -> tuple[Any, Any]:
        # onnxruntime ships no type information.
        onnxruntime = import_module("onnxruntime")
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        try:
            weights = hf_hub_download(repo, filename, cache_dir=cache_dir)
            vocabulary = hf_hub_download(repo, "tokenizer.json", cache_dir=cache_dir)
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = threads
            session = onnxruntime.InferenceSession(
                weights, options, providers=["CPUExecutionProvider"]
            )
            tokenizer = Tokenizer.from_file(vocabulary)
        except Exception as error:
            raise CheckerError(
                f"The NLI model '{repo}' did not load: {error}",
                "Check the network and the file name, or set ARXIV_SCALED_BOOST__CHECKER=lexical.",
            ) from error
        tokenizer.enable_truncation(max_length=512)
        return session, tokenizer

    def score(premise: str, claim: str) -> list[float]:
        import numpy as np

        with lock:
            if not loaded:
                loaded.append(load())
            session, tokenizer = loaded[0]
            encoded = tokenizer.encode(premise, claim)
            available = {
                "input_ids": encoded.ids,
                "attention_mask": encoded.attention_mask,
                "token_type_ids": encoded.type_ids,
            }
            feeds = {
                item.name: np.array([available[item.name]], dtype=np.int64)
                for item in session.get_inputs()
            }
            logits = session.run(None, feeds)[0][0]
        peak = max(float(value) for value in logits)
        exponents = [math.exp(float(value) - peak) for value in logits]
        return [value / sum(exponents) for value in exponents]

    return score


def best_support(
    checker: Checker, question: str, answer: str, evidence: Sequence[SearchHit]
) -> tuple[float, SearchHit | None]:
    scored = [(checker(question, answer, hit), hit) for hit in evidence]
    support, hit = max(scored, key=lambda item: item[0], default=(0.0, None))
    return support, hit if support > 0 else None
