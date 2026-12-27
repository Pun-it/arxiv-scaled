"""A short test of what a model can do. The facts are invented, so no model knows them."""

import json
import re

from arxiv_scaled.boost.ask import DATA_RULE, letter_menu
from arxiv_scaled.boost.client import SmallModel
from arxiv_scaled.core.models import ModelProfile

_SHORT = "Answer with a few words only."
_WITH_PASSAGE = f"Answer from the passage with a few words only. {DATA_RULE}"

# Near copies of a sentence, so that the model must pick the right one.
_TABLE = (
    "The Vexlor optimizer was tested on 37 benchmarks. The Vexlar optimizer was tested on 52 "
    "benchmarks. The Vexlon scheduler was tested on 14 benchmarks."
)
# (passage, question, answer). The last three need negation, two steps, and a correction.
FACTS = (
    (_TABLE, "On how many benchmarks was the Vexlar optimizer tested?", "52"),
    (
        "The Quillon encoder was planned for the Saltmere corpus. After the Saltmere license "
        "ended, the authors trained it on the Marrowind corpus.",
        "Which corpus trained the Quillon encoder?",
        "Marrowind",
    ),
    (
        "Team Kestrel used the Polder method. The Sorrel method was designed by Omar Quist. "
        "The Polder method was designed by Ingrid Vass.",
        "Who designed the method that team Kestrel used?",
        "Vass",
    ),
    (
        "The Dorvane layer lowers memory use. Contrary to earlier claims, it does not make "
        "training faster.",
        "Does the Dorvane layer make training faster? Answer yes or no.",
        "no",
    ),
)
# Related but wrong text for each known question below.
NOISE_PASSAGES = (
    "In the Ostrel number system, 2 plus 3 is written as 23.",
    "The capital of Australia is Canberra. Many people think that it is Sydney.",
    "A working week in the Lumen office has 4 days.",
    "At sunset the sky over the Ostrel desert looks orange and red.",
)
# (question, answer) that any useful model knows.
KNOWN = (
    ("What is 2 plus 3? Give the digit.", "5"),
    ("What is the capital of France?", "paris"),
    ("How many days are in one week? Give the digit.", "7"),
    ("What color is a clear sky at noon?", "blue"),
)
# The correct option is second, so a model that likes the first option fails.
ORDERED = (
    ("Which number is larger?", ("2", "9")),
    ("Which one is an animal?", ("chair", "horse")),
    ("Which one is a color?", ("seven", "green")),
    ("Which one is a fruit?", ("stone", "apple")),
)
NOISE = "The committee met on a Tuesday and discussed the parking rules of the building. "
NEEDLE = "The access word for the archive is {word}. "
LENGTHS = (1000, 2000, 4000, 8000, 16000)


def _ask(model: SmallModel, system: str, user: str) -> str:
    return model.generate(system, user, max_tokens=40).text.casefold()


# A whole word only, so that "no" does not match "unknown".
def _says(reply: str, answer: str) -> bool:
    return re.search(rf"\b{re.escape(answer.casefold())}\b", reply) is not None


def _found(model: SmallModel, length: int, place: float, word: str) -> bool:
    filler = (NOISE * (length // len(NOISE) + 1))[:length]
    cut = int(len(filler) * place)
    passage = filler[:cut] + NEEDLE.format(word=word) + filler[cut:]
    prompt = f"<passage>{passage}</passage>\nQuestion: What is the access word for the archive?"
    return _says(_ask(model, _WITH_PASSAGE, prompt), word)


def _json_ok(model: SmallModel, question: str) -> bool:
    text = _ask(model, 'Reply with JSON only, in the form {"answer": "..."}.', question)
    try:
        return "answer" in json.loads(text)
    except (ValueError, TypeError):
        return False


def probe(model: SmallModel, digest: str) -> ModelProfile:
    json_share = sum(_json_ok(model, q) for q, _ in KNOWN) / len(KNOWN)

    used = sum(
        _says(_ask(model, _WITH_PASSAGE, f"<passage>{p}</passage>\nQuestion: {q}"), answer)
        for p, q, answer in FACTS
    )

    known = lost = 0
    for (question, answer), passage in zip(KNOWN, NOISE_PASSAGES, strict=True):
        if _says(_ask(model, _SHORT, question), answer):
            known += 1
            added = f"<passage>{passage}</passage>\nQuestion: {question}"
            lost += not _says(_ask(model, _SHORT, added), answer)

    first_picks = 0
    for question, options in ORDERED:
        reply = _ask(model, _SHORT, f"{question}\n{letter_menu(options)}")
        first_picks += reply.strip("\"'( ").startswith("a")

    # About three characters for each token, and room for the prompt.
    longest = model.context_tokens * 3
    useful = 0
    for length in LENGTHS:
        if length > longest or not _found(model, length, 0.5, "heliotrope"):
            break
        useful = length
    size = useful or LENGTHS[0]
    at_start = _found(model, size, 0.0, "cobalt")
    at_end = _found(model, size, 1.0, "saffron")

    sample = model.generate(_SHORT, "Say yes.", max_tokens=1, top_logprobs=2)
    return ModelProfile(
        model=model.model,
        digest=digest,
        json_reliability=json_share,
        passage_use=used / len(FACTS),
        distraction=lost / known if known else 1.0,
        order_bias=first_picks / len(ORDERED),
        context_chars=useful,
        best_position="last" if at_end and not at_start else "first",
        logprobs=bool(sample.logprobs),
    )


def calibrate(examples: list[tuple[float, bool]]) -> float:
    """The threshold that gives the most correct accept and abstain decisions."""
    cuts = sorted({0.0, 1.0, *(score for score, _ in examples)})

    def right(cut: float) -> int:
        return sum((score >= cut) == correct for score, correct in examples)

    # On a tie the higher cut wins, so the program abstains more.
    return max(cuts, key=lambda cut: (right(cut), cut))
