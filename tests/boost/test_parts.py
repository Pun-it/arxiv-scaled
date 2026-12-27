import json
import re

import httpx
import pytest

from arxiv_scaled.boost import checker, evidence, planner, probe, tools
from arxiv_scaled.boost.ask import choose, fill
from arxiv_scaled.core.errors import LLMError


@pytest.mark.parametrize(
    ("question", "result"),
    [
        ("What is 12 * (3 + 4)?", "84"),
        ("Calculate 2^10", "1024"),
        ("convert 5 km to m", "5000 m"),
        ("2 GiB in MiB", "2048 MiB"),
        ("How many days are between 2026-01-01 and 2026-03-01?", "59 days"),
        ("What is 2 weeks after 2026-02-20?", "2026-03-06"),
    ],
)
def test_tools_answer_without_a_model(question, result):
    computed = tools.compute(question)
    assert computed and computed[1] == result


@pytest.mark.parametrize(
    "question",
    [
        "__import__('os').system('x')",
        "9 ** 9 ** 9",
        "1 / 0",
        "(1).__class__",
        "convert 5 km to kg",
        "What is attention?",
    ],
)
def test_tools_refuse_what_they_cannot_do_safely(question):
    assert tools.compute(question) is None


def test_table_lookup_needs_one_row_and_one_column():
    table = "| Model | BLEU | Params |\n|---|---|---|\n| Marlin | 31.2 | 5M |\n| Orca | 29.0 | 9M |"
    assert tools.lookup("What BLEU does Marlin get?", table) == ("31.2", "Marlin | 31.2 | 5M")
    assert tools.lookup("What BLEU do Marlin and Orca get?", table) is None


def test_a_span_must_be_in_the_passage():
    passage = "The model reaches 91.5 percent accuracy on the test set."
    assert evidence.find_span('"91.5 percent accuracy."', passage) == "91.5 percent accuracy"
    assert evidence.find_span("95 percent accuracy", passage) is None
    assert evidence.find_span("ode", passage) is None
    assert evidence.find_span("NONE", passage) is None


def test_shaping_keeps_the_verified_span_within_the_budget():
    lines = [
        evidence.Line(1, "Attention scales with sequence length in the model."),
        evidence.Line(1, "The weather was mild."),
        evidence.Line(2, "The code word is heron."),
    ]
    span = evidence.Line(2, "heron")
    kept = evidence.shape("How does attention scale?", lines, 40, spans=(span,))
    assert kept == [lines[2]]
    assert evidence.retains(kept, ["heron"]) and not evidence.retains(kept, ["sequence length"])
    both = evidence.shape("How does attention scale?", lines, 90, position="last", spans=(span,))
    assert both == [lines[0], lines[2]]


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("Does sparse attention help?", "yes_no"),
        ("How many layers does it have?", "count"),
        ("List the datasets", "list"),
        ("Which datasets are used?", "list"),
        ("Compare LoRA and QLoRA on memory", "compare"),
        ("Who proposed the Brellium loss?", "fact"),
    ],
)
def test_question_types(question, kind):
    assert planner.plan(question).kind == kind


def test_multi_hop_questions_become_single_fact_steps():
    plan = planner.plan("What dataset does the model that introduced rotary embeddings use?")
    assert [step.question for step in plan.steps] == [
        "Which model introduced rotary embeddings?",
        "What dataset does {1} use?",
    ]
    plan = planner.plan("What is the size of the corpus used by the model that won the task?")
    assert plan.kind == "multi_hop"
    assert plan.steps[0].question == "Which model won the task?"


def test_word_check_needs_the_numbers_and_the_polarity(make_hit):
    hit = make_hit("Sparse attention does not reduce accuracy on long documents, 12 tasks.")
    question = "Does sparse attention reduce accuracy?"
    assert checker.lexical(question, "no", hit) > 0.9
    assert checker.lexical(question, "yes", hit) == 0
    assert checker.lexical("How many tasks?", "12", hit) > 0.5
    assert checker.lexical("How many tasks?", "14", hit) == 0


def test_nli_check_reads_contradiction_for_no(make_hit):
    seen = []

    def model(premise, claim):
        seen.append(claim)
        return (0.8, 0.1, 0.1)

    check = checker.nli_checker(model)
    hit = make_hit("It fails.")
    assert check("Does it work?", "no", hit) == 0.8
    assert check("Does it work?", "yes", hit) == 0.1
    assert seen[0] == "it work."


def test_both_option_orders_cancel_a_first_option_habit(scripted, small):
    scripted.default = "A"
    assert choose(small(), "s", "u", ("yes", "no"))[0] is None


def test_log_probabilities_decide_past_the_position_bias(scripted, small):
    def logprobs(prompt):
        # The first letter gets a bonus, and the text "no" gets a larger one.
        return {"A": -0.2, "B": -1.5} if "A) no" in prompt else {"A": -1.0, "B": -0.5}

    scripted.logprobs = logprobs
    answer, probability = choose(small(), "s", "u", ("yes", "no"))
    assert answer == "no" and probability > 0.6


def test_broken_json_falls_back_to_the_text(scripted, small):
    scripted.default = "{answer: heron"
    assert fill(small(), "s", "u", "answer", constrained=True) == "{answer: heron"
    assert scripted.requests[-1]["format"]["required"] == ["answer"]
    assert scripted.requests[-1]["think"] is False
    scripted.default = json.dumps({"answer": " heron "})
    assert fill(small(), "s", "u", "answer", constrained=True) == "heron"


def test_openai_wire_format_and_usage(scripted, small, ledger):
    scripted.default = '{"span": "x"}'
    scripted.logprobs = lambda prompt: {"A": -0.1}
    model = small("openai")
    assert fill(model, "s", "u", "span", constrained=True) == "x"
    assert scripted.requests[-1]["response_format"]["json_schema"]["strict"] is True
    assert model.generate("s", "u", top_logprobs=3).logprobs == {"A": -0.1}
    assert len(ledger.records) == 2


def test_server_errors_are_retried_once(small, fake_clock):
    calls = []

    def unavailable(request):
        calls.append(request)
        return httpx.Response(503)

    with pytest.raises(LLMError):
        small(server=unavailable).generate("s", "u")
    assert len(calls) == 2 and fake_clock.slept == [1.0]


def test_probe_measures_a_weak_model(scripted, small):
    # Ignores passages, breaks JSON, and likes the first option.
    scripted.on(r"A\) ", "A")
    scripted.on("2 plus 3", lambda p: "9" if "<passage>" in p else "5")
    profile = probe.probe(small(), "abc")
    assert profile.json_reliability == 0 and profile.passage_use == 0
    assert profile.distraction == 1 and profile.order_bias == 1
    assert profile.context_chars == 0 and not profile.strong


def test_probe_measures_a_strong_model(scripted, small):
    scripted.on("Reply with JSON", '{"answer": "x"}')
    scripted.on(r"A\) ", "B")
    scripted.on("access word", lambda p: re.search(r"archive is (\w+)\.", p)[1])
    # The last line of the prompt is the question itself.
    for part, answer in (
        ("2 plus 3", "5"),
        ("capital of France", "Paris"),
        ("one week", "7"),
        ("clear sky", "blue"),
        ("Vexlar", "52"),
        ("Dorvane", "no"),
        ("Kestrel", "Vass"),
        ("Quillon", "Marrowind"),
    ):
        scripted.on(rf"{part}[^\n]*$", answer)
    profile = probe.probe(small(), "abc")
    assert profile.strong
    assert profile.context_chars == 8000 and profile.best_position == "first"


def test_calibration_picks_the_cut_with_the_most_right_decisions():
    examples = [(0.9, True), (0.8, True), (0.6, False), (0.55, True), (0.3, False)]
    assert probe.calibrate(examples) == 0.8
