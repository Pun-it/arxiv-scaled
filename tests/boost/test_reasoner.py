import pytest

from arxiv_scaled.boost.agent import BoostAgent
from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ConfigError
from arxiv_scaled.core.models import AnswerStatus, AskRequest, ModelProfile
from arxiv_scaled.core.registry import default_registry

QUESTION = "Which corpus trained the Quillon encoder?"
PASSAGE = "The Quillon encoder was trained on the Marrowind corpus. It has six layers."


class Memory:
    def __init__(self):
        self.turns = []

    def append(self, turn):
        self.turns.append(turn)

    def history(self, session_id, limit=10):
        return self.turns[-limit:]


def ask(reasoner, question=QUESTION):
    return reasoner.solve(AskRequest(question=question))


def test_a_wrong_copy_is_rejected_and_the_answer_is_cited(reasoner, scripted, retriever, make_hit):
    retriever.fallback = [make_hit("Pelicans eat fish.", 1), make_hit(PASSAGE, 2)]
    scripted.on("Pelicans.*Copy:", "trained on the Atlantis corpus")
    scripted.on("Copy:", "Marrowind corpus")
    scripted.on("<evidence>", "Marrowind")
    answer = ask(reasoner())
    assert answer.status is AnswerStatus.ANSWERED and answer.origin == "evidence"
    assert answer.text == "Marrowind [2]."
    assert answer.citations[0].arxiv_id == "2601.00002"
    assert [step.passed for step in answer.trace if step.name == "extract"] == [False, True]
    # The rejected passage never reaches the answer prompt.
    assert not any("<evidence>" in p and "Pelicans" in p for p in scripted.prompts())


def test_a_model_that_ignores_the_evidence_gets_the_verified_span(
    reasoner, scripted, retriever, make_hit
):
    retriever.fallback = [make_hit(PASSAGE)]
    scripted.on("Copy:", "the Marrowind corpus")
    scripted.default = "Wikipedia"
    assert ask(reasoner()).text == "the Marrowind corpus [1]."


def test_memory_answer_survives_when_no_passage_is_relevant(
    reasoner, scripted, retriever, make_hit
):
    retriever.fallback = [make_hit("Pelicans eat fish.")]
    scripted.on("Copy:", "NONE")
    scripted.on("own knowledge", "Paris")
    answer = ask(reasoner(), "What is the capital of France?")
    assert answer.origin == "model_memory" and not answer.citations
    assert answer.text.startswith("From model memory")


def test_memory_answer_wins_when_the_passages_support_it_better(
    reasoner, scripted, retriever, make_hit
):
    retriever.fallback = [make_hit(PASSAGE)]
    scripted.on("Copy:", "It has six layers")
    scripted.on("own knowledge", "Marrowind")
    scripted.on("<evidence>", "Atlantis")
    answer = ask(reasoner())
    assert answer.origin == "model_memory" and answer.citations
    assert "Marrowind" in answer.text


def test_unsupported_answers_abstain_and_the_gate_can_be_switched_off(
    reasoner, scripted, retriever, make_hit
):
    question = "Who funded the work on pelicans?"
    retriever.fallback = [make_hit(PASSAGE)]
    scripted.on("Copy:", "six layers")
    scripted.on("own knowledge", "Atlantis")
    scripted.on("<evidence>", "Atlantis")
    assert ask(reasoner(), question).status is AnswerStatus.ABSTAINED
    scripted.requests.clear()
    ask(reasoner(gate=False), question)
    assert not any("own knowledge" in p for p in scripted.prompts())


def test_multi_hop_puts_the_first_answer_into_the_second_step(
    reasoner, scripted, retriever, make_hit
):
    retriever.hits = {
        "introduced": [make_hit("RoFormer introduced rotary embeddings.", 1)],
        "RoFormer": [make_hit("RoFormer uses the Cluecorpus dataset.", 2)],
    }
    scripted.on(r"introduced rotary.*Copy:", "RoFormer")
    scripted.on(r"Copy:", "Cluecorpus")
    scripted.on(r"<evidence>.*Which model", "RoFormer")
    scripted.on(r"<evidence>", "Cluecorpus")
    built = reasoner(learn=True)
    answer = ask(built, "What dataset does the model that introduced rotary embeddings use?")
    assert retriever.queries[1] == "What dataset does RoFormer use?"
    assert answer.text == "Cluecorpus [2]."
    learned = [p for p in built.procedures() if p.source == "checked"]
    assert "{1}" in learned[0].steps and "Cluecorpus" not in learned[0].steps


def test_a_multi_hop_plan_without_passages_still_uses_the_gate(reasoner, scripted):
    scripted.on("own knowledge", "ImageNet")
    answer = ask(reasoner(), "What dataset does the model that introduced residual links use?")
    assert answer.origin == "model_memory" and "ImageNet" in answer.text


def test_compare_is_assembled_by_the_program(reasoner, scripted, retriever, make_hit):
    retriever.hits = {
        "Alpha": [make_hit("Alpha uses dense layers.", 1)],
        "Beta": [make_hit("Beta uses sparse layers.", 2)],
    }
    scripted.on(r"Alpha uses.*Copy:", "dense layers")
    scripted.on(r"Beta uses.*Copy:", "sparse layers")
    scripted.on(r"<evidence>.*about Alpha", "dense layers")
    scripted.on(r"<evidence>.*about Beta", "sparse layers")
    answer = ask(reasoner(), "Compare Alpha and Beta")
    assert answer.text == "Alpha: dense layers [1]. Beta: sparse layers [2]."


def test_a_method_is_used_only_after_a_yes_and_is_never_cited(
    reasoner, scripted, retriever, make_hit
):
    retriever.fallback = [make_hit(PASSAGE)]
    built = reasoner()
    built.add_procedure("Quillon corpus", "The question asks which corpus trained.", "SECRETSTEP")
    scripted.on("Copy:", "Marrowind corpus")
    scripted.on(r"SECRET|which corpus trained\..*A\) yes", "A")
    scripted.on(r"which corpus trained\..*A\) no", "B")
    scripted.on("Does the method fit", "?")
    scripted.on("<evidence>", "Marrowind")
    answer = ask(built)
    assert any("Method: SECRETSTEP" in p for p in scripted.prompts())
    assert all("SECRETSTEP" not in c.quote for c in answer.citations)
    scripted.requests.clear()
    ask(reasoner(procedures=False))
    assert not any("SECRETSTEP" in p for p in scripted.prompts())


def test_low_support_goes_to_the_larger_model_and_is_counted(
    reasoner, scripted, small, retriever, make_hit
):
    retriever.fallback = [make_hit(PASSAGE)]
    big = type(scripted)("Marrowind")
    built = reasoner(larger=small(name="big", server=big), isolation=False)
    scripted.default = "Atlantis"
    assert ask(built).text == "Marrowind [1]."
    assert len(big.requests) == 1
    summary = built.escalations()
    assert (summary.questions, summary.escalations, summary.accepted) == (1, 1, 1)


def test_a_strong_model_gets_one_plain_call(reasoner, scripted, retriever, make_hit):
    strong = ModelProfile(
        model="weak",
        json_reliability=1,
        passage_use=1,
        distraction=0,
        order_bias=0,
        context_chars=16000,
    )
    retriever.fallback = [make_hit(PASSAGE)]
    scripted.default = "The Quillon encoder was trained on the Marrowind corpus [1]."
    assert ask(reasoner(strong)).citations
    assert len(scripted.requests) == 1


def test_the_plain_path_keeps_an_answer_that_the_model_knows(
    reasoner, scripted, retriever, make_hit
):
    strong = ModelProfile(
        model="weak",
        json_reliability=1,
        passage_use=1,
        distraction=0,
        order_bias=0,
        context_chars=16000,
    )
    retriever.fallback = [make_hit("Pelicans eat fish.")]
    scripted.on("own knowledge", "Paris")
    answer = ask(reasoner(strong), "What is the capital of France?")
    assert answer.origin == "model_memory" and "Paris" in answer.text


def test_the_profile_is_measured_once_for_each_digest(reasoner, scripted):
    built = reasoner(None)
    built.probe()
    calls = len(scripted.requests)
    assert built.probe().digest == "abc" and len(scripted.requests) == calls
    assert built.calibrate([(0.9, True), (0.4, False)]) == 0.9
    assert built.probe(refresh=True).threshold == 0.9


def test_stream_reports_steps_and_the_answer(reasoner, scripted, retriever, make_hit, fake_clock):
    retriever.fallback = [make_hit(PASSAGE)]
    scripted.on("Copy:", "Marrowind corpus")
    scripted.on("<evidence>", "Marrowind")
    agent = BoostAgent(reasoner(), Memory(), fake_clock, 4, lambda: None)
    events = list(agent.stream(AskRequest(question=QUESTION, session_id="s")))
    assert [e.kind for e in events][-2:] == ["token", "answer"]
    assert any(e.text.startswith("extract:") for e in events)


def test_settings_select_the_boost_agent(settings, fake_embedder):
    boost = settings.boost.model_copy(update={"model": "weak"})
    agent = settings.agent.model_copy(update={"backend": "boost"})
    chosen = settings.model_copy(update={"boost": boost, "agent": agent})
    container = Container(chosen, default_registry(), overrides={"embedder": fake_embedder})
    try:
        assert isinstance(container.agent(), BoostAgent)
    finally:
        container.close()


def test_a_missing_model_names_the_variable(settings, fake_embedder):
    container = Container(settings, default_registry(), overrides={"embedder": fake_embedder})
    try:
        with pytest.raises(ConfigError, match="ARXIV_SCALED_BOOST__MODEL"):
            container.reasoner()
    finally:
        container.close()
