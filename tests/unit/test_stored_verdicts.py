import re
from typing import get_origin

import pytest
from pydantic import BaseModel, ValidationError

from ragelo import Experiment, get_agent_ranker, get_answer_evaluator, get_retrieval_evaluator
from ragelo.evaluators.base_evaluator import BaseEvaluator
from ragelo.llm_providers.base_llm_provider import BaseLLMProvider
from ragelo.types.answer_formats import (
    AnswerEvaluationAnswer,
    Criterion,
    EvaluationAnswer,
    PairwiseEvaluationAnswer,
    RetrievalEvaluationAnswer,
)
from ragelo.types.configurations import OllamaConfiguration
from ragelo.types.evaluables import AgentAnswer
from ragelo.types.formats import LLMResponseType
from ragelo.types.query import Query

RUBRIC_EVALUATORS = ["rubric_coverage", "rubric_pointwise", "rubric_pairwise"]


class Judge(BaseLLMProvider):
    """Writes `verdict` in every text field of its answers."""

    def __init__(self, verdict: str | None):
        self.verdict = verdict
        self.calls = 0
        self.prompts: list[str] = []

    async def call_async(self, input, response_schema=None) -> LLMResponseType:
        self.calls += 1
        self.prompts.append(input.user_message)
        return LLMResponseType(raw_answer="", parsed_answer=self._fill(response_schema) if self.verdict else None)

    def _fill(self, schema: type[BaseModel]) -> BaseModel:
        values = {str: self.verdict, bool: True, int: 1, float: 1.0}
        fields = {name: field.annotation for name, field in schema.model_fields.items() if field.is_required()}
        filled = {
            name: [] if get_origin(kind) is list else values[kind] if kind in values else self._fill(kind)
            for name, kind in fields.items()
            if name != "winner"
        }
        return schema(**filled, **({"winner": "A"} if "winner" in fields else {}))


@pytest.fixture
def experiment_config(base_experiment_config, tmp_path):
    return {**base_experiment_config, "save_on_disk": True, "save_path": str(tmp_path / "e.json")}


def make_evaluator(name: str, judge: Judge, force: bool = False, **config) -> BaseEvaluator:
    get_evaluator = get_retrieval_evaluator if name in ("rubric_coverage", "reasoner") else get_answer_evaluator
    return get_evaluator(name, judge, force=force, **config)


def items(query: Query) -> list:
    return [*query.retrieved_docs.values(), *query.answers.values(), *query.pairwise_games.values()]


def verdicts(experiment: Experiment, qid: str) -> list[str]:
    return [e.answer.model_dump_json() for item in items(experiment[qid]) for e in item.evaluations.values()]


@pytest.mark.parametrize("scope", ["item", "query", "experiment"])
@pytest.mark.parametrize("name", RUBRIC_EVALUATORS)
def test_a_forced_verdict_survives_a_reload(experiment_config, name, scope):
    experiment = Experiment(**experiment_config)
    for query in experiment:
        query.rubric = [Criterion(criterion_name="accurate", short_question="Is it accurate?")]
    make_evaluator(name, Judge("first")).evaluate_experiment(experiment)
    query = experiment["0"]

    judge = Judge("second")
    evaluator = make_evaluator(name, judge, force=True)
    if scope == "experiment":
        evaluator.evaluate_experiment(experiment)
    elif scope == "query":
        evaluator.evaluate_all_evaluables(query)
        experiment.save()
    else:
        make_evaluator(name, Judge("not saved yet"), force=True).evaluate_all_evaluables(query)
        for item in (item for item in items(query) if item.evaluations):
            answers = (
                {"answer_a": item.agent_a_answer, "answer_b": item.agent_b_answer} if name == "rubric_pairwise" else {}
            )
            result = evaluator.evaluate(query, **answers) if answers else evaluator.evaluate(query, item)
            experiment.add_evaluation((query, item), result, force=True)
        experiment.save()

    in_memory = verdicts(experiment, "0")
    assert in_memory and all("second" in verdict for verdict in in_memory)
    assert verdicts(Experiment(**experiment_config), "0") == in_memory
    results = experiment.evaluations_cache_path.read_text()
    judge.calls = 0
    make_evaluator(name, judge).evaluate_all_evaluables(query)
    experiment.save()
    assert judge.calls == 0
    assert experiment.evaluations_cache_path.read_text() == results


@pytest.mark.parametrize("change", ["new", "copied", "edited", "only the game is old"])
@pytest.mark.parametrize("name", ["rubric_pointwise", "pairwise"])
def test_a_replaced_answer_is_evaluated_again(experiment_config, name, change):
    experiment = Experiment(**experiment_config)
    for query in experiment:
        query.rubric = [Criterion(criterion_name="accurate", short_question="Is it accurate?")]
    make_evaluator(name, Judge("first")).evaluate_experiment(experiment)
    stored = experiment["0"].answers["agent1"]
    old_text = stored.text
    judge = Judge("second")
    evaluator = make_evaluator(name, judge)

    assert experiment.add_agent_answer(old_text, "agent1", "0", force=True)
    evaluator.evaluate_experiment(experiment)
    assert judge.calls == 0

    answer = AgentAnswer(qid="0", agent="agent1", text="A new answer.")
    if change == "copied":
        answer = stored.model_copy(update={"text": "A new answer."})
    elif change == "edited":
        stored.text = "A new answer."
        answer = stored
    elif change == "only the game is old":
        experiment["0"].answers["agent1"] = answer.model_copy()
    evaluations = dict(answer.evaluations)
    assert experiment.add_agent_answer(answer, force=True)
    assert answer.evaluations == evaluations
    evaluator.evaluate_experiment(experiment)
    assert judge.prompts and all("A new answer." in prompt and old_text not in prompt for prompt in judge.prompts)
    assert verdicts(Experiment(**experiment_config), "0") == verdicts(experiment, "0")


@pytest.mark.parametrize("name", RUBRIC_EVALUATORS)
def test_only_verdicts_made_under_the_current_rubric_are_reused(experiment_config, name):
    experiment = Experiment(**experiment_config)
    for query in experiment:
        query.rubric = [Criterion(criterion_name="accurate", short_question="Is it accurate?")]
    judge = Judge("first")
    evaluator = make_evaluator(name, judge)
    evaluator.evaluate_experiment(experiment)
    calls_per_query = judge.calls // len(experiment)

    judge.verdict, judge.calls = "second", 0
    experiment["0"].rubric[0].short_question = "Is it correct?"
    evaluator.evaluate_experiment(experiment)

    assert judge.calls == calls_per_query
    assert all("second" in verdict for verdict in verdicts(experiment, "0"))
    assert all("first" in verdict for verdict in verdicts(experiment, "1"))
    reopened = Experiment(**experiment_config)
    assert verdicts(reopened, "0") == verdicts(experiment, "0")
    judge.calls = 0
    evaluator.evaluate_experiment(reopened)
    assert judge.calls == 0


def test_a_verdict_without_a_fingerprint_is_reused_until_a_newer_one_exists(experiment_config):
    experiment = Experiment(**experiment_config)
    for query in experiment:
        query.rubric = [Criterion(criterion_name="accurate", short_question="Is it accurate?")]
    judge = Judge("old")
    make_evaluator("rubric_pointwise", judge).evaluate_experiment(experiment)
    results = experiment.evaluations_cache_path
    results.write_text(re.sub(r'"fingerprint":"\w+"', '"fingerprint":null', results.read_text()))

    judge.calls = 0
    experiment = Experiment(**experiment_config)
    make_evaluator("rubric_pointwise", judge).evaluate_experiment(experiment)
    assert judge.calls == 0

    make_evaluator("rubric_pointwise", judge, force=True).evaluate_experiment(experiment)
    experiment["0"].rubric[0].short_question = "Is it correct?"
    experiment.save()
    judge.calls = 0
    make_evaluator("rubric_pointwise", judge).evaluate_experiment(Experiment(**experiment_config))
    assert judge.calls == len(experiment["0"].answers)


@pytest.mark.parametrize("name", ["reasoner", "pairwise", "rubric_pointwise"])
def test_a_failed_judgment_never_replaces_a_verdict(experiment_config, name):
    experiment = Experiment(**experiment_config)
    for query in experiment:
        query.rubric = [Criterion(criterion_name="accurate", short_question="Is it accurate?")]
    query = experiment["0"]
    game = query.add_pairwise_game("agent1", "agent2")
    evaluables = {"reasoner": query.retrieved_docs["0"], "pairwise": game, "rubric_pointwise": query.answers["agent1"]}
    pair = (query, evaluables[name])
    failing_evaluator = make_evaluator(name, Judge(None), force=True)
    with pytest.warns(UserWarning, match="evaluations failed"):
        failure = failing_evaluator.evaluate_all_evaluables(query)[0]

    experiment.add_evaluation(pair, failure)
    make_evaluator(name, Judge("good")).evaluate_experiment(experiment)
    good = verdicts(experiment, "0")
    query.rubric = [Criterion(criterion_name="accurate", short_question="Is it correct?")]
    experiment.save()
    experiment.add_evaluation(pair, failure, force=True)

    assert good and all("good" in verdict for verdict in good)
    assert verdicts(experiment, "0") == good
    assert verdicts(Experiment(**experiment_config), "0") == good


@pytest.mark.parametrize(
    ("name", "config"), [*((name, {}) for name in RUBRIC_EVALUATORS), ("rubric_coverage", {"graduated_scoring": True})]
)
def test_a_rubric_edit_does_not_change_the_stored_verdicts(experiment, name, config):
    for query in experiment:
        query.rubric = [Criterion(criterion_name="accurate", short_question="Is it accurate?")]
    make_evaluator(name, Judge("first"), **config).evaluate_experiment(experiment)
    before = verdicts(experiment, "0")

    experiment["0"].rubric[0].short_question = "Is it complete?"
    experiment["0"].rubric[0].evidence.append("a document")

    assert before
    assert verdicts(experiment, "0") == before


CHANGES = {
    "guidelines": {"guidelines": "Be strict."},
    "system prompt": {"system_prompt": "Another system prompt."},
    "expert": {"expert_in": "Geography"},
    "built-in criterion": {"citation_quality": True},
    "weight of a built-in criterion": {"citation_quality": True, "citation_quality_weight": 2.0},
}


@pytest.mark.parametrize(
    ("name", "changes"),
    [
        ("reasoner", ["guidelines", "system prompt"]),
        ("pairwise", ["guidelines", "system prompt"]),
        ("rubric_coverage", ["guidelines", "expert"]),
        ("rubric_pointwise", ["expert", "built-in criterion", "weight of a built-in criterion"]),
    ],
)
def test_other_options_lead_to_a_new_verdict(experiment_config, name, changes):
    experiment = Experiment(**experiment_config)
    for query in experiment:
        query.rubric = [Criterion(criterion_name="accurate", short_question="Is it accurate?")]
    make_evaluator(name, Judge("first")).evaluate_experiment(experiment)

    for change in changes:
        judge = Judge(change)
        assert make_evaluator(name, judge, **CHANGES[change]).evaluate_experiment(experiment) == []
        assert all(change in verdict for verdict in verdicts(experiment, "0"))
        reopened = Experiment(**experiment_config)
        assert verdicts(reopened, "0") == verdicts(experiment, "0")
        judge.calls = 0
        make_evaluator(name, judge, n_threads=4, **CHANGES[change]).evaluate_experiment(reopened)
        assert judge.calls == 0


@pytest.mark.parametrize("name", ["reasoner", "pairwise"])
def test_another_model_leads_to_a_new_verdict(experiment, name):
    judge = Judge("first")
    judge.config = OllamaConfiguration(model="small")
    make_evaluator(name, judge).evaluate_experiment(experiment)
    judge = Judge("second")
    judge.config = OllamaConfiguration(model="large")
    make_evaluator(name, judge).evaluate_experiment(experiment)
    assert all("second" in verdict for verdict in verdicts(experiment, "0"))


def replace_answer(experiment: Experiment) -> None:
    experiment.add_agent_answer("A new answer.", "agent1", "0", force=True)


def replace_answer_in_query(experiment: Experiment) -> None:
    experiment["0"].add_agent_answer(AgentAnswer(qid="0", agent="agent1", text="A new answer."), force=True)
    experiment.save()


def replace_document(experiment: Experiment) -> None:
    experiment.add_retrieved_doc("A new text.", "0", "0", force=True)


def replace_query(experiment: Experiment) -> None:
    replacement = Query(qid="0", query="A new question?")
    for answer in experiment["0"].answers.values():
        replacement.add_agent_answer(AgentAnswer(qid="0", agent=answer.agent, text="A new answer."))
    experiment.add_query(replacement, force=True)


@pytest.mark.parametrize("replace", [replace_answer, replace_answer_in_query, replace_document, replace_query])
def test_the_evaluations_of_a_replaced_item_are_gone_after_a_reload(experiment_config, replace):
    experiment = Experiment(**experiment_config)
    for verdict in ("first", "second"):
        for name in ("reasoner", "custom_prompt", "pairwise"):
            make_evaluator(name, Judge(verdict), force=True).evaluate_experiment(experiment)
    n_evaluations = len(experiment.get_results())

    replace(experiment)
    reopened = Experiment(**experiment_config)

    assert reopened.get_results() == experiment.get_results()
    assert 0 < len(reopened.get_results()) < n_evaluations
    for name in ("reasoner", "custom_prompt", "pairwise"):
        make_evaluator(name, Judge("third")).evaluate_experiment(reopened)
    assert Experiment(**experiment_config).get_results() == reopened.get_results()


@pytest.mark.parametrize("save_on_disk", [True, False])
def test_a_tournament_is_removed_with_the_answers_that_it_ranked(experiment_config, save_on_disk):
    experiment = Experiment(**{**experiment_config, "save_on_disk": save_on_disk})
    evaluator, ranker = make_evaluator("pairwise", Judge("first")), get_agent_ranker("elo")
    evaluator.evaluate_experiment(experiment)
    ranker.run(experiment)

    replace_document(experiment)
    assert len(experiment.elo_tournaments) == 1
    replace_answer(experiment)
    assert experiment.elo_tournaments == []
    if save_on_disk:
        assert Experiment(**experiment_config).elo_tournaments == []

    ranker.run(experiment)
    answer = AgentAnswer(qid="0", agent="agent1", text="Another answer.")
    experiment["0"].add_agent_answer(answer, force=True)
    evaluator.evaluate_all_evaluables(experiment["0"])
    latest = ranker.run(experiment)
    experiment.save()
    assert experiment.elo_tournaments == [latest]
    if save_on_disk:
        assert Experiment(**experiment_config).elo_tournaments == [latest]


def test_a_new_evaluation_survives_the_save_after_a_replacement(experiment_config):
    experiment = Experiment(**experiment_config)
    make_evaluator("custom_prompt", Judge("first")).evaluate_experiment(experiment)
    query = experiment["0"]
    make_evaluator("custom_prompt", Judge("not saved yet"), force=True).evaluate_all_evaluables(query)
    query.add_agent_answer(AgentAnswer(qid="0", agent="agent1", text="A new answer."), force=True)
    make_evaluator("custom_prompt", Judge("second")).evaluate_all_evaluables(query)
    experiment.save()

    reopened = Experiment(**experiment_config)
    assert "second" in reopened["0"].answers["agent1"].evaluations["custom_prompt"].answer.model_dump_json()
    assert verdicts(reopened, "0") == verdicts(experiment, "0")


@pytest.mark.parametrize("name", ["rubric_pointwise", "pairwise"])
def test_an_answer_replaced_before_a_reload_is_evaluated_again(experiment_config, name):
    experiment = Experiment(**experiment_config)
    for query in experiment:
        query.rubric = [Criterion(criterion_name="accurate", short_question="Is it accurate?")]
    make_evaluator(name, Judge("first")).evaluate_experiment(experiment)
    experiment.add_agent_answer("A new answer.", "agent1", "0", force=True)

    reopened = Experiment(**experiment_config)
    judge = Judge("second")
    make_evaluator(name, judge).evaluate_experiment(reopened)
    assert judge.prompts and all("A new answer." in prompt for prompt in judge.prompts)
    assert any("second" in verdict for verdict in verdicts(reopened, "0"))


class Tone(EvaluationAnswer):
    tone: str
    polite: bool


class DocumentTone(RetrievalEvaluationAnswer):
    tone: str
    score: int


class AnswerTone(AnswerEvaluationAnswer):
    tone: str


class GameTone(PairwiseEvaluationAnswer):
    tone: str


DOCUMENT_PROMPT = "{{ query.query }} {{ document.text }}"
ANSWER_PROMPT = "{{ query.query }} {{ answer.text }}"
GAME_PROMPT = "{{ query.query }} {{ game.agent_a_answer.text }} {{ game.agent_b_answer.text }}"


@pytest.mark.parametrize(
    ("get_evaluator", "name", "prompt", "answer_format", "loaded_format"),
    [
        (get_retrieval_evaluator, "custom_prompt", DOCUMENT_PROMPT, Tone, EvaluationAnswer),
        (get_retrieval_evaluator, "custom_prompt", DOCUMENT_PROMPT, DocumentTone, RetrievalEvaluationAnswer),
        (get_answer_evaluator, "custom_prompt", ANSWER_PROMPT, Tone, EvaluationAnswer),
        (get_answer_evaluator, "custom_prompt", ANSWER_PROMPT, AnswerTone, AnswerEvaluationAnswer),
        (get_answer_evaluator, "custom_pairwise", GAME_PROMPT, GameTone, PairwiseEvaluationAnswer),
    ],
)
def test_a_custom_format_keeps_its_fields_after_a_reload(
    experiment_config, get_evaluator, name, prompt, answer_format, loaded_format
):
    experiment = Experiment(**experiment_config)
    evaluator = get_evaluator(name, Judge("warm"), user_prompt=prompt, result_type=answer_format)
    assert evaluator.evaluate_experiment(experiment) == []

    reopened = Experiment(**experiment_config)

    assert verdicts(experiment, "0")
    assert verdicts(reopened, "0") == verdicts(experiment, "0")
    answers = [e.answer for item in items(reopened["0"]) for e in item.evaluations.values()]
    assert all(isinstance(answer, loaded_format) and answer.tone == "warm" for answer in answers)
    assert reopened["0"].get_qrels() == experiment["0"].get_qrels()
    judge = Judge("cold")
    get_evaluator(name, judge, user_prompt=prompt, result_type=answer_format).evaluate_experiment(reopened)
    assert judge.calls == 0


def test_a_custom_format_for_games_needs_a_winner():
    with pytest.raises(ValidationError, match="PairwiseEvaluationAnswer"):
        get_answer_evaluator("custom_pairwise", Judge("warm"), user_prompt=GAME_PROMPT, result_type=Tone)
