import pytest

from ragelo import get_agent_ranker, get_answer_evaluator, get_retrieval_evaluator
from ragelo.llm_providers.base_llm_provider import BaseLLMProvider
from ragelo.types.answer_formats import (
    Criterion,
    EvidenceRecallSchema,
    PairwiseEvaluationAnswer,
    RetrievalEvaluationAnswer,
)
from ragelo.types.formats import LLMResponseType
from ragelo.types.results import RetrievalEvaluatorResult

VERDICTS = {
    "reasoner": RetrievalEvaluationAnswer(reasoning="Good.", score=1),
    "pairwise": PairwiseEvaluationAnswer(
        answer_a_analysis="Good.", answer_b_analysis="Good.", comparison_reasoning="Same.", winner="C"
    ),
}


class Judge(BaseLLMProvider):
    """Fails the calls whose prompt contains `broken`."""

    def __init__(self, verdict, broken: str | None = None, error: Exception | None = None):
        self.verdict = verdict
        self.broken = broken
        self.error = error
        self.calls = 0

    async def call_async(self, input, response_schema=None) -> LLMResponseType:
        self.calls += 1
        if self.broken is None or self.broken not in input.user_message:
            return LLMResponseType(raw_answer="", parsed_answer=self.verdict)
        if self.error:
            raise self.error
        return LLMResponseType(raw_answer="", parsed_answer=None)


def make_evaluator(name, judge):
    return (get_retrieval_evaluator if name == "reasoner" else get_answer_evaluator)(name, judge)


@pytest.mark.parametrize("error", [RuntimeError("401 invalid key"), None])
@pytest.mark.parametrize("name", VERDICTS)
def test_failures_are_returned_and_only_they_are_evaluated_again(experiment, name, error):
    broken = experiment["0"]
    judge = Judge(VERDICTS[name], broken=broken.query, error=error)
    with pytest.warns(UserWarning, match="evaluations failed") as caught:
        failures = make_evaluator(name, judge).evaluate_experiment(experiment)

    assert caught[0].filename == __file__
    assert failures and {failure.qid for failure in failures} == {broken.qid}
    items = broken.retrieved_docs if name == "reasoner" else broken.pairwise_games
    assert [item.evaluations[name] for item in items.values()] == failures
    errors = {row["qid"]: row["exception"] for row in experiment.get_results()}
    assert ("401 invalid key" if error else "ValidationError") in errors.pop("0")
    assert set(errors.values()) == {None}

    calls_for_each_item = 1 if name == "reasoner" else 2
    judge = Judge(VERDICTS[name])
    assert make_evaluator(name, judge).evaluate_experiment(experiment) == []
    assert judge.calls == len(failures) * calls_for_each_item
    assert not any(row["exception"] for row in experiment.get_results())


def test_a_failed_evaluation_only_replaces_another_failed_one(experiment):
    [query, *_] = experiment
    [document, *_] = query.retrieved_docs.values()
    first, second, success, third = (
        RetrievalEvaluatorResult(qid=query.qid, did=document.did, evaluator_name="reasoner", **fields)
        for fields in (
            {"exception": "first"},
            {"exception": "second"},
            {"answer": VERDICTS["reasoner"]},
            {"exception": "third"},
        )
    )
    stored = []
    for evaluation in (first, second, success, third):
        experiment.add_evaluation((query, document), evaluation, exist_ok=True)
        stored.append(document.evaluations["reasoner"])
    assert stored == [first, second, success, success]


def test_qrels_ignore_failed_evaluations(experiment):
    query = experiment["0"]
    with pytest.warns(UserWarning, match="401 invalid key"):
        make_evaluator("reasoner", Judge(None, "", RuntimeError("401 invalid key"))).evaluate_all_evaluables(query)
    get_retrieval_evaluator("reasoner", Judge(VERDICTS["reasoner"]), name="second").evaluate_all_evaluables(query)

    assert query.get_qrels() == dict.fromkeys(query.retrieved_docs, 1)
    assert query.get_qrels(retrieval_evaluator_name="reasoner") == {}


@pytest.mark.parametrize("name", VERDICTS)
def test_one_query_is_evaluated_like_an_experiment(experiment, name):
    query = experiment["0"]
    items = query.retrieved_docs if name == "reasoner" else query.pairwise_games
    judge = Judge(VERDICTS[name], broken=query.query, error=RuntimeError("401 invalid key"))
    with pytest.warns(UserWarning, match="401 invalid key") as caught:
        failures = make_evaluator(name, judge).evaluate_all_evaluables(query)
    assert caught[0].filename == __file__
    assert len(failures) == len(items) > 0

    assert make_evaluator(name, Judge(VERDICTS[name])).evaluate_all_evaluables(query) == []
    assert all(name in item.evaluations for item in items.values())


@pytest.mark.parametrize("name", ["rubric_pointwise", "rubric_pairwise"])
def test_a_failed_check_does_not_stop_the_other_evaluations(experiment, llm_provider_mock, name):
    async def fail_one_check(prompt, schema):
        if schema is EvidenceRecallSchema:
            if "Broken" in prompt.user_message:
                raise RuntimeError("401 invalid key")
            return LLMResponseType(raw_answer="", parsed_answer=schema(evaluations=[]))
        texts = dict.fromkeys(("reasoning", "agent_a_assessment", "agent_b_assessment", "winner_reasoning"), "")
        verdict = {**texts, "fulfillment": True, "winner": "A"}
        return LLMResponseType(
            raw_answer="", parsed_answer=schema(**{field: verdict for field in schema.model_fields})
        )

    for query, evidence in zip(experiment, ("Broken", "Paris")):
        query.rubric = [Criterion(criterion_name="cited", short_question="Is it?", evidence=[evidence])]
    llm_provider_mock.async_call_mocker.side_effect = fail_one_check
    options = {"rich_pairwise_output": False} if name == "rubric_pairwise" else {}
    evaluator = get_answer_evaluator(name, llm_provider_mock, evidence_recall=True, **options)

    with pytest.warns(UserWarning, match="401 invalid key"):
        failures = evaluator.evaluate_experiment(experiment)

    assert {failure.qid for failure in failures} == {"0"}
    query = experiment["1"]
    items = query.answers if name == "rubric_pointwise" else query.pairwise_games
    assert items and all(name in item.evaluations for item in items.values())


def test_a_ranking_without_evaluated_games_is_an_error(experiment):
    with pytest.raises(ValueError, match="no evaluated games"):
        get_agent_ranker("elo").run(experiment)
