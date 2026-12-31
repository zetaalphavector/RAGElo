import asyncio
import inspect

import pytest

from ragelo import Experiment, RubricGenerator, get_retrieval_evaluator
from ragelo.agent_rankers.elo_ranker import EloRanker
from ragelo.evaluators.answer_evaluators import BaseAnswerEvaluator
from ragelo.evaluators.retrieval_evaluators import BaseRetrievalEvaluator
from ragelo.llm_providers.base_llm_provider import BaseLLMProvider
from ragelo.types.answer_formats import RetrievalEvaluationAnswer
from ragelo.types.formats import LLMResponseType

METHODS = [
    (BaseRetrievalEvaluator, "evaluate"),
    (BaseAnswerEvaluator, "evaluate"),
    (BaseRetrievalEvaluator, "evaluate_all_evaluables"),
    (BaseRetrievalEvaluator, "evaluate_experiment"),
    (RubricGenerator, "generate"),
    (RubricGenerator, "generate_experiment"),
    (Experiment, "run_retrievers"),
    (EloRanker, "run_single_game"),
    (EloRanker, "add_agent_without_games"),
]


class Judge(BaseLLMProvider):
    """Fails the calls whose prompt contains `broken`."""

    def __init__(self, broken: str | None = None, delay: float = 0):
        self.broken = broken
        self.delay = delay
        self.started = 0
        self.running = 0
        self.most_running = 0

    async def call_async(self, input, response_schema=None) -> LLMResponseType:
        self.started += 1
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.running -= 1
        if self.broken and self.broken in input.user_message:
            raise RuntimeError("401 invalid key")
        return LLMResponseType(raw_answer="", parsed_answer=RetrievalEvaluationAnswer(reasoning="Good.", score=1))


@pytest.mark.parametrize(("owner", "name"), METHODS)
def test_the_two_forms_of_a_method_take_the_same_arguments(owner, name):
    method, async_method = getattr(owner, name), getattr(owner, f"{name}_async")
    assert inspect.signature(method) == inspect.signature(async_method)
    assert inspect.iscoroutinefunction(async_method) and not inspect.iscoroutinefunction(method)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["query", "experiment"])
async def test_async_code_gets_the_failures_and_a_warning(experiment, scope):
    query = experiment["0"]
    judge = Judge(broken=query.query)
    evaluator = get_retrieval_evaluator("reasoner", judge, n_processes=2)

    evaluate = evaluator.evaluate_all_evaluables_async if scope == "query" else evaluator.evaluate_experiment_async

    with pytest.warns(UserWarning, match="401 invalid key") as caught:
        failures = await evaluate(query if scope == "query" else experiment)

    assert caught[0].filename == __file__
    assert len(failures) == len(query.retrieved_docs) and {failure.qid for failure in failures} == {"0"}
    assert judge.most_running == 2
    evaluated = [document.qid for q in experiment for document in q.retrieved_docs.values() if document.evaluation]
    assert set(evaluated) == (set() if scope == "query" else {"1"})


@pytest.mark.asyncio
async def test_evaluate_async_raises_like_evaluate(experiment):
    query = experiment["0"]
    evaluator = get_retrieval_evaluator("reasoner", Judge(broken=query.query))

    results = await asyncio.gather(
        *(evaluator.evaluate_async(q, document) for q in experiment for document in q.retrieved_docs.values()),
        return_exceptions=True,
    )

    failed = [result for result in results if isinstance(result, ValueError)]
    assert len(failed) == len(query.retrieved_docs) < len(results)
    assert "401 invalid key" in str(failed[0])
    assert isinstance(failed[0].__cause__, RuntimeError)


@pytest.mark.asyncio
async def test_a_cancelled_run_stops_its_calls(experiment):
    judge = Judge(delay=60)
    evaluator = get_retrieval_evaluator("reasoner", judge, n_processes=2)
    run = asyncio.ensure_future(evaluator.evaluate_experiment_async(experiment))
    while judge.running < 2:
        await asyncio.sleep(0)

    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    await asyncio.sleep(0)

    assert (judge.started, judge.running) == (2, 0)
