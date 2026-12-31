import pytest

from ragelo import (
    AnswerEvaluatorFactory,
    RetrievalEvaluatorFactory,
    get_agent_ranker,
    get_answer_evaluator,
    get_llm_provider,
    get_retrieval_evaluator,
)
from ragelo.benchmarks.datasets.base import get_dataset
from ragelo.types.types import (
    AgentRankerTypes,
    AnswerEvaluatorTypes,
    BenchmarkDatasetTypes,
    LLMProviderTypes,
    RetrievalEvaluatorTypes,
)


@pytest.mark.parametrize(
    ("get_by_name", "names"),
    [
        (get_retrieval_evaluator, RetrievalEvaluatorTypes),
        (get_answer_evaluator, AnswerEvaluatorTypes),
        (get_agent_ranker, AgentRankerTypes),
        (get_llm_provider, LLMProviderTypes),
        (get_dataset, BenchmarkDatasetTypes),
    ],
)
def test_the_error_for_an_unknown_name_lists_the_valid_ones(get_by_name, names):
    with pytest.raises(ValueError, match="reasonr") as error:
        get_by_name("reasonr")

    assert all(name in str(error.value) for name in names)


@pytest.mark.parametrize("factory", [RetrievalEvaluatorFactory, AnswerEvaluatorFactory])
def test_evaluations_are_stored_under_the_name_of_their_evaluator(factory):
    for name, evaluator_class in factory.registry.items():
        assert evaluator_class.get_config_class().model_fields["evaluator_name"].default == name
