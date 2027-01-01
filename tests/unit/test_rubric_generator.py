from unittest.mock import AsyncMock

import pytest

from ragelo import get_answer_evaluator, get_retrieval_evaluator
from ragelo.generators import RubricGenerator, get_rubric_generator
from ragelo.types.answer_formats import Criterion, RubricSchema
from ragelo.types.configurations import RubricGeneratorConfig
from ragelo.types.evaluables import ChatMessage
from ragelo.types.formats import LLMResponseType
from ragelo.types.query import Query
from ragelo.utils import call_async_fn


def _criteria() -> list[Criterion]:
    return [
        Criterion(criterion_name="capital", short_question="Does it name the capital?"),
        Criterion(criterion_name="since_when", short_question="Does it say since when?", weight=2.0),
    ]


def _responds_with_criteria(llm_provider_mock) -> None:
    llm_provider_mock.async_call_mocker = AsyncMock(
        side_effect=[LLMResponseType(raw_answer="rubric", parsed_answer=RubricSchema(criteria=_criteria()))]
    )


class TestRubricGenerator:
    def test_generates_from_the_retrieved_documents(self, llm_provider_mock, experiment):
        _responds_with_criteria(llm_provider_mock)
        generator = RubricGenerator(RubricGeneratorConfig(expert_in="geography"), llm_provider_mock)

        query = experiment["0"]
        rubric = generator.generate(query)

        assert [c.criterion_name for c in rubric] == ["capital", "since_when"]
        prompt = llm_provider_mock.async_call_mocker.call_args_list[0][0][0]
        assert "geography" in prompt.system_prompt
        for did, document in query.retrieved_docs.items():
            assert f"[[{did}]]" in prompt.user_message
            assert document.text in prompt.user_message

    def test_evidence_is_requested_only_when_configured(self, llm_provider_mock, experiment):
        _responds_with_criteria(llm_provider_mock)
        query = experiment["0"]
        RubricGenerator(RubricGeneratorConfig(expert_in="geography"), llm_provider_mock).generate(query)
        prompt, schema = llm_provider_mock.async_call_mocker.call_args_list[0][0]
        assert "evidence list" in prompt.system_prompt
        assert "report" not in prompt.system_prompt
        assert "evidence" in schema.model_json_schema()["$defs"]["Criterion"]["properties"]

        _responds_with_criteria(llm_provider_mock)
        rubric = RubricGenerator(
            RubricGeneratorConfig(expert_in="geography", with_evidence=False), llm_provider_mock
        ).generate(query)
        prompt, schema = llm_provider_mock.async_call_mocker.call_args_list[0][0]
        assert "evidence" not in prompt.system_prompt
        assert issubclass(schema, RubricSchema)
        assert "evidence" not in schema.model_json_schema()["$defs"]["Criterion"]["properties"]
        assert all(type(criterion) is Criterion for criterion in rubric)

    def test_documents_source_shows_only_the_best_scored_documents(self, llm_provider_mock, experiment):
        _responds_with_criteria(llm_provider_mock)
        generator = RubricGenerator(RubricGeneratorConfig(expert_in="geography", documents_limit=1), llm_provider_mock)
        query = experiment["0"]
        query.retrieved_docs["0"].retrieved_by = {"agent1": 1.0}
        query.retrieved_docs["1"].retrieved_by = {"agent1": 2.0}

        generator.generate(query)

        prompt = llm_provider_mock.async_call_mocker.call_args_list[0][0][0]
        assert "[[1]]" in prompt.user_message
        assert "[[0]]" not in prompt.user_message

    def test_generates_from_the_reference_answer_without_showing_the_documents(self, llm_provider_mock, experiment):
        _responds_with_criteria(llm_provider_mock)
        generator = RubricGenerator(
            RubricGeneratorConfig(expert_in="geography", source="reference_answer"), llm_provider_mock
        )
        query = experiment["0"]
        query.reference_answer = "Brasilia, since 1960."

        rubric = generator.generate(query)

        assert [c.criterion_name for c in rubric] == ["capital", "since_when"]
        prompt = llm_provider_mock.async_call_mocker.call_args_list[0][0][0]
        assert "Brasilia, since 1960." in prompt.user_message
        for document in query.retrieved_docs.values():
            assert document.text not in prompt.user_message

    def test_conversation_context_reaches_the_documents_prompt(self, llm_provider_mock, experiment):
        _responds_with_criteria(llm_provider_mock)
        generator = RubricGenerator(RubricGeneratorConfig(expert_in="geography"), llm_provider_mock)

        generator.generate(experiment["0"], [ChatMessage(sender="User", content="Shared context")])

        prompt = llm_provider_mock.async_call_mocker.call_args_list[0][0][0]
        assert "[Conversation Context]" in prompt.user_message
        assert "User: Shared context" in prompt.user_message

    @pytest.mark.parametrize(
        "source,query_kwargs,missing",
        [
            ("reference_answer", {}, "reference_answer"),
            ("documents", {}, "retrieved documents"),
        ],
    )
    def test_raises_when_the_source_it_derives_from_is_missing(self, llm_provider_mock, source, query_kwargs, missing):
        generator = RubricGenerator(RubricGeneratorConfig(expert_in="geography", source=source), llm_provider_mock)
        with pytest.raises(ValueError, match=missing):
            generator.generate(Query(qid="0", query="What is the capital of Brazil?", **query_kwargs))

    def test_generate_experiment_skips_queries_that_already_have_a_rubric(self, llm_provider_mock, experiment):
        llm_provider_mock.async_call_mocker = AsyncMock(
            side_effect=lambda *args, **kwargs: LLMResponseType(
                raw_answer="rubric", parsed_answer=RubricSchema(criteria=_criteria())
            )
        )
        experiment["0"].rubric = [Criterion(criterion_name="kept", short_question="Untouched?")]
        generator = RubricGenerator(RubricGeneratorConfig(expert_in="geography"), llm_provider_mock)

        generator.generate_experiment(experiment, should_save=False)

        assert [c.criterion_name for c in experiment["0"].rubric] == ["kept"]
        assert [c.criterion_name for c in experiment["1"].rubric] == ["capital", "since_when"]
        assert llm_provider_mock.async_call_mocker.call_count == 1

    def test_a_rubric_without_criteria_does_not_replace_the_old_one(self, llm_provider_mock, experiment):
        for query in experiment:
            query.rubric = _criteria()
        llm_provider_mock.async_call_mocker = AsyncMock(
            side_effect=lambda *_: LLMResponseType(raw_answer="", parsed_answer=RubricSchema(criteria=[]))
        )

        with pytest.raises(RuntimeError, match="without criteria.*keep the rubric that they had: 0, 1"):
            get_rubric_generator(llm_provider_mock).generate_experiment(experiment, force=True)
        assert all(query.rubric == _criteria() for query in experiment)

    def test_get_rubric_generator_builds_a_config_from_kwargs(self, llm_provider_mock):
        generator = get_rubric_generator(llm_provider_mock, expert_in="geography", n_criteria=9)
        assert generator.config.expert_in == "geography"
        assert generator.config.n_criteria == 9


RUBRIC = [Criterion(criterion_name="is_correct", short_question="Is it correct?")]


@pytest.mark.parametrize(
    "name, get_evaluator", [("rubric_pointwise", get_answer_evaluator), ("rubric_coverage", get_retrieval_evaluator)]
)
class TestSuppliedRubrics:
    def test_a_wrong_query_id_raises_an_error_before_any_call(
        self, experiment, llm_provider_mock, name, get_evaluator
    ):
        evaluator = get_evaluator(name, llm_provider_mock, rubrics={"0": RUBRIC, "wrong_id": RUBRIC})
        with pytest.raises(ValueError, match="wrong_id"):
            evaluator.evaluate_experiment(experiment)
        llm_provider_mock.async_call_mocker.assert_not_called()

    def test_the_option_replaces_the_rubric_of_the_query(self, experiment, llm_provider_mock, name, get_evaluator):
        for query in experiment:
            query.rubric = [Criterion(criterion_name="old", short_question="Is it old?")]
        evaluator = get_evaluator(name, llm_provider_mock, rubrics={"0": RUBRIC})
        call_async_fn(evaluator._prepare_experiment, experiment)
        assert experiment["0"].rubric == RUBRIC
        assert experiment["1"].rubric[0].criterion_name == "old"

    def test_rubrics_for_more_queries_than_the_experiment_has_are_accepted(
        self, experiment, llm_provider_mock, caplog, name, get_evaluator
    ):
        rubrics = {qid: RUBRIC for qid in [*experiment.keys(), "other_experiment"]}
        evaluator = get_evaluator(name, llm_provider_mock, rubrics=rubrics)
        call_async_fn(evaluator._prepare_experiment, experiment)
        assert all(query.rubric == RUBRIC for query in experiment)
        assert "not in the experiment: other_experiment" in caplog.text


class TestRubricFingerprint:
    def test_fingerprint_tracks_the_criteria_and_ignores_their_order(self):
        query = Query(qid="0", query="q", rubric=_criteria())
        fingerprint = query.rubric_fingerprint

        query.rubric = list(reversed(query.rubric))
        assert query.rubric_fingerprint == fingerprint

        query.rubric[0].short_question = "Does it say since when, exactly?"
        assert query.rubric_fingerprint != fingerprint

    def test_an_integer_weight_keeps_the_fingerprint_after_a_reload(self):
        query = Query(qid="0", query="q", rubric=_criteria())
        query.rubric[0].weight = 2

        assert Query.model_validate_json(query.model_dump_json()).rubric_fingerprint == query.rubric_fingerprint

    def test_a_query_without_a_rubric_has_no_fingerprint(self):
        assert Query(qid="0", query="q").rubric_fingerprint is None
