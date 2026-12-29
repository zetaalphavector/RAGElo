import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from ragelo import Experiment, get_retrieval_evaluator
from ragelo.evaluators.retrieval_evaluators import (
    BaseRetrievalEvaluator,
    CustomPromptEvaluator,
    DomainExpertEvaluator,
    FewShotEvaluator,
    RDNAMEvaluator,
    ReasonerEvaluator,
    RubricCoverageEvaluator,
)
from ragelo.types import Document, Query
from ragelo.types.answer_formats import (
    Criterion,
    EvaluationAnswer,
    RDNAMEvaluationAnswer,
    RetrievalEvaluationAnswer,
    RubricCoverageAnswerFormat,
    RubricSchema,
)
from ragelo.types.configurations import ReasonerEvaluatorConfig, RubricCoverageEvaluatorConfig
from ragelo.types.formats import LLMInputPrompt, LLMResponseType
from ragelo.types.results import RetrievalEvaluatorResult
from ragelo.utils import call_async_fn, string_to_template


def _schema_flags(schema) -> list[str]:
    return [name for name in schema.model_fields if name != "reasoning"]


class RetrievalEvaluator(BaseRetrievalEvaluator):
    def _build_message(self, query: Query, document: Document) -> LLMInputPrompt:
        return LLMInputPrompt(user_message=f"Query: {query.query}\nDocument: {document.text}")


class TestRetrievalEvaluator:
    def test_evaluate_single_answer(self, llm_provider_mock_retrieval, experiment, base_retrieval_eval_config):
        evaluator = RetrievalEvaluator.from_config(
            config=base_retrieval_eval_config, llm_provider=llm_provider_mock_retrieval
        )
        query = experiment["0"]
        doc = query.retrieved_docs["0"]
        result = evaluator.evaluate(query, doc)
        assert isinstance(result.answer, RetrievalEvaluationAnswer)
        assert result.answer.score == 2
        assert result.answer.reasoning == "The document is very relevant"

        expected_prompt = f"Query: {query.query}\nDocument: {doc.text}"
        call_args = llm_provider_mock_retrieval.async_call_mocker.call_args_list
        assert call_args[0][0][0].user_message == expected_prompt

    def test_evaluate_experiment(
        self,
        llm_provider_mock_retrieval,
        experiment,
        base_retrieval_eval_config,
    ):
        evaluator = RetrievalEvaluator.from_config(
            config=base_retrieval_eval_config, llm_provider=llm_provider_mock_retrieval
        )
        evaluator.evaluate_experiment(experiment)
        doc_ids = ["0", "1", "2", "3"]
        qids = ["0", "0", "1", "1"]
        evaluator_name = str(base_retrieval_eval_config.evaluator_name)
        for query in experiment:
            for doc in query.retrieved_docs_iter():
                assert len(doc.evaluations) > 0
                assert evaluator_name in doc.evaluations
                evaluation = doc.evaluations[evaluator_name]
                assert isinstance(evaluation, RetrievalEvaluatorResult)
                assert isinstance(evaluation.answer, RetrievalEvaluationAnswer)
                assert doc.did == doc_ids.pop(0)
                assert doc.qid == qids.pop(0)

    def test_evaluate_with_text(self, llm_provider_mock_retrieval, base_retrieval_eval_config):
        evaluator = RetrievalEvaluator.from_config(
            config=base_retrieval_eval_config, llm_provider=llm_provider_mock_retrieval
        )
        result = evaluator.evaluate(document="This is a document", query="This is a query")
        call_args = llm_provider_mock_retrieval.async_call_mocker.call_args_list
        assert call_args[0][0][0].user_message == "Query: This is a query\nDocument: This is a document"
        assert isinstance(result.answer, RetrievalEvaluationAnswer)
        assert result.answer.score == 2

    def test_rich_printing(
        self,
        llm_provider_mock_retrieval,
        base_retrieval_eval_config,
        experiment,
        capsys,
    ):
        base_retrieval_eval_config.rich_print = True
        evaluator = RetrievalEvaluator.from_config(
            config=base_retrieval_eval_config,
            llm_provider=llm_provider_mock_retrieval,
        )
        evaluator.evaluate_experiment(experiment)
        captured = capsys.readouterr()
        assert "🔎" in captured.out

    def test_evaluate_all_evaluables(self, llm_provider_mock_retrieval, experiment, base_retrieval_eval_config):
        evaluator = RetrievalEvaluator.from_config(
            config=base_retrieval_eval_config, llm_provider=llm_provider_mock_retrieval
        )
        query = experiment["0"]
        evaluator.evaluate_all_evaluables(query)
        evaluator_name = str(base_retrieval_eval_config.evaluator_name)
        for doc in query.retrieved_docs.values():
            assert evaluator_name in doc.evaluations
            evaluation = doc.evaluations[evaluator_name]
            assert isinstance(evaluation, RetrievalEvaluatorResult)


class TestRDNAMEvaluator:
    def test_process_single_answer(self, llm_provider_mock_rdnam, rdnam_config, experiment):
        evaluator = RDNAMEvaluator.from_config(config=rdnam_config, llm_provider=llm_provider_mock_rdnam)
        query = experiment["0"]
        doc = query.retrieved_docs["0"]
        result = evaluator.evaluate(query, doc)

        assert isinstance(result.answer, RDNAMEvaluationAnswer)
        assert result.answer.intent_match == 1.0
        assert result.answer.trustworthiness == 0.8
        assert result.answer.score == 1.2

        call_args = llm_provider_mock_rdnam.async_call_mocker.call_args_list
        assert call_args[0][0][0].system_prompt.startswith("You are a search quality rater evaluating")
        assert len(call_args) == 1, "the five annotators answer in one call"

    @pytest.mark.parametrize("use_multiple_annotators", [False, True])
    def test_llm_failure_is_reported_on_the_result(self, use_multiple_annotators, llm_provider_mock, experiment):
        llm_provider_mock.call_async = AsyncMock(side_effect=ValueError("gateway said no"))
        evaluator = get_retrieval_evaluator(
            "RDNAM", llm_provider=llm_provider_mock, use_multiple_annotators=use_multiple_annotators
        )
        query = experiment["0"]

        result = call_async_fn(evaluator.evaluate_async, (query, query.retrieved_docs["0"]))

        assert result.answer is None
        assert "gateway said no" in result.exception

    @pytest.mark.parametrize("use_aspects", [False, True])
    @pytest.mark.parametrize("use_multiple_annotators", [False, True])
    def test_every_config_stores_the_same_format_and_reloads_from_the_cache(
        self, use_aspects, use_multiple_annotators, llm_provider_mock, base_experiment_config, tmp_path
    ):
        """All four configs write `RDNAMEvaluationAnswer`, the one format an experiment accepts from RDNAM."""
        config = base_experiment_config | {"save_on_disk": True, "save_path": str(tmp_path / "rdnam.json")}
        evaluator = get_retrieval_evaluator(
            "RDNAM",
            llm_provider=llm_provider_mock,
            use_aspects=use_aspects,
            use_multiple_annotators=use_multiple_annotators,
        )

        evaluator.evaluate_experiment(Experiment(**config))

        answer = Experiment(**config)["0"].retrieved_docs["0"].evaluations["RDNAM"].answer
        aspect = 2.0 if use_aspects else None
        assert (answer.score, answer.intent_match, answer.trustworthiness) == (1.0, aspect, aspect)
        assert answer.reasoning.count("Doc judged") == (5 if use_multiple_annotators else 1)


class TestReasonerEvaluator:
    def test_process_single_answer(self, llm_provider_reasoner_mock, base_retrieval_eval_config, experiment):
        evaluator = ReasonerEvaluator.from_config(
            config=base_retrieval_eval_config, llm_provider=llm_provider_reasoner_mock
        )
        query = experiment["0"]
        doc = query.retrieved_docs["0"]
        result = evaluator.evaluate(query, doc)
        user_prompt = evaluator.user_prompt.render(query=query, document=doc)
        call_args = llm_provider_reasoner_mock.async_call_mocker.call_args_list

        assert result.answer.score == 2
        assert call_args[0][0][0].user_message == user_prompt
        assert all(f"- {grade}" in call_args[0][0][0].system_prompt for grade in ReasonerEvaluator.relevance_grades)

    @pytest.mark.parametrize(
        ("error", "recorded"),
        [(ValueError("gateway said no"), "ValueError: gateway said no"), (TimeoutError(), "TimeoutError: ")],
    )
    def test_llm_failure_is_reported_on_the_result(
        self, error, recorded, llm_provider_mock, base_retrieval_eval_config, experiment
    ):
        """A timeout carries no message, and an empty exception would make the failure read as a success."""
        llm_provider_mock.call_async = AsyncMock(side_effect=error)
        evaluator = ReasonerEvaluator.from_config(config=base_retrieval_eval_config, llm_provider=llm_provider_mock)
        query = experiment["0"]

        result = call_async_fn(evaluator.evaluate_async, (query, query.retrieved_docs["0"]))

        assert result.exception == recorded
        assert result.answer is None


class TestCustomPromptEvaluator:
    def test_process_single_answer(
        self,
        llm_provider_mock_retrieval,
        custom_prompt_retrieval_eval_config,
        experiment,
    ):
        query = experiment["0"]
        doc = query.retrieved_docs["0"]

        evaluator = CustomPromptEvaluator.from_config(
            config=custom_prompt_retrieval_eval_config,
            llm_provider=llm_provider_mock_retrieval,
        )
        system_prompt = evaluator.system_prompt.render(query=query, document=doc)
        user_prompt = evaluator.user_prompt.render(query=query, document=doc)

        response = evaluator.evaluate(query, doc)
        call_args = llm_provider_mock_retrieval.async_call_mocker.call_args_list

        assert response.answer.score == 2
        assert call_args[0][0][0].user_message == user_prompt
        assert call_args[0][0][0].system_prompt == system_prompt

    def test_evaluates_without_a_system_prompt(
        self, llm_provider_mock_retrieval, custom_prompt_retrieval_eval_config, experiment
    ):
        custom_prompt_retrieval_eval_config.system_prompt = None
        query = experiment["0"]
        doc = query.retrieved_docs["0"]

        evaluator = CustomPromptEvaluator.from_config(
            config=custom_prompt_retrieval_eval_config,
            llm_provider=llm_provider_mock_retrieval,
        )
        response = evaluator.evaluate(query, doc)

        assert response.answer.score == 2
        llm_input = llm_provider_mock_retrieval.async_call_mocker.call_args_list[0][0][0]
        assert llm_input.system_prompt is None
        assert llm_input.user_message == evaluator.user_prompt.render(query=query, document=doc)

    def test_process_with_custom_fields(self, llm_provider_mock_retrieval, custom_prompt_retrieval_eval_config):
        custom_prompt_retrieval_eval_config.user_prompt = string_to_template(
            "query: {{ query.query }} doc: {{ document.text }} q_metadata: {{ query.metadata.q_metadata }} d_metadata: {{ document.metadata.d_metadata }}"
        )
        evaluator = get_retrieval_evaluator(
            "custom_prompt",
            llm_provider_mock_retrieval,
            config=custom_prompt_retrieval_eval_config,
        )
        evaluator.evaluate(
            query="this is a query",
            document="this is a document",
            query_metadata={"q_metadata": "q_1"},
            doc_metadata={"d_metadata": "d_1"},
        )
        assert (
            llm_provider_mock_retrieval.async_call_mocker.call_args_list[0][0][0].user_message
            == "query: this is a query doc: this is a document q_metadata: q_1 d_metadata: d_1"
        )

    def test_a_relevance_field_is_not_a_relevance_label(self, llm_provider_mock, caplog):
        """A custom schema may name a field `relevance`; only a `relevance()` method feeds the qrels."""

        class FieldOnlyAnswer(EvaluationAnswer):
            relevance: int

        answer = FieldOnlyAnswer(relevance=1)
        llm_provider_mock.async_call_mocker = AsyncMock(
            side_effect=lambda *args: LLMResponseType(raw_answer=answer.model_dump_json(), parsed_answer=answer)
        )
        evaluator = get_retrieval_evaluator(
            "custom_prompt",
            llm_provider=llm_provider_mock,
            user_prompt="{{ query.query }} {{ document.text }}",
            result_type=FieldOnlyAnswer,
        )
        query = Query(qid="q", query="What is the capital of France?")
        query.add_retrieved_doc(Document(qid="q", did="d", text="Paris."), agent="agent")
        evaluator.evaluate_all_evaluables(query)

        assert query.retrieved_docs["d"].evaluation.answer == answer
        assert query.get_qrels() == {}
        assert "does not contribute a relevance label" in caplog.text

    @pytest.mark.parametrize(
        ("relevance_grades", "bounds"),
        [(None, (None, None)), (["off topic", "on topic", "partial", "full"], (0, 3))],
        ids=["the prompt's own scale is left alone", "given grades bound the score"],
    )
    def test_the_score_is_only_bounded_by_grades_the_evaluator_knows(
        self, llm_provider_mock, relevance_grades, bounds
    ):
        evaluator = get_retrieval_evaluator(
            "custom_prompt",
            llm_provider=llm_provider_mock,
            user_prompt="Score from 1 to 5. {{ query.query }} {{ document.text }}",
            relevance_grades=relevance_grades,
        )
        score = evaluator.answer_format.model_json_schema()["properties"]["score"]
        assert (score.get("minimum"), score.get("maximum")) == bounds


class TestAnswerFormatSchemas:
    @pytest.mark.parametrize(
        "answer_format,hidden",
        [
            (RubricCoverageAnswerFormat, {"score"}),
            (RDNAMEvaluationAnswer, {"reasoning"}),
        ],
    )
    def test_internal_fields_are_hidden_from_the_llm_schema(self, answer_format, hidden):
        """Fields the evaluator fills in itself must not be requested from the LLM.

        `Annotated[T, SkipJsonSchema]` passes the class rather than a marker instance, which makes
        `model_json_schema()` raise instead of hiding the field; `SkipJsonSchema[T]` is the form
        that works.
        """
        schema_fields = set(answer_format.model_json_schema()["properties"])
        assert hidden.isdisjoint(schema_fields)
        assert hidden < set(answer_format.model_fields)


class TestRelevanceGrades:
    GRADES = ("irrelevant to it", "related to it", "highly relevant to it", "a perfect answer to it")

    @pytest.mark.parametrize(
        "evaluator_kwargs,default_only_text",
        [
            ({"evaluator_name": "reasoner"}, "Very relevant"),
            ({"evaluator_name": "domain_expert", "expert_in": "web search"}, "- Highly Relevant:"),
            ({"evaluator_name": "RDNAM", "use_aspects": True, "use_multiple_annotators": True}, "mark it 2"),
        ],
    )
    def test_custom_grades_replace_the_default_scale_in_the_prompt_and_the_schema(
        self, evaluator_kwargs, default_only_text, llm_provider_mock, experiment
    ):
        evaluator = get_retrieval_evaluator(
            llm_provider=llm_provider_mock, relevance_grades=list(self.GRADES), **evaluator_kwargs
        )

        evaluator.evaluate(experiment["0"], experiment["0"].retrieved_docs["0"])

        prompt, schema = llm_provider_mock.async_call_mocker.call_args_list[0][0]
        json_schema = schema.model_json_schema()
        judgment = next(iter(json_schema.get("$defs", {}).values()), json_schema)
        assert all(grade in prompt.system_prompt for grade in self.GRADES)
        assert default_only_text not in prompt.system_prompt
        assert all(field["maximum"] == 3 for field in judgment["properties"].values() if "maximum" in field)
        assert judgment["properties"]["score"]["maximum"] == 3
        assert all(grade in judgment["properties"]["score"]["description"] for grade in self.GRADES)

    def test_custom_prompts_can_render_the_grades_and_score_on_them(self, llm_provider_mock, experiment):
        evaluator = get_retrieval_evaluator(
            "custom_prompt",
            llm_provider=llm_provider_mock,
            relevance_grades=list(self.GRADES),
            user_prompt="{{ query.query }} {{ document.text }} scale: 0 to {{ max_score }} {{ relevance_grades | last }}",
        )

        evaluator.evaluate(experiment["0"], experiment["0"].retrieved_docs["0"])

        prompt, schema = llm_provider_mock.async_call_mocker.call_args_list[0][0]
        assert prompt.user_message.endswith("scale: 0 to 3 a perfect answer to it")
        assert schema.model_json_schema()["properties"]["score"]["maximum"] == 3

    def test_a_single_grade_is_not_a_scale(self):
        with pytest.raises(ValidationError):
            ReasonerEvaluatorConfig(relevance_grades=["relevant"])


class TestRequestedAnswerFormat:
    def test_union_member_order_does_not_decide_the_requested_schema(self, llm_provider_mock_retrieval, experiment):
        """A result class is shared by every judge writing to the same evaluable, so its `answer`
        union lists what it can store, in no particular order. The schema asked of the LLM comes
        from the evaluator's `answer_format`, so reordering the union must not change it."""
        evaluator = ReasonerEvaluator.from_config(
            config=ReasonerEvaluatorConfig(force=True), llm_provider=llm_provider_mock_retrieval
        )
        original = RetrievalEvaluatorResult.model_fields["answer"].annotation

        try:
            RetrievalEvaluatorResult.model_fields["answer"].annotation = (
                RubricCoverageAnswerFormat | RetrievalEvaluationAnswer | None
            )
            evaluator.evaluate(experiment["0"], experiment["0"].retrieved_docs["0"])
        finally:
            RetrievalEvaluatorResult.model_fields["answer"].annotation = original

        requested = llm_provider_mock_retrieval.async_call_mocker.call_args_list[0][0][1]
        assert issubclass(requested, RetrievalEvaluationAnswer)

    def test_evaluator_declaring_its_own_format_is_asked_for_that_format(self, llm_provider_mock, experiment):
        query = experiment["0"]
        query.rubric = [Criterion(criterion_name="c", short_question="q")]
        evaluator = RubricCoverageEvaluator.from_config(
            config=RubricCoverageEvaluatorConfig(expert_in="geography", force=True),
            llm_provider=llm_provider_mock,
        )
        assert evaluator.answer_format is RubricCoverageAnswerFormat


class TestRubricCoverageExpertise:
    @pytest.mark.parametrize(
        ("expert_in", "opening"),
        [
            (None, "You are an impartial expert document annotator.\n"),
            ("geography", "You are an impartial expert document annotator and a domain expert in geography.\n"),
        ],
    )
    def test_the_domain_expertise_is_optional(self, expert_in, opening, experiment, llm_provider_mock):
        query = experiment["0"]
        query.rubric = [Criterion(criterion_name="names_capital", short_question="Does it name the capital?")]
        provider = llm_provider_mock
        provider.async_call_mocker = AsyncMock(
            side_effect=lambda prompt, schema: LLMResponseType(
                raw_answer="{}", parsed_answer=schema(reasoning="It does.", names_capital=True)
            )
        )
        evaluator = RubricCoverageEvaluator.from_config(
            config=RubricCoverageEvaluatorConfig(expert_in=expert_in), llm_provider=provider
        )

        result = evaluator.evaluate(query, query.retrieved_docs["0"])

        assert provider.async_call_mocker.call_args_list[0][0][0].system_prompt.startswith(opening)
        assert result.answer.score == 1


class TestGuidelines:
    def test_guidelines_are_appended_to_the_system_prompt_only_when_given(
        self, llm_provider_mock_retrieval, experiment
    ):
        query = experiment["0"]
        document = query.retrieved_docs["0"]
        calls = llm_provider_mock_retrieval.async_call_mocker.call_args_list

        ReasonerEvaluator.from_config(
            config=ReasonerEvaluatorConfig(force=True), llm_provider=llm_provider_mock_retrieval
        ).evaluate(query, document)
        plain = calls[0][0][0]
        assert "<guidelines>" not in plain.system_prompt

        ReasonerEvaluator.from_config(
            config=ReasonerEvaluatorConfig(force=True, guidelines="  Prefer primary sources.  "),
            llm_provider=llm_provider_mock_retrieval,
        ).evaluate(query, document)
        guided = calls[1][0][0]
        assert guided.system_prompt.startswith(plain.system_prompt)
        assert guided.system_prompt.endswith("<guidelines>\nPrefer primary sources.\n</guidelines>")
        assert "The user message carries only the material to judge." in guided.system_prompt
        assert guided.user_message == plain.user_message

    def test_rubric_evaluators_pass_guidelines_on_to_rubric_generation(self, llm_provider_mock, experiment):
        llm_provider_mock.async_call_mocker.side_effect = lambda input, schema: LLMResponseType(
            raw_answer="rubric",
            parsed_answer=RubricSchema(criteria=[Criterion(criterion_name="c", short_question="q?")]),
        )
        evaluator = RubricCoverageEvaluator.from_config(
            config=RubricCoverageEvaluatorConfig(expert_in="geography", guidelines="Only count cited facts."),
            llm_provider=llm_provider_mock,
        )

        evaluator.prepare_query(experiment["0"])

        generation_input = llm_provider_mock.async_call_mocker.call_args_list[0][0][0]
        assert generation_input.system_prompt.endswith("<guidelines>\nOnly count cited facts.\n</guidelines>")


class TestRubricCoverageEvaluator:
    def _rubric(self):
        return [
            Criterion(criterion_name="names_capital", short_question="Does it name the capital?"),
            Criterion(criterion_name="gives_population", short_question="Does it give the population?"),
        ]

    def test_judges_each_criterion_and_scores_coverage(self, llm_provider_mock, experiment):
        query = experiment["0"]
        query.rubric = self._rubric()
        document = query.retrieved_docs["0"]

        def address_first_criterion_only(input, response_schema):
            parsed = response_schema(
                reasoning="Names the capital but says nothing about population.",
                names_capital=True,
                gives_population=False,
            )
            return LLMResponseType(raw_answer=parsed.model_dump_json(), parsed_answer=parsed)

        llm_provider_mock.async_call_mocker.side_effect = address_first_criterion_only
        evaluator = RubricCoverageEvaluator.from_config(
            config=RubricCoverageEvaluatorConfig(expert_in="geography", force=True),
            llm_provider=llm_provider_mock,
        )

        result = evaluator.evaluate(query, document)

        assert result.answer.criteria_addressed == ["names_capital"]
        assert result.answer.score == 1
        llm_input = llm_provider_mock.async_call_mocker.call_args_list[0][0][0]
        assert "Does it give the population?" in llm_input.system_prompt
        assert set(llm_input.llm_response_schema.model_fields) == {
            "reasoning",
            "names_capital",
            "gives_population",
        }

    def test_graduated_scoring_grades_each_criterion_with_its_own_reasoning(self, llm_provider_mock, experiment):
        query = experiment["0"]
        query.rubric = self._rubric()
        document = query.retrieved_docs["0"]

        def score_each_criterion(input, response_schema):
            parsed = response_schema(
                names_capital={"reasoning": "States Brasilia.", "score": 2},
                gives_population={"reasoning": "Mentions the city is large, no figure.", "score": 1},
            )
            return LLMResponseType(raw_answer=parsed.model_dump_json(), parsed_answer=parsed)

        llm_provider_mock.async_call_mocker.side_effect = score_each_criterion
        evaluator = RubricCoverageEvaluator.from_config(
            config=RubricCoverageEvaluatorConfig(expert_in="geography", graduated_scoring=True, force=True),
            llm_provider=llm_provider_mock,
        )

        result = evaluator.evaluate(query, document)

        assert [(c.criterion.criterion_name, c.fulfillment, c.reasoning) for c in result.answer.criteria] == [
            ("names_capital", 1.0, "States Brasilia."),
            ("gives_population", 0.5, "Mentions the city is large, no figure."),
        ]
        assert result.answer.criteria_addressed == ["names_capital", "gives_population"]
        assert result.answer.score == 1.5
        assert result.answer.reasoning == (
            "names_capital: States Brasilia.\ngives_population: Mentions the city is large, no figure."
        )
        llm_input = llm_provider_mock.async_call_mocker.call_args_list[0][0][0]
        assert "integer score from 0 to 2" in llm_input.system_prompt
        assert "reasoning" not in llm_input.llm_response_schema.model_fields
        criterion_schema = llm_input.llm_response_schema.model_fields["names_capital"].annotation
        assert set(criterion_schema.model_fields) == {"reasoning", "score"}
        with pytest.raises(ValueError, match="less than or equal to 2"):
            criterion_schema(reasoning="too generous", score=3)

    def test_judging_directly_without_a_rubric_raises_instead_of_generating(self, llm_provider_mock, experiment):
        query = experiment["0"]
        evaluator = RubricCoverageEvaluator.from_config(
            config=RubricCoverageEvaluatorConfig(expert_in="geography", force=True),
            llm_provider=llm_provider_mock,
        )
        with pytest.raises(RuntimeError, match="no rubric to grade against"):
            evaluator.evaluate(query, query.retrieved_docs["0"])

    def test_evaluate_experiment_generates_the_rubric_from_the_pooled_documents(self, llm_provider_mock, experiment):
        def generate_then_judge(input, response_schema):
            if issubclass(response_schema, RubricSchema):
                parsed = RubricSchema(criteria=self._rubric())
            else:
                parsed = response_schema(
                    reasoning="Addresses everything.",
                    **dict.fromkeys(_schema_flags(response_schema), True),
                )
            return LLMResponseType(raw_answer=parsed.model_dump_json(), parsed_answer=parsed)

        llm_provider_mock.async_call_mocker.side_effect = generate_then_judge
        evaluator = RubricCoverageEvaluator.from_config(
            config=RubricCoverageEvaluatorConfig(expert_in="geography"),
            llm_provider=llm_provider_mock,
        )

        evaluator.evaluate_experiment(experiment)

        generation_input, generation_schema = llm_provider_mock.async_call_mocker.call_args_list[0][0]
        assert issubclass(generation_schema, RubricSchema)
        assert "evidence" not in generation_schema.model_json_schema()["$defs"]["Criterion"]["properties"]
        assert "[[0]]" in generation_input.user_message
        for query in experiment:
            assert [c.criterion_name for c in query.rubric] == ["names_capital", "gives_population"]
            for document in query.retrieved_docs.values():
                assert document.evaluations["rubric_coverage"].answer.score == 2

    def test_evaluate_experiment_fails_loud_when_the_rubric_source_is_missing(self, llm_provider_mock, experiment):
        llm_provider_mock.async_call_mocker.side_effect = lambda input, schema: LLMResponseType(
            raw_answer="rubric", parsed_answer=RubricSchema(criteria=self._rubric())
        )
        experiment["0"].reference_answer = "Brasilia, since 1960."
        evaluator = RubricCoverageEvaluator.from_config(
            config=RubricCoverageEvaluatorConfig(expert_in="geography", rubric_source="reference_answer"),
            llm_provider=llm_provider_mock,
        )

        with pytest.raises(RuntimeError, match="1 queries have no rubric"):
            evaluator.evaluate_experiment(experiment)

        assert experiment["0"].rubric, "the query with a reference answer must keep its generated rubric"
        assert not experiment["1"].rubric

    def test_editing_the_rubric_invalidates_that_querys_cached_judgements(self, llm_provider_mock, experiment):
        query = experiment["0"]
        query.rubric = self._rubric()
        llm_provider_mock.async_call_mocker.side_effect = lambda input, schema: LLMResponseType(
            raw_answer="{}",
            parsed_answer=schema(reasoning="Addresses both.", **dict.fromkeys(_schema_flags(schema), True)),
        )
        evaluator = RubricCoverageEvaluator.from_config(
            config=RubricCoverageEvaluatorConfig(expert_in="geography"),
            llm_provider=llm_provider_mock,
        )
        document = query.retrieved_docs["0"]
        query.add_evaluation(document, evaluator.evaluate(query, document))
        assert llm_provider_mock.async_call_mocker.call_count == 1

        evaluator.evaluate(query, document)
        assert llm_provider_mock.async_call_mocker.call_count == 1, "the same rubric must reuse the judgement"

        query.rubric = [*self._rubric(), Criterion(criterion_name="dates_it", short_question="Does it give a date?")]
        evaluator.evaluate(query, document)
        assert llm_provider_mock.async_call_mocker.call_count == 2, "an edited rubric must re-judge"

    def test_edited_coverage_rubric_only_appends_new_judgments(
        self, llm_provider_mock, base_experiment_config, tmp_path
    ):
        base_experiment_config.update(save_on_disk=True, save_path=str(tmp_path / "coverage.json"))
        experiment = Experiment(**base_experiment_config)
        for query in experiment:
            query.rubric = self._rubric()
        llm_provider_mock.async_call_mocker.side_effect = lambda input, schema: LLMResponseType(
            raw_answer="{}",
            parsed_answer=schema(reasoning="Addresses both.", **dict.fromkeys(_schema_flags(schema), True)),
        )
        evaluator = RubricCoverageEvaluator.from_config(
            config=RubricCoverageEvaluatorConfig(expert_in="geography"), llm_provider=llm_provider_mock
        )
        evaluator.evaluate_experiment(experiment)
        experiment["0"].rubric = [*self._rubric(), Criterion(criterion_name="dates_it", short_question="Dated?")]
        evaluator.evaluate_experiment(experiment)
        evaluator.evaluate_experiment(experiment)

        assert llm_provider_mock.async_call_mocker.call_count == 6
        assert len(experiment.evaluations_cache_path.read_text().splitlines()) == 6
        for doc in experiment["0"].retrieved_docs.values():
            assert doc.evaluations["rubric_coverage"].answer.rubric_fingerprint == experiment["0"].rubric_fingerprint

    def test_a_judgement_made_before_fingerprints_existed_is_reused(self, llm_provider_mock, experiment):
        query = experiment["0"]
        query.rubric = self._rubric()
        evaluator = RubricCoverageEvaluator.from_config(
            config=RubricCoverageEvaluatorConfig(expert_in="geography"),
            llm_provider=llm_provider_mock,
        )
        query.add_evaluation(
            query.retrieved_docs["0"],
            RetrievalEvaluatorResult(
                qid="0",
                did="0",
                evaluator_name="rubric_coverage",
                answer=RubricCoverageAnswerFormat(reasoning="No fingerprint on this one.", score=1),
            ),
        )

        evaluator.evaluate(query, query.retrieved_docs["0"])
        assert llm_provider_mock.async_call_mocker.call_count == 0


class TestDomainExpertEvaluator:
    def test_process_single_answer(
        self,
        llm_provider_mock_retrieval,
        expert_retrieval_eval_config,
        experiment,
    ):
        evaluator = DomainExpertEvaluator.from_config(
            config=expert_retrieval_eval_config,
            llm_provider=llm_provider_mock_retrieval,
        )
        query = experiment["0"]
        doc = query.retrieved_docs["0"]
        _ = evaluator.evaluate(query, doc)

        assert llm_provider_mock_retrieval.async_call_mocker.call_count == 1
        prompt = llm_provider_mock_retrieval.async_call_mocker.call_args_list[0][0][0]

        assert prompt.system_prompt.startswith("You are a domain expert in")
        assert expert_retrieval_eval_config.expert_in in prompt.system_prompt
        assert expert_retrieval_eval_config.guidelines in prompt.system_prompt
        assert expert_retrieval_eval_config.domain_short in prompt.system_prompt
        assert expert_retrieval_eval_config.company in prompt.system_prompt

        assert prompt.user_message == f"User query:\n{query.query}\n\nDocument passage:\n{doc.text}"


class TestFewShotEvaluator:
    def test_process_single_answer(
        self,
        llm_provider_mock_retrieval,
        few_shot_retrieval_eval_config,
        experiment,
    ):
        evaluator = FewShotEvaluator.from_config(
            config=few_shot_retrieval_eval_config,
            llm_provider=llm_provider_mock_retrieval,
        )
        query = experiment["0"]
        doc = query.retrieved_docs["0"]

        _ = evaluator.evaluate(query, doc)
        call_args = llm_provider_mock_retrieval.async_call_mocker.call_args_list

        # Check that the call was made with the expected structure
        prompt = call_args[0][0][0]
        system_prompt = prompt.system_prompt
        messages = prompt.messages

        # Check system prompt
        assert system_prompt == "System prompt"
        assert len(messages) == len(few_shot_retrieval_eval_config.few_shots) * 2 + 1

        # Check that user prompt contains few-shot examples and the main query
        assert messages[0]["role"] == messages[2]["role"] == "user"
        assert messages[1]["role"] == messages[3]["role"] == "assistant"
        assert "Few shot query 1" in messages[0]["content"]
        assert "Few shot example 1" in messages[0]["content"]
        assert "Few shot query 2" in messages[2]["content"]
        assert "Few shot example 2" in messages[2]["content"]
        assistant_answer_1 = json.loads(messages[1]["content"])
        assistant_answer_2 = json.loads(messages[3]["content"])
        assert assistant_answer_1["reasoning"] == "This is a good document"
        assert assistant_answer_2["reasoning"] == "This is a bad document"
        assert assistant_answer_1["relevance"] == 2
        assert assistant_answer_2["relevance"] == 0
        assert "What is the capital of Brazil?" in messages[-1]["content"]  # Should contain the actual query


class TestReadmeExamples:
    def test_rdnam_example(self, llm_provider_mock):
        evaluator = get_retrieval_evaluator("RDNAM", llm_provider=llm_provider_mock)
        result = evaluator.evaluate(
            query="What is the capital of France?",
            document="Lyon is the second largest city in France.",
        )
        assert isinstance(result.answer, RDNAMEvaluationAnswer)
        assert (result.answer.score, result.answer.intent_match) == (1.0, None)

    def test_custom_prompt_evaluator_example(self, llm_provider_mock):
        answer_dict = {
            "relevance": 0,
            "recency": 0,
            "truthfulness": 0,
            "reasoning": (
                "The document is outdated and incorrect. Rio de Janeiro was the capital of "
                "Brazil until 1960 when it was changed to Brasília."
            ),
        }

        system_prompt = string_to_template(
            """
            You are a helpful assistant for evaluating the relevance of a retrieved document to a user query.
            You should pay extra attention to how **recent** a document is. A document older than 5 years is considered outdated.

            The answer should be evaluated according to its recency, truthfulness, and relevance to the user query.
            """
        )

        user_prompt = string_to_template(
            """
            User query: {{ query.query }}

            Retrieved document: {{ document.text }}

            The document has a date of {{ document.metadata.date }}.
            Today is {{ query.metadata.today_date }}.
            """
        )

        expected_user_prompt = string_to_template(
            """
            User query: What is the capital of Brazil?

            Retrieved document: Rio de Janeiro is the capital of Brazil.

            The document has a date of 04-03-1950.
            Today is 08-04-2024.
        """
        ).render()
        from pydantic import Field

        class ResponseSchema(EvaluationAnswer):
            relevance: int = Field(
                description="An integer, either 0 or 1. 0 if the document is irrelevant, 1 if it is relevant."
            )
            recency: int = Field(
                description="An integer, either 0 or 1. 0 if the document is outdated, 1 if it is recent."
            )
            truthfulness: int = Field(
                description="An integer, either 0 or 1. 0 if the document is false, 1 if it is true."
            )
            reasoning: str = Field(
                description="A short explanation of why you think the document is relevant or irrelevant."
            )

        mocked_answer: LLMResponseType[ResponseSchema] = LLMResponseType(
            raw_answer=json.dumps(answer_dict), parsed_answer=ResponseSchema.model_validate(answer_dict)
        )
        evaluator = get_retrieval_evaluator(
            "custom_prompt",  # name of the retrieval evaluator
            llm_provider=llm_provider_mock,  # Which LLM provider to use
            system_prompt=system_prompt,  # your custom prompt
            user_prompt=user_prompt,  # your custom prompt
            result_type=ResponseSchema,
        )
        assert issubclass(evaluator.result_type, RetrievalEvaluatorResult)

        def side_effect(*args, **kwargs):
            return mocked_answer

        llm_provider_mock.async_call_mocker = AsyncMock(side_effect=side_effect)

        result = evaluator.evaluate(
            query="What is the capital of Brazil?",  # The user query
            document="Rio de Janeiro is the capital of Brazil.",  # The retrieved document
            query_metadata={"today_date": "08-04-2024"},  # Some metadata for the query
            doc_metadata={"date": "04-03-1950"},  # Some metadata for the document
        )
        call_args = llm_provider_mock.async_call_mocker.call_args_list
        assert isinstance(result.answer, ResponseSchema)
        assert result.answer.reasoning == answer_dict["reasoning"]
        assert result.answer.relevance == 0
        assert call_args[0][0][0].system_prompt == system_prompt.render()
        assert call_args[0][0][0].user_message == expected_user_prompt
