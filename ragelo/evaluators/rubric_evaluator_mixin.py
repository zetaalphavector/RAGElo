import logging
import warnings
from typing import Any, cast

from pydantic import BaseModel

from ragelo.evaluators.answer_evaluators.builtin_criteria import get_evidence_snippets, sort_documents
from ragelo.generators.rubric_generator import RubricGenerator
from ragelo.llm_providers.base_llm_provider import BaseLLMProvider
from ragelo.types.answer_formats import Criterion, check_criterion_names
from ragelo.types.configurations import RubricConfigMixin, RubricGeneratorConfig
from ragelo.types.evaluables import AgentAnswer, ChatMessage, Evaluable, PairwiseGame
from ragelo.types.experiment import Experiment
from ragelo.types.query import Query

logger = logging.getLogger(__name__)


class RubricEvaluatorMixin:
    """Rubric plumbing shared by the evaluators that grade an evaluable against `query.rubric`."""

    config: RubricConfigMixin
    llm_provider: BaseLLMProvider
    name: str
    rubric_evidence: bool = True

    def __init__(self, *args, rubric_generator: RubricGenerator | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.answer_schema_cache: dict[str, type[BaseModel]] = {}
        self.rubric_generator = rubric_generator or RubricGenerator(
            RubricGeneratorConfig(
                expert_in=self.config.expert_in,
                company=self.config.company,
                n_criteria=self.config.n_criteria,
                source=self.config.rubric_source,
                documents_limit=self.config.rubric_documents_limit,
                n_threads=self.config.n_threads,
                guidelines=self.config.guidelines,
                with_evidence=self.rubric_evidence,
            ),
            self.llm_provider,
        )

    def _build_evaluation_schema(self, rubric: list[Criterion]) -> type[BaseModel]:
        raise NotImplementedError

    def _rubric_for(self, query: Query) -> list[Criterion]:
        """Returns the rubric of the query, after replacing it with the one in `config.rubrics`."""
        if self.config.rubrics and query.qid in self.config.rubrics:
            query.rubric = self.config.rubrics[query.qid]
        check_criterion_names(query.rubric)
        return query.rubric

    async def _prepare_experiment(self, experiment: Experiment) -> None:
        unknown = [qid for qid in self.config.rubrics or {} if qid not in experiment]
        missing = [query.qid for query in experiment if not self._rubric_for(query)]
        if unknown and missing:
            raise ValueError(
                f"`rubrics` has no rubric for the query {missing[0]}, but it has one for {unknown[0]}, which is not in "
                "the experiment. Use the query ids of the experiment as the keys."
            )
        if unknown:
            logger.warning(f"`rubrics` has rubrics for queries that are not in the experiment: {', '.join(unknown)}")
        contexts = {}
        for query in experiment:
            context = self._rubric_conversation_context(query)
            if context:
                contexts[query.qid] = context
        try:
            await self.rubric_generator.generate_experiment_async(experiment, conversation_contexts=contexts)
        except RuntimeError as error:
            if not any(query.rubric for query in experiment):
                raise
            warnings.warn(f"{error} The {self.name} evaluator skips these queries.", stacklevel=2)

    async def _prepare_query(self, query: Query) -> None:
        if not self._rubric_for(query):
            rubric = await self.rubric_generator.generate_async(query, self._rubric_conversation_context(query))
            query.rubric = query.rubric or rubric

    def _prepare_evaluables(self, query: Query) -> list[Evaluable]:
        return super()._prepare_evaluables(query) if query.rubric else []  # type: ignore[misc]

    def _rubric_conversation_context(self, query: Query) -> list[ChatMessage]:
        return []

    def _get_scoring_inputs(self, query: Query, evaluable: Evaluable) -> Any:
        """Returns the rubric and the inputs of the built-in criteria."""
        builtin_criteria = {
            "evidence_recall",
            "evidence_recall_weight",
            "evidence_snippets",
            "citation_quality",
            "citation_quality_weight",
        }
        inputs: list[Any] = [
            query.rubric_fingerprint,
            self.config.model_dump(include=builtin_criteria, exclude_defaults=True),
        ]
        if getattr(self.config, "evidence_recall", False):
            inputs.append(get_evidence_snippets(query, getattr(self.config, "evidence_snippets", None)))
        if getattr(self.config, "citation_quality", False):
            answers = (
                [evaluable.agent_a_answer, evaluable.agent_b_answer]
                if isinstance(evaluable, PairwiseGame)
                else [cast(AgentAnswer, evaluable)]
            )
            for answer in answers:
                documents = sort_documents(query, answer.agent)
                inputs.append([(document.did, document.text) for document in documents])
            inputs.append(getattr(self.config, "max_context_chars", None))
        return inputs

    def _rubric_schema(self, query: Query) -> type[BaseModel]:
        """The per-query response schema, one field per criterion, memoized per distinct rubric."""
        rubric = self._rubric_for(query)
        fingerprint = query.rubric_fingerprint
        if fingerprint is None:
            raise RuntimeError(
                f"Query {query.qid} has no rubric. `evaluate` does not generate one. Set `query.rubric`, pass "
                "`rubrics` to the evaluator, or generate them with `get_rubric_generator`. "
                "`evaluate_experiment` and `evaluate_all_evaluables` generate missing rubrics."
            )
        if fingerprint not in self.answer_schema_cache:
            self.answer_schema_cache[fingerprint] = self._build_evaluation_schema(rubric)
        return self.answer_schema_cache[fingerprint]
