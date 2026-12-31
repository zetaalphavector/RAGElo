from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any, ClassVar, TypeVar

from pydantic import Field, create_model

from ragelo.evaluators.base_evaluator import BaseEvaluator
from ragelo.llm_providers.base_llm_provider import BaseLLMProvider, get_llm_provider, split_llm_provider_kwargs
from ragelo.types import LLMInputPrompt, Query, RetrievalEvaluatorResult
from ragelo.types.answer_formats import EvaluationAnswer, RetrievalEvaluationAnswer
from ragelo.types.configurations import BaseRetrievalEvaluatorConfig
from ragelo.types.evaluables import Document, Evaluable
from ragelo.types.types import RetrievalEvaluatorTypes, result_type_registry
from ragelo.utils import call_async_fn, warn_ignored_arguments

logger = logging.getLogger(__name__)

T_Config = TypeVar("T_Config", bound=BaseRetrievalEvaluatorConfig)


class BaseRetrievalEvaluator(BaseEvaluator[T_Config, RetrievalEvaluatorResult]):
    config: T_Config
    evaluable_name: str = "Retrieved document"
    result_type: type[RetrievalEvaluatorResult] = RetrievalEvaluatorResult
    answer_format: type[EvaluationAnswer] = RetrievalEvaluationAnswer
    relevance_grades: Sequence[str] = ("non-relevant", "somewhat relevant", "highly relevant")

    def __init__(self, config: T_Config, llm_provider: BaseLLMProvider):
        super().__init__(config, llm_provider)
        states_its_grades = type(self).relevance_grades is not BaseRetrievalEvaluator.relevance_grades
        if config.relevance_grades:
            self.relevance_grades = config.relevance_grades
        # A custom prompt brings its own scale, so its score is only bounded once the grades are given.
        if self.answer_format is RetrievalEvaluationAnswer and (states_its_grades or config.relevance_grades):
            self.answer_format = create_model(
                "RetrievalEvaluationAnswer", __base__=RetrievalEvaluationAnswer, score=(int, self._score_field())
            )

    @property
    def max_score(self) -> int:
        return len(self.relevance_grades) - 1

    def _score_field(self) -> Any:
        grades = "\n".join(f"{score}: {grade}" for score, grade in enumerate(self.relevance_grades))
        return Field(
            description=f"Your relevance score for the document, an integer from 0 to {self.max_score}.\n{grades}",
            ge=0,
            le=self.max_score,
        )

    def _prompt_context(self, query: Query, document: Document) -> dict[str, Any]:
        """`custom_grades` lets a prompt drop text that only explains the evaluator's own grades."""
        return {
            "query": query,
            "document": document,
            "relevance_grades": self.relevance_grades,
            "max_score": self.max_score,
            "custom_grades": self.config.relevance_grades is not None,
        }

    def evaluate(
        self,
        query: Query | str,
        document: Document | str,
        query_metadata: dict[str, Any] | None = None,
        doc_metadata: dict[str, Any] | None = None,
    ) -> RetrievalEvaluatorResult:
        """Evaluates one document for a query.
        Args:
            query (Query | str): The query to evaluate.
                If a string is provided, a Query object will be created with the provided query_metadata.
            document (Document | str): The document to evaluate.
                If a string is provided, a Document object will be created with the provided doc_metadata.
            query_metadata (dict[str, Any] | None): The metadata for the query.
            doc_metadata (dict[str, Any] | None): The metadata for the document.
        Raises:
            ValueError: If the evaluation fails.
        """
        return call_async_fn(self.evaluate_async, query, document, query_metadata, doc_metadata)

    async def evaluate_async(
        self,
        query: Query | str,
        document: Document | str,
        query_metadata: dict[str, Any] | None = None,
        doc_metadata: dict[str, Any] | None = None,
    ) -> RetrievalEvaluatorResult:
        """Evaluates one document for a query.

        Raises:
            ValueError: If the evaluation fails.
        """
        query = Query.build(query, query_metadata)
        document = Document.build(document, query.qid, metadata=doc_metadata)
        return await self._evaluate_or_raise(query, document)

    def _build_prompts(self, query: Query, evaluable: Evaluable) -> list[LLMInputPrompt]:
        if not isinstance(evaluable, Document):
            raise TypeError(f"can't evaluate a {type(evaluable).__name__} in a Retrieval Evaluator")
        return [self._with_guidelines(self._build_message(query, evaluable))]

    async def _evaluate_prompts(
        self, query: Query, evaluable: Evaluable, prompts: list[LLMInputPrompt]
    ) -> RetrievalEvaluatorResult:
        answer, usage = await self._call_judge(query, prompts[0])
        return self._build_result(query, evaluable, answer=answer, usage=usage)

    def _get_identifiers(self, evaluable: Evaluable) -> dict[str, str]:
        assert isinstance(evaluable, Document)
        return {"did": evaluable.did}

    def _prepare_evaluables(self, query: Query) -> list[Evaluable]:
        return list(query.retrieved_docs.values())

    def _build_message(self, query: Query, document: Document) -> LLMInputPrompt:
        context = self._prompt_context(query, document)
        user_message = self.user_prompt.render(**context) if self.user_prompt else None
        system_prompt = self.system_prompt.render(**context) if self.system_prompt else None

        return LLMInputPrompt(
            system_prompt=system_prompt,
            user_message=user_message,
        )

    @classmethod
    def from_config(cls, config: T_Config, llm_provider: BaseLLMProvider):
        return cls(config, llm_provider)


class RetrievalEvaluatorFactory:
    registry: ClassVar[dict[RetrievalEvaluatorTypes, type[BaseRetrievalEvaluator]]] = {}

    @classmethod
    def register(cls, evaluator_name: RetrievalEvaluatorTypes) -> Callable:
        def inner_wrapper(
            wrapped_class: type[BaseRetrievalEvaluator],
        ) -> type[BaseRetrievalEvaluator]:
            if evaluator_name in cls.registry:
                logger.debug(f"Overwriting {evaluator_name} in registry")
            cls.registry[evaluator_name] = wrapped_class
            result_type_registry[f"retrieval:{evaluator_name}"] = wrapped_class.result_type
            return wrapped_class

        return inner_wrapper

    @classmethod
    def create(
        cls,
        evaluator_name: RetrievalEvaluatorTypes,
        llm_provider: BaseLLMProvider | str,
        config: BaseRetrievalEvaluatorConfig | None = None,
        **kwargs,
    ) -> BaseRetrievalEvaluator:
        if isinstance(llm_provider, str):
            provider_kwargs, kwargs = split_llm_provider_kwargs(llm_provider, kwargs)
            llm_provider_instance = get_llm_provider(llm_provider, **provider_kwargs)
        else:
            llm_provider_instance = llm_provider
        if config is None:
            config_class = cls.registry[evaluator_name].get_config_class()
            warn_ignored_arguments(f"The {evaluator_name} retrieval evaluator", config_class, kwargs)
            config = config_class(**kwargs)
        return cls.registry[evaluator_name].from_config(config, llm_provider_instance)


def get_retrieval_evaluator(
    evaluator_name: RetrievalEvaluatorTypes | str | None = None,
    llm_provider: BaseLLMProvider | str = "openai",
    config: BaseRetrievalEvaluatorConfig | None = None,
    **kwargs,
) -> BaseRetrievalEvaluator:
    """Creates a retrieval evaluator.

    To see the names and options of the evaluators, call `describe_evaluators()`.

    Args:
        evaluator_name: The name of the evaluator. Defaults to the name in `config`.
        llm_provider: The LLM provider, or its name.
        config: The options of the evaluator as one object. Use this or `kwargs`.
        **kwargs: The options of the evaluator. If `llm_provider` is a name, also the options of the provider, such
            as `model`.
    """
    if evaluator_name is None:
        # get the name from the config
        if config is None:
            raise ValueError("Either the evaluator_name or a config object must be provided")
        evaluator_name = config.evaluator_name
    return RetrievalEvaluatorFactory.create(
        RetrievalEvaluatorTypes(evaluator_name),
        llm_provider=llm_provider,
        config=config,
        **kwargs,
    )
