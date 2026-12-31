from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, Generic, TypeVar, get_type_hints

from jinja2 import Template
from pydantic import BaseModel

from ragelo.llm_providers.base_llm_provider import BaseLLMProvider
from ragelo.presenters import render_failed_evaluations
from ragelo.types.answer_formats import EvaluationAnswer
from ragelo.types.configurations import BaseEvaluatorConfig
from ragelo.types.evaluables import Evaluable
from ragelo.types.experiment import Experiment
from ragelo.types.formats import LLMInputPrompt, LLMResponseType, LLMUsage
from ragelo.types.query import Query
from ragelo.types.results import EvaluatorResult
from ragelo.utils import call_async_fn, describe_exception, get_pbar, string_to_template, with_guidelines

logger = logging.getLogger(__name__)

T_Config = TypeVar("T_Config", bound=BaseEvaluatorConfig)
T_Result = TypeVar("T_Result", bound=EvaluatorResult)


class BaseEvaluator(ABC, Generic[T_Config, T_Result]):
    config: T_Config
    system_prompt: Template | None = None
    user_prompt: Template
    evaluable_name: str = "Evaluable"
    _required_input: str = "a query with something to evaluate"
    result_type: type[T_Result]
    answer_format: type[EvaluationAnswer]

    def __init__(self, config: T_Config, llm_provider: BaseLLMProvider):
        self.config = config
        self.name = config.name or str(config.evaluator_name)
        if config.result_type:
            self.answer_format = config.result_type
        self.llm_provider = llm_provider
        if isinstance(config.system_prompt, Template):
            self.system_prompt = config.system_prompt
        elif isinstance(config.system_prompt, str):
            self.system_prompt = string_to_template(config.system_prompt)
        if isinstance(config.user_prompt, Template):
            self.user_prompt = config.user_prompt
        if isinstance(config.user_prompt, str):
            self.user_prompt = string_to_template(config.user_prompt)

    @classmethod
    def get_config_class(cls) -> type[T_Config]:
        return get_type_hints(cls)["config"]

    def _with_guidelines(self, prompt: LLMInputPrompt) -> LLMInputPrompt:
        if not self.config.guidelines:
            return prompt
        return prompt.model_copy(
            update={"system_prompt": with_guidelines(prompt.system_prompt, self.config.guidelines)}
        )

    def evaluate_experiment(self, experiment: Experiment, n_threads: int | None = None) -> list[EvaluatorResult]:
        """Evaluates everything without a current evaluation.

        The evaluations are stored in the experiment, also the failed ones. A failed call does not stop the
        others. A warning at the end contains the number of failures.

        Args:
            experiment: The experiment to evaluate.
            n_threads: The number of parallel LLM calls. Defaults to `config.n_threads`.

        Returns:
            The failed results. `exception` contains the error. Run the evaluator again to retry them.
        """
        failures, n_evaluated = call_async_fn(self.__evaluate_experiment, experiment, n_threads)
        return self._warn_about_failures(failures, n_evaluated)

    async def evaluate_experiment_async(
        self, experiment: Experiment, n_threads: int | None = None
    ) -> list[EvaluatorResult]:
        """Evaluates everything without a current evaluation.

        Returns the failed results. Run the evaluator again to retry them.
        """
        failures, n_evaluated = await self.__evaluate_experiment(experiment, n_threads)
        return self._warn_about_failures(failures, n_evaluated)

    def evaluate_all_evaluables(self, query: Query, n_threads: int | None = None) -> list[EvaluatorResult]:
        """Evaluates the documents, answers or games of one query.

        Returns the failed results. Run the evaluator again to retry them.
        If the query belongs to an experiment, the next `experiment.save()` writes the evaluations to disk.
        """
        failures, n_evaluated = call_async_fn(self.__evaluate_query, query, n_threads)
        return self._warn_about_failures(failures, n_evaluated)

    async def evaluate_all_evaluables_async(self, query: Query, n_threads: int | None = None) -> list[EvaluatorResult]:
        """Evaluates the documents, answers or games of one query.

        Returns the failed results. Run the evaluator again to retry them.
        If the query belongs to an experiment, the next `experiment.save()` writes the evaluations to disk.
        """
        failures, n_evaluated = await self.__evaluate_query(query, n_threads)
        return self._warn_about_failures(failures, n_evaluated)

    def _warn_about_failures(self, failures: list[EvaluatorResult], n_evaluated: int) -> list[EvaluatorResult]:
        if failures:
            warnings.warn(
                f"{len(failures)} of {n_evaluated} evaluations failed. First error: {failures[0].exception}",
                stacklevel=3,
            )
        return failures

    async def __evaluate_experiment(
        self, experiment: Experiment, n_threads: int | None
    ) -> tuple[list[EvaluatorResult], int]:
        if not isinstance(experiment, Experiment):
            raise TypeError("evaluate_experiment needs an Experiment. For one Query, use evaluate_all_evaluables.")
        await self._prepare_experiment(experiment)
        pairs = [(query, evaluable) for query in experiment for evaluable in self._prepare_evaluables(query)]
        experiment.save()

        def store(pair: tuple[Query, Evaluable], result: EvaluatorResult) -> None:
            experiment.add_evaluation(
                pair, result, exist_ok=True, force=self.config.force, should_print=self.config.show_results
            )

        return await self.__evaluate_pairs(pairs, store, n_threads)

    async def __evaluate_query(self, query: Query, n_threads: int | None) -> tuple[list[EvaluatorResult], int]:
        if not isinstance(query, Query):
            raise TypeError("evaluate_all_evaluables needs a Query. For an Experiment, use evaluate_experiment.")
        await self._prepare_query(query)
        pairs = [(query, evaluable) for evaluable in self._prepare_evaluables(query)]

        def store(pair: tuple[Query, Evaluable], result: EvaluatorResult) -> None:
            query.add_evaluation(pair[1], result, exist_ok=True, force=self.config.force)

        return await self.__evaluate_pairs(pairs, store, n_threads)

    async def __evaluate_pairs(
        self,
        pairs: Sequence[tuple[Query, Evaluable]],
        store: Callable[[tuple[Query, Evaluable], EvaluatorResult], None],
        n_threads: int | None,
    ) -> tuple[list[EvaluatorResult], int]:
        """Returns the failures and the number of evaluations."""
        if not pairs:
            logger.warning(f"The {self.name} evaluator has nothing to evaluate. It needs {self._required_input}.")
            return [], 0
        pending_pairs = [pair for pair in pairs if self._find_reusable_result(*pair) is None]
        if not pending_pairs:
            logger.info(f"Nothing to evaluate: {len(pairs)} {self.evaluable_name}s already have an evaluation.")
            return [], 0
        failures: list[EvaluatorResult] = []
        semaphore = asyncio.Semaphore(n_threads or self.config.n_threads)

        async def evaluate_and_store(pair: tuple[Query, Evaluable]) -> None:
            async with semaphore:
                try:
                    prompts = self._build_prompts(*pair)
                    result = await self.__evaluate(*pair, prompts)
                except Exception as error:  # noqa: BLE001
                    result = self._build_result(*pair, exception=describe_exception(error))
                    failures.append(result)
            pbar.update()
            store(pair, result)

        with get_pbar(
            len(pending_pairs),
            self.config.rich_print,
            desc=f"Evaluating {self.evaluable_name}s",
            disable=not self.config.use_progress_bar,
        ) as pbar:
            tasks = [asyncio.ensure_future(evaluate_and_store(pair)) for pair in pending_pairs]
            try:
                await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    task.cancel()
        if self.config.show_results:
            render_failed_evaluations(len(pending_pairs), len(failures), self.config.rich_print)
        return failures, len(pending_pairs)

    async def _prepare_experiment(self, experiment: Experiment) -> None:
        """Creates missing rubrics or other inputs."""
        for query in experiment:
            await self._prepare_query(query)

    async def _prepare_query(self, query: Query) -> None:
        """Creates the missing rubric or other inputs of one query."""
        return

    @abstractmethod
    def _prepare_evaluables(self, query: Query) -> list[Evaluable]:
        """Returns the evaluables, after adding missing ones."""
        raise NotImplementedError

    async def _evaluate_one(self, query: Query, evaluable: Evaluable) -> T_Result:
        """Returns the stored evaluation or a new one.

        This method does not store the new one.

        Raises:
            ValueError: If the evaluation fails.
        """
        stored = self._find_reusable_result(query, evaluable)
        if stored is not None:
            return stored
        prompts = self._build_prompts(query, evaluable)
        try:
            return await self.__evaluate(query, evaluable, prompts)
        except Exception as error:
            raise ValueError(
                f"Failed to evaluate query {query.qid}, {self._get_identifiers(evaluable)}: {describe_exception(error)}"
            ) from error

    async def __evaluate(self, query: Query, evaluable: Evaluable, prompts: list[LLMInputPrompt]) -> T_Result:
        """Returns a new evaluation with its fingerprint.

        The rubric is copied first. If it is edited during the evaluation, the result still has the criteria that the
        judge saw.
        """
        fingerprint = self._compute_fingerprint(query, evaluable, prompts)
        query = query.model_copy(update={"rubric": [criterion.model_copy(deep=True) for criterion in query.rubric]})
        result = await self._evaluate_prompts(query, evaluable, prompts)
        result.fingerprint = fingerprint
        return result

    @abstractmethod
    def _build_prompts(self, query: Query, evaluable: Evaluable) -> list[LLMInputPrompt]:
        """Builds every prompt of one evaluation."""
        raise NotImplementedError

    @abstractmethod
    async def _evaluate_prompts(self, query: Query, evaluable: Evaluable, prompts: list[LLMInputPrompt]) -> T_Result:
        """Sends the prompts and returns one result."""
        raise NotImplementedError

    @abstractmethod
    def _get_identifiers(self, evaluable: Evaluable) -> dict[str, str]:
        """Returns the fields that identify an evaluable in a result."""
        raise NotImplementedError

    def _build_result(self, query: Query, evaluable: Evaluable, **fields: Any) -> T_Result:
        return self.result_type(
            qid=query.qid,
            evaluator_name=self.name,
            **self._get_identifiers(evaluable),
            **fields,
        )

    async def _call_judge(self, query: Query, prompt: LLMInputPrompt) -> tuple[BaseModel, LLMUsage | None]:
        """Returns the answer and the tokens of one call."""
        response = await self.llm_provider.call_async(prompt, self._resolve_response_schema(prompt))
        return self._process_answer(response, query).parsed_answer, response.usage

    def _resolve_response_schema(self, prompt: LLMInputPrompt) -> type[BaseModel]:
        return prompt.llm_response_schema or self.config.llm_response_schema or self.answer_format

    def _find_reusable_result(self, query: Query, evaluable: Evaluable) -> T_Result | None:
        """Returns the stored evaluation if it is current.

        An evaluation without a fingerprint comes from an older version. It counts as current, unless its criteria are
        different from the rubric. If the prompt cannot be built, the stored evaluation is not current. The error is
        raised when the item is evaluated.
        """
        stored = evaluable.evaluations.get(self.name)
        if self.config.force or stored is None or stored.failed:
            return None
        if stored.fingerprint is None:
            return None if query._has_other_criteria(stored) else stored
        try:
            prompts = self._build_prompts(query, evaluable)
        except Exception:  # noqa: BLE001
            return None
        return stored if stored.fingerprint == self._compute_fingerprint(query, evaluable, prompts) else None

    def _compute_fingerprint(self, query: Query, evaluable: Evaluable, prompts: list[LLMInputPrompt]) -> str:
        """Returns a hash of the evaluation's inputs."""
        schemas = [self._resolve_response_schema(prompt) for prompt in prompts]
        inputs = {
            "model": getattr(self.llm_provider.config, "model", None),
            "prompts": [prompt.model_dump(exclude={"llm_response_schema", "batch_key"}) for prompt in prompts],
            "schemas": [schema.model_json_schema() for schema in schemas],
            "scoring": self._get_scoring_inputs(query, evaluable),
        }
        return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]

    def _get_scoring_inputs(self, query: Query, evaluable: Evaluable) -> Any:
        """Returns the inputs missing from the prompts."""
        return None

    def _process_answer(self, llm_response: LLMResponseType[BaseModel], query: Query) -> LLMResponseType[BaseModel]:
        """Processes the raw answer returned by the LLM. Should be implemented by the subclass if needed."""
        return llm_response
