from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import warnings
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Sequence
from typing import TYPE_CHECKING, Any, Generic, TypeVar, get_type_hints

from jinja2 import Template
from pydantic import BaseModel

from ragelo.llm_providers.base_llm_provider import BaseLLMProvider
from ragelo.presenters import render_failed_evaluations
from ragelo.types.answer_formats import EvaluationAnswer
from ragelo.types.configurations import BaseEvaluatorConfig
from ragelo.types.evaluables import Evaluable
from ragelo.types.formats import LLMInputPrompt, LLMResponseType, LLMUsage
from ragelo.types.query import Query
from ragelo.types.results import EvaluatorResult
from ragelo.utils import call_async_fn, describe_exception, get_pbar, string_to_template, with_guidelines

if TYPE_CHECKING:
    from ragelo.types.experiment import Experiment

logger = logging.getLogger(__name__)

T_Config = TypeVar("T_Config", bound=BaseEvaluatorConfig)
T_Result = TypeVar("T_Result", bound=EvaluatorResult)


class BaseEvaluator(ABC, Generic[T_Config, T_Result]):
    """
    An abstract class for all evaluators. An evaluator is responsible for evaluating a query and an evaluable
    """

    config: T_Config
    system_prompt: Template | None = None
    user_prompt: Template
    evaluable_name: str = "Evaluable"
    result_type: type[T_Result]
    answer_format: type[EvaluationAnswer]

    def __init__(self, config: T_Config, llm_provider: BaseLLMProvider):
        self.config = config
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

        The evaluations are stored in the experiment and a failed call does not stop the others. A warning
        at the end tells the user how many evaluations failed.

        Args:
            experiment: The experiment to evaluate.
            n_threads: The number of parallel LLM calls. Defaults to `config.n_processes`.

        Returns:
            The failed results. `exception` contains the error, or `None` if the judge returned no answer.
            Run the evaluator again to retry them.
        """
        self.prepare_experiment(experiment)
        pairs = [(query, evaluable) for query in experiment for evaluable in self._prepare_evaluables(query)]
        experiment.save()

        def store(pair: tuple[Query, Evaluable], result: EvaluatorResult) -> None:
            experiment.add_evaluation(
                pair, result, exist_ok=True, force=self.config.force, should_print=self.config.show_results
            )

        return self.__evaluate_pairs(pairs, store, n_threads)

    def evaluate_all_evaluables(self, query: Query, n_threads: int | None = None) -> list[EvaluatorResult]:
        """Does the same as `evaluate_experiment`, for one query.

        If the query belongs to an experiment, the next `experiment.save()` writes the evaluations to disk.
        """
        self.prepare_query(query)
        pairs = [(query, evaluable) for evaluable in self._prepare_evaluables(query)]

        def store(pair: tuple[Query, Evaluable], result: EvaluatorResult) -> None:
            if query.add_evaluation(pair[1], result, exist_ok=True, force=self.config.force):
                query._unsaved_results.append(result)

        return self.__evaluate_pairs(pairs, store, n_threads)

    def __evaluate_pairs(
        self,
        pairs: Sequence[tuple[Query, Evaluable]],
        store: Callable[[tuple[Query, Evaluable], EvaluatorResult], None],
        n_threads: int | None,
    ) -> list[EvaluatorResult]:
        pending_pairs = [pair for pair in pairs if self._find_reusable_result(*pair) is None]
        if not pending_pairs:
            logger.info(f"Nothing to evaluate: {len(pairs)} {self.evaluable_name}s already have an evaluation.")
            return []
        failures = call_async_fn(
            self.__evaluate_pairs_async, pending_pairs, store, n_threads or self.config.n_processes
        )
        if failures:
            error = failures[0].exception or "The judge returned no answer"
            warnings.warn(
                f"{len(failures)} of {len(pending_pairs)} evaluations failed. First error: {error}", stacklevel=3
            )
        return failures

    async def __evaluate_pairs_async(
        self,
        pairs: Sequence[tuple[Query, Evaluable]],
        store: Callable[[tuple[Query, Evaluable], EvaluatorResult], None],
        n_threads: int,
    ) -> list[EvaluatorResult]:
        failures = []
        with get_pbar(
            len(pairs),
            self.config.rich_print,
            desc=f"Evaluating {self.evaluable_name}s",
            disable=not self.config.use_progress_bar,
        ) as pbar:
            async for pair, result in self._run_evaluations(pairs, n_threads):
                pbar.update()
                if result.failed:
                    failures.append(result)
                else:
                    store(pair, result)
        if self.config.show_results:
            render_failed_evaluations(len(pairs), len(failures), self.config.rich_print)
        return failures

    def prepare_experiment(self, experiment: Experiment) -> None:
        """Produce the artifacts this evaluator grades against, before any evaluation starts."""
        for query in experiment:
            self.prepare_query(query)

    def prepare_query(self, query: Query) -> None:
        """Produce a single query's artifacts. Evaluators that grade against data they can generate
        override this; the rest need nothing.
        """
        return

    @abstractmethod
    def _prepare_evaluables(self, query: Query) -> list[Evaluable]:
        """Returns the evaluables, after adding missing ones."""
        raise NotImplementedError

    async def evaluate_async(self, eval_sample: tuple[Query, Evaluable]) -> EvaluatorResult:
        """Returns the stored evaluation or a new one.

        A new result contains any error in `exception`. This method does not store it.
        """
        query, evaluable = eval_sample
        stored = self._find_reusable_result(query, evaluable)
        if stored is not None:
            return stored
        prompts = self._build_prompts(query, evaluable)
        fingerprint = self._compute_fingerprint(query, prompts)
        try:
            result = await self._evaluate_prompts(query, evaluable, prompts)
        except Exception as error:  # noqa: BLE001
            result = self._build_result(query, evaluable, exception=describe_exception(error))
            logger.warning(
                f"Failed to evaluate query {query.qid}, {self._get_identifiers(evaluable)}: {result.exception}"
            )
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
            evaluator_name=str(self.config.evaluator_name),
            **self._get_identifiers(evaluable),
            **fields,
        )

    async def _call_judge(self, query: Query, prompt: LLMInputPrompt) -> tuple[BaseModel | None, LLMUsage | None]:
        """Returns the answer and the tokens of one call."""
        response = await self.llm_provider.call_async(prompt, self._resolve_response_schema(prompt))
        return self._process_answer(response, query).parsed_answer, response.usage

    def _resolve_response_schema(self, prompt: LLMInputPrompt) -> type[BaseModel]:
        return prompt.llm_response_schema or self.config.llm_response_schema or self.answer_format

    def run_evaluations(
        self, tuples_to_eval: Sequence[tuple[Query, Evaluable]], n_threads: int | None = None
    ) -> list[tuple[tuple[Query, Evaluable], EvaluatorResult]]:
        n_threads = n_threads or self.config.n_processes
        return call_async_fn(self._collect_evaluations, tuples_to_eval, n_threads)

    async def _collect_evaluations(
        self, tuples_to_eval: Sequence[tuple[Query, Evaluable]], n_threads: int
    ) -> list[tuple[tuple[Query, Evaluable], EvaluatorResult]]:
        return [pair async for pair in self._run_evaluations(tuples_to_eval, n_threads)]

    async def _run_evaluations(
        self, tuples_to_eval: Sequence[tuple[Query, Evaluable]], n_threads: int
    ) -> AsyncIterator[tuple[tuple[Query, Evaluable], EvaluatorResult]]:
        pending: set[asyncio.Future] = set()
        tuples_iter = iter(tuples_to_eval)
        future_to_tuple: dict[asyncio.Future, tuple[Query, Evaluable]] = {}
        awaitables_ended = False
        while pending or not awaitables_ended:
            while len(pending) < n_threads and not awaitables_ended:
                try:
                    eval_tuple = next(tuples_iter)
                except StopIteration:
                    awaitables_ended = True
                else:
                    future = asyncio.ensure_future(self.evaluate_async(eval_tuple))
                    pending.add(future)
                    future_to_tuple[future] = eval_tuple
            if not pending:
                break
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            while done:
                finished = done.pop()
                evaluation = await finished
                eval_tuple = future_to_tuple.pop(finished)
                yield eval_tuple, evaluation

    def _find_reusable_result(self, query: Query, evaluable: Evaluable) -> EvaluatorResult | None:
        """Returns the stored evaluation if it is current.

        An evaluation without a fingerprint comes from an older version and counts as current.
        """
        stored = evaluable.evaluations.get(str(self.config.evaluator_name))
        if self.config.force or stored is None or stored.failed:
            return None
        if stored.fingerprint is None:
            return stored
        prompts = self._build_prompts(query, evaluable)
        return stored if stored.fingerprint == self._compute_fingerprint(query, prompts) else None

    def _compute_fingerprint(self, query: Query, prompts: list[LLMInputPrompt]) -> str:
        """Returns a hash of the evaluation's inputs."""
        schemas = [self._resolve_response_schema(prompt) for prompt in prompts]
        inputs = {
            "model": getattr(self.llm_provider.config, "model", None),
            "prompts": [prompt.model_dump(exclude={"llm_response_schema", "batch_key"}) for prompt in prompts],
            "schemas": [schema.model_json_schema() for schema in schemas],
            "scoring": self._get_scoring_inputs(query),
        }
        return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]

    def _get_scoring_inputs(self, query: Query) -> Any:
        """Returns the inputs missing from the prompts."""
        return None

    def _process_answer(self, llm_response: LLMResponseType[BaseModel], query: Query) -> LLMResponseType[BaseModel]:
        """Processes the raw answer returned by the LLM. Should be implemented by the subclass if needed."""
        return llm_response
