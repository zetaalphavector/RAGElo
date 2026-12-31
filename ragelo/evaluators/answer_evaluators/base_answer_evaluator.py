import logging
from collections.abc import Callable
from typing import Any, ClassVar, TypeVar

from ragelo.evaluators.base_evaluator import BaseEvaluator, T_Result
from ragelo.llm_providers.base_llm_provider import BaseLLMProvider, get_llm_provider, split_llm_provider_kwargs
from ragelo.types import AnswerEvaluatorResult, LLMInputPrompt, PairwiseGameEvaluatorResult, Query
from ragelo.types.answer_formats import (
    AnswerEvaluationAnswer,
    EvaluationAnswer,
    PairwiseEvaluationAnswer,
    PairwiseWinner,
    RubricAnswerFormat,
)
from ragelo.types.configurations import BaseAnswerEvaluatorConfig
from ragelo.types.evaluables import AgentAnswer, Document, Evaluable, PairwiseGame
from ragelo.types.types import AnswerEvaluatorTypes
from ragelo.utils import call_async_fn, get_placeholders, warn_once

logger = logging.getLogger(__name__)

T_AnswerConfig = TypeVar("T_AnswerConfig", bound=BaseAnswerEvaluatorConfig)


class BaseAnswerEvaluator(BaseEvaluator[T_AnswerConfig, T_Result]):
    config: T_AnswerConfig
    pairwise: ClassVar[bool] = False
    _required_input: str = "a query with an answer"
    evaluable_name: str = "Agent Answer"
    answer_format: type[EvaluationAnswer] = AnswerEvaluationAnswer
    result_type: type[T_Result] = AnswerEvaluatorResult  # type: ignore[assignment]

    def evaluate(
        self,
        query: Query | str,
        answer: AgentAnswer | str | None = None,
        answer_a: AgentAnswer | str | None = None,
        answer_b: AgentAnswer | str | None = None,
        retrieved_documents: list[Document | str] | str | None = None,
        document_metadata: list[dict[str, Any]] | None = None,
        query_metadata: dict[str, Any] | None = None,
        answer_metadata: dict[str, Any] | None = None,
        answer_a_metadata: dict[str, Any] | None = None,
        answer_b_metadata: dict[str, Any] | None = None,
    ) -> T_Result:
        """Evaluates one answer or one game.

        The result is not stored. Pass `answer`, or `answer_a` and `answer_b` for a pairwise evaluator.

        Args:
            query: The query, or its text.
            answer: The answer, or its text.
            answer_a: The first answer to compare, or its text. Without an agent, its name is "answer_a".
            answer_b: The second answer to compare, or its text. Without an agent, its name is "answer_b".
            retrieved_documents: The documents for the judge. They replace the documents of the query.
            document_metadata: The metadata of each document in `retrieved_documents`.
            query_metadata: The metadata of the query.
            answer_metadata: The metadata of `answer`.
            answer_a_metadata: The metadata of `answer_a`.
            answer_b_metadata: The metadata of `answer_b`.

        Raises:
            ValueError: If the evaluation fails, or if `retrieved_documents` would be ignored.
        """
        return call_async_fn(
            self.evaluate_async,
            query,
            answer,
            answer_a,
            answer_b,
            retrieved_documents,
            document_metadata,
            query_metadata,
            answer_metadata,
            answer_a_metadata,
            answer_b_metadata,
        )

    async def evaluate_async(
        self,
        query: Query | str,
        answer: AgentAnswer | str | None = None,
        answer_a: AgentAnswer | str | None = None,
        answer_b: AgentAnswer | str | None = None,
        retrieved_documents: list[Document | str] | str | None = None,
        document_metadata: list[dict[str, Any]] | None = None,
        query_metadata: dict[str, Any] | None = None,
        answer_metadata: dict[str, Any] | None = None,
        answer_a_metadata: dict[str, Any] | None = None,
        answer_b_metadata: dict[str, Any] | None = None,
    ) -> T_Result:
        """Evaluates one answer or one game.

        Raises:
            ValueError: If the evaluation fails, or if `retrieved_documents` would be ignored.
        """
        query = Query.build(query, query_metadata)

        if isinstance(retrieved_documents, str):
            retrieved_documents = [retrieved_documents]

        if retrieved_documents:
            documents = Document.assemble_documents(retrieved_documents, query.qid, document_metadata)
            has_evaluations = any(document.evaluation for document in documents.values())
            options = ("citation_quality", "evidence_recall", "include_evidence_in_evaluation")
            has_checks = any(getattr(self.config, name, False) for name in options)
            is_shown = self.config.user_prompt or self.config.include_raw_documents or has_evaluations or has_checks
            if not is_shown:
                raise ValueError(
                    "`retrieved_documents` would be ignored. Create the evaluator with "
                    "`include_raw_documents=True` to show them to the judge."
                )
            query = query.model_copy(update={"retrieved_docs": documents})

        evaluable: AgentAnswer | PairwiseGame

        if self.pairwise:
            if answer_a is None or answer_b is None:
                raise ValueError(f"{self.config.evaluator_name} compares two answers. Pass `answer_a` and `answer_b`.")
            answer_a = AgentAnswer.assemble_answer(answer_a, query.qid, "answer_a", answer_a_metadata)
            answer_b = AgentAnswer.assemble_answer(answer_b, query.qid, "answer_b", answer_b_metadata)
            evaluable = PairwiseGame(
                qid=query.qid,
                agent_a_answer=answer_a,
                agent_b_answer=answer_b,
            )
        else:
            if answer is None:
                raise ValueError(f"{self.config.evaluator_name} evaluates one answer. Pass `answer`.")
            evaluable = AgentAnswer.assemble_answer(answer, query.qid, metadata=answer_metadata)
        return await self._evaluate_one(query, evaluable)

    def _build_prompts(self, query: Query, evaluable: Evaluable) -> list[LLMInputPrompt]:
        """Builds one prompt for an answer, and one for each order of a game."""
        if isinstance(evaluable, PairwiseGame):
            # model_construct keeps the reversed order. The validator of PairwiseGame would sort the agents again.
            reversed_game = PairwiseGame.model_construct(
                qid=evaluable.qid,
                metadata=evaluable.metadata,
                evaluations={},
                agent_a_answer=evaluable.agent_b_answer,
                agent_b_answer=evaluable.agent_a_answer,
            )
            self.__check_conversation("game.agent_a_answer", evaluable.agent_a_answer)
            self.__check_conversation("game.agent_b_answer", evaluable.agent_b_answer)
            prompts = [self._build_message_pairwise(query, game) for game in (evaluable, reversed_game)]
        elif isinstance(evaluable, AgentAnswer):
            self.__check_conversation("answer", evaluable)
            prompts = [self._build_message(query, evaluable)]
        else:
            raise TypeError(f"can't evaluate a {type(evaluable).__name__} in an Answer Evaluator")
        return [self._with_guidelines(prompt) for prompt in prompts]

    def __check_conversation(self, name: str, answer: AgentAnswer) -> None:
        """Raises an error if the prompt would show None instead of a conversation."""
        fields = [f"{name}.{field}" for field in ("conversation", "rendered_text", "final_response")]
        if answer.conversation and self.config.user_prompt and not self.__is_in_prompt(*fields):
            raise ValueError(
                f"The answer of {answer.agent} is a conversation, and the prompt only uses `{name}.text`. "
                f"Use `{name}.rendered_text` instead."
            )

    async def _evaluate_prompts(self, query: Query, evaluable: Evaluable, prompts: list[LLMInputPrompt]) -> T_Result:
        if isinstance(evaluable, PairwiseGame):
            result = await self.__evaluate_game(query, evaluable, prompts)
        else:
            answer, usage = await self._call_judge(query, prompts[0])
            result = self._build_result(query, evaluable, answer=answer, usage=usage)
        return await self._augment_judgment(result, query, evaluable)

    def _get_identifiers(self, evaluable: Evaluable) -> dict[str, str]:
        if isinstance(evaluable, PairwiseGame):
            return {"agent_a": evaluable.agent_a_answer.agent, "agent_b": evaluable.agent_b_answer.agent}
        assert isinstance(evaluable, AgentAnswer)
        return {"agent": evaluable.agent}

    async def __evaluate_game(self, query: Query, game: PairwiseGame, prompts: list[LLMInputPrompt]) -> T_Result:
        agent_a, agent_b = game.agent_a_answer.agent, game.agent_b_answer.agent
        orders = []
        for prompt, (first, second) in zip(prompts, ((agent_a, agent_b), (agent_b, agent_a))):
            answer, usage = await self._call_judge(query, prompt)
            order = PairwiseGameEvaluatorResult(
                qid=query.qid,
                agent_a=first,
                agent_b=second,
                evaluator_name=self.name,
                answer=answer,  # type: ignore[arg-type]
                usage=usage,
            )
            orders.append(order)
        a_vs_b_result, b_vs_a_result = orders

        # Reconcile using weighted scores.
        # Positive margin = A is better; the reversed game's margin is negated
        # to normalize back to the original (A vs B) perspective.
        margin_normal = self._get_game_margin(a_vs_b_result)
        margin_reversed = -self._get_game_margin(b_vs_a_result)
        total_margin = margin_normal + margin_reversed

        # Pick the answer source from whichever direction had the stronger signal.
        use_reversed = abs(margin_reversed) > abs(margin_normal)

        if total_margin > 0:
            final_winner: PairwiseWinner = "A"
        elif total_margin < 0:
            final_winner = "B"
        else:
            final_winner = "C"

        forward_answer = a_vs_b_result.answer
        reversed_canonical = self._canonicalize_pairwise_answer(b_vs_a_result.answer)

        # Build parent result reconciled across both directions.
        # Rubric answers carry per-criterion votes and weighted aggregates;
        # merging keeps the top-level ``winner`` consistent with the
        # per-criterion verdicts and the ``agent_a_wins``/``agent_b_wins``
        # totals. Plain pairwise answers only carry a winner, so for them we
        # fall back to picking the stronger direction and overriding ``winner``.
        parent_answer: PairwiseEvaluationAnswer | RubricAnswerFormat | None
        if isinstance(forward_answer, RubricAnswerFormat) and isinstance(reversed_canonical, RubricAnswerFormat):
            parent_answer = forward_answer.merge_with_canonicalized(reversed_canonical)
        elif (
            isinstance(forward_answer, PairwiseEvaluationAnswer)
            and isinstance(reversed_canonical, PairwiseEvaluationAnswer)
            and forward_answer.probabilities
            and reversed_canonical.probabilities
        ):
            parent_answer = forward_answer.averaged_with(reversed_canonical)
        else:
            answer_source = reversed_canonical if use_reversed else forward_answer
            if answer_source is None:
                parent_answer = None
            else:
                parent_answer = answer_source.model_copy(update={"winner": final_winner})

        return self._build_result(
            query,
            game,
            answer=parent_answer,
            usage=a_vs_b_result.usage + b_vs_a_result.usage if a_vs_b_result.usage and b_vs_a_result.usage else None,
            a_vs_b_result=a_vs_b_result,
            b_vs_a_result=b_vs_a_result,
        )

    async def _augment_judgment(self, result: T_Result, query: Query, evaluable: Evaluable) -> T_Result:
        """Adds checks that need their own LLM calls.

        It runs only after a successful evaluation.
        """
        return result

    def _canonicalize_pairwise_answer(
        self,
        answer: PairwiseEvaluationAnswer | RubricAnswerFormat | None,
    ) -> PairwiseEvaluationAnswer | RubricAnswerFormat | None:
        if answer is None:
            return None
        return answer.swap_perspective()

    def _get_game_margin(self, result: PairwiseGameEvaluatorResult) -> float:
        if isinstance(result.answer, RubricAnswerFormat):
            return result.answer.margin
        if result.winner == "A":
            return 1.0
        if result.winner == "B":
            return -1.0
        return 0.0

    def _prepare_evaluables(self, query: Query) -> list[Evaluable]:
        return list(query.answers.values())

    def _build_message(self, query: Query, answer: AgentAnswer) -> LLMInputPrompt:
        for field in ("tool_calls", "files"):
            if getattr(answer, field) and not self.__is_in_prompt(f"answer.{field}"):
                warn_once(
                    f"The {self.name} evaluator does not show the {field} of an answer to the judge, because its prompt "
                    f"does not use `answer.{field}`."
                )
        documents = self._filter_documents(query)
        context = {"query": query, "answer": answer, "documents": documents}
        user_message = self.user_prompt.render(**context)
        system_prompt = self.system_prompt.render(**context) if self.system_prompt else None
        return LLMInputPrompt(
            system_prompt=system_prompt,
            user_message=user_message,
        )

    def _build_message_pairwise(self, query: Query, game: PairwiseGame) -> LLMInputPrompt:
        documents = self._filter_documents(query)
        context = {"query": query, "game": game, "documents": documents}
        user_message = self.user_prompt.render(**context)
        system_prompt = self.system_prompt.render(**context) if self.system_prompt else None
        return LLMInputPrompt(
            system_prompt=system_prompt,
            user_message=user_message,
        )

    @classmethod
    def from_config(cls, config: T_AnswerConfig, llm_provider: BaseLLMProvider):
        return cls(config, llm_provider)

    def _filter_documents(self, query: Query) -> list[Document]:
        if not (
            self.config.include_raw_documents
            or self.config.include_relevance_score
            or self.config.include_relevance_reasoning
        ):
            return []
        if self.config.include_raw_documents and not self.__is_in_prompt("documents", "query.retrieved_docs"):
            warn_once(
                f"The {self.name} evaluator does not show the documents to the judge, because its prompt does not use "
                "`documents`."
            )
        documents = self._select_documents(query)
        if self.config.include_relevance_score and documents and not any(d.evaluation for d in documents):
            warn_once(
                f"`include_relevance_score` is set in the {self.name} evaluator, but at least one retrieved document "
                "doesn't have a score. Run a retrieval evaluator first."
            )
        elif documents and not (
            self.config.user_prompt or self.config.include_raw_documents or any(d.evaluation for d in documents)
        ):
            warn_once(
                f"The {self.name} evaluator does not show the documents to the judge, because they have no evaluations. "
                "Run a retrieval evaluator first, or set `include_raw_documents=True`."
            )
        return documents

    def __is_in_prompt(self, *names: str) -> bool:
        prompts = [prompt for prompt in (self.system_prompt, self.user_prompt) if prompt]
        return any(name in get_placeholders(prompt) for prompt in prompts for name in names)

    def _select_documents(self, query: Query) -> list[Document]:
        """Returns the documents for the prompt, each with the evaluation of only one retrieval evaluator."""
        threshold, is_included = self.config.document_relevance_threshold, self.config.document_filter
        evaluator_name = self.__find_retrieval_evaluator(query)
        documents = []
        for document in query.retrieved_docs.values():
            evaluations = {name: result for name, result in document.evaluations.items() if name == evaluator_name}
            score = evaluations[evaluator_name].score if evaluator_name in evaluations else None
            if threshold is not None and (score is None or score < threshold):
                continue
            if is_included is None or is_included(document):
                documents.append(document.model_copy(update={"evaluations": evaluations}))
        if not documents and (query.retrieved_docs or self.config.include_raw_documents):
            warn_once(
                f"No relevant documents were retrieved for the query {query.qid}. "
                "No documents will be provided to the Answer Evaluator."
            )
        return documents

    def __find_retrieval_evaluator(self, query: Query) -> str | None:
        documents = query.retrieved_docs.values()
        names = list(dict.fromkeys(n for d in documents for n, result in d.evaluations.items() if not result.failed))
        if chosen_name := self.config.retrieval_evaluator_name:
            if names and chosen_name not in names:
                warn_once(
                    f"The documents have no evaluations from {chosen_name}. They have evaluations from "
                    f"{', '.join(names)}. Change `retrieval_evaluator_name` in the {self.name} evaluator."
                )
            return chosen_name
        if len(names) > 1:
            warn_once(
                f"The documents have evaluations from {', '.join(names)}. The {self.name} evaluator uses {names[0]}. "
                "Choose another one with `retrieval_evaluator_name`."
            )
        return names[0] if names else None


class AnswerEvaluatorFactory:
    registry: ClassVar[dict[AnswerEvaluatorTypes, type[BaseAnswerEvaluator]]] = {}

    @classmethod
    def register(cls, name: AnswerEvaluatorTypes) -> Callable:
        def inner_wrapper(wrapped_class: type[BaseAnswerEvaluator]):
            if name in cls.registry:
                logger.warning(f"Overwriting {name} in registry")
            cls.registry[name] = wrapped_class
            return wrapped_class

        return inner_wrapper

    @classmethod
    def create(
        cls,
        evaluator_name: AnswerEvaluatorTypes,
        llm_provider: BaseLLMProvider | str,
        config: BaseAnswerEvaluatorConfig | None = None,
        **kwargs,
    ) -> BaseAnswerEvaluator:
        if isinstance(llm_provider, str):
            provider_kwargs, kwargs = split_llm_provider_kwargs(llm_provider, kwargs)
            llm_provider_instance = get_llm_provider(llm_provider, **provider_kwargs)
        else:
            llm_provider_instance = llm_provider
        config = cls.registry[evaluator_name].get_config_class().build(config, kwargs)
        return cls.registry[evaluator_name].from_config(config, llm_provider_instance)


def get_answer_evaluator(
    evaluator_name: AnswerEvaluatorTypes | str | None = None,
    llm_provider: BaseLLMProvider | str = "openai",
    config: BaseAnswerEvaluatorConfig | None = None,
    **kwargs,
) -> BaseAnswerEvaluator:
    """Creates an answer evaluator.

    To see the names and options of the evaluators, call `describe_evaluators()`.

    Args:
        evaluator_name: The name of the evaluator. Defaults to the name in `config`.
        llm_provider: The LLM provider, or its name.
        config: The options of the evaluator as one object. Use this or `kwargs`.
        **kwargs: The options of the evaluator. If `llm_provider` is a name, also the options of the provider, such
            as `model`.
    """
    if evaluator_name is None and config is not None:
        evaluator_name = config.evaluator_name
    if evaluator_name is None:
        raise ValueError("Either the evaluator_name or a config object must be provided")
    return AnswerEvaluatorFactory.create(
        AnswerEvaluatorTypes(evaluator_name),
        llm_provider=llm_provider,
        config=config,
        **kwargs,
    )
