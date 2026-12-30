from __future__ import annotations

from contextlib import suppress
from functools import lru_cache
from typing import Any, ClassVar, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError, computed_field, create_model, field_serializer, field_validator
from pydantic.json_schema import SkipJsonSchema

from ragelo.types.answer_formats import (
    AnswerEvaluationAnswer,
    EvaluationAnswer,
    PairwiseEvaluationAnswer,
    RDNAMEvaluationAnswer,
    RetrievalEvaluationAnswer,
    RubricAnswerFormat,
    RubricCoverageAnswerFormat,
    RubricPointwiseAnswerFormat,
)
from ragelo.types.formats import LLMUsage


def _load_as(answer_format: type[EvaluationAnswer], answer: dict[str, Any]) -> EvaluationAnswer:
    """Builds an answer and keeps its extra fields.

    Extra fields come from a custom format. The class of that format is not known when a file is loaded.
    """
    fields = {name: value for name, value in answer.items() if name not in answer_format.model_computed_fields}
    if fields.keys() <= answer_format.model_fields.keys():
        return answer_format.model_validate(fields)
    return _allow_extra_fields(answer_format).model_validate(fields)


@lru_cache
def _allow_extra_fields(answer_format: type[EvaluationAnswer]) -> type[EvaluationAnswer]:
    return create_model(answer_format.__name__, __base__=answer_format, __cls_kwargs__={"extra": "allow"})


class EvaluatorResult(BaseModel):
    """Generic class with the results of an evaluator.
    Args:
        qid str: The query ID to which the result corresponds.
        evaluator_name str: The name of the evaluator that produced this result.
        exception Optional[str]: Any exception captured during evaluation.
        answer: The LLM-generated evaluation content (without metadata).
    """

    answer_formats: ClassVar[tuple[type[EvaluationAnswer], ...]] = ()

    qid: SkipJsonSchema[str] = Field(description="The query ID to which the result corresponds.")
    evaluator_name: SkipJsonSchema[str] = Field(description="The name of the evaluator that produced this result.")
    exception: SkipJsonSchema[str | None] = Field(
        default=None, description="Any exception captured during evaluation."
    )
    answer: EvaluationAnswer | None = Field(default=None, description="The LLM-generated evaluation content.")
    fingerprint: SkipJsonSchema[str | None] = Field(
        default=None,
        description="Identifies the prompts, the model and the rubric behind the answer. "
        "The evaluator evaluates again if one of them changes.",
    )
    usage: SkipJsonSchema[LLMUsage | None] = Field(
        default=None,
        description="The tokens billed for the LLM calls behind this result. A pairwise game adds up "
        "both answer orders. Rubric generation and the evidence recall and citation quality checks are not counted.",
    )

    @property
    def failed(self) -> bool:
        return self.exception is not None or self.answer is None

    @field_validator("answer", mode="before")
    @classmethod
    def load_answer(cls, answer: Any) -> Any:
        """Builds the answer from saved fields."""
        if not isinstance(answer, dict):
            return answer
        name = answer.get("answer_format")
        for answer_format in cls.answer_formats:
            if name == answer_format.model_fields["answer_format"].default:
                return _load_as(answer_format, answer)
            if name is None:
                with suppress(ValidationError):
                    return _load_as(answer_format, answer)
        return _load_as(EvaluationAnswer, answer)

    @field_serializer("answer")
    def serialize_answer(self, answer: EvaluationAnswer | None, _info) -> dict[str, Any] | None:
        """Serialize the answer field using its actual runtime type, not the base type."""
        if answer is None:
            return None
        # Use the actual class's model_dump to get all fields
        return answer.model_dump()

    def flatten(self) -> dict[str, Any]:
        """Returns the result as one row of a table.

        The row contains the fields of the answer, except lists and dictionaries.
        """
        columns = ("qid", "evaluator_name", "did", "agent", "agent_a", "agent_b", "winning_agent", "exception")
        answer = self.answer.model_dump(exclude={"answer_format"}, exclude_none=True) if self.answer else {}
        return {
            **{name: getattr(self, name, None) for name in columns},
            **{name: value for name, value in answer.items() if not isinstance(value, (dict, list))},
        }

    def strigify_answer(self) -> str:
        return self.model_dump_json(indent=4)


class RetrievalEvaluatorResult(EvaluatorResult):
    """Results of a retrieval evaluator.
    Args:
        did str: The document ID to which the result corresponds.
        answer: The LLM-generated evaluation with score and reasoning (typically RetrievalEvaluationAnswer).
    """

    did: SkipJsonSchema[str] = Field(description="The document ID to which the result corresponds.")
    answer_formats: ClassVar[tuple[type[EvaluationAnswer], ...]] = (
        RetrievalEvaluationAnswer,
        RubricCoverageAnswerFormat,
    )

    @property
    def score(self) -> float | int | None:
        """Convenience property to access the score from the nested answer."""
        if self.answer and hasattr(self.answer, "score"):
            return self.answer.score  # type: ignore
        return None

    @property
    def reasoning(self) -> str | None:
        """Convenience property to access the reasoning from the nested answer."""
        if self.answer and hasattr(self.answer, "reasoning"):
            return self.answer.reasoning  # type: ignore
        return None

    def strigify_answer(self) -> str:
        if self.answer and hasattr(self.answer, "score") and hasattr(self.answer, "reasoning"):
            return f"Score: {self.answer.score}\nReasoning: {self.answer.reasoning}"  # type: ignore
        return "No answer available"


class AnswerEvaluatorResult(EvaluatorResult):
    """Results of an answer evaluator for a single agent answer.
    Args:
        agent str: The agent that provided the answer.
        answer: The LLM-generated evaluation with score and reasoning (typically AnswerEvaluationAnswer).
    """

    agent: SkipJsonSchema[str] = Field(description="The agent that provided the answer.")
    answer_formats: ClassVar[tuple[type[EvaluationAnswer], ...]] = (
        RubricPointwiseAnswerFormat,
        AnswerEvaluationAnswer,
    )

    @property
    def score(self) -> int | None:
        """Convenience property to access the score from the nested answer."""
        if self.answer and hasattr(self.answer, "score"):
            return self.answer.score  # type: ignore
        return None

    @property
    def reasoning(self) -> str | None:
        """Convenience property to access the reasoning from the nested answer."""
        if self.answer and hasattr(self.answer, "reasoning"):
            return self.answer.reasoning  # type: ignore
        return None

    def strigify_answer(self) -> str:
        if self.answer and hasattr(self.answer, "score") and hasattr(self.answer, "reasoning"):
            return f"Score: {self.answer.score}\nReasoning: {self.answer.reasoning}"  # type: ignore
        return "No answer available"


class PairwiseGameEvaluatorResult(EvaluatorResult):
    """Results of a pairwise game evaluator.
    Args:
        agent_a str: The first agent that provided the answer.
        agent_b str: The second agent that provided the answer. In `answer` and `winner`, "A" is `agent_a` and "B"
            is `agent_b`. Their order can differ from the order in the call. `winning_agent` is the name of the winner.
        answer: The LLM-generated pairwise evaluation (typically PairwiseEvaluationAnswer).
    """

    agent_a: SkipJsonSchema[str]
    agent_b: SkipJsonSchema[str]
    answer_formats: ClassVar[tuple[type[EvaluationAnswer], ...]] = (RubricAnswerFormat, PairwiseEvaluationAnswer)
    answer: PairwiseEvaluationAnswer | RubricAnswerFormat | None = None
    a_vs_b_result: PairwiseGameEvaluatorResult | None = None
    b_vs_a_result: PairwiseGameEvaluatorResult | None = None

    @property
    def answer_a_analysis(self) -> str | None:
        """Convenience property to access answer_a_analysis from the nested answer."""
        if isinstance(self.answer, PairwiseEvaluationAnswer):
            return self.answer.answer_a_analysis
        return None

    @property
    def answer_b_analysis(self) -> str | None:
        """Convenience property to access answer_b_analysis from the nested answer."""
        if isinstance(self.answer, PairwiseEvaluationAnswer):
            return self.answer.answer_b_analysis
        return None

    @property
    def comparison_reasoning(self) -> str | None:
        """Convenience property to access comparison_reasoning from the nested answer."""
        if isinstance(self.answer, PairwiseEvaluationAnswer):
            return self.answer.comparison_reasoning
        return None

    @property
    def winner(self) -> Literal["A", "B", "C"] | None:
        """Convenience property to access winner from the nested answer."""
        if isinstance(self.answer, (PairwiseEvaluationAnswer, RubricAnswerFormat)):
            return self.answer.winner
        return None

    @property
    def winning_agent(self) -> str | None:
        """The name of the agent that won, or None for a tie."""
        return {"A": self.agent_a, "B": self.agent_b}.get(self.winner or "")

    def strigify_answer(self) -> str:
        if isinstance(self.answer, PairwiseEvaluationAnswer):
            return f"""Answer A Analysis: {self.answer.answer_a_analysis}
Answer B Analysis: {self.answer.answer_b_analysis}
Comparison Reasoning: {self.answer.comparison_reasoning}
Winner: {self.winning_agent or "tie"}"""
        if isinstance(self.answer, RubricAnswerFormat):
            return f"Winner: {self.winning_agent or 'tie'}"
        return "No answer available"

    @computed_field
    @property
    def game_id(self) -> str:
        """The ID of the pairwise game."""
        sorted_agents = sorted([self.agent_a, self.agent_b])
        return f"{sorted_agents[0]}-{sorted_agents[1]}"


class EloTournamentResult(BaseModel):
    """A class to store the results of an Elo tournament between multiple agents."""

    evaluator_name: str = "EloTournament"
    agents: list[str]
    scores: dict[str, float]
    games_played: dict[str, int]
    wins: dict[str, int]
    loses: dict[str, int]
    ties: dict[str, int]
    std_dev: dict[str, float]
    total_games: int
    total_tournaments: int


class MetricComparison(BaseModel):
    """Paired comparison of two agents on one metric. Deltas, wins and losses read as agent_b minus agent_a."""

    mean_a: float
    mean_b: float
    p_value: float
    per_query_delta: dict[str, float]

    @computed_field
    @property
    def delta(self) -> float:
        return self.mean_b - self.mean_a

    @computed_field
    @property
    def wins(self) -> int:
        return sum(1 for delta in self.per_query_delta.values() if delta > 0)

    @computed_field
    @property
    def ties(self) -> int:
        return sum(1 for delta in self.per_query_delta.values() if delta == 0)

    @computed_field
    @property
    def losses(self) -> int:
        return sum(1 for delta in self.per_query_delta.values() if delta < 0)


class RetrievalComparisonResult(BaseModel):
    agent_a: str
    agent_b: str
    metrics: dict[str, MetricComparison]


class RDNAMEvaluatorResult(RetrievalEvaluatorResult):
    """Specialized retrieval result for RDNAM (answer is typically RDNAMEvaluationAnswer)."""

    answer_formats: ClassVar[tuple[type[EvaluationAnswer], ...]] = (RDNAMEvaluationAnswer,)

    @property
    def intent_match(self) -> float | None:
        """Convenience property to access intent_match from the nested answer."""
        if self.answer and hasattr(self.answer, "intent_match"):
            return self.answer.intent_match  # type: ignore
        return None

    @property
    def trustworthiness(self) -> float | None:
        """Convenience property to access trustworthiness from the nested answer."""
        if self.answer and hasattr(self.answer, "trustworthiness"):
            return self.answer.trustworthiness  # type: ignore
        return None

    def strigify_answer(self) -> str:
        if (
            self.answer
            and hasattr(self.answer, "score")
            and hasattr(self.answer, "reasoning")
            and hasattr(self.answer, "intent_match")
            and hasattr(self.answer, "trustworthiness")
        ):
            return f"Score: {self.answer.score}\nReasoning: {self.answer.reasoning}\
            Intent Match: {self.answer.intent_match}\nTrustworthiness: {self.answer.trustworthiness}"
        return "No answer available"


T_Result = TypeVar("T_Result", bound=EvaluatorResult)
