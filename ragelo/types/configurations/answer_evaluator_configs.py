from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar

from jinja2 import Template
from pydantic import BaseModel, Field, field_validator

from ragelo.types.answer_formats import PairwiseEvaluationAnswer, RubricAnswerFormat, RubricPointwiseAnswerFormat
from ragelo.types.configurations.base_configs import BaseEvaluatorConfig
from ragelo.types.configurations.generator_configs import RubricConfigMixin
from ragelo.types.evaluables import Document
from ragelo.types.types import AnswerEvaluatorTypes
from ragelo.utils import get_placeholders_and_tags


class BaseAnswerEvaluatorConfig(BaseEvaluatorConfig):
    pairwise: bool = Field(default=False, description="Whether or not to the evaluator is pairwise")
    include_relevance_score: bool = Field(
        default=False,
        description="Whether or not to include the document relevance annotations in the prompt",
    )
    include_relevance_reasoning: bool = Field(
        default=True,
        description=(
            "Whether or not to include the RetrievalEvaluator reasoning for the document relevance in the prompt."
        ),
    )
    include_raw_documents: bool = Field(
        default=False,
        description="Whether or not to include the raw documents in the prompt",
    )
    factors: str | None = Field(
        default=(
            "the correctness, helpfulness, completeness, accuracy, depth, and level of detail of their responses"
        ),
        description="A string containing the factors to be used when evaluating an answer.",
    )
    document_filter: Callable[[Document], bool] | None = Field(
        default=None,
        description=(
            "A function to filter the documents. It should take a Document object and return a boolean "
            "indicating whether the document should be included in the prompt."
        ),
    )
    document_relevance_threshold: int | None = Field(
        default=None,
        description=(
            "The minimum relevance score for a document to be included in the prompt. "
            "By default, all documents are included."
        ),
    )


class PairwiseEvaluatorConfig(BaseAnswerEvaluatorConfig):
    """Configuration for the pairwise evaluator."""

    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.PAIRWISE
    n_games_per_query: int = Field(default=100, description="Maximum number of games to generate for each query")
    pairwise: bool = Field(default=True, description="Whether or not to the evaluator is pairwise")
    required_placeholders: ClassVar[set[str]] = {
        "query.query",
        "game.agent_a_answer.text",
        "game.agent_b_answer.text",
    }

    @field_validator("user_prompt", mode="after")
    def validate_user_prompt(cls, prompt: Template) -> Template:
        placeholders = get_placeholders_and_tags(prompt)
        missing = sorted(cls.required_placeholders - placeholders)
        if missing:
            raise ValueError(f"The user prompt is missing placeholders: {', '.join(missing)}")
        return prompt


class ChatPairwiseEvaluatorConfig(PairwiseEvaluatorConfig):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.CHAT_PAIRWISE


class JevAnswerEvaluatorConfig(BaseAnswerEvaluatorConfig):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.JEV
    answer_grades: list[str] = Field(
        default=[
            "The answer does not answer the question.",
            "The answer answers the question but is not very helpful.",
            "The answer answers the question and is very helpful.",
        ],
        min_length=2,
        description="What each answer score means, from the lowest score (0) to the highest.",
    )


class JevPairwiseEvaluatorConfig(PairwiseEvaluatorConfig):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.JEV_PAIRWISE


class CustomPairwiseEvaluatorConfig(PairwiseEvaluatorConfig):
    """Configuration for a custom pairwise evaluator."""

    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.CUSTOM_PAIRWISE
    user_prompt: Template = Field(
        description=(
            "User prompt to use for the evaluator. Should contain at least a {{ query.query }}, a "
            "{{ game.agent_a_answer.text }}, and a {{ game.agent_b_answer.text }} placeholder."
        )
    )
    result_type: type[PairwiseEvaluationAnswer] | None = Field(
        default=None,
        description="A custom answer format. It must extend PairwiseEvaluationAnswer.",
    )


class CustomPromptAnswerEvaluatorConfig(BaseAnswerEvaluatorConfig):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.CUSTOM_PROMPT
    system_prompt: Template | None = Field(
        default_factory=lambda: Template(
            "You are a helpful assistant tasked with evaluating the correctness of answers."
        ),
        description="The system prompt to use for the evaluator.",
    )
    user_prompt: Template = Field(
        default_factory=lambda: Template(
            "retrieved documents: {% for document in documents %}{{document.text}}\n{% endfor %} "
            "query: {{query.query}} answer: {{answer.text}}"
        ),
        description=(
            "The prompt to be used to evaluate the documents. It should contain a"
            " {{query.query}} and a {{document.text}} and a {{answer.text}} placeholder"
        ),
    )

    @field_validator("user_prompt", mode="after")
    def validate_user_prompt(cls, prompt: Template) -> Template:
        placeholders = get_placeholders_and_tags(prompt)
        required = {"query.query", "answer.text"}
        missing = sorted(required - placeholders)
        if missing:
            raise ValueError(f"The user prompt is missing placeholders: {', '.join(missing)}")
        return prompt


class PairwiseDomainExpertEvaluatorConfig(PairwiseEvaluatorConfig):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.DOMAIN_EXPERT
    expert_in: str = Field(description="What the LLM should mimic being an expert in.")
    company: str | None = Field(
        default=None,
        description="Name of the company or organization that the user that "
        "submitted the query works for. that the domain belongs to. "
        "(e.g.: ChemCorp, CS Inc.)",
    )


class RubricEvaluatorConfigBase(RubricConfigMixin, PairwiseDomainExpertEvaluatorConfig):
    evidence_recall: bool = Field(default=False, description="Enable evidence recall scoring as a built-in criterion.")
    citation_quality: bool = Field(
        default=False, description="Enable citation quality scoring as a built-in criterion."
    )
    evidence_snippets: dict[str, list[str]] | None = Field(
        default=None,
        description="Override evidence snippets per query ID. Maps qid to a list of text snippets.",
    )
    evidence_recall_weight: float = Field(
        default=1.0, description="Weight for the evidence recall criterion in the final score."
    )
    citation_quality_weight: float = Field(
        default=1.0, description="Weight for the citation quality criterion in the final score."
    )
    max_context_chars: int = Field(
        default=60_000,
        gt=0,
        description="How much context the judge sees, in characters. Documents, tool calls and files each get this "
        "limit. Longer text is cut.",
    )


class RubricPairwiseEvaluatorConfig(RubricEvaluatorConfigBase):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.RUBRIC_PAIRWISE
    llm_response_schema: type[BaseModel] | None = Field(
        default=RubricAnswerFormat,
        description="The response schema for the LLM.",
    )
    include_evidence_in_evaluation: bool = Field(
        default=False,
        description="Include evidence snippets in the pairwise evaluation prompt for evidence-grounded evaluation.",
    )
    max_evidence_tokens: int = Field(
        default=2000,
        description="Maximum character budget for evidence snippets in the evaluation prompt.",
    )
    preserve_d: bool = Field(
        default=True,
        description="Preserve D (both-bad) as distinct from C (tied-good) at criterion level.",
    )
    rich_pairwise_output: bool = Field(
        default=True,
        description="Request richer diagnostic fields (score_a, score_b, loser_fix, failure_tags, confidence) "
        "from the LLM judge. When False, only basic fields are requested.",
    )


class RubricPointwiseEvaluatorConfig(RubricEvaluatorConfigBase):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.RUBRIC_POINTWISE
    llm_response_schema: type[BaseModel] | None = Field(
        default=RubricPointwiseAnswerFormat,
        description="The response schema for the LLM.",
    )
    pairwise: bool = False
    required_placeholders: ClassVar[set[str]] = {"query.query", "answer.text"}
    graduated_scoring: bool = Field(
        default=False,
        description="Use a graduated numeric scale (0 to max_score) instead of binary yes/no fulfillment.",
    )
    max_score: int = Field(
        default=5,
        description="The maximum score for graduated scoring. Only used when graduated_scoring is True.",
    )


class JevRubricPointwiseEvaluatorConfig(RubricPointwiseEvaluatorConfig):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.JEV_RUBRIC_POINTWISE


class JevRubricPairwiseEvaluatorConfig(RubricPairwiseEvaluatorConfig):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.JEV_RUBRIC_PAIRWISE
    rich_pairwise_output: bool = Field(default=False, description="Jev cannot write the rich per-criterion output.")
