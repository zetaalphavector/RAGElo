import re
from collections.abc import Callable
from typing import ClassVar

from jinja2 import Template
from pydantic import BaseModel, Field, field_validator

from ragelo.types.answer_formats import PairwiseEvaluationAnswer, RubricAnswerFormat, RubricPointwiseAnswerFormat
from ragelo.types.configurations.base_configs import BaseConfig, BaseEvaluatorConfig
from ragelo.types.configurations.generator_configs import RubricConfigMixin
from ragelo.types.evaluables import Document
from ragelo.types.types import AnswerEvaluatorTypes
from ragelo.utils import get_placeholders, string_to_template


class BaseAnswerEvaluatorConfig(BaseEvaluatorConfig):
    include_relevance_score: bool = Field(
        default=False,
        description="Whether to include the relevance score of each document in the prompt. "
        "The rubric evaluators ignore it.",
    )
    include_relevance_reasoning: bool = Field(
        default=True,
        description="Whether to include the reasoning behind each relevance score in the prompt. "
        "The rubric evaluators ignore it.",
    )
    include_raw_documents: bool = Field(
        default=False,
        description="Whether to include the text of the documents in the prompt.",
    )
    retrieval_evaluator_name: str | None = Field(
        default=None,
        description="The retrieval evaluator whose scores and reasoning are used. By default, it is the first one that "
        "evaluated the documents.",
    )
    document_filter: Callable[[Document], bool] | None = Field(
        default=None,
        description="A function that takes a Document and returns whether to include it in the prompt.",
    )
    document_relevance_threshold: int | None = Field(
        default=None,
        description=(
            "The minimum relevance score for a document to be included in the prompt. "
            "By default, all documents are included."
        ),
    )
    required_placeholders: ClassVar[set[str]] = {"query.query"}

    @field_validator("user_prompt", mode="after")
    def validate_user_prompt(cls, prompt: Template | None) -> Template | None:
        if prompt is None:
            return None
        placeholders = {
            re.sub(r"\.(rendered_text|final_response|conversation)$", ".text", p) for p in get_placeholders(prompt)
        }
        missing = sorted(cls.required_placeholders - placeholders)
        if missing:
            raise ValueError(f"The user prompt is missing placeholders: {', '.join(missing)}")
        return prompt


class ContextConfigMixin(BaseConfig):
    max_context_chars: int = Field(
        default=60_000,
        gt=0,
        description="How much context the judge sees, in characters. Tool calls and files each get this limit. In the "
        "rubric evaluators, the documents get it too. Longer text is cut.",
    )


class PairwiseEvaluatorConfig(ContextConfigMixin, BaseAnswerEvaluatorConfig):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.PAIRWISE
    n_games_per_query: int = Field(
        default=100,
        ge=1,
        description="The maximum number of games for each query. Each game needs two LLM calls, one for each order of "
        "the answers.",
    )
    factors: str | None = Field(
        default=(
            "the correctness, helpfulness, completeness, accuracy, depth, and level of detail of their responses"
        ),
        description="What the judge looks at to compare two answers. The rubric evaluators ignore it.",
    )
    required_placeholders: ClassVar[set[str]] = {
        "query.query",
        "game.agent_a_answer.text",
        "game.agent_b_answer.text",
    }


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
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.CUSTOM_PAIRWISE
    user_prompt: Template = Field(
        description=(
            "User prompt to use for the evaluator. Should contain at least a {{ query.query }}, a "
            "{{ game.agent_a_answer.text }}, and a {{ game.agent_b_answer.text }} placeholder. If the answers are "
            "conversations, use `rendered_text` instead of `text`."
        )
    )
    result_type: type[PairwiseEvaluationAnswer] | None = Field(
        default=None,
        description="A custom answer format. It must extend PairwiseEvaluationAnswer.",
    )


class CustomPromptAnswerEvaluatorConfig(BaseAnswerEvaluatorConfig):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.CUSTOM_PROMPT
    system_prompt: Template | None = Field(
        default_factory=lambda: string_to_template(
            "You are a helpful assistant tasked with evaluating the correctness of answers."
        ),
        description="The system prompt to use for the evaluator.",
    )
    user_prompt: Template = Field(
        default_factory=lambda: string_to_template(
            "retrieved documents: {% for document in documents %}{{document.text}}\n{% endfor %} "
            "query: {{query.query}} answer: {{answer.rendered_text}}"
        ),
        description=(
            "The user prompt to use for the evaluator. Should contain at least a {{ query.query }} and "
            "an {{ answer.text }} placeholder. The retrieved documents are in {{ documents }}."
        ),
    )

    required_placeholders: ClassVar[set[str]] = {"query.query", "answer.text"}


class PairwiseDomainExpertEvaluatorConfig(PairwiseEvaluatorConfig):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.DOMAIN_EXPERT
    expert_in: str = Field(description="The field in which the judge is an expert, such as Chemistry.")
    company: str | None = Field(
        default=None,
        description="The company that the judge works for, such as ChemCorp.",
    )


class RubricEvaluatorConfigBase(RubricConfigMixin, ContextConfigMixin, BaseAnswerEvaluatorConfig):
    evidence_recall: bool = Field(
        default=False, description="Add a criterion for how much of the evidence is in the answer."
    )
    citation_quality: bool = Field(
        default=False,
        description="Add a criterion for how well the answer cites its sources. The judge sees "
        "the texts of all the retrieved documents, also without `include_raw_documents`.",
    )
    evidence_snippets: dict[str, list[str]] | None = Field(
        default=None,
        description="The evidence for each query, as a dictionary from `qid` to a list of texts. By default, "
        "the evidence comes from the rubric. If the rubric has none, it is the text of the "
        "retrieved documents.",
    )
    evidence_recall_weight: float = Field(
        default=1.0, ge=0, description="Weight for the evidence recall criterion in the final score."
    )
    citation_quality_weight: float = Field(
        default=1.0, ge=0, description="Weight for the citation quality criterion in the final score."
    )


class RubricPairwiseEvaluatorConfig(RubricEvaluatorConfigBase, PairwiseEvaluatorConfig):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.RUBRIC_PAIRWISE
    llm_response_schema: type[BaseModel] | None = Field(
        default=RubricAnswerFormat,
        description="The response schema for the LLM.",
    )
    include_evidence_in_evaluation: bool = Field(
        default=False,
        description="Show the evidence to the judge, and ask which parts of it the losing answer left out.",
    )
    max_evidence_tokens: int = Field(
        default=2000,
        ge=1,
        description="The maximum length of the evidence in the prompt, in characters and not in tokens.",
    )
    preserve_d: bool = Field(
        default=True,
        description="Let the judge answer D for a criterion if both answers are bad. If False, a tie is always C.",
    )
    rich_pairwise_output: bool = Field(
        default=True,
        description="Ask the judge for more details about each criterion: a score for each answer, how to "
        "improve the losing answer, its types of errors, and the confidence of the judge.",
    )


class RubricPointwiseEvaluatorConfig(RubricEvaluatorConfigBase):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.RUBRIC_POINTWISE
    llm_response_schema: type[BaseModel] | None = Field(
        default=RubricPointwiseAnswerFormat,
        description="The response schema for the LLM.",
    )
    required_placeholders: ClassVar[set[str]] = {"query.query", "answer.text"}
    graduated_scoring: bool = Field(
        default=False,
        description="Use a graduated numeric scale (0 to max_score) instead of binary yes/no fulfillment.",
    )
    max_score: int = Field(
        default=5,
        ge=1,
        description="The maximum score for graduated scoring. Only used when graduated_scoring is True.",
    )


class JevRubricPointwiseEvaluatorConfig(RubricPointwiseEvaluatorConfig):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.JEV_RUBRIC_POINTWISE


class JevRubricPairwiseEvaluatorConfig(RubricPairwiseEvaluatorConfig):
    evaluator_name: AnswerEvaluatorTypes = AnswerEvaluatorTypes.JEV_RUBRIC_PAIRWISE
    rich_pairwise_output: bool = Field(default=False, description="Jev cannot write the rich per-criterion output.")
