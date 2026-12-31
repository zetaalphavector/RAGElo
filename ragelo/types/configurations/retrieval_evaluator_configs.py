from __future__ import annotations

from jinja2 import Template
from pydantic import BaseModel, Field, field_validator

from ragelo.types.configurations.base_configs import BaseConfig, BaseEvaluatorConfig
from ragelo.types.configurations.generator_configs import RubricConfigMixin
from ragelo.types.types import RetrievalEvaluatorTypes
from ragelo.utils import get_placeholders_and_tags, string_to_template


class FewShotExample(BaseModel):
    """A few-shot example used in the few-shot retrieval evaluator.
    Args:
        passage str: The passage of the example.
        query str: The query of the example.
        relevance int: The relevance of the example.
        reasoning str: The reasoning behind the relevance
    """

    passage: str
    query: str
    relevance: int
    reasoning: str


class BaseRetrievalEvaluatorConfig(BaseEvaluatorConfig):
    user_prompt: Template | None = Field(
        default=None,
        description="The user prompt to use for the evaluator. Should contain at least a {{ query.query }} and a {{ document.text }} placeholder for the query and the document text.",
    )

    relevance_grades: list[str] | None = Field(
        default=None,
        description="What each relevance score means, from the lowest score (0) to the highest. Replaces the "
        "evaluator's own 0 to 2 grades, so four grades make the evaluator score from 0 to 3.",
    )

    @field_validator("relevance_grades", mode="after")
    def validate_relevance_grades(cls, grades: list[str] | None) -> list[str] | None:
        if grades is not None and len(grades) < 2:
            raise ValueError("relevance_grades needs at least two grades")
        return grades

    @field_validator("user_prompt", mode="after")
    def validate_user_prompt(cls, prompt: Template | None) -> Template | None:
        if prompt is None:
            return prompt
        if isinstance(prompt, str):
            prompt = string_to_template(prompt)
        placeholders = get_placeholders_and_tags(prompt)
        if "query.query" not in placeholders:
            raise ValueError("The user prompt must contain a {{ query.query }} placeholder")
        if "document.text" not in placeholders:
            raise ValueError("The user prompt must contain a {{ document.text }} placeholder")
        return prompt


class JevDocumentConfigMixin(BaseConfig):
    max_document_chars: int = Field(
        default=30_000,
        gt=0,
        description="Documents longer than this are cut to their first characters before Jev sees them. Jev "
        "rejects prose beyond about 83,000 characters and number-dense text beyond about 38,000.",
    )


class ReasonerEvaluatorConfig(BaseRetrievalEvaluatorConfig):
    evaluator_name: str | RetrievalEvaluatorTypes = RetrievalEvaluatorTypes.REASONER


class JevRetrievalEvaluatorConfig(JevDocumentConfigMixin, ReasonerEvaluatorConfig):
    evaluator_name: str | RetrievalEvaluatorTypes = RetrievalEvaluatorTypes.JEV
    boolean_question: bool = Field(
        default=True,
        description="Ask Jev one yes/no question: would this document be used in a report on the topic of the "
        "query? The score is the probability of a yes, scaled to the highest grade. To ask another "
        "question, set system_prompt. If False, Jev picks one of the relevance grades.",
    )


class DomainExpertEvaluatorConfig(BaseRetrievalEvaluatorConfig):
    evaluator_name: str | RetrievalEvaluatorTypes = RetrievalEvaluatorTypes.DOMAIN_EXPERT
    expert_in: str = Field(description="The field in which the judge is an expert, such as Chemistry.")
    domain_short: str | None = Field(
        default=None,
        description="People outside the company who also use the retrieval system, such as chemists.",
    )
    company: str | None = Field(
        default=None,
        description="The company that the judge works for, such as ChemCorp.",
    )


class RubricCoverageEvaluatorConfig(RubricConfigMixin, BaseRetrievalEvaluatorConfig):
    evaluator_name: str | RetrievalEvaluatorTypes = RetrievalEvaluatorTypes.RUBRIC_COVERAGE
    graduated_scoring: bool = Field(
        default=False,
        description="Score each criterion on a 0 to max_score scale, with a reasoning per criterion, "
        "instead of a yes/no addressed flag.",
    )
    max_score: int = Field(
        default=2,
        ge=1,
        description="The top of the per-criterion scale. Only used when graduated_scoring is True.",
    )


class CustomPromptEvaluatorConfig(BaseRetrievalEvaluatorConfig):
    evaluator_name: str | RetrievalEvaluatorTypes = RetrievalEvaluatorTypes.CUSTOM_PROMPT
    user_prompt: Template | None = Field(
        default=...,
        description=(
            "The user prompt to be used to evaluate the documents. "
            "It should contain at least a {{query.query}} and a {{document.text}} placeholder"
        ),
    )


class FewShotEvaluatorConfig(BaseRetrievalEvaluatorConfig):
    evaluator_name: str | RetrievalEvaluatorTypes = RetrievalEvaluatorTypes.FEW_SHOT

    few_shots: list[FewShotExample] = Field(
        default_factory=list,
        description="A list of few-shot examples to be used in the prompt",
    )
    few_shot_assistant_answer: Template | None = Field(
        default=None,
        description="How the answer of each example is written in the prompt. It should contain at least a "
        "{{ relevance }} placeholder, and can contain a {{ reasoning }} placeholder.",
    )

    @field_validator("few_shot_assistant_answer", mode="before")
    def string_to_template_few_shot_assistant_answer(cls, prompt: str | None) -> Template | None:
        if prompt is None:
            return prompt
        return string_to_template(prompt)

    @field_validator("few_shot_assistant_answer", mode="after")
    def validate_few_shot_assistant_answer(cls, prompt: Template | None) -> Template | None:
        if prompt is None:
            return prompt
        placeholders = get_placeholders_and_tags(prompt)
        if "relevance" not in placeholders:
            raise ValueError("The few_shot_assistant_answer must contain a {{ relevance }} placeholder")
        return prompt


class RDNAMEvaluatorConfig(BaseRetrievalEvaluatorConfig):
    evaluator_name: str | RetrievalEvaluatorTypes = RetrievalEvaluatorTypes.RDNAM
    annotator_role: str | None = Field(
        default=None,
        description="A first sentence for the prompt that says who the judge is, such as 'You are a search "
        "quality rater evaluating the relevance of web pages.'",
    )
    use_aspects: bool = Field(
        default=False,
        description="Ask the judge for two other scores before the final one: M (does the document match the "
        "intent of the query?) and T (is it trustworthy?).",
    )
    use_multiple_annotators: bool = Field(
        default=False,
        description="Evaluate every document five times, independently, and average the scores.",
    )


class JevRDNAMEvaluatorConfig(JevDocumentConfigMixin, RDNAMEvaluatorConfig):
    evaluator_name: str | RetrievalEvaluatorTypes = RetrievalEvaluatorTypes.JEV_RDNAM


class JevRubricCoverageEvaluatorConfig(JevDocumentConfigMixin, RubricCoverageEvaluatorConfig):
    evaluator_name: str | RetrievalEvaluatorTypes = RetrievalEvaluatorTypes.JEV_RUBRIC_COVERAGE
