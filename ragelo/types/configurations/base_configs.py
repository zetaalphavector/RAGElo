from typing import Any, Self

from jinja2 import Template
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from ragelo.types.results import EvaluationAnswer
from ragelo.types.types import AnswerEvaluatorTypes
from ragelo.utils import get_placeholders, string_to_template


class Configuration(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def reject_unknown_options(cls, options: Any) -> Any:
        if not isinstance(options, dict):
            return options
        known = set(cls.model_fields)
        for field in cls.model_fields.values():
            if isinstance(field.validation_alias, AliasChoices):
                known.update(str(alias) for alias in field.validation_alias.choices)
        if unknown := sorted(options.keys() - known):
            raise TypeError(
                f"{cls.__name__} does not have these options: {', '.join(unknown)}. "
                f"Valid options: {', '.join(sorted(known))}"
            )
        return options

    @classmethod
    def build(cls, config: Self | None, options: dict[str, Any]) -> Self:
        """Returns the config, or a new one with the options.

        Raises:
            ValueError: If there is a config and also options.
        """
        if config is None:
            return cls(**options)
        if options:
            raise ValueError(
                f"The options {', '.join(sorted(options))} have no effect together with `config`. "
                "Set them in the config object."
            )
        return config


class OutputConfig(Configuration):
    model_config = ConfigDict(populate_by_name=True)

    rich_print: bool = Field(default=False, description="Use rich to print colorful outputs.")
    show_results: bool = Field(
        default=False,
        description="Whether to render evaluation result tables and summaries to the console.",
        validation_alias=AliasChoices("show_results", "verbose"),
    )


class BaseConfig(OutputConfig):
    force: bool = Field(
        default=False,
        description="Evaluate again, even if an evaluation already exists.",
    )
    llm_provider_name: str = Field(default="openai", description="The name of the LLM provider to be used.")
    use_progress_bar: bool = Field(
        default=True,
        description="Whether or not to show a progress bar while running the evaluations.",
    )
    n_threads: int = Field(
        default=1,
        ge=1,
        description="The number of parallel LLM calls to use for the evaluation.",
    )


class GuidelinesConfigMixin(BaseConfig):
    guidelines: str | None = Field(
        default=None,
        description="Free-text guidelines from the evaluation author, appended to the system prompt. "
        "They refine how the evidence is weighed and never change the task, the scale or the output format.",
    )


class BaseEvaluatorConfig(GuidelinesConfigMixin):
    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)
    evaluator_name: str | AnswerEvaluatorTypes | None = Field(
        default=None,
        description="The name of the evaluator to use.",
    )
    name: str | None = Field(
        default=None,
        description="The name that the evaluations are stored under. Defaults to the name of the evaluator. An "
        "experiment keeps one evaluation for each name, so evaluators of the same type need different names.",
    )

    system_prompt: Template | str | None = Field(
        default=None,
        description="The system prompt to use for the evaluator.",
    )
    user_prompt: Template | None = Field(
        default=None,
        description=(
            "The user prompt to use for the evaluator. Should contain at least "
            "a {{ query.query }} placeholder for the query's text."
        ),
    )

    result_type: type[EvaluationAnswer] | None = Field(
        default=None,
        description="A custom answer format. The LLM answer will contain these fields in the `answer` of each result.",
    )

    llm_response_schema: type[BaseModel] | None = Field(
        default=None,
        description="The response schema for the LLM. Overrides the schema of the answer format.",
    )

    @field_validator("system_prompt", "user_prompt", mode="before")
    def check_system_prompt_and_user_prompt(cls, v: str | Template | None) -> Template | None:
        if isinstance(v, str):
            return string_to_template(v)
        if isinstance(v, Template) and not hasattr(v, "_ragelo_source"):
            raise ValueError("Pass the prompt as a string. RAGElo cannot read the text of a jinja2.Template")
        return v

    @field_validator("user_prompt", mode="after")
    def validate_query_and_document_placeholders(cls, prompt: Template) -> Template:
        placeholders = get_placeholders(prompt)
        if "query.query" not in placeholders:
            raise ValueError("The user prompt must contain a {{query.query}} placeholder")
        return prompt
