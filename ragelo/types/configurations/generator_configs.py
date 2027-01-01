from typing import Literal

from pydantic import Field

from ragelo.types.answer_formats import Criterion
from ragelo.types.configurations.base_configs import GuidelinesConfigMixin

RubricSource = Literal["documents", "reference_answer"]


class RubricGeneratorConfig(GuidelinesConfigMixin):
    expert_in: str | None = Field(
        default=None, description="The field in which the LLM is an expert, such as Chemistry."
    )
    company: str | None = Field(
        default=None,
        description="The company that the LLM works for, such as ChemCorp.",
    )
    n_criteria: int = Field(default=5, ge=1, description="The number of criteria to write.")
    source: RubricSource = Field(
        default="documents",
        description="What the criteria are generated from: 'documents' (the retrieved documents of the query) "
        "or 'reference_answer' (`query.reference_answer`). With 'documents', the criteria only "
        "cover what the retrievers found.",
    )
    documents_limit: int = Field(
        default=20,
        ge=1,
        description="The maximum number of retrieved documents in the prompt, best scores first. Only used with"
        " the 'documents' source.",
    )
    with_evidence: bool = Field(
        default=True,
        description="Ask for the document IDs or answer passages that support each criterion. The answer "
        "evaluators use them for evidence recall. Turn it off if you use the rubric to evaluate "
        "documents.",
    )


class RubricConfigMixin(GuidelinesConfigMixin):
    """The rubric-generation settings shared by every evaluator that grades against `query.rubric`."""

    expert_in: str | None = Field(
        default=None, description="The field in which the judge is an expert, such as Chemistry."
    )
    company: str | None = Field(
        default=None,
        description="The company that the judge works for, such as ChemCorp.",
    )
    n_criteria: int = Field(
        default=5, ge=1, description="The number of criteria to generate for a query without a rubric."
    )
    rubrics: dict[str, list[Criterion]] | None = Field(
        default=None,
        description=(
            "Your own criteria for each query, as a dictionary from `qid` to a list of Criterion "
            "objects. They replace the criteria that a query already has. RAGElo generates criteria only for "
            "the queries without any."
        ),
    )
    rubric_source: RubricSource = Field(
        default="documents",
        description="What missing criteria are generated from: 'documents' (the retrieved documents of the "
        "query) or 'reference_answer' (`query.reference_answer`).",
    )
    rubric_documents_limit: int = Field(
        default=20,
        ge=1,
        description="The maximum number of retrieved documents used to generate criteria, best scores first.",
    )
