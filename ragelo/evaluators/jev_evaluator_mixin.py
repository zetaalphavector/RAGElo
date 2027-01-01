from pydantic import BaseModel

from ragelo.llm_providers.base_llm_provider import BaseLLMProvider
from ragelo.llm_providers.jev_provider import JevProvider
from ragelo.types.formats import JevAnswer, JevResponse, LLMResponseType
from ragelo.types.query import Query

JEV_REASONING = "Jev returns probabilities, not reasoning."


class JevEvaluatorMixin:
    """Shared by the evaluators that ask Jev typed questions instead of prompting an LLM."""

    llm_provider: BaseLLMProvider
    config: BaseModel
    unsupported_options: tuple[str, ...] = ()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.llm_provider, JevProvider):
            raise TypeError(f'{type(self).__name__} only works with the "typesafe" and "vercel-jev" LLM providers')
        enabled = [option for option in self.unsupported_options if getattr(self.config, option, False)]
        if enabled:
            raise ValueError(
                f"{type(self).__name__} does not support {', '.join(enabled)}: Jev generates no text and "
                "answers the same request the same way"
            )

    def _batch_key(self, query: Query) -> str:
        """Returns the key of the requests to join.

        The key identifies this query object. The query id is not enough, because two experiments can use the same one.
        """
        return f"{self.name}:{query.qid}:{id(query)}"  # type: ignore[attr-defined]

    @staticmethod
    def _jev_answer(llm_response: LLMResponseType[BaseModel], question: str) -> JevAnswer:
        response = llm_response.parsed_answer
        if not isinstance(response, JevResponse):
            raise TypeError(f"Expected a JevResponse, got {type(response).__name__}")
        return response.answers[question]


class JevRubricEvaluatorMixin(JevEvaluatorMixin):
    """Asks Jev one question for each criterion.

    All the questions are in one request. Jev cannot write a rubric. The queries need one already, or the evaluator needs
    a `rubric_generator` with an LLM.
    """

    unsupported_options = (
        "graduated_scoring",
        "evidence_recall",
        "citation_quality",
        "rich_pairwise_output",
        "include_evidence_in_evaluation",
    )
