from __future__ import annotations

import logging
import warnings
from typing import Any, ClassVar, Generic, Self

from pydantic import BaseModel, computed_field, field_validator, model_validator

from ragelo.types.results import (
    AnswerEvaluatorResult,
    EvaluatorResult,
    PairwiseGameEvaluatorResult,
    RetrievalEvaluatorResult,
    T_Result,
    get_game_id,
)

logger = logging.getLogger(__name__)


class ChatMessage(BaseModel):
    sender: str
    content: str

    def __str__(self) -> str:
        return f"{self.sender}: {self.content}"


class Evaluable(BaseModel, Generic[T_Result]):
    """Base class for documents, answers and games.

    Attributes:
        qid: The id of the query.
        evaluations: The evaluations, by the name of the evaluator.
        metadata: Values that you can use in a prompt.
    """

    result_type: ClassVar[type[EvaluatorResult]]
    qid: str
    metadata: dict[str, Any] | None = None
    evaluations: dict[str, T_Result] = {}

    @field_validator("qid", mode="before")
    def qid_into_string(cls, v):
        if not isinstance(v, str):
            try:
                v = str(v)
            except ValueError:
                raise ValueError("qid must be a string or convertible to a string")
        return v

    def add_metadata(self, metadata: dict[str, Any] | None):
        if not metadata:
            return
        if self.metadata is None:
            self.metadata = {}
        for k in metadata:
            if k in self.metadata and self.metadata[k] != metadata[k]:
                logger.warning(
                    f"Metadata {k} for {self.__class__.__name__}"
                    " is being overwritten!\n"
                    f"Old metadata: {self.metadata[k]}\n"
                    f"New metadata: {metadata[k]}\n"
                )
            self.metadata[k] = metadata[k]


class Document(Evaluable[RetrievalEvaluatorResult]):
    """A document retrieved by an agent.

    Attributes:
        did: The id of the document.
        text: The text of the document.
        retrieved_by: The score from each agent that retrieved the document.
    """

    result_type: ClassVar[type[EvaluatorResult]] = RetrievalEvaluatorResult
    did: str
    text: str
    retrieved_by: dict[str, float] = {}

    @field_validator("did", mode="before")
    def did_into_string(cls, v):
        if not isinstance(v, str):
            try:
                v = str(v)
            except ValueError:
                raise ValueError("did must be a string or convertible to a string")
        return v

    def add_retrieved_by(self, agent: str, score: float | None = None, force: bool = False):
        """Adds the score of an agent that retrieved the document."""
        if force or agent not in self.retrieved_by:
            self.retrieved_by[agent] = 1.0 if score is None else float(score)

    def __str__(self) -> str:
        if len(self.text) > 100:
            return f"{self.did}: {self.text[:100]}..."
        return f"{self.did}: {self.text}"

    @classmethod
    def build(
        cls,
        document: Self | str,
        qid: str | None = None,
        did: str | None = None,
        retrieved_by: dict[str, float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Self:
        """Assembles a Document object from a string or a Document object."""
        retrieved_by = retrieved_by or {}
        if isinstance(document, str):
            if qid is None:
                raise ValueError("qid must be provided if document is a string")
            if metadata:
                valid_id_fields = ["did", "doc_id", "document_id", "id", "_id"]
                valid_id_fields = [f for f in valid_id_fields if f in metadata]
                if valid_id_fields:
                    did = metadata[valid_id_fields[0]]
            did = did or "<no_did>"
            document = cls(qid=qid, did=did, text=document, retrieved_by=retrieved_by)
        elif metadata:
            document = document.model_copy(update={"metadata": dict(document.metadata or {})})
        document.add_metadata(metadata)
        return document

    @classmethod
    def assemble_document(
        cls,
        document: Self | str,
        qid: str | None = None,
        did: str | None = None,
        retrieved_by: dict[str, float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Self:
        retrieved_by = retrieved_by or {}
        warnings.warn("assemble_document() is deprecated, use build() instead", DeprecationWarning, stacklevel=2)
        return cls.build(document, qid, did=did, retrieved_by=retrieved_by, metadata=metadata)

    @property
    def evaluation(self):
        """Returns the first evaluation that did not fail."""
        return next((evaluation for evaluation in self.evaluations.values() if not evaluation.failed), None)

    @staticmethod
    def assemble_documents(
        documents: list,
        qid: str,
        metadata: list[dict[str, Any]] | list[None] | None = None,
    ) -> dict[str, Document]:
        """Assembles a list of Document objects from a list of strings or Document objects."""
        assembled_docs: dict[str, Document] = {}
        if metadata and len(documents) != len(metadata):
            raise ValueError("The number of documents and document metadata do not match")
        if not metadata:
            metadata = [None] * len(documents)

        for idx, (doc, m) in enumerate(zip(documents, metadata)):
            doc_obj = Document.build(doc, qid, metadata=m)
            if doc_obj.did == "<no_did>":
                doc_obj.did = f"doc_{idx}"
            assembled_docs[doc_obj.did] = doc_obj
        return assembled_docs


class ToolCall(BaseModel):
    """A tool call made by an agent.

    Attributes:
        name: The name of the tool.
        input: The input of the call.
        result: The result of the call. Use None if you did not record it.
    """

    name: str
    input: dict[str, Any] | str
    result: str | None = None


class AgentAnswer(Evaluable[AnswerEvaluatorResult]):
    """The answer of an agent to a query.

    It has either a text or a conversation.

    Attributes:
        agent: The name of the agent.
        text: The text of the answer.
        conversation: The messages between the user and the agent.
        tool_calls: The tool calls of the agent, in order. Use None if you did not record them. Use [] if there
            were none.
        files: The files written by the agent. `did` is the file name. Use None if you did not record them. Use []
            if there were none.
    """

    result_type: ClassVar[type[EvaluatorResult]] = AnswerEvaluatorResult
    agent: str
    text: str | None = None
    conversation: list[ChatMessage] | None = None
    tool_calls: list[ToolCall] | None = None
    files: list[Document] | None = None

    @field_validator("conversation", mode="before")
    @classmethod
    def accept_sender_content_pairs(cls, conversation: Any) -> Any:
        if not conversation:
            return conversation
        return [
            (
                message
                if isinstance(message, (dict, ChatMessage))
                else ChatMessage(sender=message[0], content=message[1])
            )
            for message in conversation
        ]

    @property
    def rendered_text(self) -> str:
        if self.text is not None:
            return self.text
        if self.conversation:
            return "\n".join(str(msg) for msg in self.conversation)
        return ""

    @property
    def final_response(self) -> str:
        if self.text is not None:
            return self.text
        if not self.conversation:
            return ""
        assistant_labels = {"assistant", "bot"}
        assistant_messages = [msg for msg in self.conversation if msg.sender.lower() in assistant_labels]
        if assistant_messages:
            return assistant_messages[-1].content
        return self.conversation[-1].content

    @model_validator(mode="before")
    @classmethod
    def one_of_text_or_conversation(cls, values):
        text = values.get("text")
        conversation = values.get("conversation")
        if text is None and conversation is None:
            raise ValueError("Either text or conversation must be provided")

        if text is not None and conversation is not None:
            raise ValueError("Only one of text or conversation must be provided")
        return values

    @classmethod
    def assemble_answer(
        cls,
        answer: Self | str,
        qid: str,
        agent: str = "<no_agent>",
        metadata: dict[str, Any] | None = None,
    ) -> AgentAnswer:
        """Assembles an AgentAnswer object from a string or an AgentAnswer object."""
        if isinstance(answer, str):
            answer = cls(agent=agent, qid=qid, text=answer)
        elif metadata:
            answer = answer.model_copy(update={"metadata": dict(answer.metadata or {})})
        answer.add_metadata(metadata)
        return answer


class PairwiseGame(Evaluable[PairwiseGameEvaluatorResult]):
    """Two answers to the same query, to compare.

    Attributes:
        agent_a_answer: The answer of the first agent.
        agent_b_answer: The answer of the second agent.
    """

    result_type: ClassVar[type[EvaluatorResult]] = PairwiseGameEvaluatorResult
    agent_a_answer: AgentAnswer
    agent_b_answer: AgentAnswer
    reversed: bool = False

    @model_validator(mode="before")
    @classmethod
    def ensure_agent_order(cls, values):
        agent_a_answer = values.get("agent_a_answer")
        agent_b_answer = values.get("agent_b_answer")
        reversed_order = values.get("reversed", False)
        if reversed_order:
            warnings.warn(
                "PairwiseGame.reversed is deprecated; use model_construct for internal swapped games",
                DeprecationWarning,
                stacklevel=2,
            )
        agent_answers = sorted(
            [agent_a_answer, agent_b_answer],
            reverse=reversed_order,
            key=lambda answer: answer["agent"] if isinstance(answer, dict) else answer.agent,
        )
        values["agent_a_answer"] = agent_answers[0]
        values["agent_b_answer"] = agent_answers[1]
        values["reversed"] = False
        return values

    @computed_field
    @property
    def game_id(self) -> str:
        return get_game_id(self.agent_a_answer.agent, self.agent_b_answer.agent)
