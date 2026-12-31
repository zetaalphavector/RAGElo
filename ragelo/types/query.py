import hashlib
import json
import logging
import math
import warnings
from collections.abc import Iterator, Sequence
from typing import Any, Self

from pydantic import BaseModel, PrivateAttr, field_validator

from ragelo.types.answer_formats import Criterion, GradedJudgment
from ragelo.types.evaluables import AgentAnswer, Document, Evaluable, PairwiseGame
from ragelo.types.results import EvaluatorResult

logger = logging.getLogger(__name__)


class Query(BaseModel):
    """A user query that can have retrieved documents and agent answers.
    Args:
        qid str: The query ID.
        query str: The query text.
        metadata Optional[dict[str, Any]]: Metadata that can be templated in the prompt.
        rubric list[Criterion]: The criteria a complete answer to this query must satisfy, known in the
            retrieval-evaluation literature as a nugget bank. Shared by every evaluator that grades
            against it: `rubric_coverage` over retrieved documents, `rubric_pointwise` and
            `rubric_pairwise` over agent answers.
        reference_answer Optional[str]: A known-correct answer to the query, for evaluators and rubric
            generators that grade against a gold answer.
        retrieved_docs dict[str, Document]: A dictionary of retrieved documents, where the key is the document ID.
        answers dict[str, AgentAnswer]: The agent answers, where the key is the name of the agent.
        pairwise_games dict[str, PairwiseGame]: The games between the answers of two agents, where the key is the
            `game_id`. The pairwise evaluators create them.
    """

    qid: str
    query: str
    metadata: dict[str, Any] | None = None
    rubric: list[Criterion] = []
    reference_answer: str | None = None
    retrieved_docs: dict[str, Document] = {}
    answers: dict[str, AgentAnswer] = {}
    pairwise_games: dict[str, PairwiseGame] = {}
    _unsaved_results: list[EvaluatorResult] = PrivateAttr(default_factory=list)
    _replaced_ids: set[tuple[str, str]] = PrivateAttr(default_factory=set)

    @property
    def rubric_fingerprint(self) -> str | None:
        """Identifies the current rubric, so judgments made against an edited one can be spotted."""
        if not self.rubric:
            return None
        criteria = sorted(json.dumps(c.model_dump(), sort_keys=True) for c in self.rubric)
        return hashlib.sha256("\n".join(criteria).encode()).hexdigest()[:16]

    @property
    def retrieval_systems(self) -> set[str]:
        """All retrievers that retrieved documents for this query"""
        return {agent for document in self.retrieved_docs.values() for agent in document.retrieved_by}

    @field_validator("qid", mode="before")
    def qid_into_string(cls, v):
        if not isinstance(v, str):
            try:
                v = str(v)
            except ValueError:
                raise ValueError("qid must be a string or convertible to a string")
        return v

    def add_metadata(self, metadata: dict[str, Any] | None):
        """Adds metadata to the query that may be templated in the prompt.
        Args:
            metadata dict[str, Any]: The metadata to add to the query.
        """
        if not metadata:
            return
        if self.metadata is None:
            self.metadata = {}
        for k in metadata:
            if k in self.metadata and self.metadata[k] != metadata[k]:
                logger.warning(
                    f"Metadata {k} for query {self.qid} is being overwritten!\n"
                    f"Old metadata: {self.metadata[k]}\n"
                    f"New metadata: {metadata[k]}\n"
                )
            self.metadata[k] = metadata[k]

    def add_retrieved_docs(
        self,
        docs: Sequence[Document | tuple[Document, float]],
        agent: str | None = None,
        force: bool = False,
    ):
        """Adds retrieved documents to the query.

        Args:
            docs: The documents, or pairs of a document and its score. Without scores, the documents must be in the
                order of the ranking, and the score of the document at position n is 1/n.
            agent: The agent that retrieved the documents. Required if there are scores.
            force: Whether to replace the text and the metadata of the stored documents.
        """
        for position, item in enumerate(docs, start=1):
            if isinstance(item, tuple):
                if agent is None:
                    raise ValueError("Documents with scores need the name of the agent that retrieved them.")
                doc, score = item
            else:
                doc, score = item, 1 / position
            self.add_retrieved_doc(doc, score=score, agent=agent, force=force)

    def add_retrieved_doc(
        self,
        doc: Document,
        score: float | None = None,
        agent: str | None = None,
        force: bool = False,
        exist_ok: bool = False,
    ):
        """Add a retrieved document to the query.
        Args:
            doc Document: The document object retrieved for the query.
            score float: The score of the document when retrieved.
            agent str: The agent that retrieved the document.
            force bool: Whether to replace the text and the metadata of the stored document. The new document starts
                without evaluations and keeps the scores of all agents. An equal document keeps its evaluations.
            exist_ok bool: Whether to skip the warning about a document that is already there with a different text.
        """
        stored = self.retrieved_docs.get(doc.did)
        if stored is None:
            stored = self.retrieved_docs[doc.did] = doc.model_copy(deep=True)
        elif force and (stored is doc or (stored.text, stored.metadata) != (doc.text, doc.metadata)):
            kept = {"evaluations": {}, "retrieved_by": dict(stored.retrieved_by)}
            stored = self.retrieved_docs[doc.did] = doc.model_copy(update=kept, deep=True)
            self.__discard_results("did", doc.did)
        elif not force and not exist_ok and stored.text != doc.text:
            logger.warning(
                f"Query {self.qid} already has a document {doc.did} with a different text. The new text is ignored. "
                "Use force=True to replace the old one."
            )
        stored.retrieved_by.update(doc.retrieved_by)
        if agent is not None:
            stored.add_retrieved_by(agent, score, force, exist_ok)

    def add_agent_answer(self, answer: AgentAnswer, force: bool = False, exist_ok: bool = False) -> bool:
        """Add an answer generated by an agent to the query.
        Args:
            answer AgentAnswer: The answer object to add to the query.
            force bool: Whether to replace the stored answer. The query stores a copy of the new answer. That copy and
                its games start without evaluations. An equal copy of the stored answer changes nothing.
            exist_ok bool: Whether to skip the warning about a different answer that is already there.
        """
        agent = answer.agent
        stored = self.answers.get(agent)

        def is_different(held: AgentAnswer) -> bool:
            ignored = {"evaluations"}
            return held.model_dump(exclude=ignored) != answer.model_dump(exclude=ignored)

        def is_outdated(held: AgentAnswer) -> bool:
            return held is answer or is_different(held)

        if stored and not force:
            if not exist_ok and is_different(stored):
                logger.warning(
                    f"Query {self.qid} already has a different answer from agent {agent}. The new answer is ignored. "
                    "Use force=True to replace the old one."
                )
            return False

        if stored is None:
            self.answers[agent] = answer
        elif is_outdated(stored):
            self.answers[agent] = answer.model_copy(update={"evaluations": {}}, deep=True)
            self.__discard_results("agent", agent)
        for game in self.pairwise_games.values():
            for side in ("agent_a_answer", "agent_b_answer"):
                held = getattr(game, side)
                if held.agent == agent and is_outdated(held):
                    setattr(game, side, self.answers[agent])
                    game.evaluations = {}
                    self.__discard_results("game_id", game.game_id)
        return True

    def _find_differences(self, other: Self) -> list[str]:
        differences = [
            name
            for name in ("query", "metadata", "reference_answer", "rubric")
            if getattr(other, name) and getattr(other, name) != getattr(self, name)
        ]
        return differences + [
            name for name in ("retrieved_docs", "answers") if getattr(other, name).keys() - getattr(self, name).keys()
        ]

    def __discard_results(self, field: str, value: str) -> None:
        """Marks the results of a replaced document, answer or game.

        The next save of the experiment removes them from the results file.
        """
        self._replaced_ids.add((field, value))
        self._unsaved_results = [result for result in self._unsaved_results if getattr(result, field, None) != value]

    def get_pairwise_game(self, agent_a: str, agent_b: str) -> PairwiseGame | None:
        sorted_agents = sorted([agent_a, agent_b])
        game_key = f"{sorted_agents[0]}-{sorted_agents[1]}"
        return self.pairwise_games.get(game_key, None)

    def add_pairwise_game(self, agent_a: str, agent_b: str) -> PairwiseGame:
        game = PairwiseGame(
            qid=self.qid,
            agent_a_answer=self.answers[agent_a],
            agent_b_answer=self.answers[agent_b],
        )
        self.pairwise_games[game.game_id] = game
        return game

    def add_evaluation(
        self,
        evaluable: Evaluable,
        evaluation: EvaluatorResult,
        force: bool = False,
        exist_ok: bool = False,
    ) -> bool:
        """Add an evaluation to the query.

        A failed evaluation only replaces another failed one.
        Args:
            evaluable Evaluable: The evaluable object to add the evaluation to.
            evaluation EvaluatorResult: The evaluation result to add to the query.
            force bool: Whether to replace an evaluation with the same fingerprint.
            exist_ok bool: Whether to skip the warning about an evaluation that is already there.
        """
        if not isinstance(evaluation, evaluable.result_type):
            raise TypeError(
                f"The evaluation of a {type(evaluable).__name__} must be a {evaluable.result_type.__name__}, "
                f"not a {type(evaluation).__name__}"
            )

        evaluator_name = evaluation.evaluator_name
        stored = evaluable.evaluations.get(evaluator_name)
        is_repeated = stored and stored.fingerprint == evaluation.fingerprint
        if stored and not stored.failed and (evaluation.failed or (is_repeated and not force)):
            if not exist_ok:
                evaluable_id = getattr(evaluable, "did", getattr(evaluable, "agent", type(evaluable).__name__))
                logger.warning(
                    f"Evaluable {evaluable_id} in query {self.qid} already has an evaluation for {evaluator_name}."
                )
            return False
        evaluable.evaluations[evaluator_name] = evaluation
        return True

    def get_qrels(
        self,
        relevance_threshold: int = 0,
        retrieval_evaluator_name: str | None = None,
    ) -> dict[str, float]:
        """Get a qrels-formatted dictionary with the relevance of the retrieved documents.
        Args:
            relevance_threshold int: The minimum relevance value to consider a document as relevant.
                Documents with a relevance lower than this value will be considered as 0.
            retrieval_evaluator_name str: The name of the retrieval evaluator to use to get the relevance
                of the documents.
        """
        qrels: dict[str, float] = {}
        if len(self.retrieved_docs) == 0:
            logger.warning(f"Query {self.qid} does not have any retrieved documents. Returning empty qrels.")
        docs_without_relevance = 0
        for did, document in self.retrieved_docs.items():
            if retrieval_evaluator_name is None:
                for key, value in document.evaluations.items():
                    if not value.failed:
                        retrieval_evaluator_name = key
                        break
                if retrieval_evaluator_name is None:
                    logger.warning("No valid retrieval evaluator result found.")
                    docs_without_relevance += 1
                    continue
                logger.info(f"No retrieval evaluator name provided. Using {retrieval_evaluator_name}.")
            evaluation = document.evaluations.get(retrieval_evaluator_name)
            if evaluation is None or evaluation.failed:
                logger.warning(
                    f"Document {did} in query {self.qid} does not have an evaluation from {retrieval_evaluator_name}."
                )
                docs_without_relevance += 1
                continue
            answer = evaluation.answer
            if not isinstance(answer, GradedJudgment) or not callable(answer.relevance):
                logger.warning(f"Evaluation {answer} does not contribute a relevance label.")
                docs_without_relevance += 1
                continue
            score = answer.relevance()
            if not isinstance(score, (int, float)):
                logger.warning(f"Relevance {score} is not an integer or a float.")
                docs_without_relevance += 1
                continue

            # Relevance labels must be integers: pytrec_eval rejects float qrels. Halves round up,
            # as round() sends 0.5 to 0 but 1.5 to 2.
            label = math.floor(score + 0.5)
            qrels[did] = label if label >= relevance_threshold else 0
        if docs_without_relevance > 0:
            logger.warning(f"Query {self.qid} has {docs_without_relevance} documents without relevance.")
        if docs_without_relevance == len(self.retrieved_docs):
            logger.error(f"Query {self.qid} has no documents with relevance.")
        return qrels

    def get_runs(self, agents: list[str] | None = None) -> dict[str, dict[str, dict[str, float]]]:
        """Get a trec-style run dictionary with the documents retrieved by the agents provided.
        If no agents are provided, all agents will be included.
        Args:
            agents list[str]: The list of agent IDs to include in the run.
        """
        runs: dict[str, dict[str, dict[str, float]]] = {}
        for did, document in self.retrieved_docs.items():
            for agent, score in document.retrieved_by.items():
                if agents is not None and agent not in agents:
                    continue
                if agent not in runs:
                    runs[agent] = {self.qid: {}}
                runs[agent][self.qid][did] = float(score)

        if len(runs) == 0:
            logger.warning(f"Query {self.qid} does not have any retrieved documents with an agent assigned.")
        return runs

    def retrieved_docs_iter(self) -> Iterator[Document]:
        return iter(self.retrieved_docs.values())

    @classmethod
    def build(cls, query: Self | str, metadata: dict[str, Any] | None = None) -> Self:
        """Assembles a Query object from a Query object or a query text.
        Args:
            query Query | str: The query object or the query text.
            metadata dict[str, Any]: Metadata to add to the query.
        """
        if isinstance(query, Query):
            # If it's already the right type and has no additional metadata, return as-is
            if type(query) is cls and not metadata:
                return query
            # Otherwise, create a new instance of the correct class with the data
            query_data = query.model_dump()
            if metadata:
                if query_data.get("metadata"):
                    query_data["metadata"].update(metadata)
                else:
                    query_data["metadata"] = metadata
            return cls(**query_data)
        return cls(qid="<no_qid>", query=query, metadata=metadata)

    @classmethod
    def assemble_query(cls, query: Self | str, metadata: dict[str, Any] | None = None) -> Self:
        warnings.warn("assemble_query() is deprecated, use build() instead", DeprecationWarning, stacklevel=2)
        return cls.build(query, metadata)
