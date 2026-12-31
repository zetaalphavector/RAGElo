import hashlib
import json
import logging
import math
import warnings
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, Literal, Self

from pydantic import BaseModel, PrivateAttr, field_validator, model_validator

from ragelo.types.answer_formats import Criterion, CriterionEvaluationPointwise, RubricCoverageAnswerFormat
from ragelo.types.evaluables import AgentAnswer, Document, Evaluable, PairwiseGame
from ragelo.types.results import EvaluatorResult, get_game_id
from ragelo.utils import to_saved_form

logger = logging.getLogger(__name__)


LabelKind = Literal["relevance", "subtopics"]


def choose_score(score: float | None, used_scores: set[float]) -> float:
    """Returns a score for the next document in a ranking.

    Two documents never have the same score. The score of the n-th document without one is 1/n.

    Raises:
        ValueError: If the score is infinite or not a number.
    """
    if score is not None and not math.isfinite(score):
        raise ValueError(f"The score of a document must be a finite number, not {score}")
    score = min({1 / (1 + len(used_scores)), *used_scores}) if score is None else float(score)
    while score in used_scores:
        score = math.nextafter(score, -math.inf)
    return score


def get_labels(query: "Query", document: Document, evaluator_name: str | None, kind: LabelKind) -> Any:
    """Returns the relevance of a document, or the subtopics that it covers.

    It is None if the evaluator has no such labels, or if they were made with an older rubric of the query.
    """
    evaluation = document.evaluations.get(evaluator_name or "")
    return None if evaluation is None or query._has_other_criteria(evaluation) else read_labels(evaluation, kind)


def read_labels(evaluation: EvaluatorResult, kind: LabelKind) -> Any:
    """Returns the labels in an evaluation, or None."""
    method = getattr(evaluation.answer, kind, None)
    return method() if callable(method) else None


def find_labelers(queries: Iterable["Query"], kind: LabelKind) -> list[str]:
    """Returns the evaluators that have such labels.

    The labels made with an older rubric count too.
    """
    return sorted(
        {
            name
            for query in queries
            for document in query.retrieved_docs.values()
            for name, evaluation in document.evaluations.items()
            if read_labels(evaluation, kind) is not None
        }
    )


def find_labeler(queries: Iterable["Query"], kind: LabelKind) -> str | None:
    """Returns the only evaluator with such labels.

    Raises:
        ValueError: If there are several.
    """
    names = find_labelers(queries, kind)
    if len(names) > 1:
        raise ValueError(
            f"Several evaluators have {kind} scores: {', '.join(names)}. Choose one with `retrieval_evaluator_name`."
        )
    return names[0] if names else None


class Query(BaseModel):
    """A query with its documents and answers.

    Attributes:
        qid: The id of the query.
        query: The text of the query.
        metadata: Values that you can use in a prompt.
        rubric: The criteria that a good answer must meet. All the rubric evaluators use it.
        reference_answer: A correct answer to the query. The rubric generator can use it.
        retrieved_docs: The documents, by document id.
        answers: The answers, by the name of the agent.
        pairwise_games: The games between two answers, by `game_id`. The pairwise evaluators create them.
    """

    qid: str
    query: str
    metadata: dict[str, Any] | None = None
    rubric: list[Criterion] = []
    reference_answer: str | None = None
    retrieved_docs: dict[str, Document] = {}
    answers: dict[str, AgentAnswer] = {}
    pairwise_games: dict[str, PairwiseGame] = {}
    _replaced_ids: set[tuple[str, str]] = PrivateAttr(default_factory=set)

    @property
    def rubric_fingerprint(self) -> str | None:
        """Returns a hash of the rubric.

        It changes when the rubric is edited.
        """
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

    @field_validator("pairwise_games")
    @classmethod
    def update_game_ids(cls, games: dict[str, PairwiseGame]) -> dict[str, PairwiseGame]:
        """Replaces the ids from older versions."""
        return {game.game_id: game for game in games.values()}

    @model_validator(mode="after")
    def link_games_to_answers(self) -> Self:
        """Makes the games and `answers` share the same objects."""
        for game in self.pairwise_games.values():
            game.agent_a_answer = self.answers.get(game.agent_a_answer.agent, game.agent_a_answer)
            game.agent_b_answer = self.answers.get(game.agent_b_answer.agent, game.agent_b_answer)
        return self

    def add_metadata(self, metadata: dict[str, Any] | None):
        """Adds metadata to the query.

        You can use the metadata in a prompt.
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
                order of the ranking.
            agent: The agent that retrieved the documents. Required if there are scores.
            force: Whether to replace the text and the metadata of the stored documents.
        """
        for item in docs:
            doc, score = item if isinstance(item, tuple) else (item, None)
            if score is not None and agent is None:
                raise ValueError("Documents with scores need the name of the agent that retrieved them.")
            self.add_retrieved_doc(doc, score=score, agent=agent, force=force)
        unscored = [item.did for item in docs if isinstance(item, Document)]
        if agent and unscored != sorted(unscored, key=lambda did: -self.retrieved_docs[did].retrieved_by[agent]):
            logger.warning(
                f"Query {self.qid} already has another ranking from agent {agent}. The new order is ignored. Use "
                "add_ranking(..., force=True) to replace the old one."
            )

    def add_retrieved_doc(
        self,
        doc: Document,
        score: float | None = None,
        agent: str | None = None,
        force: bool = False,
        exist_ok: bool = False,
    ):
        """Adds a retrieved document.

        Args:
            doc: The document.
            score: The score of the document from the agent. The score of the n-th document without one is 1/n. If another
                document of the agent has the same score, the new one gets a slightly lower score.
            agent: The agent that retrieved the document.
            force: Whether to replace the text and the metadata of the stored document. The new document starts
                without evaluations and keeps the scores of all agents. An equal document keeps its evaluations. The
                score is only replaced if you pass a new one.
            exist_ok: Whether to skip the warning about a document that is already there with other values.
        """
        stored = self.retrieved_docs.get(doc.did)
        is_metadata_different = stored is not None and to_saved_form(stored.metadata) != to_saved_form(doc.metadata)
        if stored is None:
            stored = self.retrieved_docs[doc.did] = doc.model_copy(deep=True)
        elif force and (stored is doc or stored.text != doc.text or is_metadata_different):
            kept = {"evaluations": {}, "retrieved_by": dict(stored.retrieved_by)}
            stored = self.retrieved_docs[doc.did] = doc.model_copy(update=kept, deep=True)
            self.__discard_results("did", doc.did)
        elif not force and not exist_ok and (stored.text != doc.text or (doc.metadata and is_metadata_different)):
            name = "text" if stored.text != doc.text else "metadata"
            logger.warning(
                f"Query {self.qid} already has a document {doc.did} with a different {name}. The new {name} is ignored. "
                "Use force=True to replace the old one."
            )
        stored.retrieved_by.update(doc.retrieved_by)
        if agent is None:
            return
        old_score = stored.retrieved_by.get(agent)
        if score is not None and old_score is not None and not (force or exist_ok or math.isclose(score, old_score)):
            logger.warning(
                f"Document {doc.did} of query {self.qid} already has the score {old_score} from agent {agent}. The new "
                "score is ignored. Use force=True to replace the old one."
            )
        if old_score is None or (force and score is not None):
            stored.retrieved_by[agent] = choose_score(score, self.__get_scores(agent) - {old_score})

    def __get_scores(self, agent: str) -> set[float]:
        return {
            document.retrieved_by[agent] for document in self.retrieved_docs.values() if agent in document.retrieved_by
        }

    def add_ranking(
        self,
        agent: str,
        documents: Sequence[Document],
        scores: Sequence[float] | None = None,
        force: bool = False,
        exist_ok: bool = False,
    ) -> bool:
        """Adds the ranking of an agent, or more documents at the end of it.

        Args:
            agent: The agent that retrieved the documents.
            documents: All the documents of the agent. Without scores, the best one must come first.
            scores: The score of each document. A new document never gets a higher score than the ones before it.
            force: Whether to replace the ranking that the agent already has, and the texts and the metadata of documents
                that are already there.
            exist_ok: Whether to skip the warning about a document that is already there with other values.

        Returns:
            Whether the ranking was added. It is False if the stored ranking does not start in the same way. Nothing is
            added in that case.
        """
        if scores is not None:
            if len(scores) != len(documents):
                raise ValueError(f"There are {len(documents)} documents but {len(scores)} scores.")
            pairs = sorted(zip(documents, scores), key=lambda pair: pair[1], reverse=True)
            documents, scores = [document for document, _ in pairs], [score for _, score in pairs]
        ranked = [document for document in self.retrieved_docs.values() if agent in document.retrieved_by]
        ranked.sort(key=lambda document: document.retrieved_by[agent], reverse=True)
        ranking = {document.did: document.retrieved_by[agent] for document in ranked}
        if force:
            ranking = {}
        elif list(ranking) != [document.did for document in documents[: len(ranked)]]:
            return False
        used_scores = set(ranking.values())
        last_score = min(used_scores, default=math.inf)
        new_scores: Sequence[float | None] = scores or [None] * len(documents)
        for document, score in zip(documents, new_scores):
            if self.retrieved_docs.get(document.did) is not document:
                self.add_retrieved_doc(document, force=force, exist_ok=exist_ok)
            if document.did not in ranking:
                last_score = choose_score(None if score is None else min(score, last_score), used_scores)
                ranking[document.did] = last_score
                used_scores.add(last_score)
        for document in self.retrieved_docs.values():
            document.retrieved_by.pop(agent, None)
        for did, score in ranking.items():
            self.retrieved_docs[did].retrieved_by[agent] = score
        return True

    def add_agent_answer(self, answer: AgentAnswer, force: bool = False, exist_ok: bool = False) -> bool:
        """Adds the answer of an agent.

        Args:
            answer: The answer.
            force: Whether to replace the stored answer. The query stores a copy of the new answer. That copy and
                its games start without evaluations. An equal copy of the stored answer changes nothing.
            exist_ok: Whether to skip the warning about a different answer that is already there.

        Returns:
            Whether the answer was added.
        """
        agent = answer.agent
        stored = self.answers.get(agent)

        def is_different(held: AgentAnswer) -> bool:
            ignored = {"evaluations"}
            return to_saved_form(held.model_dump(exclude=ignored)) != to_saved_form(answer.model_dump(exclude=ignored))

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
        for game_id, game in self.pairwise_games.items():
            held_answers = (game.agent_a_answer, game.agent_b_answer)
            if any(held.agent == agent and is_outdated(held) for held in held_answers):
                first, second = (self.answers.get(held.agent, held) for held in held_answers)
                self.pairwise_games[game_id] = PairwiseGame(qid=self.qid, agent_a_answer=first, agent_b_answer=second)
                self.__discard_results("game_id", game_id)
        return True

    def _find_differences(self, other: Self) -> list[str]:
        differences = [
            name
            for name in ("query", "metadata", "reference_answer", "rubric")
            if getattr(other, name) and to_saved_form(getattr(other, name)) != to_saved_form(getattr(self, name))
        ]
        return differences + [
            name for name in ("retrieved_docs", "answers") if getattr(other, name).keys() - getattr(self, name).keys()
        ]

    def __discard_results(self, field: str, value: str) -> None:
        """Marks the results of a replaced document, answer or game.

        The next save of the experiment removes them from the results file.
        """
        self._replaced_ids.add((field, value))

    def get_pairwise_game(self, agent_a: str, agent_b: str) -> PairwiseGame | None:
        return self.pairwise_games.get(get_game_id(agent_a, agent_b))

    def add_pairwise_game(self, agent_a: str, agent_b: str) -> PairwiseGame:
        if agent_a == agent_b:
            raise ValueError(f"A game needs two different agents, not {agent_a} twice.")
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
        """Stores an evaluation.

        A failed evaluation only replaces another failed one.

        Args:
            evaluable: The document, answer or game that was evaluated.
            evaluation: The evaluation.
            force: Whether to replace an evaluation with the same fingerprint.
            exist_ok: Whether to skip the warning about an evaluation that is already there.

        Returns:
            Whether the evaluation was stored.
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
        """Returns the relevance of each document.

        Args:
            relevance_threshold: The lowest score of a relevant document. Scores are rounded first: 1.5 counts as 2, and 0.5
                as 1. Lower scores count as 0.
            retrieval_evaluator_name: The retrieval evaluator to use. Required if there are several.
        """
        evaluator_name = retrieval_evaluator_name or find_labeler([self], "relevance")
        qrels: dict[str, float] = {}
        for did, document in self.retrieved_docs.items():
            score = get_labels(self, document, evaluator_name, "relevance")
            if score is not None:
                # Relevance labels must be integers: pytrec_eval rejects float qrels. Halves round up,
                # as round() sends 0.5 to 0 but 1.5 to 2.
                label = math.floor(score + 0.5)
                qrels[did] = label if label >= relevance_threshold else 0
        self._warn_about_missing_labels(len(qrels), evaluator_name)
        return qrels

    def _has_other_criteria(self, evaluation: EvaluatorResult) -> bool:
        """Returns whether an evaluation was made with another rubric."""
        if not isinstance(evaluation.answer, RubricCoverageAnswerFormat):
            return False
        items = [item for item in evaluation.answer.criteria if isinstance(item, CriterionEvaluationPointwise)]
        criteria = [item.criterion for item in items]
        return (
            bool(criteria)
            and Query(qid=self.qid, query="", rubric=criteria).rubric_fingerprint != self.rubric_fingerprint
        )

    def _warn_about_missing_labels(self, n_labels: int, evaluator_name: str | None) -> None:
        if missing := len(self.retrieved_docs) - n_labels:
            outdated = self._find_outdated_evaluators(evaluator_name)
            logger.warning(
                f"Query {self.qid}: {missing} of {len(self.retrieved_docs)} documents do not have a current score from "
                f"{evaluator_name or 'a retrieval evaluator'}."
                + (" The rubric has changed. Run the evaluator again." if outdated else "")
            )

    def _find_outdated_evaluators(self, evaluator_name: str | None) -> set[str]:
        """Returns the evaluators that used another rubric.

        Args:
            evaluator_name: The only evaluator to check. By default, all are checked.
        """
        return {
            name
            for document in self.retrieved_docs.values()
            for name, evaluation in document.evaluations.items()
            if evaluator_name in (None, name) and self._has_other_criteria(evaluation)
        }

    def get_runs(self, agents: list[str] | None = None) -> dict[str, dict[str, dict[str, float]]]:
        """Returns the score of each document, by agent.

        Args:
            agents: The names of the agents. Defaults to all of them.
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
        """Returns a query, created from its text if needed.

        Args:
            query: The query, or its text.
            metadata: Metadata to add to the query.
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
