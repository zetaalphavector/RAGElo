from __future__ import annotations

import asyncio
import csv
import functools
import hashlib
import json
import logging
import re
import threading
import uuid
import warnings
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, Self, TypeVar
from urllib.parse import quote, unquote

from ragelo.measures import (
    UNADDRESSED_DOC_PREFIX,
    calc_per_query,
    is_coverage_measure,
    make_qrel,
    paired_permutation_pvalue,
    parse_measure,
)
from ragelo.presenters import render_evaluation, render_retrieval_comparison, render_retrieval_summary
from ragelo.retrievers import RetrievedDocument, Retriever, RunFile
from ragelo.types.evaluables import AgentAnswer, Document, Evaluable
from ragelo.types.query import LabelKind, Query, find_labeler, find_labelers, get_labels
from ragelo.types.results import (
    EloTournamentResult,
    EvaluatorResult,
    MetricComparison,
    RetrievalComparisonResult,
    get_game_id,
)
from ragelo.utils import call_async_fn, get_pbar, read_csv, to_json_value, warn_once

if TYPE_CHECKING:
    from ir_measures import Qrel
    from ir_measures.measures import Measure

logger = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")
SAVE_LOCK = threading.RLock()
QUERY_ID_COLUMNS = ("query_id", "qid", "question_id", "q_id", "queryid", "questionid")
DOCUMENT_ID_COLUMNS = ("document_id", "did", "doc_id", "d_id", "documentid", "passage_id", "pid", "p_id", "passageid")


def one_thread_at_a_time(method: Callable[P, T]) -> Callable[P, T]:
    """Makes the other threads wait for `method`."""

    @functools.wraps(method)
    def call(*args: P.args, **kwargs: P.kwargs) -> T:
        with SAVE_LOCK:
            return method(*args, **kwargs)

    return call


class Experiment:
    """Stores queries, documents, answers and evaluations.

    This is the main class of RAGElo. `experiment[qid]` returns one query. A loop over the experiment returns
    all of them.

    Attributes:
        experiment_name: The name of the experiment.
        queries: The queries, by query id.
        elo_tournaments: The results of the Elo tournaments.
    """

    def __init__(
        self,
        experiment_name: str,
        save_path: str | Path | None = None,
        evaluations_cache_path: str | Path | None = None,
        save_on_disk: bool = True,
        show_results: bool = False,
        rich_print: bool = True,
        clear_evaluations: bool = False,
        queries_csv_path: str | None = None,
        query_id_col: str | None = None,
        query_text_col: str = "query",
        documents_csv_path: str | None = None,
        document_id_col: str | None = None,
        document_text_col: str = "document",
        answers_csv_path: str | None = None,
        agent_col: str = "agent",
        answer_text_col: str = "answer",
    ):
        """Creates an experiment, or reopens a saved one.

        If the files of the experiment exist, their content is loaded first. Then the CSV files add the queries,
        documents and answers that are missing. A warning is logged if a row is different from the saved one.

        Args:
            experiment_name: The name of the experiment. It is also used in the names of its files.
            save_path: The JSON file for the queries, documents and answers. Defaults to
                `ragelo_cache/<experiment_name>.json`.
            evaluations_cache_path: The JSON Lines file for the evaluations. Defaults to the name
                of `save_path` with `_results.jsonl` at the end.
            save_on_disk: Whether to save the experiment to these files. If it is False, saved files are only loaded from
                a `save_path` that you pass.
            show_results: Whether to print each new evaluation.
            rich_print: Whether to print with colors.
            clear_evaluations: Whether to delete the saved evaluations.
            queries_csv_path: A CSV file with queries.
            query_id_col: The column of the query id in all the CSV files. Defaults to a common name, such as
                'qid' or 'query_id'.
            query_text_col: The column of the query text.
            documents_csv_path: A CSV file with retrieved documents.
            document_id_col: The column of the document id. Defaults to a common name, such as 'did' or
                'document_id'.
            document_text_col: The column of the document text.
            answers_csv_path: A CSV file with answers.
            agent_col: The column of the agent name in the files of the documents and the answers.
            answer_text_col: The column of the answer text.
        """

        self.experiment_name = experiment_name
        self.queries: dict[str, Query] = {}
        self.__saved_results: dict[int, EvaluatorResult | EloTournamentResult] = {}
        self.__saved_version: str | None = None
        self.elo_tournaments: list[EloTournamentResult] = []
        self.rich_print = rich_print
        self.save_on_disk = save_on_disk
        self.save_path = Path(save_path) if save_path else None
        self.evaluations_cache_path = Path(evaluations_cache_path) if evaluations_cache_path else None
        self.show_results = show_results

        self.queries = {}
        if self.save_on_disk:
            if not self.save_path:
                self.save_path = Path("ragelo_cache") / f"{self.experiment_name}.json"
            if not self.evaluations_cache_path:
                self.evaluations_cache_path = self.__get_results_path(self.save_path)
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            self.evaluations_cache_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.save_path.exists():
                self.evaluations_cache_path.touch()
        else:
            logger.info("The experiment is not saved to disk, because `save_on_disk` is False.")
        self.__saved_version = self.__get_version(self.save_path) if self.save_path else None
        if self.save_path and self.save_path.is_file() and self.save_path.stat().st_size > 0:
            self.evaluations_cache_path = self.evaluations_cache_path or self.__get_results_path(self.save_path)
            self._load_from_cache(self.save_path)
            if not self.evaluations_cache_path.is_file():
                logger.warning(
                    f"The experiment was opened without evaluations, because {self.evaluations_cache_path} does not "
                    "exist. If they are in another file, pass its path as evaluations_cache_path. Before version 0.8.0, "
                    f"the name of the file was {self.experiment_name}_results.jsonl."
                )

        if queries_csv_path:
            self.add_queries_from_csv(queries_csv_path, query_id_col, query_text_col)
        if documents_csv_path:
            self.add_documents_from_csv(
                documents_csv_path, document_id_col, document_text_col, query_id_col, agent_col
            )
        if answers_csv_path:
            self.add_agent_answers_from_csv(answers_csv_path, agent_col, answer_text_col, query_id_col)

        if self.evaluations_cache_path and self.evaluations_cache_path.is_file():
            if not clear_evaluations:
                self._load_results_from_cache(self.evaluations_cache_path)
            elif self.save_on_disk:
                logger.warning(f"Removing the evaluations in {self.evaluations_cache_path}")
                self.evaluations_cache_path.write_text("")
        self.save()

    @one_thread_at_a_time
    def add_query(
        self,
        query: Query | str,
        query_id: str | None = None,
        metadata: dict | None = None,
        force: bool = False,
        should_save: bool = True,
    ) -> str:
        """Adds a query.

        A query with a known id is ignored. The stored query keeps its documents, answers and evaluations.

        Args:
            query: The query, or its text.
            query_id: The id of the query. Defaults to "query_1", "query_2" and so on.
            metadata: Values that you can use in a prompt. Only used if `query` is a text.
            force: Whether to replace a query with the same id. Its documents, answers and evaluations are lost.
            should_save: Whether to save the experiment.

        Returns:
            The id of the query.
        """

        if isinstance(query, Query):
            if query_id is not None and query.qid != query_id:
                warnings.warn(f"Query ID mismatch. Using ID from query object: {query.qid}")
            query_id = query.qid
            query_obj = query
        elif query_id is None:
            query_id = f"query_{len(self.queries) + 1}"
            warnings.warn(f"Query ID not provided. Using default query ID: {query_id}.")
            query_obj = Query(qid=query_id, query=query, metadata=metadata)
        else:
            query_obj = Query(qid=query_id, query=query, metadata=metadata)
            query_id = query_obj.qid
        stored = self.queries.get(query_id)
        if stored is not None and not force:
            if differences := stored._find_differences(query_obj):
                logger.warning(
                    f"There is already a query {query_id} with different values. The new values are ignored: "
                    f"{', '.join(differences)}. Use force=True to replace the old query. This also removes its "
                    "documents, answers and evaluations."
                )
            return query_id
        if stored is not None:
            accumulated = len(stored.retrieved_docs) + len(stored.answers) + len(stored.pairwise_games)
            if accumulated:
                logger.warning(
                    f'Replacing query "{query_id}" with force=True discards {accumulated} retrieved '
                    "documents, answers and games, and every evaluation on them. Omit force to keep them."
                )
            if stored is not query_obj:
                query_obj._replaced_ids.add(("qid", query_id))
        self.queries[query_id] = query_obj
        if should_save:
            self.save()
        return query_id

    def add_retrieved_docs(
        self,
        docs: Sequence[Document],
        force: bool = False,
        exist_ok: bool = False,
    ):
        """Adds retrieved documents to their queries.

        Args:
            docs: The documents. The `qid` of each one names its query.
            force: Whether to replace the text and the metadata of documents that are already there.
            exist_ok: Whether to skip the warning about a document that is already there with a different text.
        """
        for doc in docs:
            self.add_retrieved_doc(doc, force=force, exist_ok=exist_ok, should_save=False)
        if docs:
            self.save()

    @one_thread_at_a_time
    def add_retrieved_doc(
        self,
        doc: Document | str,
        query_id: str | None = None,
        doc_id: str | None = None,
        score: float | None = None,
        agent: str | None = None,
        force: bool = False,
        exist_ok: bool = False,
        should_save: bool = True,
    ):
        """Adds a retrieved document to a query.

        Args:
            doc: The document, or its text.
            query_id: The id of the query. Required if `doc` is a text.
            doc_id: The id of the document. Required if `doc` is a text.
            score: The score of the document from the agent. The score of the n-th document without one is 1/n.
            agent: The agent that retrieved the document.
            force: Whether to replace the text and the metadata of the stored document. The new document
                starts without evaluations and keeps the scores of all agents. An equal document keeps its evaluations.
            exist_ok: Whether to skip the warning about a document that is already there with a different text.
            should_save: Whether to save the experiment.
        """
        if isinstance(doc, Document):
            if doc.qid != query_id and query_id is not None:
                logger.warning(f"Query ID mismatch. Using ID from document object: {doc.qid}")
                query_id = doc.qid
            if doc.did != doc_id and doc_id is not None:
                logger.warning(f"Document ID mismatch. Using ID from document object: {doc.did}")
            doc_id = doc.did
            query_id = doc.qid
        elif doc_id is None:
            raise ValueError("Document was provided as string, but Document ID was not provided")
        if query_id is None:
            raise ValueError(f"ID of the query to which document {doc_id} was retrieved was not provided.")
        if isinstance(doc, str):
            doc = Document(qid=query_id, did=doc_id, text=doc)
            query_id = doc.qid
        if query_id not in self.queries:
            raise ValueError(f"Query {query_id} not found in queries")
        self.queries[query_id].add_retrieved_doc(doc, score, agent, force, exist_ok)
        if should_save:
            self.save()

    def run_retrievers(self, retrievers: Mapping[str, Retriever], top_k: int, n_threads: int = 1) -> None:
        """Adds the documents of each retriever.

        The experiment is saved after each call. If you run this method again, each retriever is called only for the
        queries for which it has no documents yet.

        Args:
            retrievers: The retrievers, by name. The names are also the names of the agents.
            top_k: The maximum number of documents for each query.
            n_threads: The number of parallel calls.

        Raises:
            RuntimeError: At the end, if some calls failed.
        """
        call_async_fn(self.run_retrievers_async, retrievers, top_k, n_threads)

    async def run_retrievers_async(self, retrievers: Mapping[str, Retriever], top_k: int, n_threads: int = 1) -> None:
        """Adds the documents of each retriever to every query.

        Raises:
            RuntimeError: At the end, if some calls failed.
        """
        if n_threads < 1:
            raise ValueError("n_threads must be 1 or more")
        semaphore = asyncio.Semaphore(n_threads)

        async def fetch(query: Query, name: str, retriever: Retriever):
            async with semaphore:
                try:
                    return query, name, list(await retriever.retrieve(query, top_k))[:top_k]
                except Exception as error:  # noqa: BLE001 - collected and re-raised as one RuntimeError
                    return query, name, error

        tasks = [
            asyncio.ensure_future(fetch(query, name, retriever))
            for query in self
            for name, retriever in retrievers.items()
            if name not in query.retrieval_systems
        ]
        pbar = get_pbar(len(tasks), self.rich_print, desc="Retrieving")
        failures: list[tuple[str, str, Exception]] = []
        try:
            for future in asyncio.as_completed(tasks):
                query, name, result = await future
                pbar.update()
                try:
                    if isinstance(result, Exception):
                        raise result
                    self.__add_run(query, name, result)
                except Exception as failure:  # noqa: BLE001 - collected and re-raised as one RuntimeError
                    failures.append((query.qid, name, failure))
                    logger.error(f"Retriever {name} failed for query {query.qid}: {failure}")
                    continue
                self.save()
        finally:
            pbar.close()
            for task in tasks:
                task.cancel()
        if missing := retrievers.keys() - {agent for query in self for agent in query.retrieval_systems}:
            logger.warning(
                f"The metrics do not include {', '.join(sorted(missing))}, because no documents were found."
            )
        if failures:
            qid, name, error = failures[0]
            raise RuntimeError(
                f"{len(failures)} of {len(tasks)} retrieve calls failed, first: {name} on query {qid}: {error!r}. "
                "Successful calls are saved, so re-running retries only the failed ones."
            ) from error

    def __add_run(self, query: Query, agent: str, docs: list[RetrievedDocument]) -> None:
        texts = {did: document.text for did, document in query.retrieved_docs.items()}
        for doc in docs:
            if texts.setdefault(doc.did, doc.text) != doc.text:
                raise ValueError(
                    f"Retriever {agent} returned document {doc.did} for query {query.qid}, but this id already has "
                    "another text. Each text needs its own id. For retrievers with different documents, use "
                    "NamespacedRetriever."
                )
        ranks = [1 / position for position in range(1, len(docs) + 1)]
        scores = [rank if doc.score is None else doc.score for doc, rank in zip(docs, ranks)]
        if scores != sorted(scores, reverse=True):
            warn_once(
                f"The scores of the retriever {agent} do not go from high to low. They are ignored, and the order of the "
                "documents is used as the ranking."
            )
            scores = ranks
        documents = [Document(qid=query.qid, did=doc.did, text=doc.text, metadata=doc.metadata) for doc in docs]
        query.add_ranking(agent, documents, scores, exist_ok=True)

    def add_agent_answers(self, answers: list[AgentAnswer], force: bool = False, exist_ok: bool = False) -> int:
        added = 0
        for answer in answers:
            added += self.add_agent_answer(answer, force=force, exist_ok=exist_ok, should_save=False)
        if added > 0:
            self.save()
        if added < len(answers):
            logger.info(f"Added {added} out of {len(answers)} answers. Use force=True to overwrite existing answers.")
        return added

    @one_thread_at_a_time
    def add_agent_answer(
        self,
        answer: AgentAnswer | str,
        agent: str | None = None,
        query_id: str | None = None,
        force: bool = False,
        exist_ok: bool = False,
        should_save: bool = True,
    ) -> bool:
        """Adds the answer of an agent to a query.

        Args:
            answer: The answer, or its text.
            agent: The name of the agent. Defaults to "agent_1", "agent_2" and so on.
            query_id: The id of the query. Required if `answer` is a text.
            force: Whether to replace the stored answer. The new answer and its games start without evaluations.
            exist_ok: Whether to skip the warning about a different answer that is already there.
            should_save: Whether to save the experiment.

        Returns:
            Whether the answer was added.
        """
        if query_id is None:
            if not isinstance(answer, AgentAnswer):
                raise ValueError("Query ID not provided")
            query_id = answer.qid
        if isinstance(answer, AgentAnswer):
            if agent and answer.agent != agent:
                logger.warning(f"Agent mismatch. Using agent from answer object: {answer.agent}")
            agent = answer.agent
            if query_id and answer.qid != query_id:
                logger.warning(f"Query ID mismatch. Using ID from answer object: {answer.qid}")
            query_id = answer.qid
        if query_id not in self.queries:
            raise ValueError(f"Query {query_id} not found in queries")
        if isinstance(answer, str):
            if agent is None:
                agent = f"agent_{len(self.queries[query_id].answers) + 1}"
                logger.info(f"Agent not provided. Using default agent name: {agent}.")
            answer = AgentAnswer(qid=query_id, agent=agent, text=answer)

        added = self.queries[query_id].add_agent_answer(answer, force=force, exist_ok=exist_ok)
        if added and should_save:
            self.save()
        return added

    @one_thread_at_a_time
    def add_evaluation(
        self,
        eval_tuple: tuple[Query, Evaluable] | None,
        evaluation: EvaluatorResult | EloTournamentResult,
        should_save: bool = True,
        should_print: bool | None = None,
        force: bool = False,
        exist_ok: bool = False,
    ):
        """Stores an evaluation or an Elo tournament.

        Args:
            eval_tuple: The query, and the document, answer or game that was evaluated. Use None for a tournament.
            evaluation: The evaluation or the tournament.
            should_save: Whether to write the evaluation to the results file.
            should_print: Whether to print the evaluation. Defaults to `show_results` of the experiment.
            force: Whether to replace an evaluation with the same fingerprint.
            exist_ok: Whether to skip the warning about an evaluation that is already there.
        """
        if isinstance(evaluation, EloTournamentResult):
            if should_save:
                self.__save_new_results(self)
            self.elo_tournaments.append(evaluation)
            if should_save:
                self.__save_new_results(self)
            added = True
        elif eval_tuple is None:
            raise ValueError("eval_tuple is required when evaluation is not an EloTournamentResult")
        else:
            qid = evaluation.qid
            if qid not in self.queries:
                raise ValueError(f"Query {qid} not found in queries")
            evaluable = eval_tuple[1]
            added = self.queries[qid].add_evaluation(evaluable, evaluation, force=force, exist_ok=exist_ok)
            if added:
                self.__saved_results.pop(id(evaluation), None)
            if added and should_save:
                self.__save_new_results([self.queries[qid]])
        if not added:
            return
        if should_print is None:
            should_print = self.show_results
        if should_print:
            render_evaluation(evaluation, self.rich_print)

    def evaluate_retrieval(
        self,
        metrics: Sequence[str] = ["Precision@10", "nDCG@10", "Judged@10"],
        relevance_threshold: int = 0,
        retrieval_evaluator_name: str | None = None,
    ) -> dict[str, dict[str, float]]:
        """Calculates retrieval metrics for each agent.

        Args:
            metrics: The names of the metrics. `alpha_nDCG`, `alpha_DCG`, `StRecall`, `NRBP` and `nNRBP` measure how
                much of the rubric is covered, and need the `rubric_coverage` evaluator.
            relevance_threshold: The lowest score of a relevant document. Scores are rounded first: 1.5 counts as 2, and 0.5
                as 1. Lower scores count as 0.
            retrieval_evaluator_name: The retrieval evaluator to use. Required if there are several.

        Returns:
            The mean of each metric, by agent. For example, `{"agent1": {"nDCG@10": 0.6}}`. Queries without
                evaluations are left out.

        Raises:
            ImportError: If `ir_measures` is not installed.
            ValueError: If a metric does not exist, or if no document has a score.
        """

        measures = {str(metric): parse_measure(metric) for metric in metrics}
        scores = self.__score_runs(self.get_runs(), measures, relevance_threshold, retrieval_evaluator_name)
        results = {
            agent: {name: fmean(values.values()) for name, values in metrics.items()}
            for agent, metrics in scores.items()
        }
        render_retrieval_summary(results, list(measures), relevance_threshold, self.rich_print)
        return results

    def compare_retrieval(
        self,
        agent_a: str,
        agent_b: str,
        metrics: Sequence[str] = ("Precision@10", "nDCG@10", "Judged@10"),
        relevance_threshold: int = 0,
        retrieval_evaluator_name: str | None = None,
        n_permutations: int = 10_000,
        seed: int = 42,
    ) -> RetrievalComparisonResult:
        """Compares two agents on each query.

        A query without documents from an agent counts as 0. The differences are `agent_b` minus `agent_a`. The p-value
        comes from a permutation test.

        Args:
            agent_a: The first agent.
            agent_b: The second agent.
            metrics: The names of the metrics, as in `evaluate_retrieval`.
            relevance_threshold: The lowest score of a relevant document. Scores are rounded first: 1.5 counts as 2, and 0.5
                as 1. Lower scores count as 0.
            retrieval_evaluator_name: The retrieval evaluator to use. Required if there are several.
            n_permutations: The number of permutations in the test.
            seed: The seed of the test.
        """
        runs = self.get_runs([agent_a, agent_b])
        unknown = [agent for agent in (agent_a, agent_b) if agent not in runs]
        if unknown:
            known = sorted({agent for query in self for agent in query.retrieval_systems})
            raise ValueError(f"No retrieved documents for {', '.join(unknown)}. Agents with runs: {known}")

        measures = {str(metric): parse_measure(metric) for metric in metrics}
        scores = self.__score_runs(runs, measures, relevance_threshold, retrieval_evaluator_name)
        comparisons: dict[str, MetricComparison] = {}
        for name in measures:
            scores_a, scores_b = scores[agent_a][name], scores[agent_b][name]
            deltas = {qid: scores_b[qid] - scores_a[qid] for qid in scores_a}
            comparisons[name] = MetricComparison(
                mean_a=fmean(scores_a.values()),
                mean_b=fmean(scores_b.values()),
                p_value=paired_permutation_pvalue(list(deltas.values()), n_permutations, seed),
                per_query_delta=deltas,
            )
        result = RetrievalComparisonResult(agent_a=agent_a, agent_b=agent_b, metrics=comparisons)
        render_retrieval_comparison(result, self.rich_print)
        return result

    def __score_runs(
        self,
        runs: dict[str, dict[str, dict[str, float]]],
        measures: dict[str, Measure],
        relevance_threshold: int,
        retrieval_evaluator_name: str | None,
    ) -> dict[str, dict[str, dict[str, float]]]:
        """Returns the score of each query, by agent and metric.

        Raises:
            ValueError: If no document has a score.
        """
        coverage_measures = [measure for measure in measures.values() if is_coverage_measure(measure)]
        flat_measures = [measure for measure in measures.values() if not is_coverage_measure(measure)]
        scores: dict[str, dict[str, dict[str, float]]] = {agent: {} for agent in runs}
        if flat_measures:
            qrels = self.get_qrels(relevance_threshold, retrieval_evaluator_name=retrieval_evaluator_name)
            qrels = {qid: labels for qid, labels in qrels.items() if labels}
            self.__check_scores(qrels, "relevance", retrieval_evaluator_name)
            for agent, run in runs.items():
                scores[agent] |= calc_per_query(flat_measures, qrels, run)
        if coverage_measures:
            rubric_qrels = self.get_rubric_qrels(retrieval_evaluator_name)
            self.__check_scores(rubric_qrels, "subtopics", retrieval_evaluator_name)
            for agent, run in runs.items():
                scores[agent] |= calc_per_query(coverage_measures, rubric_qrels, run)
        return {
            agent: {name: values[str(measure)] for name, measure in measures.items()}
            for agent, values in scores.items()
        }

    def __check_scores(self, qrels: Collection[Any], kind: LabelKind, retrieval_evaluator_name: str | None) -> None:
        """Raises an error if there is nothing to measure."""
        if not qrels:
            outdated = {name for query in self for name in query._find_outdated_evaluators(retrieval_evaluator_name)}
            if outdated:
                raise ValueError(
                    f"The rubrics changed after the evaluation. Run {', '.join(sorted(outdated))} again to get {kind} "
                    "scores."
                )
            raise ValueError(
                f"No document has {kind} scores from {retrieval_evaluator_name or 'a retrieval evaluator'}. "
                f"Evaluators with such scores: {', '.join(find_labelers(self, kind)) or 'none'}."
            )

    @one_thread_at_a_time
    def get_rubric_qrels(
        self,
        retrieval_evaluator_name: str | None = None,
    ) -> list[Qrel]:
        """Returns the criteria covered by each document.

        The coverage metrics, such as `StRecall`, need these rows. Each row has a query, a document and a criterion. The
        name of the criterion is in the field `iteration`. They come from the `rubric_coverage` evaluator.

        A criterion that is not covered by any document gets a row with a document that does not exist. Otherwise, the
        metrics would not count that criterion.

        Args:
            retrieval_evaluator_name: The retrieval evaluator to use. Required if there are several.
        """

        evaluator_name = retrieval_evaluator_name or find_labeler(self, "subtopics")
        qrels = []
        for qid, query in self.queries.items():
            covered = {
                did: names
                for did, document in query.retrieved_docs.items()
                if (names := get_labels(query, document, evaluator_name, "subtopics")) is not None
            }
            query._warn_about_missing_labels(len(covered), evaluator_name)
            if not covered:
                continue
            qrels += [make_qrel(qid, did, 1, subtopic=name) for did, names in covered.items() for name in names]
            missed = {criterion.criterion_name for criterion in query.rubric}.difference(*covered.values())
            prefix = UNADDRESSED_DOC_PREFIX
            while any(did.startswith(prefix) for did in query.retrieved_docs):
                prefix = f"_{prefix}"
            qrels += [make_qrel(qid, f"{prefix}{name}", 1, subtopic=name) for name in sorted(missed)]
        if not qrels:
            logger.warning(
                "No addressed rubric criteria found. Coverage measures need judgements from a "
                "rubric_coverage evaluator."
            )
        return qrels

    @one_thread_at_a_time
    def get_qrels(
        self,
        relevance_threshold: int = 0,
        output_path: str | None = None,
        output_format: Literal["trec", "json"] = "trec",
        retrieval_evaluator_name: str | None = None,
    ) -> dict[str, dict[str, float]]:
        """Returns the relevance of each document, by query.

        Args:
            relevance_threshold: The lowest score of a relevant document. Scores are rounded first: 1.5 counts as 2, and 0.5
                as 1. Lower scores count as 0.
            output_path: The file to write the result to. By default, nothing is written.
            output_format: The format of the file, "trec" or "json".
            retrieval_evaluator_name: The retrieval evaluator to use. Required if there are several.

        Returns:
            The scores. For example, `{"q0": {"d0": 2}}`.
        """

        evaluator_name = retrieval_evaluator_name or find_labeler(self, "relevance")
        qrels = {qid: query.get_qrels(relevance_threshold, evaluator_name) for qid, query in self.queries.items()}
        if output_path and self.__is_trec(output_format):
            self.__write_trec(
                Path(output_path), ((qid, "Q0", did, rel) for qid, qrel in qrels.items() for did, rel in qrel.items())
            )
        elif output_path:
            Path(output_path).write_text(json.dumps(qrels), encoding="utf-8")
        return qrels

    @staticmethod
    def __is_trec(output_format: str) -> bool:
        if output_format.lower() not in {"trec", "json"}:
            raise ValueError(f'Unknown output_format "{output_format}". Use "trec" or "json".')
        return output_format.lower() == "trec"

    @staticmethod
    def __write_trec(path: Path, rows: Iterable[tuple[object, ...]]) -> None:
        lines = []
        for row in rows:
            values = [str(value) for value in row]
            if broken := [value for value in values if value.split() != [value]]:
                raise ValueError(
                    f'"{broken[0]}" is empty or contains a space, and a TREC file cannot store it. Use the "json" format.'
                )
            lines.append(" ".join(values) + "\n")
        path.write_text("".join(lines), encoding="utf-8")

    @staticmethod
    def __get_file_names(agents: Iterable[str]) -> dict[str, str]:
        """Returns a name for the file and the TREC run of each agent."""
        names = {agent: re.sub(r'[\\/:*?"<>|%\s]', lambda match: quote(match[0], safe=""), agent) for agent in agents}
        agents_by_name: dict[str, str] = {}
        for agent, name in names.items():
            other = agents_by_name.setdefault(name.casefold(), agent)
            if other != agent:
                raise ValueError(
                    f"The agents {other} and {agent} have the same file name on some systems. Export them one by one "
                    "with `agents`, to different folders."
                )
        return names

    @one_thread_at_a_time
    def get_runs(
        self,
        agents: list[str] | None = None,
        output_path: str | Path | None = None,
        output_format: Literal["trec", "json"] = "trec",
    ) -> dict[str, dict[str, dict[str, float]]]:
        """Returns the documents retrieved by each agent.

        Args:
            agents: The names of the agents. Defaults to all of them.
            output_path: Where to write the result. By default, nothing is written. For "trec", it is a folder with one
                file for each agent. For "json", it is one file.
            output_format: The format of the files, "trec" or "json".

        Returns:
            The score of each document. For example, `{"agent1": {"q0": {"d0": 0.9}}}`.
        """

        runs_by_agent: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
        for query in self.queries.values():
            runs = query.get_runs(agents)
            for agent, run in runs.items():
                runs_by_agent[agent].update(run)
        if output_path and self.__is_trec(output_format):
            output_path = Path(output_path)
            output_path.mkdir(parents=True, exist_ok=True)
            names = self.__get_file_names(runs_by_agent)
            for agent, run in runs_by_agent.items():
                rows = (
                    (qid, "Q0", did, rank, score, names[agent])
                    for qid, docs in run.items()
                    for rank, (did, score) in enumerate(
                        sorted(docs.items(), key=lambda x: x[1], reverse=True), start=1
                    )
                )
                self.__write_trec(output_path / f"{names[agent]}.run", rows)
        elif output_path:
            Path(output_path).write_text(json.dumps(runs_by_agent), encoding="utf-8")

        return runs_by_agent

    def __evaluations(self, queries: Iterable[Query] | None = None) -> Iterator[tuple[Query, EvaluatorResult]]:
        for query in self if queries is None else queries:
            for evaluable in (
                *query.retrieved_docs.values(),
                *query.answers.values(),
                *query.pairwise_games.values(),
            ):
                for result in evaluable.evaluations.values():
                    yield query, result

    def __results(self, queries: Iterable[Query] | None = None) -> Iterator[EvaluatorResult | EloTournamentResult]:
        """Yields the evaluations of the queries and all the Elo tournaments."""
        for _, result in self.__evaluations(queries):
            yield result
        yield from self.elo_tournaments

    @one_thread_at_a_time
    def get_results(self, output_path: str | Path | None = None) -> list[dict[str, Any]]:
        """Returns the evaluations as a table.

        Each evaluation is one row, and all rows have the same columns. The value is None if a column does
        not apply. Lists, dictionaries and the Elo ratings are not included.

        Args:
            output_path: The CSV file to write the table to.
        """
        rows = [{"qid": query.qid, "query": query.query, **result.flatten()} for query, result in self.__evaluations()]
        columns = dict.fromkeys(name for row in rows for name in row)
        if output_path:
            with open(output_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, columns)
                writer.writeheader()
                writer.writerows(rows)
        return [{name: row.get(name) for name in columns} for row in rows]

    @one_thread_at_a_time
    def get_run_files(
        self,
        agents: list[str] | None = None,
        output_dir: str | Path | None = None,
    ) -> dict[str, RunFile]:
        """Returns the ranked documents of each agent.

        Each file contains the texts of the documents. `FileRetriever` can read it. If several agents retrieved a
        document, its metadata comes from the first one.

        Args:
            output_dir: The folder to write the files to. By default, nothing is written.
        """
        if agents is None:
            agents = sorted({agent for query in self for agent in query.retrieval_systems})
        run_files: dict[str, RunFile] = {}
        for agent in agents:
            runs: dict[str, list[RetrievedDocument]] = {}
            for query in self:
                scored = [
                    (document, score)
                    for document in query.retrieved_docs.values()
                    for retrieved_by, score in document.retrieved_by.items()
                    if retrieved_by == agent
                ]
                scored.sort(key=lambda pair: pair[1], reverse=True)
                runs[query.qid] = [
                    RetrievedDocument(did=document.did, text=document.text, score=score, metadata=document.metadata)
                    for document, score in scored
                ]
            run_files[agent] = RunFile(retriever_name=agent, runs=runs)
        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            names = self.__get_file_names(run_files)
            for agent, run_file in run_files.items():
                (output_dir / f"{names[agent]}.json").write_text(
                    run_file.model_dump_json(indent=2, exclude_none=True), encoding="utf-8"
                )
            logger.info(f"Wrote {len(run_files)} run files to {output_dir}")
        return run_files

    @one_thread_at_a_time
    def save(self, output_path: str | Path | None = None) -> None:
        """Saves the experiment to a JSON file.

        The evaluations are not in this file. They are saved to `evaluations_cache_path`.

        With an `output_path`, a copy of the experiment is saved. Its evaluations are written to a file that ends in
        `_results.jsonl`, in the same folder. Both files are overwritten. A warning is logged if the old results file
        has evaluations that are not in this experiment.

        Args:
            output_path: The file to write. Defaults to `save_path`. If `save_on_disk` is False, nothing is saved without
                it.
        """
        self.__save_new_results(self)
        if not self.save_on_disk and output_path is None:
            return
        output_path = output_path or self.save_path
        if output_path is None:
            raise ValueError("Cannot save experiment without a save path")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        is_own_file = self.save_path is not None and output_path.resolve() == self.save_path.resolve()
        if not (self.save_on_disk and is_own_file):
            results = list(self.__results())
            lines = [f"{result.model_dump_json()}\n" for result in results]
            results_path = self.__get_results_path(output_path)
            own_results_path = self.evaluations_cache_path
            if own_results_path and not is_own_file and results_path.resolve() == own_results_path.resolve():
                raise ValueError(f"The copy needs another name, because this experiment already uses {results_path}.")
            if results_path.exists():
                with results_path.open(encoding="utf-8") as f:
                    lost = set(f) - set(lines)
                if lost:
                    logger.warning(f"Overwriting {results_path}. {len(lost)} results in it are not in this experiment")
            with results_path.open("w", encoding="utf-8") as f:
                f.writelines(lines)
        output_dict: dict[str, Any] = {}

        # Do not save evaluations. They will be saved on _results.jsonl and loaded from there.
        exclude_fields = {
            "retrieved_docs": {"__all__": {"evaluations"}},
            "answers": {"__all__": {"evaluations"}},
            "pairwise_games": {"__all__": {"evaluations"}},
        }
        output_dict["queries"] = {
            qid: query.model_dump(exclude=exclude_fields, exclude_defaults=True) for qid, query in self.queries.items()
        }
        output_dict["experiment_name"] = self.experiment_name
        output_dict["elo_tournaments"] = [tournament.model_dump() for tournament in self.elo_tournaments]

        if is_own_file and self.__get_version(output_path) != self.__saved_version:
            logger.warning(
                f"Another process or another Experiment object changed {output_path}. Its changes are overwritten. Use one "
                "Experiment object for each file."
            )
        self.__write_file(output_path, [json.dumps(output_dict, indent=4, ensure_ascii=False, default=to_json_value)])
        if is_own_file:
            self.__saved_version = self.__get_version(output_path)

    @staticmethod
    def __get_version(path: Path) -> str | None:
        """Returns a hash of the file, or None if it does not exist."""
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None

    @staticmethod
    def __get_results_path(path: Path) -> Path:
        name = path.stem if path.suffix == ".json" else path.name
        return path.with_name(f"{name}_results.jsonl")

    @one_thread_at_a_time
    def __save_new_results(self, queries: Iterable[Query]) -> None:
        self.__remove_replaced_results(queries)
        for result in self.__results(queries):
            if id(result) not in self.__saved_results:
                self.save_result(result)
                self.__saved_results[id(result)] = result

    def __remove_replaced_results(self, queries: Iterable[Query]) -> None:
        """Removes the results of replaced documents, answers and games from the results file.

        The Elo tournaments are removed too if a game was replaced.
        """
        replaced = {query.qid: query._replaced_ids for query in queries if query._replaced_ids}
        if not replaced:
            return
        fields = {field for ids in replaced.values() for field, _ in ids}
        are_tournaments_outdated = not fields.isdisjoint({"qid", "game_id"})
        if are_tournaments_outdated:
            self.elo_tournaments = []

        def is_replaced(line: str) -> bool:
            try:
                result = json.loads(line)
            except json.JSONDecodeError:
                return False
            if "qid" not in result:
                return are_tournaments_outdated
            if "agent_a" in result:
                result["game_id"] = get_game_id(result["agent_a"], result["agent_b"])
            return any(result.get(field) == value for field, value in replaced.get(result.get("qid"), ()))

        if self.save_on_disk and self.evaluations_cache_path and self.evaluations_cache_path.is_file():
            with self.evaluations_cache_path.open(encoding="utf-8") as f:
                kept = [line for line in f if not is_replaced(line)]
            self.__write_file(self.evaluations_cache_path, kept)
        for qid in replaced:
            self.queries[qid]._replaced_ids = set()

    @staticmethod
    def __write_file(path: Path, lines: Iterable[str]) -> None:
        """Replaces a file in one step."""
        temp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        with temp_path.open("w", encoding="utf-8") as f:
            f.writelines(lines)
        temp_path.replace(path)

    @one_thread_at_a_time
    def save_result(self, result: EvaluatorResult | EloTournamentResult):
        """Appends one result to the evaluations file.

        Nothing is saved if `save_on_disk` is False.
        """

        if not self.save_on_disk:
            return
        if self.evaluations_cache_path is None:
            raise ValueError("Results cache path not set. Cannot dump result")

        with open(self.evaluations_cache_path, "a", encoding="utf-8") as f:
            f.write(result.model_dump_json() + "\n")

    def add_queries_from_csv(
        self,
        file_path: str,
        query_id_col: str | None = None,
        query_text_col: str = "query",
        exist_ok: bool = False,
    ):
        known_queries = len(self.queries)
        rows = read_csv(
            file_path,
            optional=() if query_id_col else ("qid",),
            qid=query_id_col or QUERY_ID_COLUMNS,
            query=query_text_col,
        )
        for idx, (row, metadata) in enumerate(rows):
            qid = row["qid"] or f"query_{idx}"
            if qid in self.queries and exist_ok:
                continue
            self.add_query(Query(qid=qid, query=row["query"], metadata=metadata), should_save=False)
        if added := len(self.queries) - known_queries:
            logger.info(f"Loaded {added} queries from {file_path}")
            self.save()

    def add_documents_from_csv(
        self,
        file_path: str,
        document_id_col: str | None = None,
        document_text_col: str = "document",
        query_id_col: str | None = None,
        agent_col: str | None = None,
        exist_ok: bool = False,
        force: bool = False,
    ):
        """Adds the retrieved documents in a CSV file.

        The other columns of the file are added as metadata. If a document has several rows, its text and its metadata
        come from the first one.

        Args:
            file_path: The CSV file.
            document_id_col: The column of the document id. Defaults to a common name, such as 'did' or 'document_id'.
            query_id_col: The column of the query id. Defaults to a common name, such as 'qid' or 'query_id'.
            document_text_col: The column of the document text.
            agent_col: The column of the agent name. If it is None, or if the file does not have this column, the
                documents are added without an agent. The order of the rows is the ranking of the agent.
            exist_ok: Whether to skip the warning about a document that is already there with other values.
            force: Whether to replace the documents and the rankings that are already there.
        """
        rows = read_csv(
            file_path,
            optional=("agent",),
            qid=query_id_col or QUERY_ID_COLUMNS,
            did=document_id_col or DOCUMENT_ID_COLUMNS,
            text=document_text_col,
            agent=agent_col or (),
        )
        documents: dict[tuple[str, str], Document] = {}
        rankings: dict[tuple[str, str], dict[str, float | None]] = defaultdict(dict)
        unknown_queries = set()
        for row, metadata in rows:
            qid, did, text = row["qid"], row["did"], row["text"]
            if qid not in self.queries:
                unknown_queries.add(qid)
                continue
            document = documents.setdefault((qid, did), Document(qid=qid, did=did, text=text, metadata=metadata))
            if document.text != text:
                logger.warning(
                    f"Document {did} of query {qid} has several texts in {file_path}. The first one is used."
                )
            if row["agent"]:
                rankings[qid, row["agent"]][did] = None
        if unknown_queries:
            logger.warning(f"Skipped {len(unknown_queries)} unknown queries: {', '.join(sorted(unknown_queries))}")
        self.__add_rankings(documents, rankings, file_path, force, exist_ok)

    def __add_rankings(
        self,
        documents: dict[tuple[str, str], Document],
        rankings: Mapping[tuple[str, str], Mapping[str, float | None]],
        file_path: str,
        force: bool,
        exist_ok: bool = False,
    ) -> None:
        """Adds the documents of a file by query and document id, and the scores by query, agent and document id."""
        ranked = {(qid, did) for (qid, _), scores in rankings.items() for did in scores}
        n_documents = sum(len(query.retrieved_docs) for query in self)
        for (qid, did), document in documents.items():
            if (qid, did) not in ranked or did in self.queries[qid].retrieved_docs:
                self.add_retrieved_doc(document, force=force, exist_ok=exist_ok, should_save=False)
        refused = set()
        for (qid, agent), scores in rankings.items():
            ranking = [documents[qid, did] for did in scores]
            values = [score for score in scores.values() if score is not None]
            if not self.queries[qid].add_ranking(agent, ranking, values or None, force, exist_ok=True):
                refused.add(agent)
        if refused:
            logger.warning(
                f"The rankings of {', '.join(sorted(refused))} in {file_path} are different from the saved ones. The saved "
                "ones are used. Use force=True to replace them."
            )
        n_new = sum(len(query.retrieved_docs) for query in self) - n_documents
        logger.info(f"Loaded {n_new} new documents from {file_path}")
        self.save()

    def add_retrieved_docs_from_runfile(
        self,
        run_file_path: str,
        corpus: dict[str, Document] | dict[str, str],
        top_k: int = 1000,
        force: bool = False,
    ):
        """Adds the retrieved documents in a TREC run file.

        Each line of the file has a query id, a value that is ignored, a document id, a rank, a score and the name of the
        agent, with spaces between them.

        Args:
            run_file_path: The run file. The best documents of each query must come first.
            corpus: The documents, or their texts, by document id.
            top_k: The maximum number of documents for each query and agent.
            force: Whether to replace the documents and the rankings that are already there.
        """
        rankings: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
        missing_docs = set()
        unknown_queries = set()
        with open(run_file_path, encoding="utf-8") as f:
            for number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    qid, _, did, _, score, agent = line.split()
                except ValueError as error:
                    raise ValueError(
                        f"Line {number} of {run_file_path} does not have 6 values: {line.strip()}"
                    ) from error
                agent = unquote(agent)
                if qid not in self.queries:
                    unknown_queries.add(qid)
                elif did not in corpus:
                    missing_docs.add(did)
                elif len(rankings[qid, agent]) < top_k:
                    rankings[qid, agent].setdefault(did, float(score))
        documents = {}
        for (qid, _), scores in rankings.items():
            for did in scores:
                source = corpus[did]
                text, metadata = (source.text, source.metadata) if isinstance(source, Document) else (source, None)
                documents[qid, did] = Document(qid=qid, did=did, text=text, metadata=metadata)
        if unknown_queries:
            logger.warning(f"Skipped {len(unknown_queries)} unknown queries: {', '.join(sorted(unknown_queries))}")
        if missing_docs:
            logger.warning(f"Skipped {len(missing_docs)} documents that are not in the corpus")
        self.__add_rankings(documents, rankings, run_file_path, force)

    def add_agent_answers_from_csv(
        self,
        file_path: str,
        agent_col: str = "agent",
        answer_text_col: str = "answer",
        query_id_col: str | None = None,
        exist_ok: bool = False,
        force: bool = False,
    ):
        """Adds the answers in a CSV file.

        The other columns of the file are added as metadata.

        Args:
            file_path: The CSV file.
            agent_col: The column of the agent name.
            answer_text_col: The column of the answer text.
            query_id_col: The column of the query id. Defaults to a common name, such as 'qid' or 'query_id'.
            exist_ok: Whether to skip the warning about a different answer that is already there.
            force: Whether to replace answers that are already there. Changed answers are evaluated again.
        """
        answers_read = 0
        warned_queries = set()
        rows = read_csv(file_path, qid=query_id_col or QUERY_ID_COLUMNS, agent=agent_col, answer=answer_text_col)
        for row, metadata in rows:
            qid, agent = row["qid"], row["agent"]
            if qid not in self.queries:
                if qid not in warned_queries:
                    warned_queries.add(qid)
                    logger.warning(f"Query {qid} found in {file_path} but not found in queries. Skipping")
                continue
            answer = AgentAnswer(qid=qid, agent=agent, text=row["answer"])
            answer.add_metadata(metadata)
            answers_read += self.add_agent_answer(answer, force=force, exist_ok=exist_ok, should_save=False)
        logger.info(f"Loaded {answers_read} answers from {file_path}")
        self.save()

    def add_answers_from_multiple_csv(
        self,
        answers_files: list[str],
        query_id_col: str | None = None,
        query_text_col: str = "query",
        answer_text_col: str = "answer",
    ):
        """Adds queries and answers from several CSV files.

        Each file contains the answers of one agent. The name of the file is the name of the agent.

        Args:
            answers_files: The CSV files.
            query_id_col: The column of the query id. Defaults to a common name, such as 'qid' or 'query_id'. Without such
                a column, the text of the query is its id.
            query_text_col: The column of the query text.
            answer_text_col: The column of the answer text.
        """
        added_rows = 0
        for file_path in answers_files:
            rows = read_csv(
                file_path,
                optional=() if query_id_col else ("qid",),
                qid=query_id_col or QUERY_ID_COLUMNS,
                query=query_text_col,
                answer=answer_text_col,
            )
            for row, _ in rows:
                qid = row["qid"] or row["query"]
                if qid in self.queries and self.queries[qid].query != row["query"]:
                    raise ValueError(f"Query {qid} in {file_path} has another text: {self.queries[qid].query}")
                self.add_query(row["query"], qid, should_save=False)
                self.add_agent_answer(row["answer"], Path(file_path).stem, qid, should_save=False)
                added_rows += 1
        if added_rows > 0:
            self.save()

    def _load_from_cache(self, cache_path: Path):
        if not cache_path.is_file():
            raise FileNotFoundError(f"Cache file {cache_path} not found")
        logger.info(f"Loading existing experiment from {cache_path}")
        with cache_path.open(encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                raise ValueError(f"Cache file {cache_path} is not a valid JSON file")
        read_experiment_name = data.get("experiment_name")
        if read_experiment_name and read_experiment_name != self.experiment_name:
            raise ValueError(
                f'The experiment in {cache_path} is named "{read_experiment_name}", not "{self.experiment_name}".'
            )

        queries_data = data.get("queries", {})
        for qid, q_data in queries_data.items():
            self.queries[qid] = Query.model_validate({**q_data, "qid": qid})

    def _load_results_from_cache(self, cache_path: Path | None):
        if cache_path is None:
            return
        with cache_path.open(encoding="utf-8") as f:
            lines = f.readlines()
        for line in lines:
            try:
                result = json.loads(line)
            except json.JSONDecodeError as e:
                logger.error(f"Invalid JSON in results cache, skipping line: {e}")
                continue
            try:
                if "qid" not in result:
                    self.elo_tournaments.append(EloTournamentResult.model_validate(result))
                    continue
                evaluable = self.__find_evaluable(result)
                result = evaluable.result_type.model_validate(result)
            except KeyError as e:
                logger.warning(f"Skipping a saved evaluation, because {e} is missing")
                continue
            except ValueError as e:
                logger.error(f"Skipping a saved evaluation, because it is not valid: {e}")
                continue
            self.add_evaluation(
                (self.queries[result.qid], evaluable),
                result,
                should_save=False,
                exist_ok=True,
                force=True,
                should_print=False,
            )
        self.__saved_results = {id(result): result for result in self.__results()}
        if self.save_on_disk and lines and not lines[-1].endswith("\n"):
            with cache_path.open("a", encoding="utf-8") as f:
                f.write("\n")

    def __find_evaluable(self, result: dict[str, Any]) -> Evaluable:
        """Returns the document, the answer or the game of a saved result."""
        query = self.queries[result["qid"]]
        if "did" in result:
            return query.retrieved_docs[result["did"]]
        if "agent" in result:
            return query.answers[result["agent"]]
        agents = result["agent_a"], result["agent_b"]
        return query.get_pairwise_game(*agents) or query.add_pairwise_game(*agents)

    def __len__(self):
        return len(self.queries)

    def __iter__(self):
        return iter(list(self.queries.values()))

    def __getitem__(self, key: str) -> Query:
        return self.queries[key]

    def __contains__(self, key: str) -> bool:
        return key in self.queries

    def keys(self):
        return self.queries.keys()

    @classmethod
    def load(cls, experiment_name: str, path: str | Path, evaluations_cache_path: str | Path | None = None) -> Self:
        """Opens a saved experiment.

        Args:
            experiment_name: The name of the experiment.
            path: The JSON file with the queries, documents and answers.
            evaluations_cache_path: The JSON Lines file with the evaluations. Defaults to the
                name of `path` with `_results.jsonl` at the end.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the experiment in the file has another name.
        """
        if not Path(path).is_file():
            raise FileNotFoundError(f"There is no experiment in {path}.")
        return cls(experiment_name=experiment_name, save_path=path, evaluations_cache_path=evaluations_cache_path)
