from __future__ import annotations

import asyncio
import csv
import json
import logging
import os
import warnings
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

from ragelo.measures import (
    UNADDRESSED_DOC_PREFIX,
    calc_aggregate,
    calc_per_query,
    is_coverage_measure,
    make_qrel,
    make_run,
    paired_permutation_pvalue,
    parse_measure,
)
from ragelo.presenters import render_evaluation, render_retrieval_comparison, render_retrieval_summary
from ragelo.retrievers import RetrievedDocument, Retriever, RunFile
from ragelo.types.answer_formats import SubtopicJudgment
from ragelo.types.evaluables import AgentAnswer, Document, Evaluable
from ragelo.types.query import Query
from ragelo.types.results import EloTournamentResult, EvaluatorResult, MetricComparison, RetrievalComparisonResult
from ragelo.utils import call_async_fn, get_pbar, read_csv

if TYPE_CHECKING:
    from ir_measures import Qrel

logger = logging.getLogger(__name__)

QUERY_ID_COLUMNS = ("query_id", "qid", "question_id", "q_id", "queryid", "questionid")
DOCUMENT_ID_COLUMNS = ("document_id", "did", "doc_id", "d_id", "documentid", "passage_id", "pid", "p_id", "passageid")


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
        documents and answers that are missing.

        Args:
            experiment_name: The name of the experiment. It is also used in the names of its files.
            save_path: The JSON file for the queries, documents and answers. Defaults to
                `ragelo_cache/<experiment_name>.json`.
            evaluations_cache_path: The JSON Lines file for the evaluations. Defaults to
                `<experiment_name>_results.jsonl`, in the same folder as `save_path`.
            save_on_disk: Whether to save the experiment to these files.
            show_results: Whether to print each new evaluation.
            rich_print: Whether to print with colors.
            clear_evaluations: Whether to start without the saved evaluations.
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
                self.evaluations_cache_path = self.save_path.with_name(f"{self.experiment_name}_results.jsonl")
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            self.save_path.touch()
            if self.save_path.stat().st_size > 0:
                self._load_from_cache(self.save_path)
                if not self.evaluations_cache_path.is_file():
                    logger.warning(
                        f"The experiment was opened without evaluations, because {self.evaluations_cache_path} does not "
                        "exist. If they are in another file, pass its path as evaluations_cache_path."
                    )
            self.evaluations_cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.evaluations_cache_path.touch()
        else:
            logger.info("No save path provided. Will not save the experiment to disk.")

        if queries_csv_path:
            self.add_queries_from_csv(queries_csv_path, query_id_col, query_text_col, exist_ok=True)
        if documents_csv_path:
            self.add_documents_from_csv(
                documents_csv_path,
                document_id_col,
                document_text_col,
                query_id_col,
                agent_col,
                exist_ok=True,
            )
        if answers_csv_path:
            self.add_agent_answers_from_csv(
                answers_csv_path,
                agent_col,
                answer_text_col,
                query_id_col,
                exist_ok=True,
            )

        if self.evaluations_cache_path and self.evaluations_cache_path.is_file():
            self._load_results_from_cache(self.evaluations_cache_path)
        if clear_evaluations:
            self.__clear_all_evaluations()
        self.save()

    def add_query(
        self,
        query: Query | str,
        query_id: str | None = None,
        metadata: dict | None = None,
        force: bool = False,
        should_save: bool = True,
    ) -> str:
        """
        Adds a query to the collection of queries. Re-adding an existing query is a no-op that
        keeps the stored query and everything accumulated on it.
        Args:
            query (Query | str): The query to be added. It can be an instance of the Query class or a string.
            query_id (str | None, optional): The identifier for the query.
                If not provided, a default ID will be generated.
            metadata (dict | None, optional): Additional metadata for the query. Defaults to None.
            force (bool, optional): Replace an existing query outright, discarding its retrieved
                documents, answers, games and their evaluations. Defaults to False, which keeps the
                stored query and ignores the re-declaration.
            should_save (bool, optional): Whether to persist the experiment state after adding the query.
                Defaults to True.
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
            doc (Document | str): The document to be added. It can be an instance of the Document class or a string.
            query_id (Optional[str]): The query used to retrieve the document. Required if the document is a string.
            doc_id (Optional[str]): The identifier for the document. Required if the document is a string.
            score (Optional[float]): The score of the document. Defaults to None.
            agent (Optional[str]): The agent that retrieved the document. Defaults to None.
            force (bool): Whether to replace the text and the metadata of the stored document. The new document
                starts without evaluations and keeps the scores of all agents. An equal document keeps its evaluations.
            exist_ok (bool): Whether to skip the warning about a document that is already there with a different text.
            should_save (bool): Whether to persist the experiment state after adding the document.
                Defaults to True.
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
        """Pools each retriever's documents into every query, with its mapping key as the agent name.

        Skips pairs already in `retrieval_systems` and saves per fetch, so a re-run only fetches
        what is missing. Failed fetches raise RuntimeError once everything else is pooled.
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
                    return query, name, list(await retriever.retrieve(query, top_k))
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
                if isinstance(result, Exception):
                    failures.append((query.qid, name, result))
                    logger.error(f"Retriever {name} failed for query {query.qid}: {result}")
                    continue
                self.__add_run(query, name, result)
                self.save()
        finally:
            pbar.close()
            for task in tasks:
                task.cancel()
        if failures:
            qid, name, error = failures[0]
            raise RuntimeError(
                f"{len(failures)} of {len(tasks)} retrieve calls failed, first: {name} on query {qid}: {error!r}. "
                "Successful calls are saved, so re-running retries only the failed ones."
            ) from error

    def __add_run(self, query: Query, agent: str, docs: list[RetrievedDocument]) -> None:
        for rank, doc in enumerate(docs):
            pooled = query.retrieved_docs.get(doc.did)
            if pooled is not None and pooled.text != doc.text:
                raise ValueError(
                    f"Retriever {agent} returned document {doc.did} for query {query.qid} with text that "
                    "differs from the pooled copy. Retrievers searching different corpora must namespace "
                    "their document IDs."
                )
            score = doc.score if doc.score is not None else 1 / (rank + 1)
            query.add_retrieved_doc(
                Document(qid=query.qid, did=doc.did, text=doc.text, metadata=doc.metadata),
                score=score,
                agent=agent,
                exist_ok=True,
            )

    def add_agent_answers(self, answers: list[AgentAnswer], force: bool = False, exist_ok: bool = False) -> int:
        added = 0
        for answer in answers:
            added += self.add_agent_answer(answer, force=force, exist_ok=exist_ok, should_save=False)
        if added > 0:
            self.save()
        if added < len(answers):
            logger.info(f"Added {added} out of {len(answers)} answers. Use force=True to overwrite existing answers.")
        return added

    def add_agent_answer(
        self,
        answer: AgentAnswer | str,
        agent: str | None = None,
        query_id: str | None = None,
        force: bool = False,
        exist_ok: bool = False,
        should_save: bool = True,
    ) -> bool:
        """Add an answer generated by an agent to a query.
        Args:
            answer (AgentAnswer | str): The answer to be added. It can be an instance of AgentAnswer or a string.
            agent (str | None): The agent that generated the answer. If not provided, a default name will be generated.
            query_id (str | None): The query to which the answer should be added.
                Required if the answer is a string.
            force (bool): Whether to overwrite an existing answer (see `Query.add_agent_answer`). Defaults to False.
            exist_ok (bool): Whether to skip the warning about a different answer that is already there.
            should_save (bool): Whether to persist the experiment state after adding the answer.
                Defaults to True.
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

    def add_evaluation(
        self,
        eval_tuple: tuple[Query, Evaluable] | None,
        evaluation: EvaluatorResult | EloTournamentResult,
        should_save: bool = True,
        should_print: bool | None = None,
        force: bool = False,
        exist_ok: bool = False,
    ):
        """Add an evaluation to the queries and optionally save the result.
        Args:
            eval_tuple (tuple[Query, Evaluable] | None): The query and evaluable to add the evaluation to.
                If None, the evaluation is an EloTournamentResult.
            evaluation (EvaluatorResult | EloTournamentResult): The evaluation result to be added.
            should_save (bool): Whether to save the result to disk. Defaults to True.
            should_print (bool | None): Whether to render the evaluation. Defaults to None.
                If None, will use the show_results attribute.
            force (bool): Whether to overwrite an existing evaluation. Defaults to False.
            exist_ok (bool): Whether to skip the warning about an evaluation that is already there.
        """
        if isinstance(evaluation, EloTournamentResult):
            if should_save:
                self.__save_unsaved_results(self)
            self.elo_tournaments.append(evaluation)
            added = True
        elif eval_tuple is None:
            raise ValueError("eval_tuple is required when evaluation is not an EloTournamentResult")
        else:
            qid = evaluation.qid
            if qid not in self.queries:
                raise ValueError(f"Query {qid} not found in queries")
            evaluable = eval_tuple[1]
            added = self.queries[qid].add_evaluation(evaluable, evaluation, force=force, exist_ok=exist_ok)
            if added and should_save:
                self.__save_unsaved_results([self.queries[qid]])
        if not added:
            return
        if should_save:
            self.save_result(evaluation)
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
        """Evaluate the retrieval performance of agents using specified metrics.
        Args:
            metrics (list[str]): A list of metrics to use. defaults to ["Precision@10", "nDCG@10", "Judged@10"].
                Coverage measures (`alpha_nDCG`, `alpha_DCG`, `StRecall`, `NRBP`, `nNRBP`) are computed over
                the rubric qrels from `get_rubric_qrels()`; every other measure over the flat qrels from
                `get_qrels()`. Coverage measures additionally require `pip install 'ir-measures[pyndeval]'`.
            relevance_threshold (int): The lowest score of a relevant document. Lower scores count as 0.
            retrieval_evaluator_name (str | None): The name of the retrieval evaluator to use to get the relevance
                of the documents.
        Returns:
            dict[str, dict[str, float]]: A dictionary where keys are agent names and values are dictionaries of scores.
        Raises:
            ImportError: If the `ir_measures` package is not installed.
            ValueError: If a metric does not exist, or if no document has a score.
        Example:
        >>> results = experiment.evaluate_retrieval(metrics=["Precision@10", "nDCG@10"], relevance_threshold=1)
        >>> print(results)
        {
            "agent1": {
                "Precision@10": 0.5,
                "nDCG@10": 0.6
            },
            "agent2": {
                "Precision@10": 0.4,
                "nDCG@10": 0.5
            }
        }
        """

        measures = [parse_measure(metric) for metric in metrics]
        metrics = [str(m) for m in measures]
        flat_measures = [m for m in measures if not is_coverage_measure(m)]
        coverage_measures = [m for m in measures if is_coverage_measure(m)]

        qrels = self.__get_scored_qrels(relevance_threshold, retrieval_evaluator_name) if flat_measures else {}
        rubric_qrels = self.__get_scored_rubric_qrels(retrieval_evaluator_name) if coverage_measures else []
        runs = self.get_runs()
        results = {}
        for agent, run in runs.items():
            scores: dict[str, float] = {}
            if flat_measures:
                scores.update(calc_aggregate(flat_measures, qrels, run))
            if coverage_measures:
                scores.update(calc_aggregate(coverage_measures, rubric_qrels, make_run(run)))
            results[agent] = scores

        render_retrieval_summary(results, metrics, relevance_threshold, self.rich_print)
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
        """Paired per-metric comparison of two agents' runs, with a sign-flip permutation p-value.

        Means run over every evaluated query, counting one absent from an agent's run as 0; deltas
        and win/tie/loss counts read as agent_b minus agent_a.
        """
        measures = [parse_measure(metric) for metric in metrics]
        flat_measures = [m for m in measures if not is_coverage_measure(m)]
        coverage_measures = [m for m in measures if is_coverage_measure(m)]

        runs = self.get_runs([agent_a, agent_b])
        unknown = [agent for agent in (agent_a, agent_b) if agent not in runs]
        if unknown:
            known = sorted({agent for query in self for agent in query.retrieval_systems})
            raise ValueError(f"No retrieved documents for {', '.join(unknown)}. Agents with runs: {known}")

        qrels = self.__get_scored_qrels(relevance_threshold, retrieval_evaluator_name) if flat_measures else {}
        rubric_qrels = self.__get_scored_rubric_qrels(retrieval_evaluator_name) if coverage_measures else []
        flat_qids = {qid for qid, judgments in qrels.items() if judgments}
        coverage_qids = {qrel.query_id for qrel in rubric_qrels}

        per_agent: dict[str, dict[str, dict[str, float]]] = {}
        for agent in (agent_a, agent_b):
            scores = calc_per_query(flat_measures, qrels, runs[agent]) if flat_measures else {}
            if coverage_measures:
                scores.update(calc_per_query(coverage_measures, rubric_qrels, make_run(runs[agent])))
            per_agent[agent] = scores

        comparisons: dict[str, MetricComparison] = {}
        for measure in measures:
            name = str(measure)
            qids = sorted(coverage_qids if is_coverage_measure(measure) else flat_qids)
            scores_a = per_agent[agent_a].get(name, {})
            scores_b = per_agent[agent_b].get(name, {})
            deltas = {qid: scores_b.get(qid, 0.0) - scores_a.get(qid, 0.0) for qid in qids}
            comparisons[name] = MetricComparison(
                mean_a=sum(scores_a.get(qid, 0.0) for qid in qids) / len(qids),
                mean_b=sum(scores_b.get(qid, 0.0) for qid in qids) / len(qids),
                p_value=paired_permutation_pvalue(list(deltas.values()), n_permutations, seed),
                per_query_delta=deltas,
            )
        result = RetrievalComparisonResult(agent_a=agent_a, agent_b=agent_b, metrics=comparisons)
        render_retrieval_comparison(result, self.rich_print)
        return result

    def __get_scored_qrels(
        self, relevance_threshold: int, retrieval_evaluator_name: str | None
    ) -> dict[str, dict[str, float]]:
        qrels = self.get_qrels(relevance_threshold, retrieval_evaluator_name=retrieval_evaluator_name)
        self.__check_evaluator("relevance", retrieval_evaluator_name, has_scores=any(qrels.values()))
        return qrels

    def __get_scored_rubric_qrels(self, retrieval_evaluator_name: str | None) -> list[Qrel]:
        qrels = self.get_rubric_qrels(retrieval_evaluator_name)
        self.__check_evaluator("subtopics", retrieval_evaluator_name, has_scores=bool(qrels))
        return qrels

    def __check_evaluator(self, score: str, retrieval_evaluator_name: str | None, has_scores: bool) -> None:
        """Raises an error if the metrics would be 0 without a reason.

        Args:
            score: The method of an answer that the metrics need.
            retrieval_evaluator_name: The evaluator to use, or None for any.
            has_scores: Whether there is anything to calculate the metrics with.
        """
        names = {
            name
            for query in self
            for document in query.retrieved_docs.values()
            for name, evaluation in document.evaluations.items()
            if callable(getattr(evaluation.answer, score, None))
        }
        if not has_scores or not names or retrieval_evaluator_name not in (None, *names):
            raise ValueError(
                f"No document has {score} scores from {retrieval_evaluator_name or 'a retrieval evaluator'}. "
                f"Evaluators with such scores: {', '.join(sorted(names)) or 'none'}."
            )

    def get_rubric_qrels(
        self,
        retrieval_evaluator_name: str | None = None,
    ) -> list[Qrel]:
        """
        Retrieve subtopic qrels, where each of a query's rubric criteria is one subtopic.

        Coverage measures such as `StRecall` and `alpha_nDCG` reward a ranking that collectively
        addresses all of a query's criteria and discount redundancy, so they need to know which
        criterion each document addresses. The flat qrels from `get_qrels()` cannot express that:
        they hold one relevance value per document. Here the criterion name travels in the
        `iteration` field, which is where `ir_measures` expects a subtopic id.

        Only judgements from a `rubric_coverage` evaluator contribute, since only those record
        which criteria a document addresses.

        A criterion nothing addresses is declared against an unretrievable placeholder document.
        `ndeval` derives a query's subtopics from its *relevant* rows only, so a criterion with no
        relevant document would otherwise not exist as far as the measure is concerned: the
        denominator would be the criteria retrieval happened to find rather than the whole rubric,
        and a query with no addressed criterion would drop out of the aggregate entirely. A
        relevance-0 row does not work for this, as it declares no subtopic.
        Args:
            retrieval_evaluator_name (str | None): The name of the retrieval evaluator to read the addressed
                criteria from. If None, any evaluation carrying addressed criteria is used.
        Returns:
            list[Qrel]: One qrel per (query, criterion, addressing document).
        """

        qrels = []
        for qid, query in self.queries.items():
            addressed: set[str] = set()
            for did, document in query.retrieved_docs.items():
                for name, evaluation in document.evaluations.items():
                    if retrieval_evaluator_name is not None and name != retrieval_evaluator_name:
                        continue
                    answer = evaluation.answer
                    if not isinstance(answer, SubtopicJudgment) or not callable(answer.subtopics):
                        continue
                    for subtopic in answer.subtopics():
                        addressed.add(subtopic)
                        qrels.append(make_qrel(qid, did, 1, subtopic=subtopic))
            for criterion in query.rubric:
                if criterion.criterion_name not in addressed:
                    qrels.append(
                        make_qrel(
                            qid,
                            f"{UNADDRESSED_DOC_PREFIX}{criterion.criterion_name}",
                            1,
                            subtopic=criterion.criterion_name,
                        )
                    )
        if not qrels:
            logger.warning(
                "No addressed rubric criteria found. Coverage measures need judgements from a "
                "rubric_coverage evaluator."
            )
        return qrels

    def get_qrels(
        self,
        relevance_threshold: int = 0,
        output_path: str | None = None,
        output_format: Literal["trec", "json"] = "trec",
        retrieval_evaluator_name: str | None = None,
    ) -> dict[str, dict[str, float]]:
        """Retrieve the qrels (query relevance judgments) for the queries.
        Args:
            relevance_threshold (int): The lowest score of a relevant document. Lower scores count as 0.
            output_path (str | None): The path to save the qrels to disk. If None, the qrels are not saved.
            output_format (Literal["trec", "json"]): The format to save the qrels. Defaults to "trec".
            retrieval_evaluator_name (str | None): The name of the retrieval evaluator to use to get the relevance of
                the documents.
        Returns:
            dict[str, dict[str, float]]: A dictionary where each key is a query ID and the value is another dictionary
                mapping document IDs to their relevance scores.
        """

        qrels = {}
        for qid, query in self.queries.items():
            qrels[qid] = query.get_qrels(
                relevance_threshold=relevance_threshold, retrieval_evaluator_name=retrieval_evaluator_name
            )
        if output_path:
            with open(output_path, "w") as f:
                if output_format.lower() == "trec":
                    for qid, qrel in qrels.items():
                        f.writelines(f"{qid} Q0 {did} {rel}\n" for did, rel in qrel.items())
                elif output_format.lower() == "json":
                    json.dump(qrels, f)
                else:
                    raise ValueError(
                        f"Invalid output format for QRELS: {output_format}Valid options are 'trec' and 'json'"
                    )
        return qrels

    def get_runs(
        self,
        agents: list[str] | None = None,
        output_path: str | Path | None = None,
        output_format: str = "trec",
    ) -> dict[str, dict[str, dict[str, float]]]:
        """Retrieve runs for specified agents.
        This method aggregates runs from all queries and organizes them by agent.
        Args:
            agents (list[str] | None): A list of agent names to filter the runs.
                If None, runs for all agents are retrieved.
            output_path (str | None): The path to save the runs to disk. If None, the runs are not saved.
            output_format (str): The format to save the runs. Defaults to "trec". If TREC, output_path should be a
                directory, and each agent will have a separate file.
        Returns:
            dict[str, dict[str, dict[str, float]]]: A nested dictionary where the first level keys are agent names,
            the second level keys are query IDs, and the third level keys are document IDs with their scores.
        """

        runs_by_agent: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
        for query in self.queries.values():
            runs = query.get_runs(agents)
            for agent, run in runs.items():
                runs_by_agent[agent].update(run)
        if output_path:
            if isinstance(output_path, str):
                output_path = Path(output_path)
            if output_format.lower() == "trec":
                if not output_path.is_dir():
                    output_path.mkdir(exist_ok=True)
                for agent, run in runs_by_agent.items():
                    with (output_path / f"{agent}.run").open("w") as f:
                        for qid, docs in run.items():
                            sorted_scores = sorted(docs.items(), key=lambda x: x[1], reverse=True)
                            for idx, (did, score) in enumerate(sorted_scores):
                                f.write(f"{qid} Q0 {did} {idx + 1} {score} {agent}\n")
            elif output_format.lower() == "json":
                with output_path.open("w") as f:
                    json.dump(runs_by_agent, f)

        return runs_by_agent

    def __evaluations(self) -> Iterator[tuple[Query, EvaluatorResult]]:
        for query in self:
            for evaluable in (
                *query.retrieved_docs.values(),
                *query.answers.values(),
                *query.pairwise_games.values(),
            ):
                for result in evaluable.evaluations.values():
                    yield query, result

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

    def get_run_files(
        self,
        agents: list[str] | None = None,
        output_dir: str | Path | None = None,
    ) -> dict[str, RunFile]:
        """One reusable run file per agent, reconstructing each ranked list from the pooled documents.

        A pooled document's metadata comes from whichever agent retrieved it first, so it rides
        along for tracing rather than as the exporting agent's own record.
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
            for agent, run_file in run_files.items():
                (output_dir / f"{agent}.json").write_text(run_file.model_dump_json(indent=2, exclude_none=True))
            logger.info(f"Wrote {len(run_files)} run files to {output_dir}")
        return run_files

    def save(self, output_path: str | Path | None = None) -> None:
        """Saves the experiment to a JSON file.

        The evaluations are not in this file. They are saved to `evaluations_cache_path`.

        If `save_on_disk` is False, nothing is saved without an `output_path`. With it, the evaluations are written
        to `<experiment_name>_results.jsonl` in the same folder. Both files are overwritten. A warning is logged if
        the old results file has evaluations that are not in this experiment.

        Args:
            output_path: The file to write. Defaults to `save_path`.
        """
        self.__save_unsaved_results(self)
        if not self.save_on_disk and output_path is None:
            return
        output_path = output_path or self.save_path
        if output_path is None:
            raise ValueError("Cannot save experiment without a save path")
        output_path = Path(output_path)
        if not self.save_on_disk:
            results = [*(result for _, result in self.__evaluations()), *self.elo_tournaments]
            lines = [f"{result.model_dump_json()}\n" for result in results]
            results_path = output_path.with_name(f"{self.experiment_name}_results.jsonl")
            if results_path.exists():
                with results_path.open() as f:
                    lost = set(f) - set(lines)
                if lost:
                    logger.warning(f"Overwriting {results_path}. {len(lost)} results in it are not in this experiment")
            with results_path.open("w") as f:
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

        self.__write_file(output_path, [json.dumps(output_dict, indent=4, ensure_ascii=False)])

    def __save_unsaved_results(self, queries: Iterable[Query]) -> None:
        self.__remove_replaced_results(queries)
        for query in queries:
            while query._unsaved_results:
                self.save_result(query._unsaved_results[0])
                query._unsaved_results.pop(0)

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
            if result.get("evaluator_name") == "EloTournament":
                return are_tournaments_outdated
            return any(result.get(field) == value for field, value in replaced.get(result.get("qid"), ()))

        if self.save_on_disk and self.evaluations_cache_path:
            with self.evaluations_cache_path.open() as f:
                kept = [line for line in f if not is_replaced(line)]
            self.__write_file(self.evaluations_cache_path, kept)
        for qid in replaced:
            self.queries[qid]._replaced_ids = set()

    @staticmethod
    def __write_file(path: Path, lines: Iterable[str]) -> None:
        """Replaces a file in one step."""
        temp_path = path.with_name(f"{path.name}.tmp")
        with temp_path.open("w") as f:
            f.writelines(lines)
        temp_path.replace(path)

    def save_result(self, result: EvaluatorResult | EloTournamentResult):
        """Appends one result to the evaluations file.

        Nothing is saved if `save_on_disk` is False.
        """

        if not self.save_on_disk:
            return
        if self.evaluations_cache_path is None:
            raise ValueError("Results cache path not set. Cannot dump result")

        with open(self.evaluations_cache_path, "a+") as f:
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
    ):
        """Loads a list of retrieved documents from a csv file. The other columns of the file are added as metadata.
        Args:
            file_path (str): Path to the CSV file with the retrieved documents.
            document_id_col (str): Name of the column with the document id.
                Defaults to a common name, such as 'did' or 'document_id'.
            query_id_col (str): Name of the column with the query id to which the document was retrieved.
                Defaults to a common name, such as 'qid' or 'query_id'.
            document_text_col (str): Name of the column with the document text. Defaults to 'document'.
            agent_col (str): Name of the column with the agent name. If it is None, or if the file does not have
                this column, the documents are added without an agent.
            exist_ok (bool): Whether to skip the warning about a document that is already there with a different text.
        """
        documents_read = 0
        warned_queries = set()
        rows = read_csv(
            file_path,
            optional=("agent",),
            qid=query_id_col or QUERY_ID_COLUMNS,
            did=document_id_col or DOCUMENT_ID_COLUMNS,
            text=document_text_col,
            agent=agent_col or (),
        )
        for row, metadata in rows:
            qid, did, agent = row["qid"], row["did"], row["agent"]
            if qid not in self.queries:
                if qid not in warned_queries:
                    warned_queries.add(qid)
                    logger.warning(f"Query {qid} found in {file_path} but not found in queries. Skipping")
                continue
            documents_read += did not in self.queries[qid].retrieved_docs
            doc = Document(qid=qid, did=did, text=row["text"])
            doc.add_metadata(metadata)
            self.add_retrieved_doc(doc, agent=agent, exist_ok=exist_ok, should_save=False)
        if documents_read > 0:
            logger.info(f"Loaded {documents_read} new documents from {file_path}")
            self.save()

    def add_retrieved_docs_from_runfile(
        self,
        run_file_path: str,
        corpus: dict[str, Document] | dict[str, str],
        top_k: int = 1000,
    ):
        """
        Adds the retrieved documents from a run file to the queries.

        A run file has, traditionally, the following format:
            qid, Q0, docid, rank, score, run_name
        The run name will be considered as the agent that retrieved the documents.
            The second column is usually ignored.
        Args:
            run_file_path (str): Path to the run file.
            corpus (dict[str, Document] | dict[str, str]): A dictionary with the documents.
                If a dictionary with just docid and text is provided, we will use it as a corpus.
                Otherwise, we will assume it's a dictionary with docid as key and Document object as value.
            top_k (int): The maximum number of documents to add for each query.
                Assumes that the run file is ordered by rank.
        """
        documents_read = set()
        missing_docs = set()
        docs_per_query = {}
        warned_queries = set()

        if isinstance(next(iter(corpus.values())), str):
            corpus = {k: str(v) for k, v in corpus.items()}

        if not os.path.isfile(run_file_path):
            raise FileNotFoundError(f"Run file {run_file_path} not found")
        with open(run_file_path, "r", encoding="utf-8") as f:
            for line in f:
                qid, _, did, _, score, agent = line.strip().split()
                if did not in corpus:
                    missing_docs.add(did)
                    continue
                doc = corpus[did]
                if isinstance(doc, str):
                    doc = Document(qid=qid, did=did, text=doc)
                if qid not in self.queries:
                    if qid not in warned_queries:
                        warned_queries.add(qid)
                        logger.warning(f"Query {qid} not found in queries. Skipping")
                    continue
                if qid not in docs_per_query:
                    docs_per_query[qid] = 0
                if docs_per_query[qid] < top_k:
                    self.add_retrieved_doc(doc, qid, score=float(score), agent=agent, should_save=False)
                    docs_per_query[qid] += 1
                    documents_read.add(did)
        if len(missing_docs) > 0:
            logger.warning(f"Loaded {len(documents_read)} documents. {len(missing_docs)} missing docs")
        if documents_read:
            self.save()

    def add_agent_answers_from_csv(
        self,
        file_path: str,
        agent_col: str = "agent",
        answer_text_col: str = "answer",
        query_id_col: str | None = None,
        exist_ok: bool = False,
    ):
        """Adds agent answers from a CSV file to the queries. The other columns of the file are added as metadata.
        Args:
            file_path (str): Path to the CSV file with the agent answers.
            agent_col (str): Name of the column with the agent name. Defaults to 'agent'.
            answer_text_col (str): Name of the column with the answer text. Defaults to 'answer'.
            query_id_col (str): Name of the column with the query id.
                Defaults to a common name, such as 'qid' or 'query_id'.
            exist_ok (bool): Whether to skip the warning about a different answer that is already there.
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
            answers_read += self.add_agent_answer(answer, exist_ok=exist_ok, should_save=False)
        if answers_read > 0:
            logger.info(f"Loaded {answers_read} answers from {file_path}")
            self.save()

    def add_answers_from_multiple_csv(
        self,
        answers_files: list[str],
        query_id_col: str | None = None,
        query_text_col: str = "query",
        answer_text_col: str = "answer",
    ):
        """Loads queries and answers from a list of CSVs with queries and answers generated by agents.
        We assume that each csv was generated by a single agent, and name each agent according to the file name.
        Args:
            answers_files (list[str]): List of paths to the CSV files with the answers.
            query_id_col (str): The column name with the query ID.
                Defaults to a common name, such as 'qid' or 'query_id'. Without such a column, the query text is the ID.
            query_text_col (str): The column name with the query text. Defaults to 'query'.
            answer_text_col (str): The column name with the answer text. Defaults to 'answer'.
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
                if qid not in self.queries:
                    self.add_query(row["query"], qid, should_save=False)
                self.add_agent_answer(row["answer"], Path(file_path).stem, qid, should_save=False)
                added_rows += 1
        if added_rows > 0:
            self.save()

    def __clear_all_evaluations(self, should_save: bool = False):
        logger.warning(f"Clearing all evaluations for {len(self)} queries")
        doc_eval_count = 0
        game_eval_count = 0
        answer_eval_count = 0
        for query in self.queries.values():
            for doc in query.retrieved_docs.values():
                if len(doc.evaluations) > 0:
                    doc_eval_count += len(doc.evaluations)
                doc.evaluations = {}
            for game in query.pairwise_games.values():
                if len(game.evaluations) > 0:
                    game_eval_count += len(game.evaluations)
                game.evaluations = {}
            for answer in query.answers.values():
                if len(answer.evaluations) > 0:
                    answer_eval_count += len(answer.evaluations)
                answer.evaluations = {}
        self.elo_tournaments = []
        if doc_eval_count > 0 or game_eval_count > 0 or answer_eval_count > 0:
            logger.info(
                f"Cleared {doc_eval_count} document evaluations, {game_eval_count} game evaluations, "
                f"and {answer_eval_count} answer evaluations"
            )

        if should_save:
            if self.evaluations_cache_path and os.path.isfile(self.evaluations_cache_path):
                with open(self.evaluations_cache_path, "w"):
                    pass

            self.save()

    def _load_from_cache(self, cache_path: Path):
        if not cache_path.is_file():
            raise FileNotFoundError(f"Cache file {cache_path} not found")
        logger.info(f"Loading existing experiment from {cache_path}")
        with cache_path.open() as f:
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
        with cache_path.open() as f:
            lines = f.readlines()
        for line in lines:
            try:
                result = json.loads(line)
            except json.JSONDecodeError as e:
                logger.error(f"Invalid JSON in results cache, skipping line: {e}")
                continue
            try:
                if result["evaluator_name"] == "EloTournament":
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
        return iter(self.queries.values())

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
            evaluations_cache_path: The JSON Lines file with the evaluations. Defaults to
                `<experiment_name>_results.jsonl`, in the same folder as `path`.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the experiment in the file has another name.
        """
        if not Path(path).is_file():
            raise FileNotFoundError(f"There is no experiment in {path}.")
        return cls(experiment_name=experiment_name, save_path=path, evaluations_cache_path=evaluations_cache_path)
