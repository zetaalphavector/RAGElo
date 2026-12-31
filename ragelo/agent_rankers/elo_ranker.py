from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import random
from collections.abc import Awaitable, Callable, Iterable, Sequence
from itertools import zip_longest
from typing import TYPE_CHECKING, Any

import numpy as np

from ragelo.agent_rankers.base_agent_ranker import AgentRanker, AgentRankerFactory
from ragelo.retrievers import RetrievedDocument
from ragelo.types import EloTournamentResult, Experiment
from ragelo.types.configurations import EloAgentRankerConfig
from ragelo.types.evaluables import AgentAnswer, Document
from ragelo.types.query import Query
from ragelo.types.results import PairwiseGameEvaluatorResult
from ragelo.types.types import AgentRankerTypes
from ragelo.utils import call_async_fn, describe_exception, get_pbar

if TYPE_CHECKING:
    from ragelo.evaluators.answer_evaluators import BaseAnswerEvaluator
    from ragelo.evaluators.retrieval_evaluators import BaseRetrievalEvaluator

logger = logging.getLogger(__name__)


@AgentRankerFactory.register(AgentRankerTypes.ELO)
class EloRanker(AgentRanker[EloAgentRankerConfig]):
    name: str = "Elo Agent Ranker"
    config: EloAgentRankerConfig

    def __init__(
        self,
        config: EloAgentRankerConfig,
    ):
        super().__init__(config)
        self.score_map = config.score_mapping

        self.initial_score: int = self.config.initial_score
        self.k: int = self.config.elo_k
        self.evaluations: list[tuple[str, str, str, str]] = []
        self.evaluator_name: str | None = None
        self.__reset()

    def __reset(self) -> None:
        self.agents_scores: dict[str, float] = {}
        self.std_dev: dict[str, float] = {}
        self.wins: dict[str, int] = {}
        self.losses: dict[str, int] = {}
        self.ties: dict[str, int] = {}
        self.games_played: dict[str, int] = {}
        self.total_games: int = 0

    def run(self, experiment: Experiment) -> EloTournamentResult:
        """Computes the score of each agent.

        Raises:
            ValueError: If no game has an evaluation, or if several evaluators have games and none is chosen.
        """
        self.__calculate_ratings(experiment, self._find_evaluator_name(experiment))
        if missing := {agent for query in experiment for agent in query.answers} - self.games_played.keys():
            logger.warning(
                f"The ranking does not include agents without evaluated games: {', '.join(sorted(missing))}"
            )
        result = self._build_tournament_result()
        experiment.add_evaluation(None, result, should_print=self.config.show_results)
        return result

    def __calculate_ratings(
        self, queries: Iterable[Query], evaluator_name: str, other_games: Sequence[tuple[str, str, str, str]] = ()
    ) -> None:
        self.evaluator_name = evaluator_name
        self.evaluations = [*other_games, *self._flatten_evaluations(queries, evaluator_name)]
        self.__reset()
        for _, agent_a, agent_b, winner in self.evaluations:
            self.__count_game(agent_a, agent_b, winner)
        games = sorted(self.evaluations)
        generator = random.Random(self.config.seed)
        ratings: dict[str, list[float]] = {agent: [] for agent in self.games_played}
        for _ in range(self.config.tournaments):
            generator.shuffle(games)
            self.agents_scores = {}
            for _, agent_a, agent_b, winner in games:
                if self.config.verbose:
                    logger.info(f"Game: {agent_a} vs {agent_b} -> {winner}")
                self.update_rankings(agent_a, agent_b, self.score_map[winner])
            for agent, rating in self.agents_scores.items():
                ratings[agent].append(rating)
        self.agents_scores = {agent: float(np.mean(values)) for agent, values in ratings.items()}
        self.std_dev = {agent: float(np.std(values)) for agent, values in ratings.items()}

    def get_agents_ratings(self):
        return self.agents_scores

    def get_ranked_agents(self) -> list[tuple[str, float]]:
        ranking = sorted(self.get_agents_ratings().items(), key=lambda x: x[1], reverse=True)
        return [(agent, rating) for agent, rating in ranking]

    def run_single_game(
        self,
        query: Query,
        agent_a: str,
        agent_b: str,
        answer_evaluator: BaseAnswerEvaluator,
        retrieval_evaluator: BaseRetrievalEvaluator | None = None,
        experiment: Experiment | None = None,
    ) -> PairwiseGameEvaluatorResult:
        """Plays one game between two agents.

        The ratings are then calculated again, from all the games in `experiment`. Without an experiment, they come from
        the games of this evaluator that the ranker already knows, and the game is only saved by the next
        `experiment.save()`.
        """
        return call_async_fn(
            self.run_single_game_async, query, agent_a, agent_b, answer_evaluator, retrieval_evaluator, experiment
        )

    async def run_single_game_async(
        self,
        query: Query,
        agent_a: str,
        agent_b: str,
        answer_evaluator: BaseAnswerEvaluator,
        retrieval_evaluator: BaseRetrievalEvaluator | None = None,
        experiment: Experiment | None = None,
    ) -> PairwiseGameEvaluatorResult:
        """Plays one game between two agents.

        The ratings are then calculated again, from all the games in `experiment`. Without an experiment, they come from
        the games of this evaluator that the ranker already knows, and the game is only saved by the next
        `experiment.save()`.
        """
        if not answer_evaluator.pairwise:
            raise ValueError("Answer evaluator must be pairwise")
        if agent_a not in query.answers:
            raise ValueError(f"Agent {agent_a} not found in query")
        if agent_b not in query.answers:
            raise ValueError(f"Agent {agent_b} not found in query")

        if retrieval_evaluator:
            await retrieval_evaluator.evaluate_all_evaluables_async(query)
        await answer_evaluator._prepare_query(query)
        if experiment is not None:
            experiment.save()
        evaluation = await self.__play(query, agent_a, agent_b, answer_evaluator, experiment)
        if experiment is not None:
            self.__calculate_ratings(experiment, answer_evaluator.name)
        else:
            known_games = self.evaluations if self.evaluator_name == answer_evaluator.name else []
            other_games = [game for game in known_games if game[0] != query.qid]
            self.__calculate_ratings([query], answer_evaluator.name, other_games)
        return evaluation

    async def __play(
        self,
        query: Query,
        agent_a: str,
        agent_b: str,
        answer_evaluator: BaseAnswerEvaluator,
        experiment: Experiment | None,
    ) -> PairwiseGameEvaluatorResult:
        """Evaluates one game and stores the result."""
        game = query.get_pairwise_game(agent_a, agent_b) or query.add_pairwise_game(agent_a, agent_b)
        evaluation = await answer_evaluator._evaluate_one(query, game)
        if experiment is None:
            query.add_evaluation(game, evaluation, exist_ok=True, force=True)
        else:
            experiment.add_evaluation((query, game), evaluation, exist_ok=True, force=True, should_print=False)
        return evaluation

    def __count_game(self, agent_a: str, agent_b: str, winner: str) -> None:
        self.total_games += 1
        for agent in (agent_a, agent_b):
            self.games_played[agent] = self.games_played.get(agent, 0) + 1
        if winner == "C":
            self.ties[agent_a] = self.ties.get(agent_a, 0) + 1
            self.ties[agent_b] = self.ties.get(agent_b, 0) + 1
        else:
            won, lost = (agent_a, agent_b) if winner == "A" else (agent_b, agent_a)
            self.wins[won] = self.wins.get(won, 0) + 1
            self.losses[lost] = self.losses.get(lost, 0) + 1

    def update_rankings(self, agent_a: str, agent_b: str, score_val: float) -> tuple[float, float]:
        """Apply ELO formula to update agent ratings after a game."""
        agent_a_rating = self.agents_scores.get(agent_a, self.initial_score)
        agent_b_rating = self.agents_scores.get(agent_b, self.initial_score)

        expected_score = 1 / (1 + 10 ** ((agent_b_rating - agent_a_rating) / 400))
        self.agents_scores[agent_a] = agent_a_rating + self.k * (score_val - expected_score)
        self.agents_scores[agent_b] = agent_b_rating + self.k * ((1 - score_val) - (1 - expected_score))
        return self.agents_scores[agent_a], self.agents_scores[agent_b]

    def add_new_agent(self, agent: str):
        """Initialize scores and counters for a new agent."""
        self.agents_scores[agent] = self.initial_score
        self.std_dev[agent] = 0.0
        self.games_played[agent] = 0
        self.wins[agent] = 0
        self.losses[agent] = 0
        self.ties[agent] = 0
        return self.agents_scores[agent]

    def _expected_score(self, ra: float, rb: float) -> float:
        return 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))

    def _opponent_info_value(self, new_rating: float, opponent: str) -> float:
        rb = self.agents_scores.get(opponent, self.initial_score)
        p = self._expected_score(new_rating, rb)
        opp_uncert = 1.0 / math.sqrt(self.games_played.get(opponent, 0) + 1)
        return (p * (1.0 - p)) * opp_uncert

    def _question_entropy_scores(self, games: list[tuple[str, str, str, str]]) -> dict[str, float]:
        per_q_counts: dict[str, dict[str, int]] = {}
        for qid, _a, _b, w in games:
            d = per_q_counts.setdefault(qid, {"A": 0, "B": 0, "C": 0})
            if w in d:
                d[w] += 1
        scores: dict[str, float] = {}
        for qid, d in per_q_counts.items():
            n = sum(d.values())
            if n == 0:
                scores[qid] = 0.0
                continue
            probs = [c / n for c in d.values() if c > 0]
            entropy = -sum(p * math.log(p + 1e-12) for p in probs)
            tie_penalty = 1.0 - (d.get("C", 0) / n)
            scores[qid] = entropy * tie_penalty
        return scores

    def add_agent_without_games(
        self,
        experiment: Experiment,
        new_agent: str,
        answer_evaluator: BaseAnswerEvaluator,
        retrieval_evaluator: BaseRetrievalEvaluator | None = None,
        agent_callable: Callable[[str, str], Awaitable[tuple[str, list[Any]]]] | None = None,
    ) -> EloTournamentResult:
        """Estimates the rating of a new agent.

        The agent plays up to 10 games, against up to 3 opponents. The ratings are calculated from
        these games and all the other games in the experiment.

        Args:
            experiment: The experiment with the answers of the other agents.
            new_agent: The name of the new agent.
            answer_evaluator: The pairwise evaluator for the games.
            retrieval_evaluator: Evaluates the documents before the games.
            agent_callable: An async function that takes a query id and a text, and returns the answer and the documents of
                the new agent. It is called for the queries without an answer from the agent.

        Raises:
            ValueError: If the evaluator is not pairwise, or if the agent has no answers and there is no
                `agent_callable`.
        """
        return call_async_fn(
            self.add_agent_without_games_async,
            experiment,
            new_agent,
            answer_evaluator,
            retrieval_evaluator,
            agent_callable,
        )

    async def add_agent_without_games_async(
        self,
        experiment: Experiment,
        new_agent: str,
        answer_evaluator: BaseAnswerEvaluator,
        retrieval_evaluator: BaseRetrievalEvaluator | None = None,
        agent_callable: Callable[[str, str], Awaitable[tuple[str, list[Any]]]] | None = None,
    ) -> EloTournamentResult:
        """Estimates the Elo rating of a new agent."""
        if not answer_evaluator.pairwise:
            raise ValueError("Answer evaluator must be pairwise")

        queries = [query for query in experiment if agent_callable or new_agent in query.answers]
        if not queries:
            raise ValueError(f"The experiment has no answers from agent {new_agent}. Add them, or use agent_callable.")
        self.__calculate_ratings(experiment, answer_evaluator.name)
        if new_agent not in self.agents_scores:
            self.add_new_agent(new_agent)
        opponents = {agent for query in queries for agent in query.answers} - {new_agent}
        if not opponents:
            logger.warning(f"Agent {new_agent} plays no games, because no other agent answered the same queries.")
        entropy = self._question_entropy_scores(self.evaluations)
        games = self.__choose_games(queries, sorted(opponents), entropy, self.agents_scores[new_agent])
        if agent_callable:
            await self.__add_missing_answers(experiment, [query for query, _ in games], new_agent, agent_callable)
            games = [(query, opponent) for query, opponent in games if new_agent in query.answers]
        not_ready = set()
        for query in {query.qid: query for query, _ in games}.values():
            try:
                if retrieval_evaluator:
                    await retrieval_evaluator.evaluate_all_evaluables_async(query)
                await answer_evaluator._prepare_query(query)
            except Exception as error:  # noqa: BLE001
                logger.warning(f"No games are played for query {query.qid}: {describe_exception(error)}")
                not_ready.add(query.qid)
        games = [(query, opponent) for query, opponent in games if query.qid not in not_ready]
        experiment.save()

        semaphore = asyncio.Semaphore(answer_evaluator.config.n_threads)
        with get_pbar(len(games), self.config.rich_print, desc="Playing games") as pbar:

            async def play(query: Query, opponent: str) -> None:
                async with semaphore:
                    try:
                        await self.__play(query, new_agent, opponent, answer_evaluator, experiment)
                    except ValueError as error:
                        logger.warning(str(error))
                pbar.update()

            await asyncio.gather(*(play(query, opponent) for query, opponent in games))
        self.__calculate_ratings(experiment, answer_evaluator.name)
        if new_agent not in self.agents_scores:
            self.add_new_agent(new_agent)
        result = self._build_tournament_result()
        experiment.add_evaluation(None, result, should_print=self.config.show_results)
        return result

    def __choose_games(
        self, queries: list[Query], opponents: list[str], entropy: dict[str, float], rating: float
    ) -> list[tuple[Query, str]]:
        """Returns up to 10 games against the 3 most informative opponents."""
        opponents.sort(key=lambda opponent: self._opponent_info_value(rating, opponent), reverse=True)
        queries.sort(key=lambda query: (entropy.get(query.qid, 0.0), len(query.answers)), reverse=True)
        games = [[(query, opponent) for query in queries if opponent in query.answers] for opponent in opponents[:3]]
        return [game for games_of_a_round in zip_longest(*games) for game in games_of_a_round if game][:10]

    async def __add_missing_answers(
        self,
        experiment: Experiment,
        queries: list[Query],
        agent: str,
        agent_callable: Callable[[str, str], Awaitable[tuple[str, list[Any]]]],
    ) -> None:
        """Asks the agent. A query stays without an answer if the agent fails."""

        async def add_answer(query: Query) -> None:
            try:
                text, documents = await agent_callable(query.qid, query.query)
            except Exception as error:  # noqa: BLE001
                logger.warning(f"Agent {agent} has no answer for query {query.qid}: {describe_exception(error)}")
                return
            for document in documents or []:
                score = None
                if isinstance(document, RetrievedDocument):
                    score = document.score
                    document = Document(qid=query.qid, **document.model_dump(exclude={"score"}))
                elif isinstance(document, Document):
                    if document.qid != query.qid:
                        new_fields = {"qid": query.qid, "evaluations": {}, "retrieved_by": {}}
                        document = document.model_copy(update=new_fields)
                else:
                    did = hashlib.sha256(str(document).encode()).hexdigest()[:12]
                    document = Document(qid=query.qid, did=did, text=str(document))
                experiment.add_retrieved_doc(document, query.qid, score=score, agent=agent)
            experiment.add_agent_answer(AgentAnswer(qid=query.qid, agent=agent, text=str(text)))

        missing = {query.qid: query for query in queries if agent not in query.answers}
        await asyncio.gather(*(add_answer(query) for query in missing.values()))

    def _build_tournament_result(self) -> EloTournamentResult:
        return EloTournamentResult(
            agents=list(self.agents_scores.keys()),
            scores=self.agents_scores,
            games_played=self.games_played,
            wins=self.wins,
            loses=self.losses,
            ties=self.ties,
            std_dev=self.std_dev,
            total_games=self.total_games,
            total_tournaments=self.config.tournaments,
        )
