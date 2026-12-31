from __future__ import annotations

import asyncio
import logging
import math
import random
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from ragelo.agent_rankers.base_agent_ranker import AgentRanker, AgentRankerFactory
from ragelo.types import EloTournamentResult, Experiment
from ragelo.types.configurations import EloAgentRankerConfig
from ragelo.types.evaluables import AgentAnswer, Document, PairwiseGame
from ragelo.types.query import Query
from ragelo.types.results import PairwiseGameEvaluatorResult
from ragelo.types.types import AgentRankerTypes
from ragelo.utils import call_async_fn, get_pbar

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
        self.evaluations = self._flatten_evaluations(experiment, self._find_evaluator_name(experiment))
        self.__reset()
        for _, agent_a, agent_b, winner in self.evaluations:
            self.__count_game(agent_a, agent_b, winner)
        if missing := {agent for query in experiment for agent in query.answers} - self.games_played.keys():
            logger.warning(
                f"The ranking does not include agents without evaluated games: {', '.join(sorted(missing))}"
            )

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

        result = self._build_tournament_result()
        experiment.add_evaluation(None, result, should_print=self.config.show_results)
        return result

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
        """Run a single pairwise game between two agents on a query."""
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
        """Plays one game between two agents."""
        if not answer_evaluator.pairwise:
            raise ValueError("Answer evaluator must be pairwise")
        if agent_a not in query.answers:
            raise ValueError(f"Agent {agent_a} not found in query")
        if agent_b not in query.answers:
            raise ValueError(f"Agent {agent_b} not found in query")

        if retrieval_evaluator:
            await retrieval_evaluator.evaluate_all_evaluables_async(query, n_threads=10)
            if experiment:
                experiment.save()

        evaluation = await answer_evaluator._evaluate_one(query, self.__get_game(query, agent_a, agent_b))
        self.__add_result(query, evaluation, experiment)
        return evaluation

    @staticmethod
    def __get_game(query: Query, agent_a: str, agent_b: str) -> PairwiseGame:
        return query.get_pairwise_game(agent_a, agent_b) or query.add_pairwise_game(agent_a, agent_b)

    def __add_result(
        self, query: Query, evaluation: PairwiseGameEvaluatorResult, experiment: Experiment | None
    ) -> None:
        """Stores the result of a game and updates the ratings."""
        agent_a, agent_b, winner = evaluation.agent_a, evaluation.agent_b, evaluation.winner
        assert winner is not None
        self.__count_game(agent_a, agent_b, winner)
        self.update_rankings(agent_a, agent_b, self.score_map[winner])
        game = self.__get_game(query, agent_a, agent_b)
        if experiment is None:
            query.add_evaluation(game, evaluation, exist_ok=True, force=True)
        else:
            experiment.add_evaluation((query, game), evaluation, exist_ok=True, force=True, should_print=False)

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

    def _question_entropy_scores(self) -> dict[str, float]:
        per_q_counts: dict[str, dict[str, int]] = {}
        for qid, _a, _b, w in self.evaluations:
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

    def _wilson_ci(self, k: float, n: int, z: float) -> tuple[float, float]:
        if n == 0:
            return (0.0, 1.0)
        phat = k / n
        denom = 1.0 + (z * z) / (2.0 * n)
        center = (phat + (z * z) / (2.0 * n)) / denom
        radius = (z * math.sqrt((phat * (1 - phat) + (z * z) / (4.0 * n)) / n)) / denom
        return (max(0.0, center - radius), min(1.0, center + radius))

    def add_agent_without_games(
        self,
        experiment: Experiment,
        new_agent: str,
        answer_evaluator: BaseAnswerEvaluator,
        retrieval_evaluator: BaseRetrievalEvaluator | None = None,
        agent_callable: Callable[[str, str], Awaitable[tuple[str, list[Any]]]] | None = None,
    ) -> EloTournamentResult:
        """Estimates the rating of a new agent.

        The agent plays up to 10 games, against up to 3 opponents. The games stop early if the result is clear.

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

        existing_agents = {agent for query in experiment for agent in query.answers}
        if new_agent not in existing_agents and agent_callable is None:
            raise ValueError(f"The experiment has no answers from agent {new_agent}. Add them, or use agent_callable.")
        existing_agents.discard(new_agent)
        if new_agent not in self.agents_scores:
            self.add_new_agent(new_agent)

        if len(existing_agents) == 0:
            logger.info("No existing agents found. Returning initial score for the new agent.")
            return EloTournamentResult(
                agents=[new_agent],
                scores={new_agent: float(self.agents_scores.get(new_agent, self.initial_score))},
                games_played={new_agent: 0},
                wins={new_agent: 0},
                loses={new_agent: 0},
                ties={new_agent: 0},
                std_dev={new_agent: 0.0},
                total_games=0,
                total_tournaments=0,
            )

        self.evaluations = self._flatten_evaluations(experiment, answer_evaluator.name)
        question_entropy = self._question_entropy_scores() if len(self.evaluations) > 0 else {}

        queries_by_id: dict[str, Query] = {q.qid: q for q in experiment}
        opponent_answered_qids: dict[str, list[str]] = {}
        for opp in existing_agents:
            qids = [qid for qid, q in queries_by_id.items() if opp in q.answers]
            qids.sort(
                key=lambda qid: (
                    question_entropy.get(qid, 0.0),
                    len(queries_by_id[qid].answers),
                ),
                reverse=True,
            )
            opponent_answered_qids[opp] = qids

        max_games_budget = 10
        min_games_before_ci_check = 3
        target_ci_width = 0.30

        if len(existing_agents) == 1:
            selected_opponents = list(existing_agents)
        else:
            info_values = [
                (opp, self._opponent_info_value(self.agents_scores.get(new_agent, self.initial_score), opp))
                for opp in existing_agents
            ]
            info_values.sort(key=lambda x: x[1], reverse=True)
            selected_opponents = [opp for opp, _ in info_values[: min(3, len(info_values))]]

        # Phase 1: Collect candidate game pairs in round-robin order
        candidate_games: list[tuple[str, str]] = []
        _per_opp_idx: dict[str, int] = {opp: 0 for opp in selected_opponents}
        _remaining = list(selected_opponents)
        played_pairs: set[tuple[str, str]] = set()

        while len(candidate_games) < max_games_budget and _remaining:
            progressed = False
            for opp in list(_remaining):
                qids = opponent_answered_qids.get(opp, [])
                found = False
                while _per_opp_idx[opp] < len(qids):
                    qid = qids[_per_opp_idx[opp]]
                    _per_opp_idx[opp] += 1
                    if (qid, opp) not in played_pairs:
                        candidate_games.append((qid, opp))
                        played_pairs.add((qid, opp))
                        progressed = True
                        found = True
                        break
                if not found:
                    _remaining.remove(opp)
                if len(candidate_games) >= max_games_budget:
                    break
            if not progressed:
                break

        # Phase 2: Pre-fetch agent answers in parallel
        if agent_callable:
            qids_needing_answers = list(
                {qid for qid, _ in candidate_games if new_agent not in queries_by_id[qid].answers}
            )

            async def _fetch_answer(fetch_qid: str) -> tuple[str, str | None, list[Any] | None]:
                try:
                    answer_text, docs = await agent_callable(fetch_qid, queries_by_id[fetch_qid].query)
                    return fetch_qid, str(answer_text), docs
                except Exception as e:  # noqa: BLE001 - collected and re-raised as one RuntimeError
                    logger.warning(f"Failed to get answer for new agent on qid={fetch_qid}: {e}")
                    return fetch_qid, None, None

            fetch_results = await asyncio.gather(*[_fetch_answer(qid) for qid in qids_needing_answers])

            for qid, answer_text, docs in fetch_results:
                if answer_text is None:
                    continue
                query = queries_by_id[qid]
                if docs:
                    for d in docs:
                        try:
                            if isinstance(d, Document):
                                experiment.add_retrieved_doc(d, exist_ok=True, agent=new_agent)
                            else:
                                experiment.add_retrieved_doc(
                                    str(d), query_id=query.qid, doc_id=str(d), agent=new_agent, exist_ok=True
                                )
                        except Exception as e:  # noqa: BLE001
                            logger.debug(f"Skipping doc add for qid={qid}: {e}")
                try:
                    experiment.add_agent_answer(
                        AgentAnswer(qid=qid, agent=new_agent, text=answer_text),
                        exist_ok=True,
                    )
                except Exception as e:  # noqa BLE001
                    logger.warning(f"Failed to add new agent answer for qid={qid}: {e}")

        # Phase 3: Run retrieval evaluations for candidate queries
        if retrieval_evaluator:
            retrieval_qids = {qid for qid, _ in candidate_games if new_agent in queries_by_id[qid].answers}
            for qid in retrieval_qids:
                await retrieval_evaluator.evaluate_all_evaluables_async(queries_by_id[qid], n_threads=10)
            if experiment:
                experiment.save()

        # Phase 4: Evaluate in batches — LLM calls parallel, ELO updates sequential
        valid_games = [(qid, opp) for qid, opp in candidate_games if new_agent in queries_by_id[qid].answers]
        batch_size = max(1, len(selected_opponents))
        observed_success_sum = 0.0
        observed_games = 0

        def should_stop() -> bool:
            if observed_games < min_games_before_ci_check:
                return False
            low, high = self._wilson_ci(observed_success_sum, observed_games, 1.96)
            return (high - low) <= target_ci_width

        pbar = get_pbar(len(valid_games), self.config.rich_print, desc=f"Playing games for {new_agent}")

        for batch_start in range(0, len(valid_games), batch_size):
            batch = valid_games[batch_start : batch_start + batch_size]

            evaluations = await asyncio.gather(
                *(
                    answer_evaluator._evaluate_one(
                        queries_by_id[qid], self.__get_game(queries_by_id[qid], new_agent, opp)
                    )
                    for qid, opp in batch
                ),
                return_exceptions=True,
            )

            for (qid, _), evaluation in zip(batch, evaluations):
                pbar.update()
                if isinstance(evaluation, BaseException):
                    logger.warning(str(evaluation))
                    continue
                self.__add_result(queries_by_id[qid], evaluation, experiment)
                if evaluation.winning_agent == new_agent:
                    observed_success_sum += 1.0
                elif evaluation.winning_agent is None:
                    observed_success_sum += 0.5
                observed_games += 1

            if should_stop():
                break

        pbar.close()
        result = self._build_tournament_result()
        experiment.add_evaluation(None, result, should_print=self.config.show_results)
        return result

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
