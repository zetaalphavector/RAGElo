import asyncio

import pytest

from ragelo import RetrievedDocument, get_answer_evaluator, get_retrieval_evaluator
from ragelo.agent_rankers.elo_ranker import EloRanker
from ragelo.llm_providers.base_llm_provider import BaseLLMProvider
from ragelo.types.answer_formats import Criterion, PairwiseEvaluationAnswer, RetrievalEvaluationAnswer, RubricSchema
from ragelo.types.configurations import EloAgentRankerConfig
from ragelo.types.evaluables import AgentAnswer, Document, PairwiseGame
from ragelo.types.experiment import Experiment
from ragelo.types.formats import LLMResponseType
from ragelo.types.results import RetrievalEvaluatorResult


class Judge(BaseLLMProvider):
    """Prefers the answer with the text `best`. Fails without one."""

    def __init__(self, best: str | None = None):
        self.best = best
        self.calls = 0

    async def call_async(self, input, response_schema=None) -> LLMResponseType:
        self.calls += 1
        if self.best is None:
            raise TimeoutError("Timeout")
        _, first, second = input.user_message.rsplit("Text of ", 2)
        analysis = dict.fromkeys(("answer_a_analysis", "answer_b_analysis", "comparison_reasoning"), "")
        winner = "A" if first.startswith(self.best) else "B" if second.startswith(self.best) else "C"
        return LLMResponseType(raw_answer="", parsed_answer=PairwiseEvaluationAnswer(**analysis, winner=winner))


def add_answers(experiment: Experiment, *agents: str) -> None:
    for query in experiment:
        for agent in agents:
            query.add_agent_answer(AgentAnswer(qid=query.qid, agent=agent, text=f"Text of {agent}."), force=True)


class TestEloRanker:
    @pytest.fixture
    def elo_ranker(self):
        config = EloAgentRankerConfig()
        return EloRanker(config)

    @pytest.fixture
    def empty_experiment(self, tmp_path):
        return Experiment(experiment_name="empty_test", save_path=str(tmp_path / "empty.json"))

    def test_add_new_agent(self, elo_ranker):
        result = elo_ranker.add_new_agent("agent_x")
        assert result == elo_ranker.initial_score
        assert elo_ranker.agents_scores["agent_x"] == elo_ranker.initial_score
        assert elo_ranker.games_played["agent_x"] == 0
        assert elo_ranker.wins["agent_x"] == 0
        assert elo_ranker.losses["agent_x"] == 0
        assert elo_ranker.ties["agent_x"] == 0

    def test_update_rankings(self, elo_ranker):
        elo_ranker.add_new_agent("agent_a")
        elo_ranker.add_new_agent("agent_b")
        new_a, new_b = elo_ranker.update_rankings("agent_a", "agent_b", 1.0)
        assert new_a > elo_ranker.initial_score
        assert new_b < elo_ranker.initial_score

    def test_update_rankings_tie(self, elo_ranker):
        elo_ranker.add_new_agent("agent_a")
        elo_ranker.add_new_agent("agent_b")
        new_a, new_b = elo_ranker.update_rankings("agent_a", "agent_b", 0.5)
        assert new_a == elo_ranker.initial_score
        assert new_b == elo_ranker.initial_score

    def test_pairwise_game_reversed_deprecation_compatibility(self):
        answer_a = AgentAnswer(qid="0", agent="a_agent", text="A answer")
        answer_b = AgentAnswer(qid="0", agent="z_agent", text="Z answer")

        with pytest.warns(DeprecationWarning, match="PairwiseGame.reversed is deprecated"):
            game = PairwiseGame(qid="0", agent_a_answer=answer_a, agent_b_answer=answer_b, reversed=True)

        assert game.agent_a_answer.agent == "z_agent"
        assert game.agent_b_answer.agent == "a_agent"
        assert game.reversed is False

    @pytest.mark.parametrize("agents", [("z_agent", "a_agent"), ("a_agent", "z_agent")])
    def test_run_single_game(self, elo_ranker, experiment, agents):
        add_answers(experiment, *agents)
        query = experiment["0"]

        result = elo_ranker.run_single_game(
            query, *agents, get_answer_evaluator("pairwise", Judge(best="z_agent")), experiment=experiment
        )

        assert (result.agent_a, result.agent_b, result.winner) == ("a_agent", "z_agent", "B")
        assert (elo_ranker.wins, elo_ranker.losses, elo_ranker.ties) == ({"z_agent": 1}, {"a_agent": 1}, {})
        assert elo_ranker.games_played == {"a_agent": 1, "z_agent": 1}
        assert elo_ranker.total_games == 1
        assert elo_ranker.agents_scores["z_agent"] > elo_ranker.initial_score > elo_ranker.agents_scores["a_agent"]
        assert query.get_pairwise_game("a_agent", "z_agent").evaluations == {"pairwise": result}

    @pytest.mark.parametrize("path", ["single", "batch"])
    def test_the_documents_are_evaluated_before_the_games(self, elo_ranker, experiment, llm_provider_mock, path):
        add_answers(experiment, "agent1", "agent2")
        judge = get_answer_evaluator("pairwise", Judge(best="agent2"))
        llm_provider_mock.async_call_mocker.return_value = LLMResponseType(
            raw_answer="", parsed_answer=RetrievalEvaluationAnswer(reasoning="Good.", score=1)
        )
        retrieval_evaluator = get_retrieval_evaluator("reasoner", llm_provider_mock)

        if path == "single":
            elo_ranker.run_single_game(experiment["0"], "agent1", "agent2", judge, retrieval_evaluator)
        else:
            elo_ranker.add_agent_without_games(experiment, "agent2", judge, retrieval_evaluator)

        assert all("reasoner" in document.evaluations for document in experiment["0"].retrieved_docs.values())
        assert elo_ranker.wins["agent2"] == elo_ranker.total_games > 0

    def test_opponent_info_value(self, elo_ranker):
        elo_ranker.add_new_agent("opp1")
        elo_ranker.add_new_agent("opp2")
        elo_ranker.games_played["opp1"] = 0
        elo_ranker.games_played["opp2"] = 100
        val1 = elo_ranker._opponent_info_value(1000, "opp1")
        val2 = elo_ranker._opponent_info_value(1000, "opp2")
        # Equal-rated opponent with fewer games should be more informative
        assert val1 > val2

    def test_question_entropy_scores(self, elo_ranker):
        games = [
            ("q1", "a1", "a2", "A"),
            ("q1", "a1", "a2", "B"),
            ("q2", "a1", "a2", "A"),
            ("q2", "a1", "a2", "A"),
        ]
        scores = elo_ranker._question_entropy_scores(games)
        # q1 has more entropy (50/50 split) than q2 (100% A)
        assert scores["q1"] > scores["q2"]

    def test_question_entropy_scores_tie_penalty(self, elo_ranker):
        games = [
            ("q1", "a1", "a2", "C"),
            ("q1", "a1", "a2", "C"),
        ]
        scores = elo_ranker._question_entropy_scores(games)
        # All ties → tie_penalty = 0 → score = 0
        assert scores["q1"] == 0.0

    def test_add_agent_without_games_no_opponents(self, elo_ranker, empty_experiment):
        judge = Judge()
        empty_experiment.add_query("What is the capital of Brazil?", "q0")
        empty_experiment.add_agent_answer("Brasília.", "new_agent", "q0")

        result = elo_ranker.add_agent_without_games(
            empty_experiment, "new_agent", get_answer_evaluator("pairwise", judge)
        )

        assert result.scores == {"new_agent": float(elo_ranker.initial_score)}
        assert result.games_played == {"new_agent": 0}
        assert judge.calls == 0

    @pytest.mark.parametrize("new_agent", ["a_new_agent", "z_new_agent"])
    def test_add_agent_without_games_plays_games(self, elo_ranker, experiment, new_agent):
        add_answers(experiment, "agent1", "agent2", new_agent)
        judge = Judge(best=new_agent)

        result = elo_ranker.add_agent_without_games(experiment, new_agent, get_answer_evaluator("pairwise", judge))

        assert result.scores[new_agent] > elo_ranker.initial_score
        assert result.total_games == judge.calls / 2 > 0
        assert result.wins[new_agent] == result.games_played[new_agent] == result.total_games
        games = [game for query in experiment for game in query.pairwise_games.values() if game.evaluations]
        assert len(games) == result.total_games
        assert all(game.evaluations["pairwise"].winning_agent == new_agent for game in games)

    def test_a_new_agent_only_plays_on_queries_that_it_answered(self, elo_ranker):
        experiment = Experiment("few answers", save_on_disk=False)
        for i in range(20):
            experiment.add_query(f"question {i}", query_id=f"q{i}")
            for agent in ("agent1", "agent2") if i >= 18 else ("agent1", "agent2", "agent3", "agent4"):
                experiment.add_agent_answer(f"Text of {agent}.", agent, f"q{i}")
        for i in (18, 19):
            experiment.add_agent_answer("Text of new.", "new", f"q{i}")

        result = elo_ranker.add_agent_without_games(experiment, "new", get_answer_evaluator("pairwise", Judge("new")))

        assert result.games_played["new"] == 4

    def test_each_evaluator_plays_only_its_number_of_games(self, experiment):
        add_answers(experiment, "agent1", "agent2", "agent3")
        get_answer_evaluator("pairwise", Judge("agent1"), name="first").evaluate_experiment(experiment)
        judge = Judge("agent1")
        evaluator = get_answer_evaluator("pairwise", judge, name="second", n_games_per_query=1)

        evaluator.evaluate_experiment(experiment)
        assert judge.calls == 2 * len(experiment)
        evaluator.evaluate_experiment(experiment)
        assert judge.calls == 2 * len(experiment)

    def test_single_games_of_different_evaluators_are_not_mixed(self, elo_ranker, experiment):
        add_answers(experiment, "agent1", "agent2")
        queries = list(experiment)
        first = get_answer_evaluator("pairwise", Judge("agent1"), name="first")
        second = get_answer_evaluator("pairwise", Judge("agent2"), name="second")

        for query in queries[:2]:
            elo_ranker.run_single_game(query, "agent1", "agent2", first)
        assert elo_ranker.wins == {"agent1": 2}
        elo_ranker.run_single_game(queries[0], "agent1", "agent2", second)
        assert elo_ranker.wins == {"agent2": 1}

        first.evaluate_experiment(experiment)
        elo_ranker.config.evaluator_name = "first"
        elo_ranker.run(experiment)
        elo_ranker.run_single_game(queries[0], "agent1", "agent2", first)
        assert elo_ranker.wins == {"agent1": len(experiment)}

    def test_an_agent_without_games_has_all_the_values(self, elo_ranker):
        experiment = Experiment("alone", save_on_disk=False)
        experiment.add_query("question", query_id="q")
        experiment.add_agent_answer("Text of new.", "new", "q")
        result = elo_ranker.add_agent_without_games(experiment, "new", get_answer_evaluator("pairwise", Judge("new")))
        assert (result.scores.keys(), result.std_dev) == ({"new"}, {"new": 0})

    @pytest.mark.parametrize("play", ["run_single_game", "add_agent_without_games"])
    def test_a_missing_rubric_is_generated(self, elo_ranker, experiment, tmp_path, play):
        add_answers(experiment, "agent1", "agent2")
        query, other = list(experiment)[:2]
        n_rubrics = []

        class RubricJudge(Judge):
            async def call_async(self, input, response_schema=None):
                if issubclass(response_schema, RubricSchema):
                    n_rubrics.append(1)
                    if play != "run_single_game" and other.query in input.user_message:
                        raise TimeoutError
                    rubric = RubricSchema(criteria=[Criterion(criterion_name="fact", short_question="?")])
                    return LLMResponseType(raw_answer="", parsed_answer=rubric)
                texts = ("reasoning", "agent_a_assessment", "agent_b_assessment", "winner_reasoning")
                fact = {**dict.fromkeys(texts, ""), "winner": "A"}
                return LLMResponseType(raw_answer="", parsed_answer=response_schema.model_validate({"fact": fact}))

        evaluator = get_answer_evaluator("rubric_pairwise", RubricJudge(), rich_pairwise_output=False)
        if play == "run_single_game":
            experiment.save_path, experiment.save_on_disk = tmp_path / "one.json", True
            experiment.evaluations_cache_path = tmp_path / "one_results.jsonl"
            elo_ranker.run_single_game(query, "agent1", "agent2", evaluator, experiment=experiment)
            assert (elo_ranker.total_games, len(n_rubrics)) == (1, 1)
            assert Experiment(experiment.experiment_name, tmp_path / "one.json")[query.qid].rubric == query.rubric
        else:
            coverage = get_retrieval_evaluator("rubric_coverage", RubricJudge())
            with pytest.warns(UserWarning):
                elo_ranker.add_agent_without_games(experiment, "agent1", evaluator, retrieval_evaluator=coverage)
            assert query.pairwise_games and not other.pairwise_games
            assert len(n_rubrics) == len(experiment)

    def test_a_game_needs_two_agents(self, elo_ranker, experiment):
        add_answers(experiment, "agent1")
        judge = Judge("agent1")
        with pytest.raises(ValueError, match="two different agents"):
            elo_ranker.run_single_game(
                next(iter(experiment)), "agent1", "agent1", get_answer_evaluator("pairwise", judge)
            )
        assert judge.calls == 0

    def test_the_agent_can_return_retrieved_documents(self, elo_ranker, experiment):
        add_answers(experiment, "agent1")

        async def ask(qid, text):
            old = RetrievalEvaluatorResult(qid="corpus", did="third", evaluator_name="old", exception="failed")
            documents = [
                RetrievedDocument(did="second", text="two", score=0.5),
                RetrievedDocument(did="first", text="one", score=0.8, metadata={"page": 1}),
                Document(qid="corpus", did="third", text="three", retrieved_by={"other": 1}, evaluations={"old": old}),
                "only a text",
            ]
            return "Text of new.", documents

        evaluator = get_answer_evaluator("pairwise", Judge("new"))
        elo_ranker.add_agent_without_games(experiment, "new", evaluator, agent_callable=ask)

        query = next(query for query in experiment if "new" in query.answers)
        run = query.get_runs(["new"])["new"][query.qid]
        assert (run["second"], run["first"], len(run)) == (0.5, 0.8, 4)
        texts = {document.text: document for document in query.retrieved_docs.values()}
        assert {"three", "only a text"} <= texts.keys() and " " not in texts["only a text"].did
        assert (texts["three"].qid, texts["three"].evaluations) == (query.qid, {})
        assert texts["three"].retrieved_by.keys() == {"new"}
        document = query.retrieved_docs["first"]
        assert (document.text, document.metadata) == ("one", {"page": 1})

    def test_the_number_of_parallel_games_is_limited(self, elo_ranker, experiment):
        add_answers(experiment, "agent1", "agent2", "new")
        running = []

        class CountingJudge(Judge):
            async def call_async(self, input, response_schema=None):
                running.append(+1)
                assert sum(running) <= 2
                await asyncio.sleep(0.001)
                running.append(-1)
                return await super().call_async(input, response_schema)

        elo_ranker.add_agent_without_games(
            experiment, "new", get_answer_evaluator("pairwise", CountingJudge("new"), n_threads=1)
        )
        assert elo_ranker.total_games == elo_ranker.wins["new"] > 1

    @pytest.mark.parametrize("play_with_ranker", [True, False])
    def test_a_result_is_not_stored_for_an_answer_replaced_meanwhile(self, elo_ranker, experiment, play_with_ranker):
        add_answers(experiment, "agent1", "agent2")
        query = next(iter(experiment))

        class ReplacingJudge(Judge):
            async def call_async(self, input, response_schema=None):
                experiment.add_agent_answer("Text of another answer.", "agent1", query.qid, force=True)
                return await super().call_async(input, response_schema)

        evaluator = get_answer_evaluator("pairwise", ReplacingJudge("agent1"))
        if play_with_ranker:
            elo_ranker.run_single_game(query, "agent1", "agent2", evaluator, experiment=experiment)
        else:
            evaluator.evaluate_all_evaluables(query)
        [game] = query.pairwise_games.values()
        assert game.agent_a_answer.text == "Text of another answer."
        assert not game.evaluations

    def test_finished_games_survive_a_cancelled_run(self, elo_ranker, experiment):
        add_answers(experiment, "agent1", "new")
        judge = Judge("new")
        slow_query = next(iter(experiment)).query

        class SlowJudge(Judge):
            async def call_async(self, input, response_schema=None):
                if slow_query in input.user_message:
                    await asyncio.sleep(60)
                return await judge.call_async(input, response_schema)

        async def cancel():
            evaluator = get_answer_evaluator("pairwise", SlowJudge(), n_threads=20)
            await asyncio.wait_for(elo_ranker.add_agent_without_games_async(experiment, "new", evaluator), 0.3)

        with pytest.raises(asyncio.TimeoutError):
            asyncio.run(cancel())

        evaluated = [game for query in experiment for game in query.pairwise_games.values() if game.evaluations]
        assert len(evaluated) == len(experiment) - 1 > 0

    def test_the_ratings_come_from_the_current_games(self, elo_ranker, experiment):
        add_answers(experiment, "agent1", "agent2")
        get_answer_evaluator("pairwise", Judge("agent1")).evaluate_experiment(experiment)
        add_answers(experiment, "new")
        elo_ranker.run_single_game(
            experiment["0"], "agent2", "new", get_answer_evaluator("pairwise", Judge("agent2")), experiment=experiment
        )
        assert elo_ranker.total_games == len(experiment) + 1

        loser = elo_ranker.add_agent_without_games(experiment, "new", get_answer_evaluator("pairwise", Judge("agent")))
        assert loser.std_dev.keys() == loser.scores.keys()
        for query in experiment:
            query.add_agent_answer(AgentAnswer(qid=query.qid, agent="new", text="Text of new and better."), force=True)
        winner = elo_ranker.add_agent_without_games(experiment, "new", get_answer_evaluator("pairwise", Judge("new")))

        assert "new" not in loser.wins and "new" not in winner.loses
        assert winner.total_games == loser.total_games
        assert winner.scores == EloRanker(EloAgentRankerConfig()).run(experiment).scores

    def test_a_new_ranker_starts_with_the_stored_games(self, elo_ranker, experiment):
        add_answers(experiment, "agent1", "agent2")
        evaluator = get_answer_evaluator("pairwise", Judge("agent1"))
        evaluator.evaluate_experiment(experiment)
        add_answers(experiment, "new")

        result = elo_ranker.add_agent_without_games(experiment, "new", evaluator)
        again = elo_ranker.add_agent_without_games(experiment, "new", evaluator)

        assert result.wins["agent1"] == 2 * len(experiment)
        assert result.scores["agent1"] > result.scores["agent2"]
        assert (again.scores, again.total_games) == (result.scores, result.total_games)

    def test_a_game_counts_once(self, elo_ranker, experiment):
        add_answers(experiment, "agent1", "agent2")
        evaluator = get_answer_evaluator("pairwise", Judge("agent1"))

        for _ in range(2):
            elo_ranker.run_single_game(experiment["0"], "agent1", "agent2", evaluator, experiment=experiment)
        rating = elo_ranker.agents_scores["agent1"]
        EloRanker(EloAgentRankerConfig(tournaments=1)).run(experiment)

        assert elo_ranker.total_games == 1
        assert rating == EloRanker(EloAgentRankerConfig(tournaments=1)).run(experiment).scores["agent1"]

    def test_a_new_agent_is_asked_for_its_missing_answers(self, elo_ranker, experiment, caplog):
        add_answers(experiment, "agent1", "agent2")

        async def ask(qid, text):
            if qid == "1":
                raise TimeoutError
            return "Text of new.", ["a document", Document(qid=qid, did="0", text="Another text.")]

        evaluator = get_answer_evaluator("pairwise", Judge("new"))
        result = elo_ranker.add_agent_without_games(experiment, "new", evaluator, agent_callable=ask)

        assert result.games_played["new"] == 2
        assert "new" not in experiment["1"].answers
        [document] = [d for d in experiment["0"].retrieved_docs.values() if d.text == "a document"]
        assert document.retrieved_by == {"new": 1.0}
        assert "already has a document 0 with a different text" in caplog.text

    def test_the_games_of_one_evaluator_are_ranked(self, experiment):
        add_answers(experiment, "agent1", "agent2")
        for name, best in (("first", "agent1"), ("second", "agent2")):
            get_answer_evaluator("pairwise", Judge(best=best), name=name).evaluate_experiment(experiment)

        for evaluator_name in (None, "unknown"):
            with pytest.raises(ValueError, match="first, second"):
                EloRanker(EloAgentRankerConfig(evaluator_name=evaluator_name)).run(experiment)
        for evaluator_name, best in (("first", "agent1"), ("second", "agent2")):
            result = EloRanker(EloAgentRankerConfig(evaluator_name=evaluator_name)).run(experiment)
            assert list(result.wins) == [best]

    def test_each_game_counts_once_and_the_ratings_are_repeatable(self, experiment):
        add_answers(experiment, "agent1", "agent2", "agent3")
        evaluator = get_answer_evaluator("pairwise", Judge(best="agent1"))
        evaluator.evaluate_experiment(experiment)
        n_games = sum(len(query.pairwise_games) for query in experiment)
        ranker = EloRanker(EloAgentRankerConfig())

        first, second = ranker.run(experiment), ranker.run(experiment)

        assert first == second == EloRanker(EloAgentRankerConfig()).run(experiment)
        assert first.total_games == n_games
        assert sum(first.scores.values()) == pytest.approx(3 * ranker.initial_score)
        assert first.games_played["agent1"] == first.wins["agent1"] == 2 * len(experiment)
        for query in experiment:
            query.pairwise_games = dict(reversed(query.pairwise_games.items()))
        assert EloRanker(EloAgentRankerConfig()).run(experiment).scores == first.scores

    @pytest.mark.parametrize("path", ["single", "batch"])
    def test_a_failed_replay_keeps_the_stored_verdict(self, elo_ranker, experiment, pairwise_answer_evaluation, path):
        query = experiment["0"]
        game = query.add_pairwise_game("agent1", "agent2")
        experiment.add_evaluation((query, game), pairwise_answer_evaluation)
        judge = Judge()
        evaluator = get_answer_evaluator("pairwise", judge, force=True)

        if path == "single":
            with pytest.raises(ValueError, match="Timeout"):
                elo_ranker.run_single_game(query, "agent1", "agent2", evaluator, experiment=experiment)
        else:
            elo_ranker.add_agent_without_games(experiment, "agent2", evaluator)

        assert judge.calls > 0
        assert query.get_pairwise_game("agent1", "agent2").evaluations == {"pairwise": pairwise_answer_evaluation}

    def test_a_reloaded_game_in_reverse_order_keeps_its_winner(
        self, base_experiment_config, pairwise_answer_evaluation, tmp_path
    ):
        config = {**base_experiment_config, "save_on_disk": True, "save_path": str(tmp_path / "e.json")}
        experiment = Experiment(**config)
        query = experiment["0"]
        game = PairwiseGame.model_construct(
            qid="0", agent_a_answer=query.answers["agent2"], agent_b_answer=query.answers["agent1"], evaluations={}
        )
        query.pairwise_games[game.game_id] = game
        names = {"agent_a": "agent2", "agent_b": "agent1"}
        experiment.add_evaluation((query, game), pairwise_answer_evaluation.model_copy(update=names))
        experiment.save()

        result = EloRanker(EloAgentRankerConfig(tournaments=1)).run(Experiment(**config))

        assert pairwise_answer_evaluation.winner == "A"
        assert result.wins == {"agent2": 1}
