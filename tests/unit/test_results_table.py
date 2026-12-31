import csv
import warnings

import pytest

from ragelo import Experiment, get_retrieval_evaluator
from ragelo.types.answer_formats import (
    Criterion,
    CriterionEvaluationPointwise,
    EvaluationAnswer,
    PairwiseEvaluationAnswer,
    RetrievalEvaluationAnswer,
    RubricPointwiseAnswerFormat,
)
from ragelo.types.results import (
    AnswerEvaluatorResult,
    EloTournamentResult,
    PairwiseGameEvaluatorResult,
    RetrievalEvaluatorResult,
)

TOURNAMENT = EloTournamentResult(
    agents=["alpha", "zeta"],
    scores={"alpha": 990.0, "zeta": 1010.0},
    games_played={"alpha": 1, "zeta": 1},
    wins={"zeta": 1},
    loses={"alpha": 1},
    ties={},
    std_dev={"alpha": 0.0, "zeta": 0.0},
    total_games=1,
    total_tournaments=1,
)


def _build_experiment(**kwargs) -> Experiment:
    experiment = Experiment("table", rich_print=False, **kwargs)
    experiment.add_query("What is the capital of Brazil?", "q0")
    experiment.add_retrieved_doc("Brasília is the capital.", query_id="q0", doc_id="d0")
    for agent in ("alpha", "zeta"):
        experiment.add_agent_answer("Brasília, since 1960.", agent=agent, query_id="q0")
    query = experiment["q0"]
    query.add_pairwise_game("alpha", "zeta")
    [game] = query.pairwise_games.values()
    criterion = Criterion(criterion_name="year", short_question="Does it mention the year?")
    for evaluable, result in (
        (
            query.retrieved_docs["d0"],
            RetrievalEvaluatorResult(
                qid="q0",
                did="d0",
                evaluator_name="reasoner",
                answer=RetrievalEvaluationAnswer(reasoning="Contains the answer,\nin one line.", score=2),
            ),
        ),
        (
            query.answers["alpha"],
            AnswerEvaluatorResult(
                qid="q0",
                agent="alpha",
                evaluator_name="rubric_pointwise",
                answer=RubricPointwiseAnswerFormat(
                    criteria=[CriterionEvaluationPointwise(criterion=criterion, reasoning="Yes", fulfillment=True)]
                ),
            ),
        ),
        (
            query.answers["zeta"],
            AnswerEvaluatorResult(qid="q0", agent="zeta", evaluator_name="rubric_pointwise", exception="Timeout"),
        ),
        (
            game,
            PairwiseGameEvaluatorResult(
                qid="q0",
                agent_a="alpha",
                agent_b="zeta",
                evaluator_name="pairwise",
                answer=PairwiseEvaluationAnswer(
                    answer_a_analysis="Good",
                    answer_b_analysis="Better",
                    comparison_reasoning="B is better",
                    winner_reasoning="B is better",
                    answer_a_strengths=["Short"],
                    answer_a_weaknesses=[],
                    answer_b_strengths=[],
                    answer_b_weaknesses=[],
                    winner="B",
                ),
            ),
        ),
    ):
        experiment.add_evaluation((query, evaluable), result)
    return experiment


def test_each_evaluation_is_one_row():
    document, alpha, zeta, game = rows = _build_experiment(save_on_disk=False).get_results()

    assert all(row.keys() == document.keys() for row in rows)
    assert all((row["qid"], row["query"]) == ("q0", "What is the capital of Brazil?") for row in rows)
    assert (document["did"], document["score"], document["agent"]) == ("d0", 2, None)
    assert (alpha["agent"], alpha["score"], alpha["average_score"], alpha["exception"]) == ("alpha", 1.0, 1.0, None)
    assert (zeta["agent"], zeta["score"], zeta["exception"]) == ("zeta", None, "Timeout")
    assert (game["agent_a"], game["agent_b"], game["winning_agent"], game["score"]) == ("alpha", "zeta", "zeta", None)
    assert not any(isinstance(value, (list, dict)) for row in rows for value in row.values())


def test_a_result_shows_its_score_or_its_fields():
    query = _build_experiment(save_on_disk=False)["q0"]
    result = query.answers["alpha"].evaluations["rubric_pointwise"]
    assert result.score == result.answer.average_score == 1.0
    assert result.strigify_answer() == "Score: 1.0\nReasoning: year (1): Yes"

    class Tone(EvaluationAnswer):
        tone: str

    class Checked(EvaluationAnswer):
        agent: str
        query: str

    row = AnswerEvaluatorResult(
        qid="q0", agent="alpha", evaluator_name="custom_prompt", answer=Checked(agent="polite", query="clear")
    ).flatten()
    assert (row["agent"], row["answer_agent"], row["answer_query"]) == ("alpha", "polite", "clear")
    assert "query" not in row

    custom = AnswerEvaluatorResult(qid="q0", agent="alpha", evaluator_name="custom_prompt", answer=Tone(tone="polite"))
    assert custom.score is None
    assert '"tone": "polite"' in custom.strigify_answer()


def test_the_csv_file_contains_the_same_rows(tmp_path):
    experiment = _build_experiment(save_on_disk=False)
    path = tmp_path / "results.csv"

    rows = experiment.get_results(path)

    with path.open(encoding="utf-8", newline="") as f:
        assert list(csv.DictReader(f)) == [
            {name: "" if value is None else str(value) for name, value in row.items()} for row in rows
        ]


def test_an_experiment_without_evaluations_has_no_rows(tmp_path):
    assert Experiment("empty", save_on_disk=False).get_results(tmp_path / "results.csv") == []


def test_a_reopened_experiment_has_the_same_table_and_tournaments(tmp_path):
    path = str(tmp_path / "table.json")
    experiment = _build_experiment(save_path=path)
    experiment.add_evaluation(None, TOURNAMENT)
    experiment.save()

    with warnings.catch_warnings(record=True) as unclosed_files:
        warnings.simplefilter("always", ResourceWarning)
        reopened = Experiment.load("table", path)

    assert unclosed_files == []
    assert reopened.get_results() == experiment.get_results()
    assert reopened.elo_tournaments == [TOURNAMENT]


def test_evaluations_in_another_file_are_loaded_or_reported(tmp_path, caplog):
    path, results = tmp_path / "table.json", tmp_path / "elsewhere" / "evaluations.jsonl"
    experiment = _build_experiment(save_path=path, evaluations_cache_path=results)
    experiment.save()

    assert Experiment.load("table", path, results).get_results() == experiment.get_results() != []
    assert "without evaluations" not in caplog.text
    assert Experiment.load("table", path).get_results() == []
    assert "without evaluations" in caplog.text


def test_named_evaluators_of_the_same_type_keep_their_own_evaluations(tmp_path, llm_provider_mock_retrieval):
    path = tmp_path / "names.json"
    experiment = Experiment("names", save_path=path)
    experiment.add_query("What is the capital of Brazil?", query_id="q0")
    experiment.add_retrieved_doc("Brasília is the capital.", query_id="q0", doc_id="doc1")
    evaluators = [
        get_retrieval_evaluator("reasoner", llm_provider_mock_retrieval, name=name, guidelines=name)
        for name in ("strict", "lenient")
    ]
    for evaluator in evaluators * 2:
        evaluator.evaluate_experiment(experiment)
    assert llm_provider_mock_retrieval.async_call_mocker.call_count == 2

    for results in (experiment.get_results(), Experiment.load("names", path).get_results()):
        assert [row["evaluator_name"] for row in results] == ["strict", "lenient"]


def test_loading_from_a_wrong_path_raises_an_error_and_creates_nothing(tmp_path):
    with pytest.raises(FileNotFoundError):
        Experiment.load("table", tmp_path / "missing.json")
    assert list(tmp_path.iterdir()) == []


def test_loading_with_a_wrong_name_raises_an_error_and_changes_nothing(tmp_path):
    path = tmp_path / "table.json"
    _build_experiment(save_path=path)
    before = {file.name: file.read_text() for file in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="table"):
        Experiment.load("other", path)
    assert {file.name: file.read_text() for file in tmp_path.iterdir()} == before


def test_an_experiment_in_memory_is_saved_to_a_path(tmp_path, caplog):
    experiment = _build_experiment(save_on_disk=False)
    experiment.add_evaluation(None, TOURNAMENT)
    experiment.save()
    assert list(tmp_path.iterdir()) == []

    for _ in range(2):
        experiment.save(tmp_path / "copy.json")
    reopened = Experiment("table", save_path=tmp_path / "copy.json")
    assert reopened.get_results() == experiment.get_results()
    assert reopened.elo_tournaments == [TOURNAMENT]

    assert "Overwriting" not in caplog.text
    Experiment("table", save_on_disk=False).save(tmp_path / "other.json")
    assert "Overwriting" in caplog.text
