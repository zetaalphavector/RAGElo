import datetime
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from ragelo import Experiment, get_agent_ranker, get_answer_evaluator, get_retrieval_evaluator
from ragelo.types.answer_formats import RetrievalEvaluationAnswer
from ragelo.types.results import EloTournamentResult, RetrievalEvaluatorResult


def build(path, name="saved", **options):
    experiment = Experiment(name, save_path=path, **options)
    if "q" not in experiment:
        experiment.add_query("What is the capital of Brazil?", query_id="q")
        experiment.add_retrieved_doc("Brasília.", "q", "d", agent="a")
        for agent in ("a", "b"):
            experiment.add_agent_answer(f"answer of {agent}", agent, "q")
    return experiment


def evaluate(experiment, llm_provider, **options):
    get_retrieval_evaluator("reasoner", llm_provider, **options).evaluate_experiment(experiment)


def count(experiment):
    return sum(len(document.evaluations) for query in experiment for document in query.retrieved_docs.values())


def test_two_files_with_the_same_name_keep_their_own_evaluations(tmp_path, llm_provider_mock):
    evaluate(build(tmp_path / "one.json"), llm_provider_mock)
    build(tmp_path / "two.json")

    assert count(Experiment("saved", tmp_path / "one.json")) == 1
    assert count(Experiment("saved", tmp_path / "two.json")) == 0


def test_a_copy_contains_the_evaluations(tmp_path, llm_provider_mock):
    experiment = build(tmp_path / "one.json")
    evaluate(experiment, llm_provider_mock)
    experiment.save(tmp_path / "copy" / "two.json")

    assert count(Experiment("saved", tmp_path / "copy" / "two.json")) == 1


def test_a_copied_query_keeps_its_evaluations(tmp_path, llm_provider_mock):
    source = build(tmp_path / "one.json")
    evaluate(source, llm_provider_mock)
    target = Experiment("target", tmp_path / "two.json")
    target.add_query(source["q"])

    assert count(Experiment("target", tmp_path / "two.json")) == 1
    assert len((tmp_path / "one_results.jsonl").read_text().splitlines()) == 1


def test_cleared_evaluations_do_not_come_back(tmp_path, llm_provider_mock):
    evaluate(build(tmp_path / "one.json"), llm_provider_mock)

    assert count(Experiment("saved", tmp_path / "one.json", clear_evaluations=True)) == 0
    assert count(Experiment("saved", tmp_path / "one.json")) == 0


def test_a_cut_line_does_not_affect_the_next_one(tmp_path, llm_provider_mock):
    evaluate(build(tmp_path / "one.json"), llm_provider_mock)
    results = tmp_path / "one_results.jsonl"
    results.write_text(results.read_text()[:-20])

    evaluate(Experiment("saved", tmp_path / "one.json"), llm_provider_mock)

    assert count(Experiment("saved", tmp_path / "one.json")) == 1


def test_the_encoding_of_the_files_does_not_depend_on_the_system(tmp_path):
    script = """
import warnings
from ragelo import Experiment, FileRetriever
warnings.filterwarnings("error", category=EncodingWarning, module="ragelo")
for _ in range(2):
    experiment = Experiment("saved", "one.json")
    experiment.add_query("首都?", query_id="q")
    experiment.add_retrieved_doc("Brasília", "q", "d", agent="a", force=True)
experiment.save("two.json")
experiment.get_runs(output_path="runs")
experiment.get_runs(output_path="runs.json", output_format="json")
experiment.get_qrels(output_path="qrels")
experiment.get_run_files(output_dir="files")
FileRetriever.from_run_file("files/a.json")
"""
    environment = {**os.environ, "PYTHONPATH": os.getcwd()}
    subprocess.run(
        [sys.executable, "-X", "warn_default_encoding", "-c", script], cwd=tmp_path, env=environment, check=True
    )


def test_changed_rows_of_csv_files_are_reported(tmp_path, caplog):
    rows = {
        "queries": "qid,query\nq,{}?\n",
        "documents": "qid,did,document\nq,d,{}\n",
        "answers": "qid,agent,answer\nq,a,{}\n",
    }
    paths = {f"{name}_csv_path": str(tmp_path / f"{name}.csv") for name in rows}

    def open_with(value):
        for name, row in rows.items():
            (tmp_path / f"{name}.csv").write_text(row.format(value))
        return Experiment("saved", tmp_path / "one.json", **paths)

    open_with("old")
    open_with("old")
    assert not [record for record in caplog.records if record.levelname == "WARNING"]

    experiment = open_with("new")
    assert len([record for record in caplog.records if "ignored" in record.message]) == 3
    assert experiment["q"].answers["a"].text == "old"

    experiment.add_documents_from_csv(paths["documents_csv_path"], force=True)
    experiment.add_agent_answers_from_csv(paths["answers_csv_path"], force=True)
    reopened = Experiment("saved", tmp_path / "one.json")["q"]
    assert (reopened.retrieved_docs["d"].text, reopened.answers["a"].text) == ("new", "new")


def test_a_second_system_with_known_documents_is_saved(tmp_path):
    path = tmp_path / "documents.csv"
    path.write_text("qid,did,document,agent\nq,d,Brasília.,b\n")
    build(tmp_path / "one.json").add_documents_from_csv(str(path), agent_col="agent")

    assert Experiment("saved", tmp_path / "one.json")["q"].retrieval_systems == {"a", "b"}


def test_a_single_evaluation_does_not_change_the_query(tmp_path, llm_provider_mock):
    experiment = build(tmp_path / "one.json")
    evaluator = get_answer_evaluator("custom_prompt", llm_provider_mock, include_raw_documents=True)

    evaluator.evaluate(experiment["q"], "an answer", retrieved_documents=["another document"])

    assert list(experiment["q"].retrieved_docs) == ["d"]


@pytest.mark.parametrize("with_experiment", [True, False])
def test_a_single_game_keeps_the_other_evaluations(tmp_path, llm_provider_mock, with_experiment):
    experiment = build(tmp_path / "one.json")
    get_answer_evaluator("pairwise", llm_provider_mock, name="first").evaluate_experiment(experiment)
    second = get_answer_evaluator("pairwise", llm_provider_mock, name="second")
    ranker = get_agent_ranker("elo")

    for _ in range(2):
        ranker.run_single_game(experiment["q"], "b", "a", second, experiment=experiment if with_experiment else None)
    experiment.save()

    [game] = Experiment("saved", tmp_path / "one.json")["q"].pairwise_games.values()
    assert list(game.evaluations) == ["first", "second"]
    assert llm_provider_mock.async_call_mocker.call_count == 4


def test_agent_names_with_hyphens_have_their_own_games(tmp_path, llm_provider_mock):
    experiment = Experiment("saved", tmp_path / "one.json")
    experiment.add_query("What is the capital of Brazil?", query_id="q")
    for agent in ("a", "b-c", "a-b", "c"):
        experiment.add_agent_answer(f"answer of {agent}", agent, "q")
    evaluator = get_answer_evaluator("pairwise", llm_provider_mock)
    evaluator.evaluate_experiment(experiment)
    assert len([game for game in experiment["q"].pairwise_games.values() if game.evaluations]) == 6

    for path in (tmp_path / "one.json", tmp_path / "one_results.jsonl"):
        path.write_text(path.read_text().replace("%2D", "-"))
    reopened = Experiment("saved", tmp_path / "one.json")
    assert len([game for game in reopened["q"].pairwise_games.values() if game.evaluations]) == 6

    reopened.add_agent_answer("a new answer", "b-c", "q", force=True)
    reopened.save()
    games = Experiment("saved", tmp_path / "one.json")["q"].pairwise_games.values()
    assert len([game for game in games if game.evaluations]) == 3


def test_an_edited_evaluation_is_saved_again(tmp_path, llm_provider_mock):
    experiment = build(tmp_path / "one.json")
    evaluate(experiment, llm_provider_mock)
    document = experiment["q"].retrieved_docs["d"]
    [evaluation] = document.evaluations.values()
    evaluation.answer.score = 7

    experiment.add_evaluation((experiment["q"], document), evaluation, force=True)

    [row] = Experiment("saved", tmp_path / "one.json").get_results()
    assert row["score"] == 7


def test_different_questions_with_the_same_id_are_refused(tmp_path):
    for agent, question in (("a", "France?"), ("b", "Italy?")):
        (tmp_path / f"{agent}.csv").write_text(f"qid,query,answer\nq,{question},text\n")
    experiment = Experiment("saved", tmp_path / "one.json")

    with pytest.raises(ValueError, match="b.csv has another text: France?"):
        experiment.add_answers_from_multiple_csv([str(tmp_path / "a.csv"), str(tmp_path / "b.csv")])

    assert list(experiment["q"].answers) == ["a"]


def test_a_copy_with_another_extension_has_its_own_evaluations(tmp_path, llm_provider_mock):
    experiment = build(tmp_path / "one.json")
    evaluate(experiment, llm_provider_mock)
    experiment.save(tmp_path / "one.bak")

    Experiment("saved", tmp_path / "one.json", clear_evaluations=True)

    assert count(Experiment("saved", tmp_path / "one.bak")) == 1


def test_changed_metadata_of_a_document_is_reported(tmp_path, caplog):
    path = tmp_path / "documents.csv"
    for date in ("1990", "2020"):
        path.write_text(f"qid,did,document,agent,date,rank\nq,x,text,a,{date},1\nq,x,text,b,{date},2\n")
        build(tmp_path / "one.json").add_documents_from_csv(str(path), agent_col="agent")
    assert caplog.text.count("document x with a different metadata") == 1


def test_a_document_with_several_rows_is_evaluated_once(tmp_path, llm_provider_mock):
    experiment = build(tmp_path / "one.json")
    path = tmp_path / "documents.csv"
    path.write_text("qid,did,document,agent,rank\nq,d,text,a,1\nq,d,text,b,2\nq,e,other,,3\n")

    for _ in range(3):
        experiment.add_documents_from_csv(str(path), agent_col="agent", force=True)
        evaluate(experiment, llm_provider_mock)

    assert llm_provider_mock.async_call_mocker.call_count == 2
    assert experiment["q"].retrieval_systems == {"a", "b"}


def test_a_saved_experiment_can_be_opened_without_saving(tmp_path, llm_provider_mock):
    evaluate(build(tmp_path / "one.json"), llm_provider_mock)
    files = {path: path.read_text() for path in tmp_path.iterdir()}

    experiment = Experiment("saved", tmp_path / "one.json", save_on_disk=False)
    assert count(experiment) == 1
    experiment.add_query("Another question", query_id="other")
    experiment.save()

    assert {path: path.read_text() for path in tmp_path.iterdir()} == files


def test_a_missing_results_file_is_reported_each_time(tmp_path, caplog):
    build(tmp_path / "one.json")
    Experiment("saved", tmp_path / "one.json")
    assert "without evaluations" not in caplog.text
    (tmp_path / "one_results.jsonl").unlink()

    for _ in range(2):
        experiment = Experiment("saved", tmp_path / "one.json")
    experiment.add_agent_answer("a new answer", "a", "q", force=True)

    assert caplog.text.count("without evaluations") == 2


def test_values_that_json_does_not_have_are_saved(tmp_path, caplog):
    experiment = build(tmp_path / "one.json")
    metadata = {"year": np.int64(2020), "date": datetime.date(2020, 1, 2), "list": np.array([1, 2]), "set": {"b", "a"}}
    experiment.add_query("When?", query_id="when", metadata={**metadata, "nan": float("nan")})
    experiment.add_retrieved_doc("text", "when", "d", score=np.float32(0.5), agent="a")

    reopened = Experiment("saved", tmp_path / "one.json")
    query = reopened["when"]
    query_metadata = dict(query.metadata)

    assert math.isnan(query_metadata.pop("nan"))
    assert query_metadata == {"year": 2020, "date": "2020-01-02", "list": [1, 2], "set": ["a", "b"]}
    assert query.retrieved_docs["d"].retrieved_by == {"a": 0.5}
    reopened.add_query("When?", query_id="when", metadata={**metadata, "nan": float("nan")})
    assert "different values" not in caplog.text


def test_an_equal_document_keeps_its_evaluations(tmp_path, llm_provider_mock):
    experiment = build(tmp_path / "one.json")
    evaluate(experiment, llm_provider_mock)
    document = experiment["q"].retrieved_docs["d"]

    experiment.add_retrieved_doc(document.model_copy(update={"evaluations": {}, "metadata": {}}), force=True)

    assert count(experiment) == 1


def test_an_edited_answer_is_used_in_the_games_after_reopening(tmp_path, llm_provider_mock):
    evaluator = get_answer_evaluator("pairwise", llm_provider_mock)
    evaluator.evaluate_experiment(build(tmp_path / "one.json"))
    calls = llm_provider_mock.async_call_mocker.call_count

    experiment = Experiment("saved", tmp_path / "one.json")
    experiment["q"].answers["a"].text = "edited"
    evaluator.evaluate_experiment(experiment)

    assert llm_provider_mock.async_call_mocker.call_count == 2 * calls


def test_a_tournament_can_be_saved_later(tmp_path):
    experiment = build(tmp_path / "one.json")
    for should_save in (False, True):
        tournament = EloTournamentResult(
            agents=["a"],
            scores={"a": 1000},
            games_played={},
            wins={},
            loses={},
            ties={},
            std_dev={},
            total_games=0,
            total_tournaments=1,
        )
        experiment.add_evaluation(None, tournament, should_save=should_save, should_print=False)
    experiment.save()

    assert len(Experiment("saved", tmp_path / "one.json").elo_tournaments) == 2


def test_two_processes_can_save_at_the_same_time(tmp_path):
    code = (
        "from ragelo import Experiment\n"
        f"experiment = Experiment('saved', {str(tmp_path / 'one.json')!r})\n"
        "for i in range(300): experiment.add_query('question', query_id=f'q{i}')\n"
    )
    processes = [subprocess.Popen([sys.executable, "-c", code]) for _ in range(2)]

    assert [process.wait(timeout=60) for process in processes] == [0, 0]
    assert not list(tmp_path.glob("*.tmp"))


def test_threads_can_save_at_the_same_time(tmp_path):
    experiment = Experiment("saved", tmp_path / "one.json")
    experiment.add_query("question", query_id="q")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: experiment.add_agent_answer("text", f"agent{i}", "q"), range(200)))

    assert len(Experiment("saved", tmp_path / "one.json")["q"].answers) == 200


def test_an_evaluator_can_have_the_name_of_a_tournament(tmp_path, llm_provider_mock):
    evaluate(build(tmp_path / "one.json"), llm_provider_mock, name="EloTournament")

    assert count(Experiment("saved", tmp_path / "one.json")) == 1


def test_changes_of_another_experiment_object_are_reported(tmp_path, caplog):
    path = tmp_path / "one.json"
    path.touch()
    first = build(path)
    second = Experiment("saved", path)
    first.save()
    first.add_query("question", query_id="new")
    assert "Another process" not in caplog.text

    second.save()
    second.save()
    assert caplog.text.count("Another process or another Experiment object changed") == 1


def test_evaluations_can_be_added_while_others_are_saved(tmp_path):
    experiment = build(tmp_path / "one.json")
    document = experiment["q"].retrieved_docs["d"]

    def add(number):
        answer = RetrievalEvaluationAnswer(reasoning="", score=1)
        result = RetrievalEvaluatorResult(qid="q", did="d", evaluator_name=f"judge{number}", answer=answer)
        experiment.add_evaluation((experiment["q"], document), result, should_print=False)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(add, range(300)))
    assert count(Experiment("saved", tmp_path / "one.json")) == 300


def test_a_copy_does_not_share_the_results_file(tmp_path):
    experiment = build(tmp_path / "one.json", evaluations_cache_path=tmp_path / "two_results.jsonl")

    with pytest.raises(ValueError, match="another name"):
        experiment.save(tmp_path / "two.json")
    assert not (tmp_path / "two.json").exists()


def test_an_experiment_that_is_not_saved_can_be_written_to_its_file(tmp_path, caplog):
    build(tmp_path / "one.json")
    experiment = Experiment("saved", tmp_path / "one.json", save_on_disk=False)
    experiment.add_query("question", query_id="new")
    experiment.save(tmp_path / "one.json")

    assert "Another process" not in caplog.text


def test_an_experiment_can_be_read_while_threads_change_it(tmp_path):
    experiment = build(None, save_on_disk=False)
    answer = RetrievalEvaluationAnswer(reasoning="", score=1)
    result = RetrievalEvaluatorResult(qid="q", did="d", evaluator_name="judge", answer=answer)
    experiment.add_evaluation((experiment["q"], experiment["q"].retrieved_docs["d"]), result, should_print=False)

    def change(number):
        experiment.add_query("question", query_id=f"new{number}")
        experiment.add_retrieved_doc("text", "q", f"d{number}", agent="a")

    with ThreadPoolExecutor(4) as pool:
        changes = [pool.submit(change, number) for number in range(1500)]
        while not all(future.done() for future in changes):
            experiment.get_results()
            experiment.get_qrels()
            experiment.get_runs()
    assert all(future.exception() is None for future in changes)
