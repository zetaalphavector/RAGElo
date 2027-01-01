import asyncio
import os
import signal
import threading
import time

import pytest

from ragelo import Criterion, Document, Experiment, get_answer_evaluator, get_retrieval_evaluator
from ragelo.types.answer_formats import RubricSchema
from ragelo.types.formats import LLMResponseType


def build(n_queries=1, **options):
    experiment = Experiment("robust", save_on_disk=False, **options)
    for i in range(n_queries):
        experiment.add_query(f"question {i}", query_id=f"q{i}")
        experiment.add_retrieved_doc("text", f"q{i}", "d", agent="a")
        for agent in ("a", "b"):
            experiment.add_agent_answer(f"answer of {agent}", agent, f"q{i}")
    return experiment


def test_ctrl_c_stops_the_calls(llm_provider_mock):
    experiment = build(20)
    calls = []

    async def answer(prompt, schema):
        calls.append(prompt)
        await asyncio.sleep(0.1)
        return LLMResponseType(raw_answer="", parsed_answer=schema(reasoning="", score=1))

    llm_provider_mock.async_call_mocker.side_effect = answer
    evaluator = get_retrieval_evaluator("reasoner", llm_provider_mock, n_threads=2)
    old_handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        threading.Timer(0.15, os.kill, (os.getpid(), signal.SIGINT)).start()
        with pytest.raises(KeyboardInterrupt):
            evaluator.evaluate_experiment(experiment)
    finally:
        signal.signal(signal.SIGINT, old_handler)

    time.sleep(0.3)
    assert len(calls) < 10


def test_a_prompt_that_cannot_be_built_does_not_stop_the_others(llm_provider_mock):
    experiment = build(3)
    for query in experiment:
        query.metadata = {"user": {"name": "x"}} if query.qid != "q1" else {"user": {}}
    prompt = "{{ query.query }} {{ document.text }} {{ query.metadata.user.name.first }}"
    evaluator = get_retrieval_evaluator("custom_prompt", llm_provider_mock, user_prompt=prompt)

    for _ in range(2):
        with pytest.warns(UserWarning, match="1 of"):
            [failure] = evaluator.evaluate_experiment(experiment)
        assert failure.qid == "q1"


def test_the_printed_texts_can_contain_square_brackets(llm_provider_mock, capsys):
    text = "see [/doc_1] and [bold]"
    llm_provider_mock.async_call_mocker.side_effect = lambda prompt, schema: LLMResponseType(
        raw_answer="", parsed_answer=schema(reasoning=text, score=1)
    )
    experiment = build(show_results=True)

    evaluator = get_retrieval_evaluator("reasoner", llm_provider_mock, show_results=True)
    assert evaluator.evaluate_experiment(experiment) == []

    assert text in " ".join(capsys.readouterr().out.split())


def test_two_evaluators_use_the_same_generated_rubric(llm_provider_mock):
    names = iter("abcdefghijkl")

    async def answer(prompt, schema):
        await asyncio.sleep(0.01)
        if issubclass(schema, RubricSchema):
            criterion = {"criterion_name": next(names), "short_question": "?"}
            return LLMResponseType(raw_answer="", parsed_answer=schema.model_validate({"criteria": [criterion]}))
        value = {"reasoning": "", "fulfillment": True, "score": 1}
        fields = {
            name: "" if name == "reasoning" else True if field.annotation is bool else value
            for name, field in schema.model_fields.items()
        }
        return LLMResponseType(raw_answer="", parsed_answer=schema.model_validate(fields))

    llm_provider_mock.async_call_mocker.side_effect = answer
    experiment = build(6)
    evaluators = [
        get_answer_evaluator("rubric_pointwise", llm_provider_mock, n_threads=1),
        get_retrieval_evaluator("rubric_coverage", llm_provider_mock, n_threads=4),
    ]

    async def evaluate():
        return await asyncio.gather(*(evaluator.evaluate_experiment_async(experiment) for evaluator in evaluators))

    assert asyncio.run(evaluate()) == [[], []]
    for query in experiment:
        for evaluable in (query.retrieved_docs["d"], *query.answers.values()):
            [evaluation] = evaluable.evaluations.values()
            assert [item.criterion for item in evaluation.answer.criteria] == query.rubric


@pytest.mark.parametrize("name", ["rubric_coverage", "rubric_pointwise", "rubric_pairwise"])
@pytest.mark.parametrize("criterion_name", ["model_config", "model_dump", "copy"])
def test_a_criterion_can_have_a_reserved_name(llm_provider_mock, name, criterion_name):
    experiment = build()
    experiment["q0"].rubric = [Criterion(criterion_name=criterion_name, short_question="?")]
    schemas = []

    def record(prompt, schema):
        schemas.append(schema)
        raise TimeoutError

    llm_provider_mock.async_call_mocker.side_effect = record
    get = get_retrieval_evaluator if name == "rubric_coverage" else get_answer_evaluator
    with pytest.warns(UserWarning, match="TimeoutError"):
        get(name, llm_provider_mock).evaluate_experiment(experiment)
    assert f"c_{criterion_name}" in schemas[0].model_fields


@pytest.mark.parametrize("get", [get_retrieval_evaluator, get_answer_evaluator])
def test_a_prompt_can_be_none(llm_provider_mock, get):
    name = "reasoner" if get is get_retrieval_evaluator else "pairwise"
    evaluator = get(name, llm_provider_mock, user_prompt=None, system_prompt=None)
    assert evaluator.user_prompt is not None


def test_criteria_with_the_same_name_are_refused(llm_provider_mock):
    experiment = build()
    experiment["q0"].rubric = [Criterion(criterion_name=name, short_question="?") for name in ("is it", "is-it")]
    evaluator = get_answer_evaluator("rubric_pointwise", llm_provider_mock)

    with pytest.raises(ValueError, match="is_it"):
        evaluator.evaluate_experiment(experiment)


@pytest.mark.parametrize("name", ["rubric_coverage", "rubric_pointwise"])
def test_a_single_evaluation_uses_the_rubrics_of_the_evaluator(llm_provider_mock, name):
    def answer(prompt, schema):
        fields = {"c_reasoning": True} if name == "rubric_coverage" else {"c_reasoning": {"fulfillment": True}}
        fields = {"reasoning": "", **fields} if name == "rubric_coverage" else fields
        if name == "rubric_pointwise":
            fields["c_reasoning"]["reasoning"] = ""
        return LLMResponseType(raw_answer="", parsed_answer=schema.model_validate(fields))

    llm_provider_mock.async_call_mocker.side_effect = answer
    query = build()["q0"]
    rubrics = {"q0": [Criterion(criterion_name="reasoning", short_question="Is the reasoning good?")]}
    get = get_retrieval_evaluator if name == "rubric_coverage" else get_answer_evaluator
    evaluator = get(name, llm_provider_mock, rubrics=rubrics)

    evaluable = query.retrieved_docs["d"] if name == "rubric_coverage" else query.answers["a"]
    result = evaluator.evaluate(query, evaluable)

    assert [item.fulfillment for item in result.answer.criteria] == [True]


@pytest.mark.parametrize(
    "row, message",
    [
        ("q0,x,one, two", "Line 2 .* number of cells"),
        ("q0,,text", "Line 2 .* no value for did"),
        ("q0,x", "Line 2 .* number of cells"),
        ('q0,x,"one', "Cannot read .*documents.csv after line 1"),
    ],
)
def test_broken_rows_of_a_csv_file_are_refused(tmp_path, row, message):
    experiment = build()
    path = tmp_path / "documents.csv"
    path.write_text(f"qid,did,document\n{row}\nq0,z,text\n")

    with pytest.raises(ValueError, match=message):
        experiment.add_documents_from_csv(str(path))

    assert list(experiment["q0"].retrieved_docs) == ["d"]


def test_two_columns_with_the_same_name_are_refused(tmp_path):
    path = tmp_path / "documents.csv"
    path.write_text("qid,did,document,document\nq0,z,one,two\n")

    with pytest.raises(ValueError, match="several columns named document"):
        build().add_documents_from_csv(str(path))


def test_a_csv_cell_can_be_long(tmp_path):
    experiment = build()
    path = tmp_path / "documents.csv"
    path.write_text("qid,did,document\nq0,long," + "x" * 200_000 + "\n")

    experiment.add_documents_from_csv(str(path))

    assert len(experiment["q0"].retrieved_docs["long"].text) == 200_000


def test_trec_files_are_complete_or_refused(tmp_path):
    experiment = build()
    experiment.add_retrieved_doc("text", "q0", "d", agent="org/a model")

    experiment.get_runs(output_path=tmp_path / "new" / "runs")
    experiment.get_run_files(output_dir=tmp_path / "files")

    assert (tmp_path / "new" / "runs" / "org%2Fa%20model.run").read_text() == "q0 Q0 d 1 1.0 org%2Fa%20model\n"
    assert (tmp_path / "files" / "org%2Fa%20model.json").exists()
    reopened = build()
    reopened.add_retrieved_docs_from_runfile(str(tmp_path / "new" / "runs" / "org%2Fa%20model.run"), {"d": "text"})
    assert reopened.get_runs(["org/a model"]) == {"org/a model": {"q0": {"d": 1}}}
    with pytest.raises(ValueError, match="csv"):
        experiment.get_runs(output_path=tmp_path / "runs", output_format="csv")
    experiment.add_retrieved_doc("text", "q0", "with space", agent="a")
    with pytest.raises(ValueError, match="with space"):
        experiment.get_runs(output_path=tmp_path / "runs")


def test_empty_columns_at_the_end_are_ignored(tmp_path):
    path = tmp_path / "documents.csv"
    path.write_text("qid,did,document,year,,\nq0,z,one,2020,,\n")
    experiment = build()

    experiment.add_documents_from_csv(str(path))

    assert experiment["q0"].retrieved_docs["z"].metadata == {"year": "2020"}


@pytest.mark.parametrize("did", ["d ", " d", "", "a b"])
def test_an_id_that_a_trec_file_cannot_store_is_refused(tmp_path, did):
    experiment = build()
    experiment["q0"].add_retrieved_doc(Document(qid="q0", did=did, text="t"), agent="a")

    with pytest.raises(ValueError, match="TREC file cannot store it"):
        experiment.get_runs(output_path=tmp_path / "runs")


@pytest.mark.parametrize("n_games", [0, -1])
def test_the_number_of_games_is_positive(llm_provider_mock, n_games):
    with pytest.raises(ValueError, match="n_games_per_query"):
        get_answer_evaluator("pairwise", llm_provider_mock, n_games_per_query=n_games)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_a_score_must_be_a_finite_number(score):
    experiment = build()
    query = experiment["q0"]
    document = query.retrieved_docs["d"]

    with pytest.raises(ValueError, match="finite number"):
        experiment.add_retrieved_doc(document, score=score, agent="a", force=True)
    with pytest.raises(ValueError, match="finite number"):
        query.add_ranking("a", [document], [score], force=True)
    assert experiment.get_runs() == {"a": {"q0": {"d": 1}}}


def test_an_experiment_can_change_while_it_is_read():
    experiment = build(3)
    for i, _ in enumerate(experiment):
        experiment.add_query("question", query_id=f"new{i}")
    assert len(experiment) == 6
