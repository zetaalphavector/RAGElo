import json
import shutil
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from ragelo.cli.cli import app
from ragelo.llm_providers.base_llm_provider import LLMProviderFactory
from ragelo.types.answer_formats import PairwiseEvaluationAnswer
from ragelo.types.types import LLMProviderTypes

runner = CliRunner()

ENV = {"OPENAI_API_KEY": "test-key"}
QUERIES_PATH = str(Path("tests/data/queries.csv").resolve())
DOCUMENTS_PATH = str(Path("tests/data/documents.csv").resolve())
ANSWERS_PATH = str(Path("tests/data/answers.csv").resolve())


def _cleanup_files(*paths: str | Path):
    for path in paths:
        path = Path(path)
        if path.exists():
            path.unlink()


def test_run_all_cli(mock_llm_provider_factory):
    experiment_name = "cli-run-all"
    output_file = Path("tests/data/cli-run-all.json")
    results_file = Path("tests/data/cli-run-all_results.jsonl")

    _cleanup_files(output_file, results_file)

    result = runner.invoke(
        app,
        [
            "run-all",
            "queries.csv",
            "documents.csv",
            "answers.csv",
            "--show-results",
            "--data-dir",
            "tests/data/",
            "--experiment-name",
            experiment_name,
            "--output-file",
            output_file.name,
            "--force",
        ],
        env=ENV,
    )
    stdout = result.stdout

    assert result.exit_code == 0
    assert "Loaded 2 queries from" in stdout and QUERIES_PATH in stdout
    assert "Loaded 4 new documents from" in stdout and DOCUMENTS_PATH in stdout
    assert "Loaded 4 answers from" in stdout and ANSWERS_PATH in stdout
    assert "Evaluating Agent Answers" in stdout
    assert "🔎 Query ID:" in stdout
    assert "👤 Agent A" in stdout
    assert "👤 Agent B" in stdout
    assert "Parsed Answer" in stdout
    assert "Agents Elo Ratings" in stdout
    assert stdout.count("✅ Done!") == 2
    assert stdout.count("Total evaluations: 4") == 1
    assert stdout.count("Total evaluations: 2") == 1

    assert output_file.exists()
    assert results_file.exists()
    assert not Path(f"ragelo_cache/{experiment_name}.json").exists()

    _cleanup_files(output_file, results_file)


def test_run_reasoner_cli(mock_llm_provider_factory):
    experiment_name = "cli-reasoner"
    output_file = Path("tests/data/cli-reasoner.json")
    results_file = Path("tests/data/cli-reasoner_results.jsonl")

    _cleanup_files(output_file, results_file)

    result = runner.invoke(
        app,
        [
            "retrieval-evaluator",
            "reasoner",
            "queries.csv",
            "documents.csv",
            "--show-results",
            "--data-dir",
            "tests/data/",
            "--experiment-name",
            experiment_name,
            "--output-file",
            output_file.name,
            "--force",
        ],
        env=ENV,
    )
    stdout = result.stdout

    assert result.exit_code == 0
    assert "Loaded 2 queries from" in stdout and QUERIES_PATH in stdout
    assert "Loaded 4 new documents from" in stdout and DOCUMENTS_PATH in stdout
    assert "Query ID:" in stdout
    assert "📜 Document ID: 0" in stdout
    assert "Parsed Answer" in stdout
    assert stdout.count("✅ Done!") == 1
    assert stdout.count("Total evaluations: 4") == 1

    assert output_file.exists()
    assert results_file.exists()
    assert not Path(f"ragelo_cache/{experiment_name}.json").exists()

    _cleanup_files(output_file, results_file)


def test_run_answer_cli(mock_llm_provider_factory):
    experiment_name = "cli-pairwise"
    output_file = Path("tests/data/cli-pairwise.json")
    results_file = Path("tests/data/cli-pairwise_results.jsonl")

    _cleanup_files(output_file, results_file)

    result = runner.invoke(
        app,
        [
            "answer-evaluator",
            "pairwise",
            "queries.csv",
            "documents.csv",
            "answers.csv",
            "--show-results",
            "--data-dir",
            "tests/data/",
            "--experiment-name",
            experiment_name,
            "--output-file",
            output_file.name,
            "--force",
            "--add-reasoning",
        ],
        env=ENV,
    )
    stdout = result.stdout

    assert result.exit_code == 0
    assert "Loaded 2 queries from" in stdout and QUERIES_PATH in stdout
    assert "Loaded 4 new documents from" in stdout and DOCUMENTS_PATH in stdout
    assert "Loaded 4 answers from" in stdout and ANSWERS_PATH in stdout
    assert "Query ID:" in stdout
    assert "Agent A:" in stdout
    assert "Agent B:" in stdout
    assert "Parsed Answer" in stdout
    assert stdout.count("✅ Done!") == 2
    assert stdout.count("Total evaluations: 4") == 1
    assert stdout.count("Total evaluations: 2") == 1

    assert output_file.exists()
    assert results_file.exists()
    assert not Path(f"ragelo_cache/{experiment_name}.json").exists()

    _cleanup_files(output_file, results_file)


def test_run_domain_expert_retrieval_cli(mock_llm_provider_factory):
    experiment_name = "cli-domain-expert"
    output_file = Path("tests/data/cli-domain-expert.json")
    results_file = Path("tests/data/cli-domain-expert_results.jsonl")

    _cleanup_files(output_file, results_file)

    result = runner.invoke(
        app,
        [
            "retrieval-evaluator",
            "domain-expert",
            "queries.csv",
            "documents.csv",
            "--show-results",
            "--no-use-progress-bar",
            "--data-dir",
            "tests/data/",
            "--experiment-name",
            experiment_name,
            "--output-file",
            output_file.name,
            "--expert-in",
            "Chemical Engineering",
            "--company",
            "ChemCorp",
            "--force",
        ],
        env=ENV,
    )
    stdout = result.stdout

    assert result.exit_code == 0
    assert "Loaded 2 queries from" in stdout and QUERIES_PATH in stdout
    assert "Loaded 4 new documents from" in stdout and DOCUMENTS_PATH in stdout
    assert "Query ID:" in stdout
    assert "📜 Document ID: 0" in stdout
    assert "Parsed Answer" in stdout
    assert stdout.count("✅ Done!") == 1
    assert stdout.count("Total evaluations: 4") == 1

    assert output_file.exists()
    assert results_file.exists()
    assert not Path(f"ragelo_cache/{experiment_name}.json").exists()

    _cleanup_files(output_file, results_file)


def test_run_rdnam_retrieval_cli(mock_llm_provider_factory):
    experiment_name = "cli-rdnam"
    output_file = Path("tests/data/cli-rdnam.json")
    results_file = Path("tests/data/cli-rdnam_results.jsonl")

    _cleanup_files(output_file, results_file)

    result = runner.invoke(
        app,
        [
            "retrieval-evaluator",
            "rdnam",
            "queries.csv",
            "documents.csv",
            "--show-results",
            "--no-use-progress-bar",
            "--data-dir",
            "tests/data/",
            "--experiment-name",
            experiment_name,
            "--output-file",
            output_file.name,
            "--use-aspects",
            "--force",
        ],
        env=ENV,
    )
    stdout = result.stdout

    assert result.exit_code == 0
    assert "Loaded 2 queries from" in stdout and QUERIES_PATH in stdout
    assert "Loaded 4 new documents from" in stdout and DOCUMENTS_PATH in stdout
    assert "🔎 Query ID: 0" in stdout
    assert "📜 Document ID: 0" in stdout
    assert "Parsed Answer" in stdout
    assert stdout.count("✅ Done!") == 1
    assert stdout.count("Total evaluations: 4") == 1

    assert output_file.exists()
    assert results_file.exists()
    assert not Path(f"ragelo_cache/{experiment_name}.json").exists()

    _cleanup_files(output_file, results_file)


def test_the_expert_pairwise_command_uses_the_expert_prompt(mock_llm_provider_factory, monkeypatch, tmp_path):
    provider_class = LLMProviderFactory.registry[LLMProviderTypes.OPENAI]
    system_prompts = []
    answer = provider_class.call_async

    async def record_prompt(self, input, response_schema=None):
        system_prompts.append(input.system_prompt)
        return await answer(self, input, response_schema)

    monkeypatch.setattr(provider_class, "call_async", record_prompt)
    files = [QUERIES_PATH, DOCUMENTS_PATH, ANSWERS_PATH]
    options = ["--expert-in", "Healthcare", "--data-dir", str(tmp_path), "--output-file", "experiment.json"]

    result = runner.invoke(app, ["answer-evaluator", "expert-pairwise", *files, *options], env=ENV)

    assert result.exit_code == 0
    assert system_prompts
    assert all("domain expert in Healthcare" in prompt for prompt in system_prompts)


@pytest.mark.parametrize(
    "command", [("answer-evaluator", "expert-pairwise"), ("retrieval-evaluator", "domain-expert")]
)
def test_the_expert_commands_need_a_field(command):
    cli = typer.main.get_command(app)
    for name in command:
        cli = cli.commands[name]  # type: ignore[attr-defined]
    assert [param.name for param in cli.params if param.required] == ["expert_in"]


def test_run_expert_pairwise_cli(mock_llm_provider_factory):
    experiment_name = "cli-expert-pairwise"
    output_file = Path("tests/data/cli-expert-pairwise.json")
    results_file = Path("tests/data/cli-expert-pairwise_results.jsonl")

    _cleanup_files(output_file, results_file)

    result = runner.invoke(
        app,
        [
            "answer-evaluator",
            "expert-pairwise",
            "queries.csv",
            "documents.csv",
            "answers.csv",
            "--show-results",
            "--no-use-progress-bar",
            "--data-dir",
            "tests/data/",
            "--experiment-name",
            experiment_name,
            "--output-file",
            output_file.name,
            "--expert-in",
            "Healthcare",
            "--add-reasoning",
            "--force",
        ],
        env=ENV,
    )
    stdout = result.stdout

    assert result.exit_code == 0
    assert "Loaded 2 queries from" in stdout and QUERIES_PATH in stdout
    assert "Loaded 4 new documents from" in stdout and DOCUMENTS_PATH in stdout
    assert "Loaded 4 answers from" in stdout and ANSWERS_PATH in stdout
    assert "Query ID:" in stdout
    assert "Agent A:" in stdout
    assert "👤 Agent B" in stdout
    assert "Parsed Answer" in stdout
    assert stdout.count("✅ Done!") == 2
    assert stdout.count("Total evaluations: 4") == 1
    assert stdout.count("Total evaluations: 2") == 1

    assert output_file.exists()
    assert results_file.exists()
    assert not Path(f"ragelo_cache/{experiment_name}.json").exists()

    _cleanup_files(output_file, results_file)


@pytest.mark.parametrize(
    "command",
    [
        ["run-all"],
        ["retrieval-evaluator", "reasoner"],
        ["retrieval-evaluator", "domain-expert"],
        ["retrieval-evaluator", "rdnam"],
        ["answer-evaluator", "pairwise"],
        ["answer-evaluator", "expert-pairwise"],
    ],
)
def test_every_command_takes_a_model(command):
    """Read from the command's options: the rendered help is styled, and CI colours split the option name."""
    cli = typer.main.get_command(app)
    for name in command:
        cli = cli.commands[name]  # type: ignore[attr-defined]
    assert "--model" in [option for param in cli.params for option in param.opts]


def test_benchmark_cli_judges_a_dataset_and_reports_the_agreement(mock_llm_provider_factory, tmp_path):
    arguments = [
        "benchmark",
        "llmjudge",
        "--data-dir",
        "tests/data/llmjudge",
        "--split",
        "test",
        "--output-dir",
        str(tmp_path),
        "--models",
        "gpt-x",
        "--evaluators",
        "reasoner",
    ]

    result = runner.invoke(app, arguments, env=ENV)

    assert result.exit_code == 0
    assert "Agreement with the human labels on the 2 of 2 pairs every row evaluated" in result.stdout
    assert (tmp_path / "test_all_reasoner_gpt-x_results.jsonl").exists()
    assert runner.invoke(app, arguments[:-4], env=ENV).exit_code != 0, "models and evaluators are required"


def test_describe_evaluators():
    result = runner.invoke(app, ["describe-evaluators", "rubric_pointwise"])

    assert result.exit_code == 0
    assert 'get_answer_evaluator("rubric_pointwise")' in result.stdout


@pytest.mark.parametrize("command", [["pairwise"], ["expert-pairwise", "--expert-in", "Geography"]])
@pytest.mark.parametrize("options", [[], ["--no-include-raw-documents"], ["--add-reasoning", "--n-threads", "3"]])
def test_the_pairwise_commands_follow_their_options(
    mock_llm_provider_factory, monkeypatch, tmp_path, command, options
):
    calls = []
    provider_class = LLMProviderFactory.registry["openai"]
    call = provider_class.call_async

    async def record(self, input, response_schema=None):
        calls.append((input.user_message, response_schema))
        return await call(self, input, response_schema)

    monkeypatch.setattr(provider_class, "call_async", record)
    shutil.copytree("tests/data", tmp_path / "data")
    arguments = ["answer-evaluator", *command, "--data-dir", str(tmp_path / "data"), "--output-file", "out.json"]

    result = runner.invoke(app, [*arguments, *options], env={"OPENAI_API_KEY": "key"})

    assert result.exit_code == 0, result.output
    games = [message for message, schema in calls if issubclass(schema, PairwiseEvaluationAnswer)]
    has_documents = "--no-include-raw-documents" not in options

    assert len(games) == 4 and len(calls) == (8 if "--add-reasoning" in options else 4)
    assert all(
        ("is the capital of" in game.partition("[Reference Documents]")[2].partition("[The Start")[0]) is has_documents
        for game in games
    )


def test_force_only_replaces_the_evaluations_of_the_chosen_evaluator(mock_llm_provider_factory, tmp_path):
    shutil.copytree("tests/data", tmp_path / "data")
    options = ["--data-dir", str(tmp_path / "data"), "--output-file", "out.json"]

    for command in (["rdnam"], ["reasoner"], ["reasoner", "--force"]):
        result = runner.invoke(app, ["retrieval-evaluator", *command, *options], env={"OPENAI_API_KEY": "key"})
        assert result.exit_code == 0, result.output

    lines = (tmp_path / "data" / "out_results.jsonl").read_text().splitlines()
    names = [json.loads(line)["evaluator_name"] for line in lines]
    assert names == ["RDNAM"] * 4 + ["reasoner"] * 8

    command = ["answer-evaluator", "pairwise", "--add-reasoning", "--force"]
    result = runner.invoke(app, [*command, *options], env={"OPENAI_API_KEY": "key"})
    assert result.exit_code == 0, result.output
    assert (tmp_path / "data" / "out_results.jsonl").read_text().count('"evaluator_name":"reasoner"') == 12


@pytest.mark.parametrize("command", [["retrieval-evaluator", "reasoner"], ["answer-evaluator", "pairwise"]])
def test_the_exit_code_shows_failed_evaluations(mock_llm_provider_factory, monkeypatch, tmp_path, command):
    async def fail(self, input, response_schema=None):
        raise RuntimeError("401 invalid key")

    monkeypatch.setattr(LLMProviderFactory.registry["openai"], "call_async", fail)
    shutil.copytree("tests/data", tmp_path / "data")
    options = ["--data-dir", str(tmp_path / "data"), "--output-file", "out.json"]

    result = runner.invoke(app, [*command, *options], env={"OPENAI_API_KEY": "key"})

    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert "401 invalid key" in (tmp_path / "data" / "out_results.jsonl").read_text()
