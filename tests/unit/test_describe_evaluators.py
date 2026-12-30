import pytest

from ragelo import AnswerEvaluatorFactory, RetrievalEvaluatorFactory, describe_evaluators


@pytest.fixture(autouse=True)
def wide_terminal(monkeypatch):
    monkeypatch.setenv("COLUMNS", "300")


def test_every_evaluator_has_a_description(capsys):
    describe_evaluators()

    lines = capsys.readouterr().out.splitlines()
    rows = [[cell.strip() for cell in line.split("│")[1:-1]] for line in lines if line.startswith("│")]
    assert sorted(name for name, _, _ in rows) == sorted(
        [*RetrievalEvaluatorFactory.registry, *AnswerEvaluatorFactory.registry]
    )
    assert all(description for _, description, _ in rows)
    assert {name for name, _, required in rows if required == "expert_in"} == {"domain_expert"}


def test_the_options_of_a_name_are_printed_for_both_kinds_of_evaluators(capsys):
    describe_evaluators("domain_expert")

    output = capsys.readouterr().out
    assert 'get_retrieval_evaluator("domain_expert")' in output
    assert 'get_answer_evaluator("domain_expert")' in output
    assert output.index("expert_in") < output.index("company") < output.index("n_processes")
    assert "str, required" in output
    assert "int = 1" in output
    assert "list[str] | None = None" in output


def test_an_unknown_name_is_an_error():
    with pytest.raises(ValueError, match="'reasonr' is not one of the evaluators: .*reasoner"):
        describe_evaluators("reasonr")
