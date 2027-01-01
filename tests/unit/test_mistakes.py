import pytest
from jinja2 import Template

from ragelo import (
    Experiment,
    get_agent_ranker,
    get_answer_evaluator,
    get_llm_provider,
    get_retrieval_evaluator,
    get_rubric_generator,
)
from ragelo.types.answer_formats import Criterion
from ragelo.types.configurations import (
    CustomPromptEvaluatorConfig,
    EloAgentRankerConfig,
    OpenAIConfiguration,
    PairwiseEvaluatorConfig,
    RubricGeneratorConfig,
    RubricPointwiseEvaluatorConfig,
)
from ragelo.types.evaluables import AgentAnswer, ToolCall
from ragelo.types.query import Query
from ragelo.utils import warn_once


@pytest.fixture(autouse=True)
def no_earlier_warnings():
    warn_once.cache_clear()


@pytest.fixture
def one_agent():
    experiment = Experiment("one agent", save_on_disk=False)
    for qid in ("q0", "q1"):
        experiment.add_query("What is the capital of Brazil?", qid)
        experiment.add_retrieved_doc("Brasília is the capital.", qid, "d0")
        experiment.add_agent_answer("Brasília.", "agent1", qid)
    return experiment


@pytest.mark.parametrize("scope", ["experiment", "query"])
def test_a_pairwise_evaluator_with_one_agent_warns(one_agent, llm_provider_mock, caplog, scope):
    evaluator = get_answer_evaluator("pairwise", llm_provider_mock)
    if scope == "experiment":
        evaluator.evaluate_experiment(one_agent)
    else:
        evaluator.evaluate_all_evaluables(one_agent["q0"])
    assert "answers from two agents" in caplog.text


def test_a_known_query_with_a_new_text_warns(one_agent, caplog):
    one_agent.add_query("What is the capital of Brazil?", "q0")
    assert not caplog.records
    one_agent.add_query("What is the capital of France?", "q0")
    assert "force=True" in caplog.text
    assert one_agent["q0"].query == "What is the capital of Brazil?"


@pytest.mark.parametrize(
    "field",
    [
        {"metadata": {"year": 2026}},
        {"reference_answer": "Brasília."},
        {"rubric": [Criterion(criterion_name="year", short_question="Does it mention the year?")]},
        {"answers": {"agent2": AgentAnswer(qid="q0", agent="agent2", text="Brasília.")}},
    ],
)
def test_the_ignored_fields_of_a_known_query_are_named(one_agent, caplog, field):
    one_agent.add_query(Query(qid="q0", query="What is the capital of Brazil?", **field))
    [name] = field
    assert f": {name}." in caplog.text


def test_agents_without_evaluated_games_are_named(one_agent, llm_provider_mock, caplog):
    one_agent.add_agent_answer("Rio.", "agent2", "q0")
    get_answer_evaluator("pairwise", llm_provider_mock).evaluate_experiment(one_agent)
    one_agent.add_agent_answer("Salvador.", "agent3", "q0")
    get_agent_ranker("elo").run(one_agent)
    assert "without evaluated games: agent3" in caplog.text


def test_context_missing_from_the_prompt_is_reported(one_agent, llm_provider_mock, caplog):
    one_agent["q0"].answers["agent1"].tool_calls = [ToolCall(name="search", input="Brazil", result="Brasília")]
    prompt = "{{ query.query }} {{ answer.text }}"

    get_answer_evaluator("custom_prompt", llm_provider_mock).evaluate_experiment(one_agent)
    assert "does not show the tool_calls" in caplog.text
    assert "does not show the documents" not in caplog.text

    caplog.clear()
    options = {"user_prompt": prompt + "{{ answer.tool_calls }}", "include_raw_documents": True, "force": True}
    get_answer_evaluator("custom_prompt", llm_provider_mock, **options).evaluate_experiment(one_agent)
    assert "does not show the tool_calls" not in caplog.text
    assert "does not show the documents" in caplog.text


@pytest.mark.parametrize("name", ["pairwise", "rubric_pairwise"])
def test_the_built_in_prompts_show_the_documents(one_agent, llm_provider_mock, caplog, name):
    one_agent.add_agent_answer("Rio.", "agent2", "q0")
    one_agent["q0"].rubric = [Criterion(criterion_name="year", short_question="Is there a year?")]
    evaluator = get_answer_evaluator(name, llm_provider_mock, include_raw_documents=True)
    query = one_agent["q0"]
    [prompt, _] = evaluator._build_prompts(query, query.add_pairwise_game("agent1", "agent2"))
    assert "Brasília is the capital." in prompt.user_message
    assert "does not show" not in caplog.text


def test_the_ranker_reports_that_all_games_failed(one_agent, llm_provider_mock):
    one_agent.add_agent_answer("Rio.", "agent2", "q0")
    llm_provider_mock.async_call_mocker.side_effect = RuntimeError("401 invalid key")
    with pytest.warns(UserWarning, match="401 invalid key"):
        get_answer_evaluator("pairwise", llm_provider_mock).evaluate_experiment(one_agent)
    with pytest.raises(ValueError, match="401 invalid key"):
        get_agent_ranker("elo").run(one_agent)


@pytest.mark.parametrize("option", ["force", "n_threads", "llm_provider_name", "use_progress_bar"])
def test_the_ranker_rejects_options_of_the_judge(option):
    with pytest.raises(TypeError, match=option):
        get_agent_ranker("elo", **{option: 1})


@pytest.mark.parametrize(
    ("build", "name"),
    [
        (lambda: PairwiseEvaluatorConfig(n_threads=0), "n_threads"),
        (lambda: EloAgentRankerConfig(tournaments=0), "tournaments"),
        (lambda: RubricPointwiseEvaluatorConfig(max_score=0), "max_score"),
        (lambda: RubricPointwiseEvaluatorConfig(evidence_recall_weight=-1), "evidence_recall_weight"),
        (lambda: Criterion(criterion_name="year", short_question="Is there a year?", weight=-1), "weight"),
        (lambda: Experiment("x", save_on_disk=False).run_retrievers({}, top_k=1, n_threads=0), "n_threads"),
    ],
)
def test_an_impossible_number_raises(build, name):
    with pytest.raises(ValueError, match=name):
        build()


def test_the_methods_for_queries_and_experiments_name_each_other(one_agent, llm_provider_mock):
    evaluator = get_answer_evaluator("custom_prompt", llm_provider_mock)
    with pytest.raises(TypeError, match="use evaluate_all_evaluables"):
        evaluator.evaluate_experiment(one_agent["q0"])
    with pytest.raises(TypeError, match="use evaluate_experiment"):
        evaluator.evaluate_all_evaluables(one_agent)


@pytest.mark.parametrize("agent", [None, "agent1"])
def test_an_answer_to_an_unknown_query_raises(one_agent, agent):
    with pytest.raises(ValueError, match="missing"):
        one_agent.add_agent_answer("Brasília.", agent, "missing")


@pytest.mark.parametrize("prompt", ["system_prompt", "user_prompt"])
def test_a_jinja_template_as_a_prompt_raises(llm_provider_mock, prompt):
    template = Template("{{ query.query }} {{ answer.text }}")
    with pytest.raises(ValueError, match="as a string"):
        get_answer_evaluator("custom_prompt", llm_provider_mock, **{prompt: template})


def test_an_unknown_agent_cannot_be_ranked(one_agent, llm_provider_mock):
    ranker = get_agent_ranker("elo")
    with pytest.raises(ValueError, match="agent_1"):
        ranker.add_agent_without_games(one_agent, "agent_1", get_answer_evaluator("pairwise", llm_provider_mock))
    assert ranker.get_ranked_agents() == []


def test_only_a_changed_query_in_a_csv_file_warns(tmp_path, caplog):
    experiment = Experiment("csv", save_on_disk=False)
    path = tmp_path / "queries.csv"
    path.write_text("qid,query\nq0,What is the capital of Brazil?\nq1,What is the capital of France?\n")
    experiment.add_queries_from_csv(str(path))
    experiment.add_queries_from_csv(str(path))
    assert not caplog.records
    path.write_text("qid,query\nq0,What is the capital of Peru?\nq1,What is the capital of France?\n")
    experiment.add_queries_from_csv(str(path))
    assert [("q0" in record.message, "q1" in record.message) for record in caplog.records] == [(True, False)]


def test_missing_relevance_scores_warn_once(one_agent, llm_provider_mock, caplog):
    evaluator = get_answer_evaluator(
        "custom_prompt",
        llm_provider_mock,
        user_prompt="{{ query.query }} {{ answer.text }}",
        include_relevance_score=True,
    )
    evaluator.evaluate_experiment(one_agent)
    assert caplog.text.count("include_relevance_score") == 1


def test_a_missing_name_in_a_prompt_warns_once(one_agent, llm_provider_mock, caplog):
    prompt = """
        {{ query.query }} {{ document.text }} {{ document.metadta }}
        {% if document.metadata %}{{ document.metadata.year }}{% endif %}
    """
    get_retrieval_evaluator("custom_prompt", llm_provider_mock, user_prompt=prompt).evaluate_experiment(one_agent)
    assert caplog.text.count("`metadta`") == 1
    assert "`year`" not in caplog.text


@pytest.mark.parametrize(
    "create",
    [
        lambda llm: get_answer_evaluator("pairwise", llm, config=PairwiseEvaluatorConfig(), force=True),
        lambda llm: get_retrieval_evaluator(
            "custom_prompt",
            llm,
            config=CustomPromptEvaluatorConfig(user_prompt="{{ query.query }} {{ document.text }}"),
            force=True,
        ),
        lambda llm: get_rubric_generator(llm, config=RubricGeneratorConfig(), n_criteria=3),
        lambda _: get_agent_ranker("elo", config=EloAgentRankerConfig(), seed=1),
        lambda _: get_llm_provider("openai", config=OpenAIConfiguration(api_key="key"), model="large"),
    ],
)
def test_options_next_to_a_config_raise(llm_provider_mock, create):
    with pytest.raises(ValueError, match="config"):
        create(llm_provider_mock)


@pytest.mark.parametrize("option", [{"factors": "accuracy"}, {"n_games_per_query": 3}])
@pytest.mark.parametrize("name", ["rubric_pointwise", "custom_prompt", "jev", "jev_rubric_pointwise"])
def test_an_evaluator_of_one_answer_rejects_pairwise_options(llm_provider_mock, name, option):
    with pytest.raises(TypeError, match=next(iter(option))):
        get_answer_evaluator(name, llm_provider_mock, **option)
