import asyncio
import json

import pytest

from ragelo import AgentAnswer, Criterion, Document, Query, get_answer_evaluator, get_retrieval_evaluator
from ragelo.evaluators.answer_evaluators.builtin_criteria import evaluate_evidence_recall
from ragelo.types.answer_formats import (
    CitationQualitySchema,
    EvidenceRecallSchema,
    NumberedSnippetEvaluation,
    RetrievalEvaluationAnswer,
)
from ragelo.types.configurations.retrieval_evaluator_configs import FewShotExample
from ragelo.types.formats import LLMInputPrompt, LLMResponseType
from ragelo.types.results import RetrievalEvaluatorResult


@pytest.fixture
def query():
    query = Query(qid="q", query="What is the capital of Brazil?")
    query.add_retrieved_doc(Document(qid="q", did="d", text="Brasília is the capital."))
    for agent in ("a", "b"):
        query.add_agent_answer(AgentAnswer(qid="q", agent=agent, text=f"answer of {agent}"))
    return query


@pytest.fixture
def conversations():
    query = Query(qid="q", query="What is the capital of Brazil?")
    for agent in ("a", "b"):
        messages = [("user", "Hello"), ("assistant", f"answer of {agent}")]
        query.add_agent_answer(AgentAnswer(qid="q", agent=agent, conversation=messages))
    return query


def add_evaluation(query, name="reasoner", reasoning="It names the capital."):
    answer = RetrievalEvaluationAnswer(reasoning=reasoning, score=2)
    result = RetrievalEvaluatorResult(qid="q", did="d", evaluator_name=name, answer=answer)
    query.add_evaluation(query.retrieved_docs["d"], result)


def get_prompts(evaluator, query):
    return evaluator._build_prompts(query, evaluator._prepare_evaluables(query)[0])


@pytest.mark.parametrize("name", ["pairwise", "domain_expert", "chat_pairwise"])
@pytest.mark.parametrize("with_score", [True, False])
@pytest.mark.parametrize("with_reasoning", [True, False])
def test_the_judge_sees_the_chosen_parts_of_an_evaluation(
    llm_provider_mock, query, conversations, name, with_score, with_reasoning
):
    if name == "chat_pairwise":
        query.answers = conversations.answers
    add_evaluation(query)
    options = {"include_relevance_score": with_score, "include_relevance_reasoning": with_reasoning}
    if name == "domain_expert":
        options["expert_in"] = "Geography"

    prompt = get_prompts(get_answer_evaluator(name, llm_provider_mock, **options), query)[0]

    documents = prompt.user_message.partition("[Reference Documents]")[2].partition("[The Start")[0]
    parts = ["2"] * with_score + ["It names the capital."] * with_reasoning
    assert documents.split() == (["[d]", *" - ".join(parts).split()] if parts else [])
    assert ("scale of 0 to 2" in prompt.system_prompt) is with_score


def test_the_judge_sees_one_evaluation_of_a_document(llm_provider_mock, query, caplog):
    add_evaluation(query, "first", "one")
    add_evaluation(query, "second", "two")

    [prompt, _] = get_prompts(get_answer_evaluator("pairwise", llm_provider_mock, name="not chosen"), query)
    assert "one" in prompt.user_message and "Choose another one with `retrieval_evaluator_name`" in caplog.text

    evaluator = get_answer_evaluator("pairwise", llm_provider_mock, retrieval_evaluator_name="second")
    [prompt, _] = get_prompts(evaluator, query)
    assert "two" in prompt.user_message and "one" not in prompt.user_message

    get_prompts(get_answer_evaluator("pairwise", llm_provider_mock, retrieval_evaluator_name="third"), query)
    assert "no evaluations from third. They have evaluations from first, second" in caplog.text


def test_documents_without_evaluations_are_reported(llm_provider_mock, query, caplog):
    evaluator = get_answer_evaluator("pairwise", llm_provider_mock, name="without_evaluations")
    get_prompts(evaluator, query)
    assert "does not show the documents" in caplog.text

    caplog.clear()
    add_evaluation(query)
    get_prompts(evaluator, query)
    assert "does not show the documents" not in caplog.text


@pytest.mark.parametrize("name", ["custom_pairwise", "custom_prompt"])
def test_a_custom_prompt_shows_a_conversation(llm_provider_mock, conversations, name):
    answer = "{{ game.agent_a_answer.text }} {{ game.agent_b_answer.text }}" if "pair" in name else "{{ answer.text }}"
    prompt = "{{ query.query }} " + answer
    with pytest.raises(ValueError, match="The answer of a is a conversation.*rendered_text"):
        get_prompts(get_answer_evaluator(name, llm_provider_mock, user_prompt=prompt), conversations)

    prompt = prompt.replace(".text", ".rendered_text")
    evaluator = get_answer_evaluator(name, llm_provider_mock, user_prompt=prompt)
    assert "assistant: answer of a" in get_prompts(evaluator, conversations)[0].user_message


def answer_every_schema(prompt, schema):
    texts = ("reasoning", "agent_a_assessment", "agent_b_assessment", "winner_reasoning")
    evidence = {"missing_evidence_doc_ids": [], "missing_evidence_snippets": []}
    criterion = {**dict.fromkeys(texts, "text"), **evidence, "fulfillment": True, "winner": "A"}
    values = {
        field: [] if field in {"evaluations", "claims", "citations"} else criterion for field in schema.model_fields
    }
    return LLMResponseType(raw_answer="", parsed_answer=schema.model_validate(values))


@pytest.mark.parametrize("name", ["rubric_pointwise", "rubric_pairwise"])
def test_the_built_in_criteria_follow_the_documents(llm_provider_mock, query, name):
    query.retrieved_docs = {}
    query.rubric = [Criterion(criterion_name="one", short_question="?")]
    llm_provider_mock.async_call_mocker.side_effect = answer_every_schema
    options = {"rich_pairwise_output": False} if name == "rubric_pairwise" else {}
    evaluator = get_answer_evaluator(name, llm_provider_mock, evidence_recall=True, citation_quality=True, **options)

    def evaluate():
        calls = llm_provider_mock.async_call_mocker.call_count
        assert evaluator.evaluate_all_evaluables(query) == []
        evaluable = query.answers["a"] if name == "rubric_pointwise" else query.get_pairwise_game("a", "b")
        criteria = [item.criterion.criterion_name for item in evaluable.evaluations[name].answer.criteria]
        return criteria, llm_provider_mock.async_call_mocker.call_count > calls

    assert evaluate() == (["one", "citation_quality"], True)
    assert evaluate() == (["one", "citation_quality"], False)
    query.add_retrieved_doc(Document(qid="q", did="d", text="text"))
    assert evaluate() == (["one", "evidence_recall", "citation_quality"], True)
    assert evaluate() == (["one", "evidence_recall", "citation_quality"], False)


@pytest.mark.parametrize("name", ["rubric_pointwise", "rubric_pairwise"])
def test_the_citation_judge_sees_the_documents(llm_provider_mock, query, name):
    query.retrieved_docs = {}
    query.rubric = [Criterion(criterion_name="one", short_question="?")]
    query.add_retrieved_doc(Document(qid="q", did="d7", text="blue " * 100))
    llm_provider_mock.async_call_mocker.side_effect = answer_every_schema

    def get_citation_prompts(**options):
        llm_provider_mock.async_call_mocker.reset_mock()
        if name == "rubric_pairwise":
            options["rich_pairwise_output"] = False
        evaluator = get_answer_evaluator(name, llm_provider_mock, citation_quality=True, **options)
        assert evaluator.evaluate_all_evaluables(query) == []
        calls = [call.args for call in llm_provider_mock.async_call_mocker.call_args_list]
        return [prompt.user_message for prompt, schema in calls if schema is CitationQualitySchema]

    prompts = get_citation_prompts()
    assert len(prompts) == 2
    assert all("[Document 1] | d7\n| " + "blue " * 100 in prompt for prompt in prompts)
    assert get_citation_prompts() == []

    prompts = get_citation_prompts(max_context_chars=50)
    assert len(prompts) == 2 and all("characters cut here" in prompt for prompt in prompts)

    for did, agent, score in (("first", "a", 0.9), ("second", "a", 0.8), ("other", "b", 0.7)):
        query.add_retrieved_doc(Document(qid="q", did=did, text=did), agent=agent, score=score)
    first_prompt, last_prompt = get_citation_prompts()
    assert "[Document 1] | first" in first_prompt and "[Document 2] | second" in first_prompt
    assert "[Document 1] | other" in last_prompt and "[Document 3] | first" in last_prompt
    assert get_citation_prompts() == []

    query.add_retrieved_doc(Document(qid="q", did="d7", text="red"), force=True)
    prompts = get_citation_prompts()
    assert len(prompts) == 2 and all("| red" in prompt for prompt in prompts)


@pytest.mark.parametrize("name", ["rubric_pointwise", "rubric_pairwise"])
def test_evidence_recall_checks_the_text_of_the_documents(llm_provider_mock, conversations, name):
    conversations.add_retrieved_doc(Document(qid="q", did="d", text="Brasília is the capital."))
    conversations.rubric = [
        Criterion(criterion_name="one", short_question="?", evidence=["d", "[d]"]),
        Criterion(criterion_name="two", short_question="?", evidence=["It was founded in 1960.", "d"]),
    ]

    llm_provider_mock.async_call_mocker.side_effect = answer_every_schema
    options = {"rich_pairwise_output": False} if name == "rubric_pairwise" else {}
    evaluator = get_answer_evaluator(name, llm_provider_mock, evidence_recall=True, **options)
    evaluator.evaluate_all_evaluables(conversations)

    prompts = [call.args[0].user_message for call in llm_provider_mock.async_call_mocker.call_args_list]
    recall_prompts = [prompt for prompt in prompts if "[Evidence Snippets to Check]" in prompt]
    assert len(recall_prompts) == 2
    for prompt, agent in zip(recall_prompts, ("a", "b")):
        assert "1. Brasília is the capital." in prompt and "2. It was founded in 1960." in prompt
        assert prompt.endswith(f"answer of {agent}")


@pytest.mark.parametrize("numbers", [[1], [1, 1], [1, 3]])
def test_evidence_that_the_judge_skips_is_missing(llm_provider_mock, caplog, numbers):
    evaluations = [NumberedSnippetEvaluation(number=number, reasoning="r", present=True) for number in numbers]
    checked = EvidenceRecallSchema(evaluations=evaluations)
    llm_provider_mock.async_call_mocker.side_effect = [LLMResponseType(raw_answer="", parsed_answer=checked)]

    result = asyncio.run(evaluate_evidence_recall(llm_provider_mock, "answer", ["one", "two"]))

    assert (result.snippets_found, result.total_snippets, result.recall) == (1, 2, 0.5)
    assert [evaluation.snippet for evaluation in result.snippet_evaluations] == ["one"]
    assert "1 of 2 evidence snippets" in caplog.text


def test_the_examples_of_few_shot_match_its_answer_format(llm_provider_mock, query):
    example = FewShotExample(query="Q", passage="P", relevance=1, reasoning='It says "Paris".')
    evaluator = get_retrieval_evaluator("few_shot", llm_provider_mock, few_shots=[example], system_prompt="System")

    [prompt] = evaluator._build_prompts(query, query.retrieved_docs["d"])

    answer = json.loads(prompt.messages[1]["content"])
    assert answer == {"reasoning": 'It says "Paris".', "score": 1}
    assert answer.keys() <= RetrievalEvaluationAnswer.model_fields.keys()


def test_every_part_of_a_prompt_is_sent_as_a_message():
    messages = [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"}]
    system = {"role": "system", "content": "s"}
    assert LLMInputPrompt(system_prompt="s", messages=messages).to_messages() == [system, *messages]
    assert LLMInputPrompt(system_prompt="s", user_message="u").to_messages() == [
        system,
        {"role": "user", "content": "u"},
    ]


def test_the_documents_of_one_game_are_its_evidence(llm_provider_mock):
    llm_provider_mock.async_call_mocker.side_effect = answer_every_schema
    query = Query(qid="q", query="?", rubric=[Criterion(criterion_name="one", short_question="?")])
    options = {"include_evidence_in_evaluation": True, "rich_pairwise_output": False}
    evaluator = get_answer_evaluator("rubric_pairwise", llm_provider_mock, **options)

    evaluator.evaluate(query, answer_a="a", answer_b="b", retrieved_documents=["blue"])
    assert "blue" in llm_provider_mock.async_call_mocker.call_args.args[0].system_prompt


def test_the_metadata_of_one_evaluation_does_not_change_the_objects(llm_provider_mock):
    llm_provider_mock.async_call_mocker.side_effect = answer_every_schema
    query = Query(qid="q", query="?", rubric=[Criterion(criterion_name="one", short_question="?")])
    document = Document(qid="q", did="d", text="blue", metadata={"old": 1})
    answer = AgentAnswer(qid="q", agent="a", text="text", metadata={"old": 1})
    evaluator = get_answer_evaluator("rubric_pointwise", llm_provider_mock, include_raw_documents=True)

    new = {"new": 2}
    evaluator.evaluate(query, answer, [document], document_metadata=[new], answer_metadata=new)
    assert document.metadata == answer.metadata == {"old": 1}


@pytest.mark.parametrize("option", ["citation_quality", "evidence_recall"])
def test_the_documents_of_one_evaluation_reach_the_built_in_criteria(llm_provider_mock, option):
    llm_provider_mock.async_call_mocker.side_effect = answer_every_schema
    query = Query(qid="q", query="?", rubric=[Criterion(criterion_name="one", short_question="?")])
    evaluator = get_answer_evaluator("rubric_pointwise", llm_provider_mock, **{option: True})

    evaluator.evaluate(query, "answer", retrieved_documents=["blue"])

    prompts = [call.args[0].user_message for call in llm_provider_mock.async_call_mocker.call_args_list]
    assert "blue" in prompts[-1]
