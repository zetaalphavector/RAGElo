import itertools
import json

import pytest

from ragelo import Criterion, Document, Experiment, RetrievedDocument, get_retrieval_evaluator
from ragelo.measures import UNADDRESSED_DOC_PREFIX, paired_permutation_pvalue
from ragelo.types.answer_formats import (
    CriterionEvaluationPointwise,
    EvaluationAnswer,
    RetrievalEvaluationAnswer,
    RubricCoverageAnswerFormat,
)
from ragelo.types.formats import LLMResponseType
from ragelo.types.results import RetrievalEvaluatorResult


@pytest.fixture
def experiment():
    experiment = Experiment("metrics", save_on_disk=False)
    for qid in ("q0", "q1"):
        experiment.add_query(f"Question {qid}?", query_id=qid)
    return experiment


def add_score(experiment, qid, did, score, name="reasoner"):
    result = RetrievalEvaluatorResult(
        qid=qid, did=did, evaluator_name=name, answer=RetrievalEvaluationAnswer(reasoning="r", score=score)
    )
    experiment.add_evaluation((experiment[qid], experiment[qid].retrieved_docs[did]), result)


@pytest.mark.parametrize("deltas", [[0.1] * 9 + [-0.1] * 2, [0.1, 0.2, 0.3, -0.3, 0.1, 0.4], [0.7, -0.1, 0.2, 0.3]])
def test_the_p_value_counts_equal_sums(deltas):
    tenths = [round(delta * 10) for delta in deltas]
    signs = itertools.product((1, -1), repeat=len(tenths))
    sums = [abs(sum(sign * value for sign, value in zip(row, tenths))) for row in signs]
    exact = sum(value >= abs(sum(tenths)) for value in sums) / len(sums)

    assert paired_permutation_pvalue(deltas) == pytest.approx(exact, abs=0.02)


def test_the_order_of_a_csv_file_is_the_ranking(experiment, tmp_path):
    path = tmp_path / "documents.csv"
    path.write_text(
        "qid,did,document,agent\nq0,z,best,bm25\nq0,m,middle,bm25\nq0,m,middle,knn\nq0,a,worst,bm25\nq0,z,best,knn\n"
    )
    experiment.add_documents_from_csv(str(path), agent_col="agent")

    assert experiment.get_runs() == {
        "bm25": {"q0": {"z": 1, "m": 1 / 2, "a": 1 / 3}},
        "knn": {"q0": {"m": 1, "z": 1 / 2}},
    }


def test_both_methods_leave_out_queries_without_evaluations(experiment):
    pytest.importorskip("ir_measures")
    for qid in ("q0", "q1"):
        for agent in ("a", "b"):
            experiment.add_retrieved_doc("text", qid, "d", agent=agent)
    add_score(experiment, "q0", "d", 2)
    metrics = ["Precision@1", "nDCG@10", "Judged@10", "RR", "NumRet"]

    results = experiment.evaluate_retrieval(metrics)
    comparison = experiment.compare_retrieval("a", "b", metrics)

    assert list(results["a"]) == list(comparison.metrics) == metrics
    assert results["a"] == {name: metric.mean_a for name, metric in comparison.metrics.items()}
    assert results["a"]["Precision@1"] == 1


def test_coverage_metrics_leave_out_queries_without_evaluations(experiment):
    pytest.importorskip("pyndeval")
    for query in experiment:
        query.rubric = [Criterion(criterion_name=name, short_question="?") for name in ("one", "two")]
        experiment.add_retrieved_doc("text", query.qid, "d", agent="a")
    answer = RubricCoverageAnswerFormat(reasoning="r", criteria_addressed=["one"], score=1)
    result = RetrievalEvaluatorResult(qid="q0", did="d", evaluator_name="rubric_coverage", answer=answer)
    experiment.add_evaluation((experiment["q0"], experiment["q0"].retrieved_docs["d"]), result)

    assert experiment.evaluate_retrieval(["StRecall@10"]) == {"a": {"StRecall@10": 0.5}}


def test_several_evaluators_need_a_choice(experiment):
    pytest.importorskip("ir_measures")
    for name, score in (("strict", 0), ("lenient", 2)):
        experiment.add_retrieved_doc("text", "q0", "d", agent="a")
        add_score(experiment, "q0", "d", score, name)

    for calculate in (
        experiment.get_qrels,
        experiment["q0"].get_qrels,
        lambda: experiment.evaluate_retrieval(["P@1"]),
    ):
        with pytest.raises(ValueError, match="lenient, strict.*retrieval_evaluator_name"):
            calculate()
    assert experiment.evaluate_retrieval(["P@1"], retrieval_evaluator_name="lenient") == {"a": {"P@1": 1}}


class ListRetriever:
    def __init__(self, *documents):
        self.documents = [RetrievedDocument(did=did, text=text, score=score) for did, text, score in documents]

    async def retrieve(self, query, top_k):
        return self.documents


def test_the_order_of_a_retriever_is_the_ranking(experiment, caplog):
    distances = ListRetriever(("near", "n", 0.1), ("middle", "m", 0.5), ("far", "f", 0.9))

    experiment.run_retrievers({"distances": distances}, top_k=2)

    assert experiment.get_runs()["distances"]["q0"] == {"near": 1, "middle": 1 / 2}
    assert caplog.text.count("do not go from high to low") == 1


def test_a_conflict_adds_no_documents_of_a_retriever(experiment):
    experiment.add_retrieved_doc("Paris", "q0", "2", agent="a")

    retrievers = {"b": ListRetriever(("1", "x", 2), ("2", "Lyon", 1)), "c": ListRetriever(("3", "y", 1))}
    with pytest.raises(RuntimeError, match="1 of 4 .*document 2"):
        experiment.run_retrievers(retrievers, top_k=5)

    assert experiment["q0"].retrieval_systems == {"a", "c"}


def test_a_run_file_decides_the_query_of_a_document(experiment, tmp_path):
    path = tmp_path / "run.txt"
    path.write_text("q0 Q0 d 1 9 a\nq0 Q0 e 2 8 a\nq0 Q0 e 1 7 b\nq1 Q0 d 1 6 a\nq1 Q0 gone 2 5 a\nq9 Q0 d 1 5 a\n")
    corpus = {did: Document(qid="corpus", did=did, text=did, metadata={"url": did}) for did in ("d", "e")}

    experiment.add_retrieved_docs_from_runfile(str(path), corpus, top_k=1)

    assert experiment.get_runs() == {"a": {"q0": {"d": 9}, "q1": {"d": 6}}, "b": {"q0": {"e": 7}}}
    assert json.dumps(experiment["q1"].retrieved_docs["d"].metadata) == '{"url": "d"}'


def test_equal_scores_keep_the_order_of_the_retriever(experiment):
    first, second = ("x", "x", 1.0), ("y", "y", 1.0)
    experiment.run_retrievers({"one": ListRetriever(first, second), "two": ListRetriever(second, first)}, top_k=2)

    runs = experiment.get_runs()

    assert runs["one"]["q0"]["x"] > runs["one"]["q0"]["y"] == pytest.approx(1)
    assert runs["two"]["q0"]["y"] > runs["two"]["q0"]["x"] == pytest.approx(1)


def test_two_texts_with_the_same_id_are_refused(experiment):
    with pytest.raises(RuntimeError, match="document chunk"):
        experiment.run_retrievers({"a": ListRetriever(("chunk", "one", 2), ("chunk", "two", 1))}, top_k=5)


@pytest.mark.parametrize("name", ["documents.csv", "run.txt"])
def test_a_changed_ranking_in_a_file_is_reported_or_replaced(experiment, tmp_path, caplog, name):
    path = tmp_path / name

    def load(ranking, **options):
        caplog.clear()
        if name == "run.txt":
            path.write_text("".join(f"q0 Q0 {did} 0 {-i} a\n\n" for i, did in enumerate(ranking)))
            experiment.add_retrieved_docs_from_runfile(str(path), {did: did for did in ranking}, **options)
        else:
            path.write_text("qid,did,document,agent\n" + "".join(f"q0,{did},{did},a\n" for did in ranking))
            experiment.add_documents_from_csv(str(path), agent_col="agent", **options)
        run = experiment.get_runs()["a"]["q0"]
        return "".join(sorted(run, key=run.get, reverse=True)), "different from the saved ones" in caplog.text

    assert load("abc") == ("abc", False)
    assert load("abc") == ("abc", False)
    assert load("cab") == ("abc", True)
    assert load("cb", force=True) == ("cb", False)
    assert load("cbd") == ("cbd", False)
    assert load("cb") == ("cbd", True)
    assert load("ef") == ("cbd", True)
    assert set(experiment["q0"].retrieved_docs) == set("abcd")


def test_the_metrics_do_not_depend_on_the_query_ids_and_are_means(experiment):
    experiment.add_retrieved_doc("Paris", "q0", "d", agent="a")
    experiment.add_retrieved_doc("Lyon", "q1", "d", agent="a")
    for query in experiment:
        answer = RetrievalEvaluationAnswer(reasoning="", score=1)
        result = RetrievalEvaluatorResult(qid=query.qid, did="d", evaluator_name="r", answer=answer)
        experiment.add_evaluation((query, query.retrieved_docs["d"]), result)

    experiment.add_retrieved_doc("Paris", "q0", "my file.pdf", agent="a")
    metrics = experiment.evaluate_retrieval(["NumRet", "ERR@3"])["a"]

    assert metrics["NumRet"] == 1.5
    assert metrics["ERR@3"] > 0


def test_a_changed_score_of_a_document_is_reported_or_replaced(experiment, caplog):
    for score in (0.5, 0.5, None):
        experiment.add_retrieved_doc("Paris", "q0", "d", agent="a", score=score)
    assert not caplog.records

    experiment.add_retrieved_doc("Paris", "q0", "d", agent="a", score=0.9)
    assert "already has the score 0.5" in caplog.text
    experiment.add_retrieved_doc("Paris", "q0", "d", agent="a", score=0.9, force=True)
    assert experiment.get_runs() == {"a": {"q0": {"d": 0.9}}}


def test_the_coverage_only_counts_the_current_rubric(experiment, caplog):
    old, new = ([Criterion(criterion_name=name, short_question="?")] for name in ("old", "new"))
    query = experiment["q0"]
    for did, rubric in (("d", old), ("e", new)):
        query.add_retrieved_doc(Document(qid="q0", did=did, text="t"), agent="a")
        criteria = [CriterionEvaluationPointwise(criterion=rubric[0], reasoning="", fulfillment=True)]
        answer = RubricCoverageAnswerFormat(
            reasoning="", criteria=criteria, criteria_addressed=[rubric[0].criterion_name], score=1
        )
        result = RetrievalEvaluatorResult(qid="q0", did=did, evaluator_name="rubric_coverage", answer=answer)
        query.add_evaluation(query.retrieved_docs[did], result)
    query.rubric = new

    assert [(row.doc_id, row.iteration) for row in experiment.get_rubric_qrels()] == [("e", "new")]
    assert "1 of 2 documents do not have a current score" in caplog.text
    assert experiment.get_qrels()["q0"] == {"e": 1}

    query.rubric = [Criterion(criterion_name="newest", short_question="?")]
    for metric in ("StRecall@5", "P@1"):
        caplog.clear()
        with pytest.raises(ValueError, match="Run rubric_coverage again"):
            experiment.evaluate_retrieval([metric])
        assert "Query q0: 2 of 2 documents" in caplog.text


def test_only_the_chosen_evaluator_is_outdated(experiment, caplog):
    old, new = ([Criterion(criterion_name=name, short_question="?")] for name in ("old", "new"))
    query = experiment["q0"]
    query.add_retrieved_docs([Document(qid="q0", did=did, text="t") for did in "de"], agent="a")
    criteria = [CriterionEvaluationPointwise(criterion=old[0], reasoning="", fulfillment=True)]
    answers = {
        "coverage": RubricCoverageAnswerFormat(reasoning="", criteria=criteria, criteria_addressed=["old"], score=1),
        "reasoner": RetrievalEvaluationAnswer(reasoning="", score=1),
    }
    for name, answer in answers.items():
        result = RetrievalEvaluatorResult(qid="q0", did="d", evaluator_name=name, answer=answer)
        query.add_evaluation(query.retrieved_docs["d"], result)
    query.rubric = new

    with pytest.raises(ValueError, match="Several evaluators .* coverage, reasoner"):
        experiment.evaluate_retrieval(["P@1"])
    experiment.evaluate_retrieval(["P@1"], retrieval_evaluator_name="reasoner")
    assert "1 of 2 documents" in caplog.text and "rubric" not in caplog.text


def test_a_forced_ranking_replaces_the_texts(experiment, caplog):
    query = experiment["q0"]
    query.add_ranking("a", [Document(qid="q0", did="d", text="old")])
    new = Document(qid="q0", did="d", text="new")

    assert query.add_ranking("a", [new])
    assert query.retrieved_docs["d"].text == "old" and "different text" in caplog.text
    assert query.add_ranking("a", [new], force=True)
    assert query.retrieved_docs["d"].text == "new"


def test_a_document_is_never_a_missed_criterion(experiment):
    query = experiment["q0"]
    query.rubric = [Criterion(criterion_name="fact", short_question="?")]
    did = f"{UNADDRESSED_DOC_PREFIX}fact"
    query.add_retrieved_doc(Document(qid="q0", did=did, text="t"), agent="a")
    criteria = [CriterionEvaluationPointwise(criterion=query.rubric[0], reasoning="", fulfillment=False)]
    answer = RubricCoverageAnswerFormat(reasoning="", criteria=criteria, criteria_addressed=[], score=0)
    result = RetrievalEvaluatorResult(qid="q0", did=did, evaluator_name="rubric_coverage", answer=answer)
    query.add_evaluation(query.retrieved_docs[did], result)

    assert experiment.evaluate_retrieval(["StRecall@1"])["a"] == {"StRecall@1": 0}


def test_a_custom_answer_can_have_subtopics(experiment):
    class Facts(EvaluationAnswer):
        criteria: list[str]

        def subtopics(self):
            return self.criteria

    experiment["q0"].rubric = [Criterion(criterion_name="fact", short_question="?")]
    experiment.add_retrieved_doc("Paris", "q0", "d", agent="a")
    result = RetrievalEvaluatorResult(qid="q0", did="d", evaluator_name="facts", answer=Facts(criteria=["fact"]))
    experiment.add_evaluation((experiment["q0"], experiment["q0"].retrieved_docs["d"]), result)

    assert [(row.doc_id, row.iteration) for row in experiment.get_rubric_qrels()] == [("d", "fact")]


def test_more_documents_stay_behind_the_saved_ones(experiment, tmp_path):
    path = tmp_path / "run.txt"
    texts = dict.fromkeys("abcd", "text")
    for scores in ({"a": 0.8, "b": 0.7}, {"a": 0.95, "b": 0.9, "c": 0.85, "d": 0.6}):
        path.write_text("".join(f"q0 Q0 {did} 0 {score} a\n" for did, score in scores.items()))
        experiment.add_retrieved_docs_from_runfile(str(path), {did: f"{texts[did]} {did}" for did in scores})

    run = experiment.get_runs()["a"]["q0"]
    assert sorted(run, key=run.get, reverse=True) == ["a", "b", "c", "d"]
    assert (run["a"], run["b"], run["d"]) == (0.8, 0.7, 0.6)


def test_a_retriever_without_results_is_reported(experiment, caplog):
    experiment.run_retrievers({"empty": ListRetriever(), "full": ListRetriever(("x", "x", 1))}, top_k=1)
    assert "do not include empty," in caplog.text


def test_a_new_order_without_scores_is_reported(experiment, caplog):
    first, second, third = (Document(qid="q0", did=did, text=did) for did in "abc")
    query = experiment["q0"]
    for documents in ([first], [first, second], [third]):
        query.add_retrieved_docs(documents, agent="a")
    assert not caplog.records

    with pytest.raises(ValueError, match="2 documents but 1 scores"):
        query.add_ranking("b", [first, second], [1.0])

    query.add_retrieved_docs([second, first], agent="a")
    assert "already has another ranking from agent a" in caplog.text


def test_a_new_ranking_of_the_same_documents_keeps_their_evaluations(experiment):
    query = experiment["q0"]
    query.add_ranking("a", [Document(qid="q0", did=did, text=did) for did in "bc"], [0.9, 0.8])
    query.add_ranking("other", list(query.retrieved_docs.values()))
    for did, document in query.retrieved_docs.items():
        answer = RetrievalEvaluationAnswer(reasoning="", score=1)
        query.add_evaluation(
            document, RetrievalEvaluatorResult(qid="q0", did=did, evaluator_name="reasoner", answer=answer)
        )
    stored = list(query.retrieved_docs.values())

    for documents in (stored, [document.model_copy(deep=True) for document in stored]):
        assert query.add_ranking("a", documents, [0.85, 0.95], force=True)
        assert query.get_runs()["a"]["q0"] == {"b": 0.85, "c": 0.95}
        assert query.get_runs()["other"]["q0"] == {"b": 1, "c": 0.5}
        assert query.add_ranking("a", documents, [0.95, 0.85], force=True)
        assert query.get_runs()["a"]["q0"] == {"b": 0.95, "c": 0.85}
        assert all(document.evaluations for document in query.retrieved_docs.values())


def test_a_rubric_edited_during_an_evaluation_does_not_change_the_result(experiment, llm_provider_mock):
    query = experiment["q0"]
    query.rubric = [Criterion(criterion_name="color", short_question="Is it red?")]
    query.add_retrieved_doc(Document(qid="q0", did="d", text="red"), agent="a")

    async def edit(prompt, schema):
        query.rubric[0].short_question = "Is it blue?"
        return LLMResponseType(raw_answer="", parsed_answer=schema(reasoning="", color=True))

    llm_provider_mock.async_call_mocker.side_effect = edit
    get_retrieval_evaluator("rubric_coverage", llm_provider_mock).evaluate_experiment(experiment)

    [criterion] = query.retrieved_docs["d"].evaluations["rubric_coverage"].answer.criteria
    assert criterion.criterion.short_question == "Is it red?"
    assert experiment.get_rubric_qrels() == []


def test_agents_that_need_the_same_file_are_refused(experiment, tmp_path):
    for agent in ("BM25", "bm25"):
        experiment.add_retrieved_doc("text", "q0", "d", agent=agent)

    with pytest.raises(ValueError, match="BM25 and bm25 have the same file name"):
        experiment.get_runs(output_path=tmp_path / "all")
    with pytest.raises(ValueError, match="BM25 and bm25 have the same file name"):
        experiment.get_run_files(output_dir=tmp_path / "all")
    experiment.get_runs(["bm25"], output_path=tmp_path / "one")
    assert (tmp_path / "one" / "bm25.run").is_file()
