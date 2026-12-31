
<h1 align="center">
<img style="vertical-align:middle" src="https://raw.githubusercontent.com/zetaalphavector/RAGElo/master/docs/images/RAGElo_logo.png" height="200">
</h1>

<p  align="center" >
<i> Elo-based RAG Agent evaluator </i>
</p>


**RAGElo**[^1] is a streamlined toolkit for evaluating Retrieval Augmented Generation (RAG)-powered Large Language Models (LLMs) question answering agents using the Elo rating system.

While it has become easier to prototype and incorporate generative LLMs in production, evaluation is still the most challenging part of the solution. Comparing different outputs from multiple prompt and pipeline variations to a "gold standard" is not easy. Still, we can ask a powerful LLM to choose between pairs of answers and a set of questions.

This led us to develop a simple tool for tournament-style Elo ranking of LLM outputs. By comparing answers from different RAG pipelines and prompts over multiple questions, RAGElo computes a ranking of the different settings, providing a good overview of what works (and what doesn't).


## ⚙️ Installation
For using RAGElo as a Python library or as CLI, install it using pip:

```bash
pip install ragelo
```

When working from source we recommend an isolated environment (e.g., `uv venv && uv pip install -e '.[dev]'`). The project's Python lives at `.venv/bin/python`.

Environment variables and providers:
- OpenAI requires `OPENAI_API_KEY`. Set it in your shell or load it via dotenv before invoking the CLI.
- Ollama is supported for local models (`--llm-provider-name ollama`).
- The [Vercel AI Gateway](https://vercel.com/docs/ai-gateway) (`--llm-provider-name vercel`) requires `AI_GATEWAY_API_KEY` and takes `creator/model` ids, e.g. `ragelo run-all ... --model anthropic/claude-haiku-4-5`.
- [Jev](https://docs.typesafe.ai/introduction) requires `TYPESAFE_API_KEY` or `AI_GATEWAY_API_KEY`. See [Using Jev](#-using-jev).
- The **Instructor provider** enables multi-provider support (Anthropic, Mistral, Cohere, and more) via the [`instructor`](https://github.com/jxnl/instructor) library. Install the extra and the relevant SDK:
  ```bash
  pip install 'ragelo[instructor]' anthropic   # for Anthropic/Claude
  pip install 'ragelo[instructor]' mistralai   # for Mistral
  pip install 'ragelo[instructor]' cohere      # for Cohere
  ```
  Then set the matching API key environment variable (e.g. `ANTHROPIC_API_KEY`).

## 🚀 Library Quickstart

To get started with RAGElo as a library, you can follow these steps to create an evaluator and use it to evaluate a retrieved document and an agent's answer. `evaluate()` evaluates a single document or agent's answer and returns the result, without storing it. `evaluate_experiment()` evaluates a full experiment and stores the results in it. 

The following example uses the `RDNAM` retrieval evaluator. It is based on the paper of [Thomas et al. (2023)](https://arxiv.org/abs/2309.10621):

```python
from ragelo import get_retrieval_evaluator

evaluator = get_retrieval_evaluator("RDNAM", llm_provider="openai")
result = evaluator.evaluate(
    query="What is the capital of France?", document="Lyon is the second largest city in France."
)
print(result.answer)
# Output: answer_format='rdnam' reasoning='...' score=1.0 probabilities=None confidence=None intent_match=None trustworthiness=None
print(result.answer.score)
# Output: 1.0
print(result.answer.model_dump_json())
# Output: {"answer_format":"rdnam","reasoning":"...","score":1.0,"probabilities":null,"confidence":null,"intent_match":null,"trustworthiness":null}
```

Use the following to score a single answer with a custom prompt:

```python
from ragelo import get_answer_evaluator

evaluator = get_answer_evaluator(
    "custom_prompt",
    llm_provider="openai",
    user_prompt="Is the answer correct?\nQuestion: {{ query.query }}\nAnswer: {{ answer.text }}",
)
result = evaluator.evaluate(query="What is the capital of France?", answer="Paris is the capital of France.")
print(result.score)  # 0, 1 or 2
# Output: 2
print(result.reasoning)
```

In most cases `result.answer` contains a `BaseModel` from Pydantic with the parsed judge response. For more details, check the [answer_formats.py](https://github.com/zetaalphavector/RAGElo/blob/master/ragelo/types/answer_formats.py) file. 

To see the evaluators and their options:

```python
from ragelo import describe_evaluators

describe_evaluators()  # The names of all the evaluators
describe_evaluators("rubric_pointwise")  # The options of one evaluator
```

The command `ragelo describe-evaluators` prints the same tables.

### 🔄 Evaluating a single query incrementally

If your queries arrive one at a time, you can evaluate the documents and answers of one query without an experiment:

```python
from ragelo import AgentAnswer, Document, Query, get_retrieval_evaluator

query = Query(qid="q0", query="What is the capital of Brazil?")
query.add_retrieved_doc(Document(qid="q0", did="d0", text="Brasília is the capital of Brazil."))
query.add_agent_answer(AgentAnswer(qid="q0", agent="agent1", text="Brasília."))

retrieval_evaluator = get_retrieval_evaluator("reasoner", llm_provider="openai")
retrieval_evaluator.evaluate_all_evaluables(query)

# Each document now has an evaluation attached
for doc in query.retrieved_docs.values():
    print(doc.did, doc.evaluations)
```

A pairwise evaluator also creates the missing games between the answers of the query.

### 📜 Evaluating multiple documents or answers

RAGElo supports `Experiments` to keep track of which documents and answers were already evaluated and to compute overall scores for each Agent:

```python
from ragelo import Experiment, get_retrieval_evaluator, get_answer_evaluator, get_agent_ranker, get_llm_provider

experiment = Experiment(experiment_name="A_really_cool_RAGElo_experiment")
# Add two user queries. Alternatively, we can load them from a csv file with .add_queries_from_csv()
experiment.add_query("What is the capital of Brazil?", query_id="q0")
experiment.add_query("What is the capital of France?", query_id="q1")

# Add four documents retrieved for these queries. Alternatively, we can load them from a csv file with .add_documents_from_csv()
experiment.add_retrieved_doc("Brasília is the capital of Brazil", query_id="q0", doc_id="d0")
experiment.add_retrieved_doc("Rio de Janeiro used to be the capital of Brazil.", query_id="q0", doc_id="d1")
experiment.add_retrieved_doc("Paris is the capital of France.", query_id="q1", doc_id="d2")
experiment.add_retrieved_doc("Lyon is the second largest city in France.", query_id="q1", doc_id="d3")

# Add the answers generated by agents
experiment.add_agent_answer("Brasília is the capital of Brazil, according to [0].", agent="agent1", query_id="q0")
experiment.add_agent_answer(
    "According to [1], Rio de Janeiro used to be the capital of Brazil, until the 60s.", agent="agent2", query_id="q0"
)
experiment.add_agent_answer("Paris is the capital of France, according to [2].", agent="agent1", query_id="q1")
experiment.add_agent_answer(
    "According to [3], Lyon is the second largest city in France. Meanwhile, Paris is its capital [2].",
    agent="agent2",
    query_id="q1",
)

llm_provider = get_llm_provider("openai", model="gpt-6-luna")

# Or use the Instructor provider to run evaluations against Anthropic Claude (requires pip install 'ragelo[instructor]' anthropic):
# llm_provider = get_llm_provider("instructor", model="anthropic/claude-sonnet-4-20250514")

retrieval_evaluator = get_retrieval_evaluator("reasoner", llm_provider, rich_print=True)
answer_evaluator = get_answer_evaluator("pairwise", llm_provider, rich_print=True)

elo_ranker = get_agent_ranker("elo", show_results=True)

# Evaluate the retrieval results.
retrieval_evaluator.evaluate_experiment(experiment)

# With the retrieved documents evaluated, evaluate the quality of the answers. using the pairwise evaluator
answer_evaluator.evaluate_experiment(experiment)

# Run the ELO ranker to score the agents
elo_ranker.run(experiment)
# Output:
#   ------- Agents Elo Ratings -------
#   agent1         : 1030.5(±0.0)
#   agent2         : 969.5(±0.0)
#   ± shows how much the rating changes with the order of the games.
```

The experiment is saved to `ragelo_cache/<experiment_name>.json`, and its evaluations to `ragelo_cache/<experiment_name>_results.jsonl`.

The pairwise evaluators make two LLM calls for each game, one for each order of the answers. The judge may prefer the first answer, and the second call corrects for that.

If you run an evaluator again, RAGElo reuses the stored evaluations while the prompts, the model and the rubric stay the same. Use `force=True` to evaluate everything again. Evaluations from versions before 0.8.0 are always reused, unless you use `force=True`.

If an LLM call fails, the other evaluations continue. `evaluate_experiment` shows a warning and returns the failed results. They are also in the table of `get_results()`, with the error in the `exception` column. Run the evaluator again to retry only those:

```python
failures = answer_evaluator.evaluate_experiment(experiment)
for failure in failures:
    print(failure.qid, failure.exception)
```

The Elo ranker needs games that are already evaluated, and raises an error if there are none. RAGElo shows warnings, for example about skipped CSV rows. To see all log messages, call `ragelo.configure_logging("INFO")`.

To get the evaluations as a table, with one row for each evaluation:

```python
import pandas  # pip install pandas

experiment.get_results("results.csv")  # Writes a CSV file
df = pandas.DataFrame(experiment.get_results())  # Or use the rows directly
```

To load the queries, documents and answers from CSV files with [these columns](#-cli-quickstart):

```python
from ragelo import Experiment, get_answer_evaluator

csv_experiment = Experiment("my_csv_experiment")  # Opens the saved experiment if there is one
csv_experiment.add_queries_from_csv("tests/data/queries.csv")
csv_experiment.add_documents_from_csv("tests/data/documents.csv")
csv_experiment.add_agent_answers_from_csv("tests/data/answers.csv")

evaluator = get_answer_evaluator("pairwise", llm_provider="openai")
evaluator.evaluate_experiment(csv_experiment)
```

You can run this again after an error, or after you add rows to the files. RAGElo evaluates only what does not have an evaluation yet.

In async code, add `_async` to the name of the method. The arguments are the same:

```python
import asyncio

from ragelo import get_retrieval_evaluator


async def main():
    evaluator = get_retrieval_evaluator("reasoner", llm_provider="openai")
    result = await evaluator.evaluate_async(query="What is the capital of France?", document="Paris is the capital.")
    print(result.score)


asyncio.run(main())
```

### 📝 Rubric-based evaluators

A rubric is a list of criteria for evaluating an answer to one query. The rubric evaluators generate the criteria based on the retrieved documents, and use these criteria to evaluate each answer. Currently, we implement two rubric-based evaluators:

- **Pointwise** (`rubric_pointwise`) scores a single answer. The result has a score for each criterion and their average.
- **Pairwise** (`rubric_pairwise`) compares two answers on each criterion and chooses a winner.

```python
from ragelo import get_answer_evaluator

# Pointwise: evaluate each answer independently
pointwise = get_answer_evaluator(
    "rubric_pointwise",
    llm_provider="openai",
    expert_in="Machine Learning",
    n_criteria=5,  # number of criteria the LLM will generate
)
pointwise.evaluate_all_evaluables(query)

for agent, answer in query.answers.items():
    print(agent, answer.evaluations["rubric_pointwise"].answer)

# Pairwise: compare pairs of answers on the generated rubric, for every query of an `Experiment`
pairwise = get_answer_evaluator(
    "rubric_pairwise",
    llm_provider="openai",
    expert_in="Machine Learning",
    n_criteria=5,
)
pairwise.evaluate_experiment(experiment)
```

The rubric is stored in `query.rubric` and saved with the experiment. All the rubric evaluators share the same rubric, including the retrieval evaluator `rubric_coverage`. If the rubric is changed between runs, the next run evaluates the queries with the new rubric, reusing the other evaluations.

- **Missing rubrics:** `evaluate_experiment` and `evaluate_all_evaluables` generate the rubric, if missing, before the first evaluation. `evaluate()`, however, does not generate a rubric. The rubric can be set using `query.rubric`, by passing `rubrics=` to the evaluator, or using the [rubric generator](#generating-the-rubric-yourself).
- **Evidence:** the generator also asks the LLM for the evidence of each criterion. It is used for [evidence recall](#built-in-criteria-evidence-recall--citation-quality). Use `with_evidence=False` in the generator to leave it out.
- **Guidelines:** all the evaluators and the rubric generator accept `guidelines`, a text that is added to the system prompt. Use it to explain what matters to you, without a new prompt. It does not change the task, the scale or the output format.

#### Showing the context of an answer

By default, the judge sees the question, the answer, and the tool calls and files of the answer. It can also see the documents supplied with the question.

```python
from ragelo import AgentAnswer, Criterion, Document, Query, ToolCall, get_answer_evaluator

query = Query(
    qid="q0",
    query="Summarize this and save the revenue as a note.",
    rubric=[Criterion(criterion_name="note_is_correct", short_question="Does the note have the correct revenue?")],
)
query.add_retrieved_doc(Document(qid="q0", did="report.pdf", text="Revenue was 4.2 million euros."))
answer = AgentAnswer(
    qid="q0",
    agent="agent1",
    text="Revenue was 4.2 million euros. I saved a note.",
    tool_calls=[ToolCall(name="create_note", input={"title": "Revenue"}, result="Saved.")],
    files=[Document(qid="q0", did="Revenue", text="4.2 million euros")],
)

evaluator = get_answer_evaluator("rubric_pointwise", llm_provider="openai", include_raw_documents=True)
result = evaluator.evaluate(query, answer)
```

- **Documents:** set `include_raw_documents=True` to show the documents of the query. `document_filter` and `document_relevance_threshold` still apply. If two documents have the same id, only one is shown.
- **Tool calls and files:** the judge sees them when the answer has them. Use `None` if you did not record them. Use `[]` if there were none.
- **Other evaluators:** all the pairwise evaluators show the tool calls and the files too. With `custom_prompt`, add them to your prompt, for example with `{{ answer.tool_calls }}` and `{{ answer.files }}`. RAGElo logs a warning if an answer has them and the prompt does not use them.
- **Long text:** RAGElo cuts it and tells the judge. Documents, tool calls and files can each have 60,000 characters. Change this with `max_context_chars`. Headings are not counted.
- **Agent names:** RAGElo does not show them. If your own texts contain a name, the judge can see it. A conversation shows the sender of each message.
- **Jev:** its rubric evaluators show the context, but not the rules that explain it. `jev` does not show tool calls and files.

To change a stored answer, pass the changed answer to `experiment.add_agent_answer(..., force=True)`. The next run evaluates it again.

#### Generating the rubric yourself

Generate the rubrics in a separate step if you want to read and edit them before the evaluation:

```python
from ragelo import get_rubric_generator

generator = get_rubric_generator(
    llm_provider="openai",
    expert_in="Machine Learning",
    n_criteria=5,
    source="documents",  # the default, or "reference_answer"
)
generator.generate_experiment(experiment)  # writes query.rubric for every query without one

for criterion in experiment["q0"].rubric:
    print(criterion.criterion_name, criterion.short_question, criterion.weight)
```

The `source` tells the generator where the criteria come from:

- **`"documents"`:** the retrieved documents of the query. The rubric cannot contain facts that are missing from these documents.
- **`"reference_answer"`:** the text in `query.reference_answer`. The rubric does not depend on the documents retrieved by your agents.

You can also write `query.rubric` yourself, or pass `rubrics={qid: [Criterion(...)]}` to an evaluator.

#### Criteria weights

The LLM can give each criterion a positive **weight**. The score of an answer is the weighted average of its criteria. Only the proportions matter: the weights 1 and 2 give the same score as 10 and 20. A criterion without a weight counts as 1.

#### Graduated scoring

By default, the pointwise rubric evaluator scores each criterion in the rubric as True (The answer meets the criterion) or False (the answer does not meet the criterion). With `graduated_scoring=True`, each criterion gets a score from 0 to `max_score` instead:

```python
pointwise = get_answer_evaluator(
    "rubric_pointwise",
    llm_provider="openai",
    graduated_scoring=True,  # enable graduated scoring
    max_score=5,  # scores from 0 to 5 (default)
)
```

RAGElo divides each score by `max_score` before calculating the weighted average. The retrieval evaluator `rubric_coverage` has the same options, with a default `max_score` of 2.

#### Built-in criteria: evidence recall & citation quality

RAGElo has two built-in criteria that you can add to any rubric. Both also work with `rubric_pairwise`, which scores each answer separately and compares the two scores.

**Evidence recall** measures how many of the expected pieces of evidence are in the answer:

```python
pointwise = get_answer_evaluator(
    "rubric_pointwise",
    llm_provider="openai",
    evidence_recall=True,
    evidence_recall_weight=1.5,  # relative importance (default 1.0)
    evidence_snippets={  # optional per-query snippets
        "q0": ["Brasília is the capital", "since 1960"],
    },
)
```

The evidence comes from the first of these that exists:

1. The option `evidence_snippets`.
2. The `evidence` of the criteria in `query.rubric`. It can be a text or the id of a document. An id is replaced with the text of the document.
3. The text of the retrieved documents.

**Citation quality** measures how well the answer supports its claims with citations:

```python
pointwise = get_answer_evaluator(
    "rubric_pointwise",
    llm_provider="openai",
    citation_quality=True,
    citation_quality_weight=2.0,  # relative importance (default 1.0)
)
```

The LLM finds the claims and the citations in the answer. RAGElo then calculates two ratios: the claims that have a citation, and the citations that have an excerpt. The score is the average of the two. The judge sees the text of all the retrieved documents, so an excerpt only counts if the cited document contains it. `max_context_chars` limits how much text the judge sees.

### 💬 Evaluating multi-turn conversations

The evaluators `pairwise`, `domain_expert`, `custom_pairwise` and `rubric_pairwise` can also compare conversations. Pass a list of `ChatMessage` objects as the `conversation` of an answer:

```python
from ragelo import AgentAnswer, ChatMessage, Query, get_answer_evaluator

query = Query(qid="q0", query="What is the capital of Brazil?")

answer_a = AgentAnswer(
    qid="q0",
    agent="agent1",
    conversation=[
        ChatMessage(sender="User", content="What is the capital of Brazil?"),
        ChatMessage(sender="Assistant", content="Do you mean the current or the historical capital?"),
        ChatMessage(sender="User", content="Current capital."),
        ChatMessage(sender="Assistant", content="Brasília has been the capital since 1960."),
    ],
)

answer_b = AgentAnswer(
    qid="q0",
    agent="agent2",
    conversation=[
        ChatMessage(sender="User", content="What is the capital of Brazil?"),
        ChatMessage(sender="Assistant", content="Rio de Janeiro is a major city in Brazil."),
    ],
)

evaluator = get_answer_evaluator("pairwise", llm_provider="openai")
result = evaluator.evaluate(query, answer_a=answer_a, answer_b=answer_b)
print(result.winning_agent)  # The name of the agent, or None for a tie
```


An `AgentAnswer` has either a `text` or a `conversation`, not both. One agent can have a text and the other a conversation. The prompt changes with the type of the answers. In your own prompt, use `rendered_text` instead of `text`. It works for both.

The prompt of `chat_pairwise` is written only for conversations. Use it if both agents always have one:

```python
evaluator = get_answer_evaluator("chat_pairwise", llm_provider="openai")
```

### ⚖️ Comparing two retrieval systems end-to-end

To compare two retrieval systems, write a small class for each one with an async method `retrieve(query, top_k)`. The method returns a ranked list of `RetrievedDocument` objects. Then:

1. `run_retrievers` adds the documents of both systems to the experiment.
2. A retrieval evaluator evaluates the documents.
3. `compare_retrieval` shows the metrics of both systems and their difference. This needs `pip install 'ragelo[eval]'`.

```python
from ragelo import Experiment, RetrievedDocument, get_retrieval_evaluator


class SearchClient:  # Any class with this method works
    def __init__(self, endpoint: str):
        self.endpoint = endpoint

    async def retrieve(self, query, top_k):
        hits = await my_search_api(self.endpoint, query.query, top_k)
        return [RetrievedDocument(did=hit.id, text=hit.text, score=hit.score) for hit in hits]


experiment = Experiment(experiment_name="keyword_vs_hybrid")
experiment.add_query("What is the capital of Brazil?", query_id="q0")

experiment.run_retrievers(
    {"keyword": SearchClient("https://keyword.example"), "hybrid": SearchClient("https://hybrid.example")},
    top_k=50,
    n_threads=8,
)

evaluator = get_retrieval_evaluator("reasoner", llm_provider="openai")
evaluator.evaluate_experiment(experiment)

experiment.compare_retrieval("keyword", "hybrid", metrics=["nDCG@10", "R@50"])
# Output:
#   --- Retrieval Comparison: keyword vs hybrid ---
#   delta and W/T/L read as hybrid minus keyword
#   Metric     keyword    hybrid     delta      W/T/L       p-value
#   nDCG@10    0.5231     0.6118     +0.0887    12/3/5      0.0312
#   R@50       0.7104     0.7815     +0.0711    10/7/3      0.0489
```

**Documents**
- The keys of the dictionary, such as `"keyword"`, are the names of the agents.
- A document retrieved by both systems is evaluated only once. RAGElo compares the document ids for this. If your systems search different collections, the same id can mean two different documents. Use `NamespacedRetriever(retriever, "prefix")` to add a prefix to the ids and save yourself from the headache.
- `run_retrievers` saves the experiment after each call to a system. If you run it again, each system searches only the queries for which it has no documents yet. This is useful for recovering after an error, or to add another retrieval system to the mix.

**Metrics**
- `W/T/L` counts the queries that the second system won, tied and lost.
- The p-value comes from a two-sided permutation test on the differences for each query. A small value means that the difference is probably not luck.
- If a system returned nothing for a query, that query counts as 0.
- The returned `RetrievalComparisonResult` contains the difference for each query, in `per_query_delta`.

**Saved runs**
- `experiment.get_run_files(output_dir="runs/")` writes one JSON file for each system, with its ranked documents and texts.
- `FileRetriever.from_run_file(path)` reads such a file and works as a retriever. You can compare a saved run with a live system, or two saved runs, without access to the search index.

### 🎮 Interactive Elo ranking

You can also play single games, or rank a new agent with only a few games:

```python
from ragelo import Experiment, get_agent_ranker, get_answer_evaluator

experiment = Experiment("A_really_cool_RAGElo_experiment")  # Opens the experiment from the example above
elo = get_agent_ranker("elo")
answer_evaluator = get_answer_evaluator("pairwise", llm_provider="openai")

# Run a single game between two agents on a query
result = elo.run_single_game(
    query=experiment["q0"],
    agent_a="agent1",
    agent_b="agent2",
    answer_evaluator=answer_evaluator,
    experiment=experiment,
)
print(elo.agents_scores)  # updated Elo ratings

# Rank a new agent with a few games
experiment.add_agent_answer("Brasília.", agent="agent3", query_id="q0")
tournament = elo.add_agent_without_games(
    experiment=experiment,
    new_agent="agent3",
    answer_evaluator=answer_evaluator,
)
print(tournament.scores)
```

`add_agent_without_games` plays up to 10 games, against up to 3 opponents. It prefers opponents with a similar rating and few games, and queries with high entropy. These games are more informative for the ranking.

### 🛠️ Using a custom prompt and injecting metadata
You can write your own prompts and use metadata in them:

```python
from pydantic import Field
from ragelo import EvaluationAnswer, get_retrieval_evaluator

system_prompt = """You are a helpful assistant for evaluating the relevance of a retrieved document to a user query.
You should pay extra attention to how **recent** a document is. A document older than 5 years is considered outdated.

The answer should be evaluated according to its recency, truthfulness, and relevance to the user query.
"""

user_prompt = """
User query: {{ query.query }}

Retrieved document: {{ document.text }}

The document has a date of {{ document.metadata.date }}.
Today is {{ query.metadata.today_date }}.
"""


class ResponseSchema(EvaluationAnswer):
    relevance: int = Field(
        description="An integer, either 0 or 1. 0 if the document is irrelevant, 1 if it is relevant."
    )
    recency: int = Field(description="An integer, either 0 or 1. 0 if the document is outdated, 1 if it is recent.")
    truthfulness: int = Field(description="An integer, either 0 or 1. 0 if the document is false, 1 if it is true.")
    reasoning: str = Field(description="A short explanation of why you think the document is relevant or irrelevant.")


evaluator = get_retrieval_evaluator(
    "custom_prompt",  # name of the retrieval evaluator
    llm_provider="openai",  # Which LLM provider to use
    system_prompt=system_prompt,  # your custom prompt
    user_prompt=user_prompt,  # your custom prompt
    result_type=ResponseSchema,  # The response schema for the LLM.
)

result = evaluator.evaluate(
    query="What is the capital of Brazil?",  # The user query
    document="Rio de Janeiro is the capital of Brazil.",  # The retrieved document
    query_metadata={"today_date": "08-04-2024"},  # Some metadata for the query
    document_metadata={"date": "04-03-1950"},  # Some metadata for the document
)

print(result.answer.model_dump_json(indent=2))
# Output:
# {
#   "answer_format": "",
#   "relevance": 0,
#   "recency": 0,
#   "truthfulness": 0,
#   "reasoning": "The document is outdated and incorrect. Rio de Janeiro was the capital of Brazil until 1960 when it was changed to Brasília."
# }
```
The metadata goes into the placeholders with the same name. For example, `document_metadata={"date": ...}` replaces `{{ document.metadata.date }}`.

An experiment keeps one evaluation for each evaluator name. To use two evaluators of the same type, give each one a `name`:

```python
strict = get_retrieval_evaluator("reasoner", llm_provider="openai", name="strict", guidelines="Be strict.")
lenient = get_retrieval_evaluator("reasoner", llm_provider="openai", name="lenient", guidelines="Be lenient.")
```

For a comprehensive example of how to use RAGElo, see the [docs/examples/notebooks/rag_eval.ipynb](https://github.com/zetaalphavector/RAGElo/blob/master/docs/examples/notebooks/rag_eval.ipynb) notebook.

### 🎯 Using Jev

[Jev](https://docs.typesafe.ai/introduction) is a decision model, not an LLM. It answers questions with probabilities, and can't generate a reasoning. There are two ways to use it:

- **TypeSafe:** `llm_provider="typesafe"`. It needs `pip install 'ragelo[typesafe]'` and `TYPESAFE_API_KEY`.
- **Vercel AI Gateway:** `llm_provider="vercel-jev"`. It needs `AI_GATEWAY_API_KEY`.

Jev only works with its own evaluators: `jev`, `jev_rdnam`, `jev_pairwise`, `jev_rubric_pointwise`, `jev_rubric_pairwise` and `jev_rubric_coverage`. Their results also show how certain Jev is, in `probabilities`, `probability` or `confidence`.

```python
from ragelo import get_retrieval_evaluator

evaluator = get_retrieval_evaluator("jev", llm_provider="typesafe")
```

Most of these evaluators store the most likely label. Two retrieval evaluators store a score with decimals instead:

- **`jev`** asks if the document would be used in a report on the topic of the query. The score is the probability of a yes, scaled to the highest relevance grade. With `boolean_question=False`, Jev chooses one of the relevance grades.
- **`jev_rdnam`** stores the expected grade, which is the average of the grades weighted by their probabilities.

RAGElo sends up to 10 documents, answers or games of one query in one request. This uses about 40% fewer tokens. Set `n_threads` to 10 or more too, because the default of 1 sends the items one by one. Change the 10 with `batch_size`, or use `batch_size=1` to turn this off.

## 🚀 CLI Quickstart
Set the API key of your LLM provider, for example `OPENAI_API_KEY`, and run:
```bash
ragelo run-all \
  queries.csv documents.csv answers.csv \
  --data-dir tests/data/ \
  --experiment-name tutorial \
  --output-file tutorial.json \
  --show-results
```

With `--show-results`, the output looks like this:

```
Loaded 2 queries from .../tests/data/queries.csv
Loaded 4 new documents from .../tests/data/documents.csv
Loaded 4 answers from .../tests/data/answers.csv
🔎 Query ID: 0
📜 Document ID: 0
Parsed Answer: Score: 2
Reasoning: The document directly answers the user question by stating that Brasília is the capital of Brazil.

🔎 Query ID: 0
📜 Document ID: 1
Parsed Answer: Score: 1
Reasoning: The document mentions a former capital of Brazil but does not provide the current capital.

🔎 Query ID: 1
📜 Document ID: 2
Parsed Answer: Score: 2
Reasoning: The document clearly states that Paris is the capital of France, directly answering the user question.

🔎 Query ID: 1
📜 Document ID: 3
Parsed Answer: Score: 0
Reasoning: The document does not provide information about the capital of France.

Evaluating Retrieved documents 100% ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 4/4  [ 0:00:02 < 0:00:00 , 2 it/s ]
✅ Done!
Total evaluations: 4
🔎 Query ID: 0
👤 Agent A: agent1
👤 Agent B: agent2
Parsed Answer: Answer A Analysis: ...
Answer B Analysis: ...
Comparison Reasoning: ...
Winner: agent1

🔎 Query ID: 1
👤 Agent A: agent1
👤 Agent B: agent2
Parsed Answer: Answer A Analysis: ...
Answer B Analysis: ...
Comparison Reasoning: ...
Winner: agent1

Evaluating Agent Answers 100% ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2/2  [ 0:00:09 < 0:00:00 , 0 it/s ]
✅ Done!
Total evaluations: 2
------- Agents Elo Ratings -------
agent1         : 1030.5(±0.0)
agent2         : 969.5(±0.0)
± shows how much the rating changes with the order of the games.
```

By default, the experiment is saved to `ragelo_cache/<experiment>.json`, and its evaluations to `ragelo_cache/<experiment>_results.jsonl`. With `--output-file tutorial.json`, the files are `tutorial.json` and `tutorial_results.jsonl`. The path is relative to `--data-dir`.

You can open the output file in Python:

```python
from ragelo import Experiment

experiment = Experiment.load("tutorial", "tests/data/tutorial.json")
```

The command reads three CSV files, in this order: the queries, the retrieved documents, and the answers of the agents.

CSV columns:
- Queries: `qid`, `query`. Without `qid`, the ids are `query_0`, `query_1` and so on.
- Documents: `qid`, `did`, `document`
- Answers: `qid`, `agent`, `answer`

The id columns can also have another common name, such as `query_id` or `document_id`.
The other columns are stored as metadata, and you can use them in your prompts.

For example, `queries.csv`:
```csv
qid,query
0, What is the capital of Brazil?
1, What is the capital of France?

```

`documents.csv`:
```csv
qid,did,document
0,0, Brasília is the capital of Brazil.
0,1, Rio de Janeiro used to be the capital of Brazil.
1,2, Paris is the capital of France.
1,3, Lyon is the second largest city in France.
```

`answers.csv`:
```csv
qid,agent,answer
0, agent1,"Brasília is the capital of Brazil, according to [0]."
0, agent2,"According to [1], Rio de Janeiro used to be the capital of Brazil, until the 60s."
1, agent1,"Paris is the capital of France, according to [2]."
1, agent2,"According to [3], Lyon is the second largest city in France. Meanwhile, Paris is its capital [2]."
```


## 🧩 Components
`ragelo run-all` runs all the steps. You can also run each step with its own command.

### 📜 `retrieval-evaluator`
`ragelo retrieval-evaluator` evaluates how relevant the retrieved documents are to the query. It does not use the answers of the agents. For example, the `reasoner` evaluator writes a score and the reason for it:

```bash
ragelo retrieval-evaluator reasoner \
  queries.csv documents.csv \
  --data-dir tests/data/ \
  --experiment-name experiment \
  --output-file experiment-docs.json \
  --show-results
```
The evaluations are saved to `experiment-docs_results.jsonl`. If you run the command again, it only evaluates the documents without an evaluation. Use `--force` to evaluate all of them again.

If the text of a document or the ranking of an agent changed in the CSV files, the saved values are still used, and a warning is logged. To use the new files, choose another `--output-file`.

Domain expert example:
```bash
ragelo retrieval-evaluator domain-expert \
  queries.csv documents.csv \
  --data-dir tests/data/ \
  --experiment-name experiment \
  --expert-in "Chemical Engineering" \
  --company "ChemCorp" \
  --output-file experiment-docs.json \
  --show-results
```

RDNAM example:
```bash
ragelo retrieval-evaluator rdnam \
  queries.csv documents.csv \
  --data-dir tests/data/ \
  --experiment-name experiment \
  --output-file experiment-docs.json \
  --show-results
```

### 💬 `answer-evaluator`

`ragelo answer-evaluator` evaluates the answers of the agents. `pairwise` compares them two at a time:

```bash
ragelo answer-evaluator pairwise \
  queries.csv documents.csv answers.csv \
  --data-dir tests/data/ \
  --experiment-name experiment \
  --output-file experiment-answers.json \
  --add-reasoning \
  --show-results
```

The judge sees the text of the documents. Use `--no-include-raw-documents` to leave it out. With `--add-reasoning`, the `reasoner` evaluates the documents first, and its results are added to the prompts of the games. The games are saved in the experiment, and the Elo ranker uses them.

Domain expert pairwise example:
```bash
ragelo answer-evaluator expert-pairwise \
  queries.csv documents.csv answers.csv \
  --data-dir tests/data/ \
  --experiment-name experiment \
  --expert-in "Healthcare" \
  --add-reasoning \
  --output-file experiment-answers.json \
  --show-results
```

Useful options:
- `--n-threads` sets the number of parallel LLM calls.
- `--no-rich-print` turns off the live display, which can cause problems in CI.
- `--n-games-per-query` sets the maximum number of games for each query. If there are more possible games, RAGElo chooses them at random. The chosen games are saved, and the next run of the same experiment uses them again.

To calculate retrieval metrics in Python, after `pip install 'ragelo[eval]'`:
```python
from ragelo import Experiment

exp = Experiment("keyword_vs_hybrid")  # Opens the experiment that compares two retrieval systems
exp.evaluate_retrieval(metrics=["Precision@10", "nDCG@10"], relevance_threshold=1)
```

## 🙋 Contributing

To install the development dependencies, download the repository and run the following:

```bash
git clone https://github.com/zetaalphavector/RAGElo && cd RAGElo
uv pip install -e '.[dev]'
```

Your changes to the code work without a new installation.
For building a new version, use the `build` command:

```bash
python -m build
```

### ✅ TODO
- [ ] Add full documentation of all implemented Evaluators
- [X] Add CI/CD for publishing
- [x] Add option to few-shot examples (Undocumented, yet)
- [x] Testing!
- [x] Publish on PyPi
- [x] Add more document evaluators
- [x] Split Elo evaluator
- [x] Install as standalone CLI

[^1]: The RAGElo logo was created using Dall-E 3 and GPT-4 with the following prompt: "Vector logo design for a toolkit named 'RAGElo'. The logo should have bold, modern typography with emphasis on 'RAG' in a contrasting color. Include a minimalist icon symbolizing retrieval or ranking."
