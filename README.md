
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

To use RAGElo as a library, all you need to do is import RAGElo, initialize an `Evaluator` and call either `evaluate()` for evaluating a retrieved document or an LLM answer, or `evaluate_experiment()` to evaluate a full experiment. For example, using the `RDNAM` retrieval evaluator from the [Thomas et al. (2023)](https://arxiv.org/abs/2309.10621) paper on using GPT-4 for annotating retrieval results:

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

If queries arrive one at a time (e.g., in an online or streaming workflow), you can evaluate all evaluables for a single query without constructing a full experiment:

```python
from ragelo import get_retrieval_evaluator, get_answer_evaluator
from ragelo.types.query import Query
from ragelo.types.evaluables import Document, AgentAnswer

query = Query(qid="q0", query="What is the capital of Brazil?")
query.add_retrieved_doc(Document(qid="q0", did="d0", text="Brasília is the capital of Brazil."))
query.add_agent_answer(AgentAnswer(qid="q0", agent="agent1", text="Brasília."))

retrieval_evaluator = get_retrieval_evaluator("reasoner", llm_provider="openai")
retrieval_evaluator.evaluate_all_evaluables(query)

# Each document now has an evaluation attached
for doc in query.retrieved_docs.values():
    print(doc.did, doc.evaluations)
```

This calls the same evaluation logic as `evaluate_experiment` but scoped to one query, making it suitable for incremental pipelines. A pairwise evaluator also creates the missing games between the answers of the query.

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
experiment.add_agent_answer("According to [1], Rio de Janeiro used to be the capital of Brazil, until the 60s.", agent="agent2", query_id="q0")
experiment.add_agent_answer("Paris is the capital of France, according to [2].", agent="agent1", query_id="q1")
experiment.add_agent_answer("According to [3], Lyon is the second largest city in France. Meanwhile, Paris is its capital [2].", agent="agent2", query_id="q1")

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
#   agent1         : 1035.7(±2.9)
#   agent2         : 961.3(±2.9)
#   ± shows how much the rating changes with the order of the games.
```

The experiment is saved as a JSON in `ragelo_cache/experiment_name.json`. 

Stored judgments are reused while the prompts, the model and the rubric stay the same, unless `force=True`. The `reasoner` grades were reworded to grade what a document contributes to an answer, so judgments cached by an earlier version were made under the old wording.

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

Rubric evaluators automatically generate evaluation criteria from the retrieved documents and then score each agent's answer against those criteria. Two modes are available:

- **Pointwise** (`rubric_pointwise`) — scores a single answer against the rubric, returning per-criterion fulfillment and an average score.
- **Pairwise** (`rubric_pairwise`) — compares two answers side-by-side on each criterion and picks a winner.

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

The rubric lives on the query (`query.rubric`), so it is saved with the experiment, can be reviewed or edited between runs, and is shared by every evaluator that grades against it, including the `rubric_coverage` retrieval evaluator. By default, criteria are binary. Use `graduated_scoring=True` (and optionally `max_score`, by default 5 for `rubric_pointwise` and 2 for `rubric_coverage`) to score each criterion on a scale instead. Each judgment records which rubric it was made against, so editing one query's rubric re-evaluates that query and leaves the rest cached.

The generator asks for supporting evidence per criterion by default, which the answer evaluators use for evidence recall; `with_evidence=False` drops it, and the `rubric_coverage` retrieval evaluator generates without it since documents are what it grades.

Every evaluator config and the rubric generator accept `guidelines`, free text from the evaluation author that is appended to the system prompt. Use it to steer what counts as evidence without rewriting the prompt; the prompt tells the model that guidelines never change the task, the scale or the output format.

`evaluate_experiment` and `evaluate_all_evaluables` generate any missing rubric before they start evaluating, so every answer in a run is graded against the same criteria. Evaluating a single answer directly with `evaluate()` does not generate one: set `query.rubric`, pass `rubrics=` in the config, or run the generator below.

#### Showing the context of an answer

The judge sees only the question and the answer by default. It can also see the context: the documents supplied with the question, the tool calls of each agent, and the files that each agent wrote.

```python
from ragelo import get_answer_evaluator
from ragelo.types.answer_formats import Criterion
from ragelo.types.evaluables import AgentAnswer, Document, ToolCall
from ragelo.types.query import Query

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
- **Other evaluators:** all the pairwise evaluators show the tool calls and the files too. With `custom_prompt`, add them to your prompt, for example with `{{ answer.tool_calls }}` and `{{ answer.files }}`.
- **Long text:** RAGElo cuts it and tells the judge. Documents, tool calls and files can each have 60,000 characters. Change this with `max_context_chars`. Headings are not counted.
- **Agent names:** RAGElo does not show them. If your own texts contain a name, the judge can see it. A conversation shows the sender of each message.
- **Jev:** its rubric evaluators show the context, but not the rules that explain it. `jev` does not show tool calls and files.

To change a stored answer, pass the changed answer to `experiment.add_agent_answer(..., force=True)`. The next run evaluates it again.

#### Generating the rubric yourself

Generating rubrics as a separate pass lets you inspect and edit them before anything is graded against them:

```python
from ragelo import get_rubric_generator

generator = get_rubric_generator(
    llm_provider="openai",
    expert_in="Machine Learning",
    n_criteria=5,
    source="reference_answer",  # or "documents" (the default)
)
generator.generate_experiment(experiment)  # writes query.rubric for every query without one

for criterion in experiment["q0"].rubric:
    print(criterion.criterion_name, criterion.short_question, criterion.weight)
```

`source="documents"` derives the criteria from the query's retrieved documents, so the rubric is bounded by what retrieval found. `source="reference_answer"` decomposes `query.reference_answer` instead, which keeps the criteria out of reach of the systems being scored. You can also write `query.rubric` by hand, or pass `rubrics={qid: [Criterion(...)]}` to an evaluator's config.

#### Criteria weights

When the LLM generates criteria it may optionally assign a **weight** (a positive float) to each criterion. Weights are normalized at scoring time so their absolute scale does not matter. If no weight is generated, all criteria are weighted equally.

#### Graduated scoring (not for pairwise)

By default the pointwise evaluator uses binary answers to each criterion (yes/no). However, it also supports **graduated scoring** with the `graduated_scoring` flag in the evaluator configuration:

```python
pointwise = get_answer_evaluator(
    "rubric_pointwise",
    llm_provider="openai",
    graduated_scoring=True,  # enable graduated scoring
    max_score=5,  # score range 0–5 (default)
)
```

Scores are normalized to `[0, 1]` via `score / max_score` before computing the weighted average.

#### Built-in criteria: evidence recall & citation quality

We also include two built-in criteria to evaluate `evidence_recall` (how many relevant snippets were included in the answer) and `citation_quality` (whether the answer is well supported with proper citations). They can be added to the rubric with the `evidence_recall` and `citation_quality` flags.

**Evidence recall** — checks how many expected evidence snippets appear in the answer:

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

Evidence snippets are resolved in priority order: `evidence_snippets` config → `Criterion.evidence` fields on `query.rubric` → text of relevant documents in the query.

**Citation quality** — evaluates whether the answer supports claims with citations and includes relevant excerpts:

```python
pointwise = get_answer_evaluator(
    "rubric_pointwise",
    llm_provider="openai",
    citation_quality=True,
    citation_quality_weight=2.0,  # relative importance (default 1.0)
)
```

The LLM identifies claims and citations; ratios (claims with citations, citations with excerpts) are computed programmatically. The final citation quality score is the average of both ratios.

Both built-in criteria work with the pairwise evaluator as well — each agent is evaluated independently and the scores are compared to determine the winner.

### 💬 Evaluating multi-turn conversations

All pairwise evaluators (`pairwise`, `domain_expert`, `custom_pairwise`, `rubric_pairwise`) support multi-turn conversations in addition to single-text answers. Instead of providing a plain text answer, pass a list of `ChatMessage` objects as the `conversation` parameter:

```python
from ragelo import get_answer_evaluator
from ragelo.types.evaluables import AgentAnswer, ChatMessage, PairwiseGame
from ragelo.types.query import Query

query = Query(qid="q0", query="What is the capital of Brazil?")

answer_a = AgentAnswer(
    qid="q0",
    agent="agent1",
    conversation=[
        ChatMessage(sender="User", content="What is the capital of Brazil?"),
        ChatMessage(sender="Assistant", content="Could you clarify — current or historical?"),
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

When conversations are detected, the evaluator automatically adapts the prompt — section headers switch to "Conversation with Assistant A/B" instead of "Answer from Assistant A/B", and the system prompt adjusts its wording accordingly.

Each `AgentAnswer` must have **either** `text` or `conversation` set (not both). The two agents in a pairwise game can use different formats — one can provide `text` while the other provides `conversation`.

There is also a dedicated `chat_pairwise` evaluator with a system prompt specifically optimized for multi-turn conversation comparison. Use it when both agents always produce multi-turn conversations:

```python
evaluator = get_answer_evaluator("chat_pairwise", llm_provider="openai")
```

### ⚖️ Comparing two retrieval systems end-to-end

To A/B test retrieval systems, wrap each one in the `Retriever` protocol: any object with an async `retrieve(query, top_k)` method returning ranked `RetrievedDocument`s. `Experiment.run_retrievers` pools whatever they return, a retrieval evaluator evaluates the pool, and `compare_retrieval` reports the paired difference (metrics require `pip install 'ragelo[eval]'`):

```python
from ragelo import Experiment, RetrievedDocument, get_retrieval_evaluator

class SearchClient:  # anything with this method satisfies ragelo.Retriever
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

The mapping key becomes the agent name. Documents are pooled by `did`, so a document both systems retrieve is evaluated once and the judgment serves both; systems searching different corpora must namespace their IDs. `run_retrievers` saves after every fetch and skips (query, retriever) pairs already pooled, so an interrupted run resumes where it stopped and adding a third system later only fetches what is new.

`compare_retrieval` pairs the runs on a fixed query set per metric (a query missing from a run counts as 0), reports per-query win/tie/loss counts, and computes a two-sided sign-flip permutation p-value over the per-query differences. Because of the zero-fill, its means can differ slightly from `evaluate_retrieval`, which averages only over the queries a run scored. The returned `RetrievalComparisonResult` carries `per_query_delta` for every metric, so the biggest wins and losses are one `sorted()` away.

A run can also be extracted once and reused: `experiment.get_run_files(output_dir="runs/")` writes one JSON run file per system (ranked lists with text inline, the serialization of `RunFile`), and `FileRetriever.from_run_file(path)` serves one back as a retriever, so a saved baseline can be compared against a live system, or two saved runs against each other, without index access. When the two sides search different corpora and their ids would collide, wrap either in `NamespacedRetriever(retriever, "prefix")`.

### 🎮 Interactive Elo ranking

Instead of running a full tournament, you can rank agents incrementally — run individual games or onboard a brand-new agent with minimal matches:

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
)
print(elo.agents_scores)  # updated Elo ratings

# Rank a new agent with minimal games (picks informative opponents automatically)
experiment.add_agent_answer("Brasília.", agent="agent3", query_id="q0")
tournament = elo.add_agent_without_games(
    experiment=experiment,
    new_agent="agent3",
    answer_evaluator=answer_evaluator,
)
print(tournament.scores)
```

`add_agent_without_games` selects up to 3 informative opponents and high-entropy questions, stopping early once the rating confidence interval is tight enough (up to 10 games).

### 🛠️ Using a custom prompt and injecting metadata
For a more complete example, we can evaluate with a custom prompt, and inject metadata into our evaluation prompt:

```python
from pydantic import Field
from ragelo import get_retrieval_evaluator
from ragelo.types import EvaluationAnswer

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
    relevance: int = Field(description="An integer, either 0 or 1. 0 if the document is irrelevant, 1 if it is relevant.")
    recency: int = Field(description="An integer, either 0 or 1. 0 if the document is outdated, 1 if it is recent.")
    truthfulness: int = Field(description="An integer, either 0 or 1. 0 if the document is false, 1 if it is true.")
    reasoning: str = Field(description="A short explanation of why you think the document is relevant or irrelevant.")



evaluator = get_retrieval_evaluator(
    "custom_prompt", # name of the retrieval evaluator
    llm_provider="openai", # Which LLM provider to use
    system_prompt=system_prompt, # your custom prompt
    user_prompt=user_prompt, # your custom prompt
    result_type=ResponseSchema, # The response schema for the LLM. 
)

result = evaluator.evaluate(
    query="What is the capital of Brazil?", # The user query
    document="Rio de Janeiro is the capital of Brazil.", # The retrieved document
    query_metadata={"today_date": "08-04-2024"}, # Some metadata for the query
    document_metadata={"date": "04-03-1950"}, # Some metadata for the document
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
Note that, in this example, we passed to the `evaluate` method two dictionaries with metadata for the query and the document. This metadata is injected into the prompt by matching their keys into the placeholders in the prompt (note the `document.metadata.date` and `query.metadata.today_date` templates.)

An experiment keeps one evaluation for each evaluator name. To use two evaluators of the same type, give each one a `name`:

```python
strict = get_retrieval_evaluator("reasoner", llm_provider="openai", name="strict", guidelines="Be strict.")
lenient = get_retrieval_evaluator("reasoner", llm_provider="openai", name="lenient", guidelines="Be lenient.")
```

For a comprehensive example of how to use RAGElo, see the [docs/examples/notebooks/rag_eval.ipynb](https://github.com/zetaalphavector/RAGElo/blob/master/docs/examples/notebooks/rag_eval.ipynb) notebook.

### 🎯 Using Jev

[Jev](https://docs.typesafe.ai/introduction) is not an LLM. Reach it with `llm_provider="typesafe"`, TypeSafe's own API and SDK (`pip install 'ragelo[typesafe]'`, `TYPESAFE_API_KEY`), or with `llm_provider="vercel-jev"`, the Vercel AI Gateway (`AI_GATEWAY_API_KEY`). It answers typed questions with probabilities and writes no reasoning. It only works with the `jev`, `jev_rdnam`, `jev_pairwise`, `jev_rubric_pointwise`, `jev_rubric_pairwise` and `jev_rubric_coverage` evaluators, which store the most likely label plus `probabilities` and `confidence` on the usual answer formats:

```python
from ragelo import get_retrieval_evaluator

evaluator = get_retrieval_evaluator("jev", llm_provider="typesafe")
```

Two retrieval evaluators store a fractional score instead. `jev_rdnam` keeps Jev's expected grade, like RDNAM's annotator average. `jev` asks one yes/no question, whether the document would be used in a report on the topic of the user question, and stores the probability of a yes scaled to the top relevance grade. Pass `boolean_question=False` to score over the relevance grades and keep the most likely one. Both Jev providers ask up to `batch_size` (default 10) documents, answers or games of one query in a single request, which needs `n_threads` of at least that size to take effect and costs about 40% fewer tokens; `batch_size=1` turns it off.

## 🚀 CLI Quickstart
After installing RAGElo as a CLI app (and exporting the appropriate LLM provider credentials, e.g., `OPENAI_API_KEY`), you can run it with the following command:
```bash
ragelo run-all \
  queries.csv documents.csv answers.csv \
  --data-dir tests/data/ \
  --experiment-name tutorial \
  --output-file tutorial.json \
  --show-results
```

With `--show-results` enabled you will see outputs such as:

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
agent1         : 1033.0(±0.0)
agent2         : 966.0(±0.0)
± shows how much the rating changes with the order of the games.
```

By default, the experiment is saved to `ragelo_cache/<experiment>.json`, and its evaluations to `ragelo_cache/<experiment>_results.jsonl`. With `--output-file`, both files go to the folder of that file. The path is relative to `--data-dir`.

In this example, the output file is a JSON file with the experiment definition and tournament summary. It can be loaded directly as a new `Experiment` object:

```python
from ragelo import Experiment

experiment = Experiment.load("tutorial", "tests/data/tutorial.json")
```

When running as a CLI, RAGElo expects the input files as CSV files. Specifically, it expects a csv file with the user queries, one with the documents retrieved by the retrieval system and one of the answers each agent produced. Pass these files as arguments, in this order.

CSV columns:
- Queries: `qid`, `query`. Without `qid`, the ids are `query_0`, `query_1` and so on.
- Documents: `qid`, `did`, `document`
- Answers: `qid`, `agent`, `answer`

The id columns can also have another common name, such as `query_id` or `document_id`.
Extra columns are captured as metadata and available to prompts.

Here are some examples of their expected formats:
`queries.csv`:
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
While **RAGElo** can be used end-to-end (`run-all`), you can also drive individual CLI components.

### 📜 `retrieval-evaluator`
The `retrieval-evaluator` tool annotates retrieved documents based on their relevance to the user query. This is done regardless of the answers provided by any Agent. As an example, for calling the `Reasoner` retrieval evaluator (reasoner outputs a score and the reasoning why a document is relevant or not) we can use:

```bash
ragelo retrieval-evaluator reasoner \
  queries.csv documents.csv \
  --data-dir tests/data/ \
  --experiment-name experiment \
  --output-file experiment-docs.json \
  --show-results
```
Each run updates the experiment cache and appends evaluation traces to `<experiment>_results.jsonl`. If all documents already have evaluations you will see an informational message unless `--force` is provided.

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

The `answer-evaluator` subcommands annotate agent answers. The default `pairwise` mode compares answers two at a time and can optionally inject reasoning annotations:

```bash
ragelo answer-evaluator pairwise \
  queries.csv documents.csv answers.csv \
  --data-dir tests/data/ \
  --experiment-name experiment \
  --output-file experiment-answers.json \
  --add-reasoning \
  --show-results
```

If `--add-reasoning` is supplied the CLI will run the `reasoner` retrieval evaluator first, include the relevance scores in the prompts, and then proceed with pairwise games. Newly created games are tracked inside the experiment and re-used by the Elo ranker.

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

Concurrency and Rich output:
- Use `--n-threads` to control parallel LLM calls.
- Use `--no-rich-print` in CI to avoid live display issues.

Reproducibility tips:
- Pairwise sampling (`n_games_per_query`) is randomized; persist experiment JSON/JSONL to stabilize comparisons.

Evaluating retrieval metrics (optional, requires `pip install 'ragelo[eval]'`):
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

This will install the requirement dependencies in an editable mode (i.e., any changes to the code don't need to be rebuilt.)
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
