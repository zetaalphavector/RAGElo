# Architecture

RAGElo has three layers. The same split is used by the TREC tools (`trec_eval`, `pytrec_eval`, `ir_measures`): an
evaluation is only data, and a metric is a calculation on that data. The metric does not depend on who made the
evaluation.

1. **Artifacts** are the data that an evaluation needs: the queries, the reference answers and the rubrics. A person
   owns them and can review them. Generators create artifacts before the evaluation starts. An evaluator never changes
   its artifacts, because it would then be evaluating against its own opinion.
2. **Evaluators** read the artifacts, ask an LLM, and store an evaluation on a document, an answer or a game. An
   evaluator is identified by its name.
3. **Measures** calculate numbers from the evaluations. They read qrels (the relevance of each document) and runs (the
   documents of each agent). They work the same way for every evaluator.

The layers are connected by fixed contracts. You can add an evaluator without a change in the measures.

```mermaid
flowchart TB
    subgraph artifacts["Layer 1 · Artifacts: data a human owns and reviews"]
        query["Query<br/>qid · query · metadata<br/>reference_answer"]
        rubric["Query.rubric: a Criterion list<br/>criterion_name · short_question<br/>evidence · weight"]
        generator["RubricGenerator<br/>source = documents or reference_answer"]
        query --- rubric
        query -->|"reference_answer or retrieved_docs"| generator
        generator -->|"writes, once per query"| rubric
    end

    subgraph evaluators["Layer 2 · Evaluators: LLM machinery"]
        retrieval["BaseRetrievalEvaluator<br/>reasoner · domain_expert · RDNAM<br/>few_shot · custom_prompt · rubric_coverage"]
        answer["BaseAnswerEvaluator<br/>pairwise · rubric_pointwise<br/>rubric_pairwise · custom_prompt"]
        format["answer_format<br/>the schema asked of the LLM"]
        stored["Document.evaluations keyed by evaluator name<br/>EvaluatorResult.answer<br/>loaded by the answer_format tag"]
        retrieval --> format
        answer --> format
        retrieval --> stored
        answer --> stored
    end

    subgraph measures["Layer 3 · Measures: pure functions of qrels and runs"]
        flat["get_qrels<br/>qid → did → relevance"]
        subtopic["get_rubric_qrels<br/>Qrel with iteration = subtopic"]
        runs["get_runs<br/>agent → qid → did → score"]
        agg["evaluate_retrieval<br/>is_coverage_measure routes each metric<br/>calc_per_query"]
        cmp["compare_retrieval<br/>paired per-query deltas<br/>sign-flip permutation p-value"]
        flat --> agg
        subtopic --> agg
        runs --> agg
        flat --> cmp
        subtopic --> cmp
        runs --> cmp
    end

    rubric -->|"evaluators read it, never invent it"| retrieval
    rubric --> answer
    stored -->|"relevance()"| flat
    stored -->|"subtopics()"| subtopic
```

## The contracts

| From, to | Contract | What it guarantees |
|---|---|---|
| artifact, evaluator | `Query.rubric` | The rubric is saved with the query. All the rubric evaluators use the same one. |
| caller, experiment | `Experiment.add_query` | Adding a known query again changes nothing. See [Adding a query twice](#adding-a-query-twice). |
| retriever, experiment | the `Retriever` protocol | `run_retrievers` stores each document once, with the names of the systems that found it. Two different texts with the same document id raise an error. |
| generator, artifact | `_prepare_experiment`, `_prepare_query` | All the rubrics exist before the first evaluation. See [Rubrics come first](#rubrics-come-first). |
| inputs, evaluation | `EvaluatorResult.fingerprint` | An evaluation is reused only for the same inputs. See [When an evaluation is reused](#when-an-evaluation-is-reused). |
| evaluation, storage | `Query.add_evaluation` | A document, an answer or a game has one evaluation for each evaluator name. |
| evaluator, LLM | `answer_format` of the evaluator | It is the schema of the LLM response. The option `result_type` replaces it. |
| storage, evaluation | the `answer_format` tag | It tells which class to load. See [Loading an answer](#loading-an-answer). |
| evaluation, measure | the methods `relevance()` and `subtopics()` of an answer | An evaluation returns its own relevance or subtopics. You can add an answer format without a change in `get_qrels` or `get_rubric_qrels`. |
| criteria, total | computed fields of the rubric formats | A total always matches its criteria. See [Totals are calculated](#totals-are-calculated). |

### Adding a query twice

A script usually adds all its queries on every run, also when the experiment already has them. `add_query` keeps the
stored query with its documents, rubric, answers, games and evaluations. It logs a warning if the new query has other
values. `force=True` replaces the query, and the warning says how much is lost.

RAGElo does not merge the two queries. The rubric and the evaluations cost money, and the documents were retrieved for
the text of the stored query. A merge could delete the rubric, or keep documents that belong to another question. To
change the inputs, create a new experiment.

### Continuing a retrieval run

Each document has a `retrieved_by` dictionary with the score from each system. `Query.retrieval_systems` returns the
systems that already have documents for the query. `Experiment.run_retrievers` calls a system only for the queries
without its documents, and saves after each call.

- An interrupted run continues where it stopped.
- If the scores of a system do not go from high to low, they are ignored. The order of its documents is the ranking.
- If two documents of a system have the same score, the second one gets a slightly lower score. This keeps their order.
- A ranking in a file can only add documents at the end of the saved one. If it is different in another way, the saved
  one is used, and a warning is logged. `force=True` replaces it.
- After you add another system, only its new documents are evaluated.
- One evaluation of a document counts for all the systems that found it.

### Rubrics come first

`evaluate_experiment` and `evaluate_all_evaluables` call `_prepare_experiment` or `_prepare_query` before the first
evaluation. Both do nothing in `BaseEvaluator`. The rubric evaluators override them and call `RubricGenerator`.

All the answers to a query are therefore evaluated with the same rubric, and the rubric is already saved. `evaluate()`
does not have this step. It raises an error if there is no rubric, and the message lists the ways to add one.

If no rubric can be generated for some queries, `evaluate_experiment` shows a warning and skips them. If all the queries
are without a rubric, it raises an error.

Some criteria need their own LLM calls: evidence recall and citation quality. They are added in `_augment_judgment`,
which runs only after a successful evaluation.

### When an evaluation is reused

The fingerprint is a hash of the prompts, the response schema, the model, the rubric and the built-in criteria. Other
options of the LLM provider, such as the temperature, are not included. A new run evaluates only what has another
fingerprint. The documents in a prompt count too. If a game gets new documents in its prompt, it is evaluated again.

- `force=True` replaces an evaluation with the same fingerprint.
- An evaluation without a fingerprint comes from a version before 0.8.0. It is reused, unless you use `force=True`.
- A failed evaluation replaces only another failed one.
- The results file keeps the older evaluations. The last one is loaded.
- To use two evaluators of the same type, give each one a `name`.

### Loading an answer

The fields of an answer do not show its class, because one format can have all the fields of another. Each format
therefore has an `answer_format` tag, and `EvaluatorResult.answer_formats` lists the known formats.

Your own format has the tag of the format that it extends, or an empty tag. Its class is not known when a file is
loaded. The answer is loaded as the closest built-in format, and your fields stay available as attributes.

### The context of an answer

`add_context` adds the documents, the tool calls and the written files at the end of the prompt. It is used by the
rubric evaluators and the pairwise evaluators. The prompts of `pairwise`, `domain_expert` and similar evaluators already
have a place for the documents. Only the tool calls and the files are added there. A prompt without context does not
change.

- **Quoting:** documents, tools and agents are not trusted. Each line of their text starts with `| `, names included.
  They cannot fake a heading or a cut marker.
- **Known gap:** the question and the answer are not quoted. They can contain a fake `[Context]` line or cut marker. The
  system prompt tells the judge how to spot a fake. The judge can ignore that.
- **Cutting:** only the prompt is cut. The stored text stays whole. The limit is in characters, because each provider
  counts tokens in its own way.
- **Jev:** the Jev rubric evaluators send the context without the rules. The provider sends the system prompt only for
  questions that have no instructions, and these evaluators always set them. `jev_pairwise` sends the rules.

### Totals are calculated

The judge evaluates only the single criteria. The totals are calculated from `criteria`: `average_score` for
`rubric_pointwise`, and the wins, `winner`, `margin` and `mean_confidence` for `rubric_pairwise`. They are saved too,
but a change to a total has no effect. To change it, change the criteria.

Evidence recall and citation quality are normal criteria with a weight. The score is not corrected for them afterwards.

## The measures

`ragelo/measures.py` is the only module that imports `ir_measures`, because this package is optional. It reads the names
of the metrics, and creates the rows for qrels and runs.

### Metrics for rubric coverage

`StRecall`, `alpha_nDCG`, `NRBP` and `nNRBP` measure how much of the rubric is covered by all the documents of a ranking
together. For this, they need the criteria that each document covers. Normal qrels have only one relevance value for
each document. `get_rubric_qrels` returns one row for each document and criterion, with the name of the criterion in the
field `iteration`. `ir_measures` reads the subtopic from that field. The query id is the wrong place for it:
`ir_measures` then shows `WARNING: All queries have only 1 subtopic!`, and the numbers are wrong.

**Criteria without a document** need an extra row. `ndeval`, the program behind these metrics, counts only the criteria
that have a relevant document. Without the extra row, a criterion that was missed by all the systems would not count at
all. `get_rubric_qrels` adds a relevant document that does not exist (`UNADDRESSED_DOC_PREFIX`) for each of these
criteria. No system can return it, and the criterion counts as missed. In a test with 42 questions, this changed
`StRecall@10` from 0.70 to 0.58.

These metrics need `pyndeval`. It is installed with `pip install 'ragelo[eval]'`.

### Elo ratings

The ratings are always calculated from the stored games of one evaluator, also after a single game or for a new agent.
The ranker does not count games itself. A game that is replaced or evaluated again therefore counts once, with its last
result.

### Comparing two systems

`evaluate_retrieval` returns the mean of each metric for each agent. It does not say if a difference is only luck.
`compare_retrieval` uses the same evaluations, and compares the two systems on each query. It returns the differences,
the number of queries won, tied and lost, and a p-value from a two-sided permutation test.

Both systems are measured on the same queries: the ones with at least one evaluated document. If a system returned
nothing for such a query, the query counts as 0. `evaluate_retrieval` does the same, and the means are equal. In `MetricComparison`, the mean difference and the counts are calculated from `per_query_delta`.

## Known limits

- **Values that JSON does not have:** a date in the metadata is a text after the experiment is reopened, and a set is a
  list. A prompt that uses `{{ query.metadata.date.year }}` only works before that.
- **Custom answer formats:** if an experiment is reopened, an answer has all its fields but not its class. Its own
  `relevance()` and `subtopics()` are lost. In the table of `get_results()`, a format with the fields `qid` and
  `answer_qid` loses one of the two columns.
- **Queries without ids:** they are added again each time. A warning asks for ids.
- **Forked processes:** the sync methods hang in a process made with `os.fork()`. The async methods work.
- **Citation quality:** the judge sees the retrieved documents, but not the tool calls and files of the agent. It cannot
  check an excerpt from a source that is only there.
- **Several processes:** only one process and one `Experiment` object can use a file at a time. The last one that saves
  replaces the file, and the queries, answers and rubrics added by the others are lost. A warning is logged. Several
  threads can share one `Experiment` object.
- **Overlapping runs:** if two runs of the same evaluator overlap, an item can be evaluated twice. The last evaluation
  is stored. Two rubric evaluators can also generate a rubric twice. Both use the first one.
- **Retrievers without results:** a retriever that finds no documents for any query is not in the metrics. A warning is
  logged.
- **Reference answers:** the built-in prompts do not contain `Query.reference_answer`. To show a reference answer to the
  judge, write your own prompt with `{{ query.reference_answer }}`.
