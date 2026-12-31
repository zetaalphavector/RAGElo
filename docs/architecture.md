# Architecture

RAGElo separates evaluation into three layers. The split follows the TREC lineage
(`trec_eval` → `pytrec_eval` → `ir_measures`), where a judgment is inert data and a metric is a
pure function of qrels and runs, with no notion of who produced the labels.

1. **Artifacts:** the data an evaluation is grounded in (queries, reference answers, and the
   rubric a complete answer must satisfy). Owned, versioned and reviewed by a human. An evaluator must
   never be able to regenerate the artifact that it evaluates against, or the evaluation reduces to two
   LLM approaches agreeing with each other. Generators produce artifacts; they are not evaluators, and
   they run before evaluating rather than inside it.
2. **Evaluators:** read artifacts, ask an LLM, and write a typed judgment onto an evaluable. An evaluator's
   identity is its name, so adding one should be cheap.
3. **Measures:** turn judgments into numbers. They know about qrels and runs, never about which
   evaluator produced them.

Each crossing between layers is a declared contract rather than an inference, so that adding an
evaluator does not ripple into the metrics layer.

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
        agg["evaluate_retrieval<br/>is_coverage_measure routes each metric<br/>ir_measures.calc_aggregate"]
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
    stored -->|"GradedJudgment.relevance"| flat
    stored -->|"SubtopicJudgment.subtopics"| subtopic
```

## The contracts

| crossing | contract | why it is not an inference |
|---|---|---|
| artifact → evaluator | `Query.rubric` | A rubric on the query is persisted, reviewable, and shared by every evaluator that grades against it, rather than being private to one evaluator instance. |
| caller → experiment | `Experiment.add_query` idempotence | Re-adding an existing query keeps the stored query and everything accumulated on it (documents, rubric, evaluations); `force=True` replaces it. A harness can re-declare its query set every run without discarding paid-for judgements or keeping documents retrieved for a since-edited query. |
| retriever → experiment | the `Retriever` protocol returning `RetrievedDocument`s | `run_retrievers` records the mapping key as the agent name and pools by `did`, so one judgement serves every system that surfaced the document. A `did` arriving with different text raises rather than silently merging two corpora. |
| generator → artifact | `_prepare_experiment` / `_prepare_query` writing `Query.rubric` | Artifact production is a phase that completes before any evaluation starts, so a rubric cannot be invented halfway through a run, and every judgment in a run is made against the same one. |
| inputs → judgment | `EvaluatorResult.fingerprint` | A judgment is only valid for the inputs behind it. The fingerprint is a hash of the prompts, the response schema, the model, the rubric and the built-in criteria. A run evaluates again only what has another fingerprint. Documents in the prompt count too: if new documents enter the prompt of a game, that game is evaluated again. |
| judgment → storage slot | `Query.add_evaluation` | An evaluable keeps one judgment for each evaluator name. The `name` option separates evaluators of the same type. A judgment with the same fingerprint replaces the stored one only with `force=True`. The results file keeps the older ones too, and a reload takes the last one. A judgment without a fingerprint comes from a version before 0.8.0, and is reused. A failed judgment never replaces another one. |
| evaluator → LLM | `answer_format` on the evaluator | A result class is shared by every evaluator writing to the same evaluable, so it cannot say what one evaluator asks for. `result_type` in the config replaces `answer_format`. |
| evaluator → storage | the `answer_format` tag plus `EvaluatorResult.answer_formats` | Structural matching cannot separate formats where one declares a superset of another's fields. A custom format has the tag of the format it extends, or an empty one. Its class is unknown when a file is loaded, so the answer loads as the closest built-in format and keeps the extra fields as attributes. |
| judgment → measure | `GradedJudgment` / `SubtopicJudgment` | The metrics layer asks a judgment what it contributes. An evaluator with a new payload needs no change in `get_qrels` or `get_rubric_qrels`. |
| judgment → aggregate | computed fields on the rubric answer formats | `average_score`, `agent_a_wins`, `winner` and `margin` are pure functions of the per-criterion verdicts, so an evaluator cannot store an aggregate that contradicts the criteria it recorded. They still serialize, so consumers read them as before. |

### Declaring a query twice is normal

A harness re-declares its queries on every run, against an experiment that may already hold a pool
and its judgements. So `add_query` is idempotent: re-adding an existing query keeps the stored one
and everything accumulated on it (documents, rubric, answers, games, evaluations), and ignores the
re-declaration. `force=True` replaces the query outright and warns with a count of what it drops.

Keeping the stored query rather than merging fields is the deliberate choice. A rubric the
experiment generated and the judgements made against it cost money, and the pooled documents were
retrieved for the stored query's text; a caller re-declaring a plain query (no rubric, edited
text) that merged into the stored one would either discard the generated rubric or leave documents
retrieved for a different question. So changing an input means a new experiment, not a mutated one.

This mirrors `Query.add_retrieved_doc`, which has always merged `retrieved_by` into an existing
document rather than replacing it.

The same reload is what makes a pooled experiment resumable. `retrieved_docs` holds what *any*
system retrieved, and each document's `retrieved_by` maps system to score, so `Query.retrieval_systems`
tells a caller which systems it has already pooled. `Experiment.run_retrievers` is the harness loop
built on that: handed named `Retriever`s, it fetches only the (query, system) pairs not yet pooled
and saves after each fetch, so a new retrieval system costs the documents no existing one found
rather than a fresh run, and an interrupted run resumes where it stopped. It also means one
judgement serves every system that surfaced that document.

### Artifact production is a phase, not a side effect

`evaluate_experiment` and `evaluate_all_evaluables` run `_prepare_experiment` / `_prepare_query`
before evaluating. `BaseEvaluator` declares both as no-ops; an evaluator that grades against data it
can generate overrides them, and the rubric evaluators do so by delegating to `RubricGenerator`.

The ordering is the point. Generation used to happen inside each evaluation, so the first
evaluable to reach a query created the rubric that the rest were graded against, concurrently with
evaluating. Now every rubric exists, is persisted and can be edited before the first judgment is
asked for. Evaluating one evaluable directly, without the phase, raises and names the ways to supply a
rubric rather than quietly generating one.

Per-evaluable work that genuinely needs its own LLM calls has its own hook, `_augment_judgment`,
reached only after the evaluable has been evaluated successfully. That is how the built-in
evidence-recall and citation-quality criteria attach. The base class reuses stored evaluations and
handles errors for both rubric evaluators.

### The context of an answer is quoted, cut and appended in one place

`add_context` adds the documents, tool calls and written files at the end of the prompt. The rubric evaluators and
the pairwise evaluators use it. The pairwise evaluators without a rubric pass no documents, because their prompts
already have a place for them. An answer without context gets the plain prompt.

- **Quoting:** documents, tools and agents are not trusted. Each line of their text starts with `| `, names included.
  They cannot fake a heading or a cut marker.
- **Known gap:** the question and the answer are not quoted. They can contain a fake `[Context]` line or cut marker.
  The system prompt tells the judge how to spot a fake. The judge can ignore that.
- **Cutting:** only the prompt is cut. The stored text stays whole. The limit is in characters, because each provider
  counts tokens in its own way.
- **Jev:** the Jev rubric evaluators send the context without the rules. The provider sends the system prompt only for questions that have no instructions, and these evaluators always set them. `jev_pairwise` sends the rules.

### Aggregates are derived, not evaluated

The judge returns one verdict per criterion and nothing else. Everything above that (`average_score`
for pointwise, the win totals, `winner`, `margin` and `mean_confidence` for pairwise) is a
`@computed_field` over `criteria`.

That makes an inconsistent judgment unrepresentable, and it is what lets the built-in
evidence-recall and citation-quality checks be ordinary criteria carrying their configured weight,
rather than corrections applied to a finished score. `model_copy(update={"average_score": ...})` is
silently ignored on a computed field, so the only way to move an aggregate is to change the
criteria.

`ragelo/measures.py` holds the boundary to `ir_measures`: measure resolution, classification of which
measures read subtopic qrels, and construction of qrel and run rows. `ir_measures` is optional, so
that module is the only place that imports it.

### Coverage measures need subtopic qrels

`StRecall`, `alpha_nDCG`, `NRBP` and `nNRBP` score how much of a query's information need a ranking
collectively covers. They need to know which criterion each document addresses, which flat qrels
cannot express: those hold one relevance value per document. `get_rubric_qrels` puts the criterion
name in the `iteration` field, which is where `ir_measures` looks for a subtopic id. Encoding it in
the query id instead produces `WARNING: All queries have only 1 subtopic!` and invalid numbers.

`ndeval` derives a query's subtopics from its **relevant** rows alone, so a criterion no document
addresses simply would not exist for the measure: the denominator would be the criteria retrieval
happened to find, and a query with nothing addressed would return `NaN`. A relevance-0 row does not
help, since it declares no subtopic. So `get_rubric_qrels` declares each unaddressed criterion
against a placeholder document id (`UNADDRESSED_DOC_PREFIX`) that no run can contain: the subtopic
enters the denominator and stays permanently uncovered, which is what "the ranking missed this part
of the answer" means. Measured on a 42-question set, this moved `StRecall@10` from 0.70 to 0.58.

These measures also require `pip install 'ragelo[eval]'`, which pulls `ir-measures[pyndeval]`;
without `pyndeval` they appear in the `ir_measures` registry but are unsupported.

### Comparison is paired, not two aggregates

`evaluate_retrieval` reports each agent's aggregate, which says which number is bigger but not
whether the difference is real. `compare_retrieval` reads the same qrels and runs, fixes one query
domain per metric (every evaluated query for flat measures, every rubric-carrying query for coverage
ones), counts a query missing from a run as 0, and reports per-query deltas, win/tie/loss counts
and a two-sided sign-flip permutation p-value computed in numpy. The zero-fill is what makes the
comparison paired: both systems are scored over the same denominator, at the cost of means that can
differ slightly from `calc_aggregate`, which averages only over the queries a run scored. On
`MetricComparison`, `delta` and the win/tie/loss counts are computed fields over `per_query_delta`,
so the summary cannot contradict the per-query record it ships with.

## Where the layers still leak

- **The built-in prompts ignore `Query.reference_answer`.** A gold answer reaches `reasoner`
  and `domain_expert` only through a `{{ query.metadata.<key> }}` convention in a custom prompt.
