# Agent Instructions: RAGElo

## Project Overview

RAGElo is a Python library and CLI for evaluating RAG (Retrieval-Augmented Generation) agents using Elo-based tournament ranking. It evaluates both document retrieval quality and answer quality across multiple RAG pipeline variations.

## Commands

```bash
# Install for development
uv pip install -e '.[dev]'

# Run all tests (OpenAI integration tests are skipped by default)
pytest tests/

# Run with OpenAI integration tests (requires OPENAI_API_KEY)
pytest tests/ --runopenai

# Run a single test file or specific test
pytest tests/unit/test_experiment.py -v
pytest tests/unit/test_experiment.py::TestExperiment::test_method -v

# Lint and format (ruff rules: E, F, I; line-length: 119)
ruff check ragelo/
ruff format ragelo/

# Type checking (uses pydantic.mypy plugin)
mypy ragelo/

# Pre-commit hooks (ruff lint + format)
pre-commit run --all-files
```

## Architecture

### Factory + Registry Pattern

All major components use decorator-based factory registration. Enum types in `ragelo/types/types.py` define valid component names (`RetrievalEvaluatorTypes`, `AnswerEvaluatorTypes`, `LLMProviderTypes`, `AgentRankerTypes`).

```python
# Registration (on class definition)
@RetrievalEvaluatorFactory.register(RetrievalEvaluatorTypes.REASONER)
class ReasonerEvaluator(BaseRetrievalEvaluator): ...


# Instantiation (via factory functions)
evaluator = get_retrieval_evaluator("reasoner", llm_provider=provider)
provider = get_llm_provider("openai", api_key="...")
ranker = get_agent_ranker("elo")
```

When adding a new evaluator, LLM provider, or ranker:
1. Add the name to the corresponding `StrEnum` in `ragelo/types/types.py`.
2. Create a config class in `ragelo/types/configurations/`.
3. Implement the class and decorate it with the factory's `@register`.
4. The class is now accessible via the factory function and CLI.

### Evaluator Hierarchy

```
BaseEvaluator (ragelo/evaluators/base_evaluator.py) — async-first, abstract
├── BaseRetrievalEvaluator — evaluates document relevance (Query + Document → score)
│   Implementations: Reasoner, RDNAM, DomainExpert, FewShot, CustomPrompt, RubricCoverage, Jev, JevRDNAM, JevRubricCoverage
└── BaseAnswerEvaluator — evaluates answer quality (Query + AgentAnswer → score/winner)
    Implementations: Pairwise, ChatPairwise, CustomPairwise, DomainExpert, CustomPrompt, RubricPairwise, RubricPointwise,
    Jev, JevPairwise, JevRubricPairwise, JevRubricPointwise
```

All evaluations are **async**: `evaluate()` makes one evaluation and raises a `ValueError` if it fails. `evaluate_experiment()` runs up to `n_threads` evaluations at the same time and stores a failure as a result with its error in `exception`.

### LLM Providers

`BaseLLMProvider` defines the interface: `call_async(input, response_schema) → LLMResponseType[T]`. Implementations: `OpenAIProvider` (structured output via Responses API), `VercelProvider` (the same client pointed at the Vercel AI Gateway), `OllamaProvider`, `InstructorProvider`, and the two `JevProvider`s, `TypeSafeProvider` and `VercelJevProvider`. Providers return `LLMResponseType[T]` with `raw_answer` and `parsed_answer`.

`JevProvider` is the base of the providers that reach TypeSafe's Jev: `TypeSafeProvider` (`"typesafe"`) through TypeSafe's SDK, an optional dependency (`pip install 'ragelo[typesafe]'`) imported the same way as instructor, and `VercelJevProvider` (`"vercel-jev"`) through the Vercel AI Gateway. Jev answers typed questions about a state with probabilities and generates no text, so it returns a `JevResponse` and only the evaluators built on `JevEvaluatorMixin` can use it. They put the questions on `LLMInputPrompt.questions` and turn the response into the usual answer formats in `_process_answer`.

`InstructorProvider` is registered as `"instructor"` and uses the [`instructor`](https://github.com/jxnl/instructor) library to support multiple backends (Anthropic, OpenAI, Mistral, Cohere) through a unified interface. It is an **optional dependency** — requires `pip install 'ragelo[instructor]'` plus the relevant provider SDK. Instantiation raises `ImportError` with a helpful message if instructor is not installed, so `import ragelo` always works regardless.

Supported backends and their call path:
| `provider=` | SDK package | API path used |
|---|---|---|
| `"openai"` | `openai` | `chat.completions.create` |
| `"anthropic"` | `anthropic` | `messages.create` |
| `"mistral"` | `mistralai` | `chat.completions.create` |
| `"cohere"` | `cohere` | `chat.completions.create` |

**Conditional import pattern** — `instructor_client.py` wraps `import instructor` in a module-level `try/except` and checks `_INSTRUCTOR_AVAILABLE` in `__init__`. This is the standard Python pattern for optional dependencies and is a necessary exception to the "no conditional imports" rule. The `__init__.py` can import `InstructorProvider` unconditionally since the module-level import always succeeds (just sets a flag).

### Data Model

- **Core types** (`ragelo/types/evaluables.py`): `Query`, `Document`, `AgentAnswer`, `PairwiseGame`
- **Results** (`ragelo/types/results.py`): `EvaluatorResult`, `RetrievalEvaluatorResult`, `AnswerEvaluatorResult`, `PairwiseGameEvaluatorResult`
- **LLM answer schemas** (`ragelo/types/answer_formats.py`): Pydantic models for structured LLM outputs
- **Configs** (`ragelo/types/configurations/`): Pydantic config classes per component, resolved via `get_config_class()` introspection

### Experiment Orchestration

`Experiment` (`ragelo/types/experiment.py`) is the central orchestrator: loads queries/documents/answers from CSV, manages evaluation state with caching to avoid redundant LLM calls, and persists to JSON/JSONL.

### Prompt Templating

Jinja2 templates for all LLM prompts. Available context variables: `{{ query.query }}`, `{{ document.text }}`, `{{ answer.text }}`, `{{ game.agent_a_answer.text }}`. Extra CSV columns become metadata: `{{ query.metadata.column_name }}`.

### CLI

Typer-based CLI (`ragelo/cli/`). Entry point: `ragelo = "ragelo.cli:app"`. Subcommands: `run-all`, `retrieval-evaluator <type>`, `answer-evaluator <type>`, `benchmark <dataset>` (documented in `ragelo/benchmarks/README.md`). A command takes one config object and is decorated with `@config_command` (`ragelo/cli/args.py`), which gives Typer one parameter per field of that config, with the default and the help from its `Field(description=...)`.

## Code Style (Mandatory)

The codebase must read as if one person wrote it. **Find the existing pattern first, then follow it.** Never introduce a novel approach when an established one exists.

### Python

**Imports — absolute and top-level only:**
- ✅ `from ragelo.types.configurations import BaseEvaluatorConfig`
- ❌ `from .configurations import BaseEvaluatorConfig` (relative imports)
- ❌ `from ..types import BaseEvaluatorConfig` (relative imports)
- ❌ Imports inside function bodies — always import at module top. Deferred imports hide dependencies and break tooling.
- Use `TYPE_CHECKING` blocks for forward references only.

**Private methods — single underscore:**
- ✅ `def _build_message(self, ...)` (single underscore — matches existing codebase)
- Public methods use no prefix: `def evaluate(self, ...)`
- This project uses single-underscore private methods throughout. Follow the existing convention.

**Comments and docstrings — minimal:**
- No docstrings for self-explanatory functions. If the function signature tells you everything, adding a docstring is noise.
- No comments that restate what the code does.
- Complex algorithms or non-obvious business rules may warrant brief comments.
- CLI `Field(description=...)` serves as documentation for user-facing parameters — keep those descriptive.

**Class design:**
- Single responsibility — one class, one job.
- Use composition over inheritance (except the evaluator hierarchy, which uses inheritance deliberately).
- Config objects are separate Pydantic models, not embedded logic.

**Pydantic conventions:**
- All config classes inherit from `BaseConfig` or its subclasses.
- Use `Field(default=..., description="...")` for all config fields.
- Use `@field_validator` for validation logic.
- Use `ConfigDict(arbitrary_types_allowed=True)` when needed (e.g., Jinja2 `Template` fields).

**Async patterns:**
- A public method that calls an LLM or a retriever has two forms with the same arguments: `name` and `name_async`. The code is in the async one. `tests/unit/test_async_methods.py` lists the pairs.
- Sync wrappers use `call_async_fn()` from `ragelo/utils.py` — never call `asyncio.run()` directly.
- Bounded concurrency via `asyncio.Semaphore` with `n_threads`.

### The Chameleon Principle

Before writing any code, search for how the same problem is already solved in the codebase:
- **Naming**: Match existing conventions (e.g., factory functions are `get_<component>()`).
- **Error handling**: Use the established exception patterns.
- **Config patterns**: Follow the existing `BaseConfig` → `Component-specific Config` hierarchy.
- **File organization**: New evaluators go in their subsystem's directory with matching `__init__.py` exports.
- **Abstraction level**: If similar features use the factory pattern, don't bypass it.

If you can't find an existing pattern, that's a signal to ask before inventing one.

## Testing

### Approach

- Use `pytest` with `pytest-asyncio` and `pytest-mock`.
- `MockLLMProvider` in `tests/conftest.py` returns deterministic responses based on the requested Pydantic schema — use it for all evaluator tests.
- The `experiment` fixture loads test data from `tests/data/` (2 queries, 4 docs, 2 agents) — prefer using it over creating ad-hoc test data.
- `tests/unit/test_readme.py` runs every Python example in the README with a fake judge. An example must run after the ones above it.
- Tests that call a real API have the marker `requires_anthropic` or `requires_typesafe`. They only run with `--runanthropic` or `--runtypesafe`.

### Style

- Focus on testing critical behavior, not implementation details.
- Prefer a few high-signal cases over exhaustive/obvious ones. Cover the main success path plus 1–2 meaningful failure/edge paths.
- When several cases exercise the same behavior, combine them into a single representative test or use parametrize instead of one test per micro-variant.
- Class-based test organization: `TestRetrievalEvaluator`, `TestAnswerEvaluators`, etc.
- Never test private methods directly.
- Avoid monkeypatching — the codebase uses dependency injection (configs, LLM providers as constructor parameters). If you need to patch, the design may need refactoring.

## Adding a New Evaluator

Every evaluator follows the same 5-step pattern. The system is designed so that once these steps are done, the evaluator is automatically available via the factory function and CLI — no wiring code needed.

### Step 1: Register the type enum

Add the evaluator name to the corresponding `StrEnum` in `ragelo/types/types.py`:

```python
class RetrievalEvaluatorTypes(StrEnum):
    # ... existing ...
    MY_EVALUATOR = "my_evaluator"
```

### Step 2: Create a config class

Add a config in the appropriate file under `ragelo/types/configurations/` (`retrieval_evaluator_configs.py` or `answer_evaluator_configs.py`). Inherit from the correct base:

```python
class MyEvaluatorConfig(BaseRetrievalEvaluatorConfig):
    evaluator_name: str | RetrievalEvaluatorTypes = RetrievalEvaluatorTypes.MY_EVALUATOR
    custom_param: str = Field(description="Describe for CLI auto-generation")
```

Config hierarchy:
```
BaseConfig
└── BaseEvaluatorConfig
    ├── BaseRetrievalEvaluatorConfig  → for retrieval evaluators
    └── BaseAnswerEvaluatorConfig     → for answer evaluators
```

Every `Field(description=...)` becomes a CLI parameter automatically — keep descriptions user-facing and clear.

### Step 3: Define an answer format (if needed)

If the evaluator needs a custom LLM response schema beyond the defaults (`RetrievalEvaluationAnswer`, `AnswerEvaluationAnswer`, `PairwiseEvaluationAnswer`), add a Pydantic model in `ragelo/types/answer_formats.py`:

```python
class MyEvaluationAnswer(EvaluationAnswer):
    reasoning: str
    score: float
    custom_field: str
```

Set it as `answer_format` on the evaluator. If its evaluations must load as this class, give it its own `answer_format` tag and add it to `answer_formats` on the result class in `ragelo/types/results.py`. Otherwise they load as the closest built-in format, with the extra fields as attributes.

### Step 4: Implement the evaluator

Create a new file in the evaluator's subsystem directory (e.g., `ragelo/evaluators/retrieval_evaluators/my_evaluator.py`). Use the `@register` decorator:

```python
@RetrievalEvaluatorFactory.register(RetrievalEvaluatorTypes.MY_EVALUATOR)
class MyEvaluator(BaseRetrievalEvaluator):
    config: MyEvaluatorConfig
    system_prompt = string_to_template("You are ...")
    user_prompt = string_to_template("Query: {{ query.query }}\nDocument: {{ document.text }}")
```

**What to override (and what not to):**

| Method | Override when... |
|---|---|
| `system_prompt` / `user_prompt` | Always — defines the evaluator's behavior |
| `_build_message()` | You need to inject extra context into templates (e.g., config fields) |
| `_process_answer()` | You need post-processing of LLM output (e.g., aggregation, score normalization) |
| `answer_format` | You use a custom answer format |
| `_evaluate_prompts()` | Almost never. The base class handles LLM calls, caching, and errors |

For answer evaluators, the equivalent pairwise method is `_build_message_pairwise()`.

**Minimal evaluator** (prompts only — everything else inherited):
```python
@RetrievalEvaluatorFactory.register(RetrievalEvaluatorTypes.MY_EVALUATOR)
class MyEvaluator(BaseRetrievalEvaluator):
    config: MyEvaluatorConfig
    system_prompt = string_to_template("...")
    user_prompt = string_to_template("{{ query.query }} ... {{ document.text }}")
```

**Evaluator with custom context** (override `_build_message`):
```python
@RetrievalEvaluatorFactory.register(RetrievalEvaluatorTypes.MY_EVALUATOR)
class MyEvaluator(BaseRetrievalEvaluator):
    config: MyEvaluatorConfig
    system_prompt = string_to_template("You are an expert in {{ domain }}...")
    user_prompt = string_to_template("{{ query.query }}\n{{ document.text }}")

    def _build_message(self, query: Query, document: Document) -> LLMInputPrompt:
        context = {"query": query, "document": document, "domain": self.config.custom_param}
        return LLMInputPrompt(
            system_prompt=self.system_prompt.render(**context),
            user_message=self.user_prompt.render(**context),
        )
```

### Step 5: Export in `__init__.py`

Add the import and `__all__` entry in the subsystem's `__init__.py` (e.g., `ragelo/evaluators/retrieval_evaluators/__init__.py`):

```python
from ragelo.evaluators.retrieval_evaluators.my_evaluator import MyEvaluator

__all__ = [..., "MyEvaluator"]
```

The evaluator is now usable:
```python
evaluator = get_retrieval_evaluator("my_evaluator", llm_provider=provider, custom_param="value")
```

## Self-Improvement

When you complete a task and realize you made a mistake that could have been avoided with better instructions in this file, **append a concise note** to the "Lessons Learned" section below. Keep entries specific and actionable.

## Lessons Learned

<!-- Add entries here when you discover something that would have prevented a mistake -->
- The RDNAM retrieval evaluator is registered as `"RDNAM"` (uppercase), unlike every other evaluator name. A new evaluator config is only proven once it has gone through `evaluate_experiment`: `evaluate()` skips the result type check in `Query.add_evaluation`.
