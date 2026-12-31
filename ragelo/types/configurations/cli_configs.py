from pathlib import Path
from typing import Annotated

import typer
from jinja2 import Template
from pydantic import AliasChoices, Field

from ragelo.types.configurations.answer_evaluator_configs import (
    PairwiseDomainExpertEvaluatorConfig,
    PairwiseEvaluatorConfig,
)
from ragelo.types.configurations.base_configs import BaseConfig
from ragelo.types.configurations.benchmark_configs import BenchmarkDatasetConfig, TrecRag24AnswersDatasetConfig
from ragelo.types.configurations.retrieval_evaluator_configs import (
    DomainExpertEvaluatorConfig,
    RDNAMEvaluatorConfig,
    ReasonerEvaluatorConfig,
)

Positional = Annotated[str, typer.Argument()]


class BaseCLIConfig(BaseConfig):
    experiment_name: str = Field(
        default="experiment",
        description="The name of the experiment. It is also used in the names of its files.",
    )
    data_dir: str = Field(
        default="data",
        description="The directory where the data is stored.",
    )
    queries_csv_file: Positional = Field(
        default="queries.csv",
        description="The CSV file with the queries. It needs these columns: "
        "qid, query. The other columns are metadata.",
    )
    show_results: bool = Field(
        default=True,
        description="Whether to print the results.",
        validation_alias=AliasChoices("show_results", "verbose"),
    )
    output_file: str | None = Field(
        default=None,
        description="The JSON file for the experiment. The evaluations go to another file in the same folder.",
    )
    rich_print: bool = Field(
        default=True,
        description="Whether to print with colors.",
    )
    model: str | None = Field(
        default=None,
        description="The model to use for the LLM. The openai provider has a default. The vercel and ollama "
        "providers need one, such as anthropic/claude-haiku-4-5 or llama3.1.",
    )


class CLIEvaluatorConfig(BaseCLIConfig):
    documents_csv_file: Positional = Field(
        default="documents.csv",
        description=(
            "The CSV file with the documents. It needs these columns: "
            "qid, did, document. The other columns are metadata."
        ),
    )
    answers_csv_file: Positional = Field(
        default="answers.csv",
        description="The CSV file with the answers. It needs these columns: "
        "qid, agent, answer. The other columns are metadata. Not used by the retrieval evaluators.",
    )


class CLIDomainExpertEvaluatorConfig(CLIEvaluatorConfig, DomainExpertEvaluatorConfig):
    user_prompt: Template | None = None


class CLIReasonerEvaluatorConfig(CLIEvaluatorConfig, ReasonerEvaluatorConfig):
    user_prompt: Template | None = None


class CLIRDNAMEvaluatorConfig(CLIEvaluatorConfig, RDNAMEvaluatorConfig):
    user_prompt: Template | None = None


class CLIAnswerEvaluatorConfig(CLIEvaluatorConfig):
    add_reasoning: bool = Field(
        default=False,
        description="Evaluate the documents with the `reasoner` evaluator first, and add the results to the "
        "prompts of the games.",
    )
    include_raw_documents: bool = Field(
        default=True,
        description="Whether to include the text of the documents in the prompt.",
    )


class CLIPairwiseDomainExpertEvaluatorConfig(CLIAnswerEvaluatorConfig, PairwiseDomainExpertEvaluatorConfig):
    pass


class CLIPairwiseEvaluatorConfig(CLIAnswerEvaluatorConfig, PairwiseEvaluatorConfig):
    pass


class CLIConfig(BaseCLIConfig):
    documents_csv_file: Positional = Field(
        default="documents.csv",
        description="The CSV file with the documents. It needs these columns: "
        "qid, did, document. The other columns are metadata.",
    )
    answers_csv_file: Positional = Field(
        default="answers.csv",
        description="The CSV file with the answers. It needs these columns: "
        "qid, agent, answer. The other columns are metadata.",
    )

    n_games_per_query: int = Field(
        default=100,
        ge=1,
        description="The maximum number of games for each query. Each game needs two LLM calls, one for each order of "
        "the answers.",
    )
    initial_score: int = Field(default=1000, description="The initial Elo score for each agent")
    elo_k: int = Field(default=32, description="The K factor for the Elo ranking algorithm")


class CLIBenchmarkConfig(BenchmarkDatasetConfig):
    models: list[str] | None = Field(default=None, description="The models to use.")
    evaluators: list[str] | None = Field(
        default=None,
        description="The evaluators to use. A retrieval dataset takes the names in "
        "ragelo/benchmarks/variants.py, the others take the name of a pairwise answer evaluator.",
    )
    prices: list[str] | None = Field(
        default=None,
        description="MODEL=INPUT,OUTPUT,CACHED in USD per million tokens. Without it only the tokens are reported.",
    )
    output_dir: Path | None = Field(
        default=None,
        description="The directory where the judgments are cached. Defaults to benchmarks/results/<dataset>.",
    )
    tag: str = Field(default="", description="Suffix of the experiment names, to evaluate again beside an old cache.")
    n_threads: int = Field(default=16, ge=1, description="The number of parallel LLM calls to use for the evaluation.")


class CLITrecRag24AnswersBenchmarkConfig(CLIBenchmarkConfig, TrecRag24AnswersDatasetConfig):
    pass
