from typing import Annotated

import typer

from ragelo import describe_evaluators, get_agent_ranker, get_answer_evaluator, get_retrieval_evaluator
from ragelo.cli.answer_evaluators_cli import app as answer_evaluator_app
from ragelo.cli.args import config_command
from ragelo.cli.benchmark_cli import app as benchmark_app
from ragelo.cli.retrieval_evaluator_cli import app as retrieval_evaluator_app
from ragelo.cli.utils import config_kwargs, get_cli_llm_provider, open_experiment
from ragelo.types import CLIConfig, EloAgentRankerConfig, PairwiseEvaluatorConfig, ReasonerEvaluatorConfig

app = typer.Typer()


app.add_typer(retrieval_evaluator_app, name="retrieval-evaluator")
app.add_typer(answer_evaluator_app, name="answer-evaluator")
app.add_typer(benchmark_app, name="benchmark")


@app.command(name="describe-evaluators")
def describe(name: Annotated[str | None, typer.Argument(help="Prints the options of this evaluator.")] = None):
    """Prints the evaluators, or the options of one."""
    describe_evaluators(name)


@app.command()
@config_command
def run_all(config: CLIConfig):
    """Evaluates the documents and the answers, and then ranks the agents."""
    experiment = open_experiment(config)
    kwargs = config.model_dump()
    llm_provider = get_cli_llm_provider(config.llm_provider_name, kwargs)
    retrieval_evaluator = get_retrieval_evaluator(
        "reasoner", llm_provider=llm_provider, **config_kwargs(ReasonerEvaluatorConfig, kwargs)
    )
    answers_evaluator = get_answer_evaluator(
        "pairwise",
        llm_provider=llm_provider,
        retrieval_evaluator_name="reasoner",
        **config_kwargs(PairwiseEvaluatorConfig, kwargs),
    )
    ranker = get_agent_ranker("elo", evaluator_name="pairwise", **config_kwargs(EloAgentRankerConfig, kwargs))

    failures = [
        *retrieval_evaluator.evaluate_experiment(experiment),
        *answers_evaluator.evaluate_experiment(experiment),
    ]
    ranker.run(experiment=experiment)
    experiment.save()
    if failures:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
