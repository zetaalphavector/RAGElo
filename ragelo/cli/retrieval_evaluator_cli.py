import typer

from ragelo import get_retrieval_evaluator
from ragelo.cli.args import config_command
from ragelo.cli.utils import get_cli_llm_provider, open_experiment
from ragelo.types.configurations.cli_configs import (
    CLIDomainExpertEvaluatorConfig,
    CLIRDNAMEvaluatorConfig,
    CLIReasonerEvaluatorConfig,
)

app = typer.Typer()


@app.command()
@config_command
def domain_expert(config: CLIDomainExpertEvaluatorConfig):
    """Scores how relevant each document is to its query. The judge acts as an expert in the field of `--expert-in`.

    Example:
    ragelo retrieval-evaluator domain-expert queries.csv documents.csv --expert-in Chemistry --company ChemCorp
    """
    _evaluate_documents(config)


@app.command()
@config_command
def reasoner(config: CLIReasonerEvaluatorConfig):
    """Scores how relevant each document is to its query. The judge also writes one sentence that explains the score."""
    _evaluate_documents(config)


@app.command()
@config_command
def rdnam(config: CLIRDNAMEvaluatorConfig):
    """Scores how relevant each document is to its query, with the prompt from the paper by Thomas et al. (2023),
    https://arxiv.org/abs/2309.10621.
    """
    _evaluate_documents(config)


def _evaluate_documents(
    config: CLIDomainExpertEvaluatorConfig | CLIReasonerEvaluatorConfig | CLIRDNAMEvaluatorConfig,
) -> None:
    experiment = open_experiment(config, with_answers=False)
    llm_provider = get_cli_llm_provider(config.llm_provider_name, config.model_dump())
    evaluator = get_retrieval_evaluator(config=config, llm_provider=llm_provider)
    failures = evaluator.evaluate_experiment(experiment)
    experiment.save()
    if failures:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
