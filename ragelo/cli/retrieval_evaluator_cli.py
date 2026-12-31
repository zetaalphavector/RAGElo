import typer

from ragelo import Experiment, get_retrieval_evaluator
from ragelo.cli.args import config_command
from ragelo.cli.utils import get_cli_llm_provider, get_path
from ragelo.logger import configure_logging
from ragelo.types.configurations.cli_configs import (
    CLIDomainExpertEvaluatorConfig,
    CLIRDNAMEvaluatorConfig,
    CLIReasonerEvaluatorConfig,
)
from ragelo.types.types import RetrievalEvaluatorTypes

app = typer.Typer()


@app.command()
@config_command
def domain_expert(config: CLIDomainExpertEvaluatorConfig):
    """Scores how relevant each document is to its query. The judge acts as an expert in the field of `--expert-in`.

    Example:
    ragelo retrieval-evaluator domain-expert queries.csv documents.csv --expert-in Chemistry --company ChemCorp
    """
    configure_logging(level="INFO", rich=config.rich_print)
    llm_provider = get_cli_llm_provider(config.llm_provider_name, config.model_dump())

    queries_csv_file = get_path(config.data_dir, config.queries_csv_file)
    documents_file = get_path(config.data_dir, config.documents_csv_file)
    output_file = get_path(config.data_dir, config.output_file, check_exists=False) if config.output_file else None

    experiment = Experiment(
        experiment_name=config.experiment_name,
        save_path=output_file,
        queries_csv_path=queries_csv_file,
        documents_csv_path=documents_file,
        show_results=config.show_results,
        clear_evaluations=config.force,
        rich_print=config.rich_print,
    )

    evaluator = get_retrieval_evaluator(
        RetrievalEvaluatorTypes.DOMAIN_EXPERT, config=config, llm_provider=llm_provider
    )
    evaluator.evaluate_experiment(experiment)
    experiment.save(output_file)


@app.command()
@config_command
def reasoner(config: CLIReasonerEvaluatorConfig):
    """Scores how relevant each document is to its query. The judge also writes one sentence that explains the score."""
    configure_logging(level="INFO", rich=config.rich_print)

    queries_csv_file = get_path(config.data_dir, config.queries_csv_file)
    documents_file = get_path(config.data_dir, config.documents_csv_file)
    output_file = get_path(config.data_dir, config.output_file, check_exists=False) if config.output_file else None

    experiment = Experiment(
        experiment_name=config.experiment_name,
        save_path=output_file,
        queries_csv_path=queries_csv_file,
        documents_csv_path=documents_file,
        show_results=config.show_results,
        clear_evaluations=config.force,
        rich_print=config.rich_print,
    )

    llm_provider = get_cli_llm_provider(config.llm_provider_name, config.model_dump())
    evaluator = get_retrieval_evaluator(RetrievalEvaluatorTypes.REASONER, config=config, llm_provider=llm_provider)
    evaluator.evaluate_experiment(experiment)
    experiment.save(output_file)


@app.command()
@config_command
def rdnam(config: CLIRDNAMEvaluatorConfig):
    """Scores how relevant each document is to its query, with the prompt from the paper by Thomas et al. (2023),
    https://arxiv.org/abs/2309.10621.
    """
    configure_logging(level="INFO", rich=config.rich_print)
    queries_csv_file = get_path(config.data_dir, config.queries_csv_file)
    documents_file = get_path(config.data_dir, config.documents_csv_file)
    output_file = get_path(config.data_dir, config.output_file, check_exists=False) if config.output_file else None

    experiment = Experiment(
        experiment_name=config.experiment_name,
        save_path=output_file,
        queries_csv_path=queries_csv_file,
        documents_csv_path=documents_file,
        show_results=config.show_results,
        clear_evaluations=config.force,
        rich_print=config.rich_print,
    )

    llm_provider = get_cli_llm_provider(config.llm_provider_name, config.model_dump())
    evaluator = get_retrieval_evaluator(RetrievalEvaluatorTypes.RDNAM, config=config, llm_provider=llm_provider)
    evaluator.evaluate_experiment(experiment)
    experiment.save(output_file)


if __name__ == "__main__":
    app()
