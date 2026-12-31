import typer

from ragelo import get_answer_evaluator, get_retrieval_evaluator
from ragelo.cli.args import config_command
from ragelo.cli.utils import get_cli_llm_provider, open_experiment
from ragelo.types.configurations.cli_configs import CLIPairwiseDomainExpertEvaluatorConfig, CLIPairwiseEvaluatorConfig
from ragelo.types.results import EvaluatorResult

app = typer.Typer()


@app.command()
@config_command
def pairwise(config: CLIPairwiseEvaluatorConfig):
    """Compares the answers of two agents to the same query, for all the queries.

    Example:
    ragelo answer-evaluator pairwise queries.csv documents.csv answers.csv
    """
    _compare_answers(config)


@app.command()
@config_command
def expert_pairwise(config: CLIPairwiseDomainExpertEvaluatorConfig):
    """Compares the answers of two agents to the same query. The judge acts as an expert in the field of `--expert-in`.

    Example:
    ragelo answer-evaluator expert-pairwise queries.csv documents.csv answers.csv --expert-in Chemistry
    """
    _compare_answers(config)


def _compare_answers(config: CLIPairwiseEvaluatorConfig | CLIPairwiseDomainExpertEvaluatorConfig) -> None:
    experiment = open_experiment(config)
    llm_provider = get_cli_llm_provider(config.llm_provider_name, config.model_dump())
    failures: list[EvaluatorResult] = []
    if config.add_reasoning:
        reasoner = get_retrieval_evaluator(
            "reasoner",
            llm_provider=llm_provider,
            n_threads=config.n_threads,
            force=config.force,
            rich_print=config.rich_print,
            show_results=config.show_results,
            use_progress_bar=config.use_progress_bar,
        )
        failures += reasoner.evaluate_experiment(experiment)
        config = config.model_copy(update={"retrieval_evaluator_name": reasoner.name})
    evaluator = get_answer_evaluator(config=config, llm_provider=llm_provider)
    failures += evaluator.evaluate_experiment(experiment)
    experiment.save()
    if failures:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
