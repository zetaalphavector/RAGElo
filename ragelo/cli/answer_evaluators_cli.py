import typer

from ragelo import Experiment, get_answer_evaluator, get_retrieval_evaluator
from ragelo.cli.args import config_command
from ragelo.cli.utils import get_cli_llm_provider, get_path
from ragelo.logger import configure_logging
from ragelo.types.configurations.cli_configs import CLIPairwiseDomainExpertEvaluatorConfig, CLIPairwiseEvaluatorConfig
from ragelo.types.types import RetrievalEvaluatorTypes

app = typer.Typer()


@app.command()
@config_command
def pairwise(config: CLIPairwiseEvaluatorConfig):
    """Compares the answers of two agents to the same query, for all the queries.

    Example:
    ragelo answer-evaluator pairwise queries.csv documents.csv answers.csv
    """
    configure_logging(level="INFO", rich=config.rich_print)
    llm_provider = get_cli_llm_provider(config.llm_provider_name, config.model_dump())

    queries_csv_file = get_path(config.data_dir, config.queries_csv_file)
    documents_file = get_path(config.data_dir, config.documents_csv_file)
    answers_file = get_path(config.data_dir, config.answers_csv_file)
    output_file = get_path(config.data_dir, config.output_file, check_exists=False) if config.output_file else None

    experiment = Experiment(
        experiment_name=config.experiment_name,
        save_path=output_file,
        queries_csv_path=queries_csv_file,
        documents_csv_path=documents_file,
        answers_csv_path=answers_file,
        show_results=config.show_results,
        clear_evaluations=config.force,
        rich_print=config.rich_print,
    )

    if config.add_reasoning:
        reasoner_evaluator = get_retrieval_evaluator(
            RetrievalEvaluatorTypes.REASONER,
            llm_provider=llm_provider,
            rich_print=config.rich_print,
            show_results=config.show_results,
        )
        reasoner_evaluator.evaluate_experiment(experiment)
        config.include_relevance_score = True
        config.include_raw_documents = False
    else:
        config.include_relevance_score = False
        config.include_raw_documents = True

    evaluator = get_answer_evaluator(config=config, llm_provider=llm_provider)
    evaluator.evaluate_experiment(experiment)
    experiment.save(output_file)


@app.command()
@config_command
def expert_pairwise(config: CLIPairwiseDomainExpertEvaluatorConfig):
    """Compares the answers of two agents to the same query. The judge acts as an expert in the field of `--expert-in`.

    Example:
    ragelo answer-evaluator expert-pairwise queries.csv documents.csv answers.csv --expert-in Chemistry
    """
    configure_logging(level="INFO", rich=config.rich_print)

    llm_provider = get_cli_llm_provider(config.llm_provider_name, config.model_dump())

    queries_csv_file = get_path(config.data_dir, config.queries_csv_file)
    documents_file = get_path(config.data_dir, config.documents_csv_file)
    answers_file = get_path(config.data_dir, config.answers_csv_file)
    output_file = get_path(config.data_dir, config.output_file, check_exists=False) if config.output_file else None

    experiment = Experiment(
        experiment_name=config.experiment_name,
        save_path=output_file,
        queries_csv_path=queries_csv_file,
        documents_csv_path=documents_file,
        answers_csv_path=answers_file,
        show_results=config.show_results,
        clear_evaluations=config.force,
        rich_print=config.rich_print,
    )

    if config.add_reasoning:
        reasoner_evaluator = get_retrieval_evaluator(
            RetrievalEvaluatorTypes.REASONER,
            llm_provider=llm_provider,
            rich_print=config.rich_print,
            show_results=config.show_results,
            use_progress_bar=config.use_progress_bar,
        )
        reasoner_evaluator.evaluate_experiment(experiment)
        config.include_relevance_score = True

    evaluator = get_answer_evaluator(config=config, llm_provider=llm_provider)
    evaluator.evaluate_experiment(experiment)
    experiment.save(output_file)
