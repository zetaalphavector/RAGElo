from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ragelo import Experiment
from ragelo.llm_providers.base_llm_provider import BaseLLMProvider, get_llm_provider, split_llm_provider_kwargs
from ragelo.logger import configure_logging
from ragelo.types.configurations.cli_configs import CLIConfig, CLIEvaluatorConfig


def open_experiment(config: CLIEvaluatorConfig | CLIConfig, with_answers: bool = True) -> Experiment:
    """Opens the experiment with the data in the CSV files.

    Raises:
        FileNotFoundError: If a CSV file does not exist.
    """
    configure_logging(level="INFO", rich=config.rich_print)
    data_dir = Path(config.data_dir).resolve()
    csv_paths = {
        "queries_csv_path": data_dir / config.queries_csv_file,
        "documents_csv_path": data_dir / config.documents_csv_file,
    }
    if with_answers:
        csv_paths["answers_csv_path"] = data_dir / config.answers_csv_file
    for path in csv_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"There is no file {path}")
    return Experiment(
        experiment_name=config.experiment_name,
        save_path=data_dir / config.output_file if config.output_file else None,
        show_results=config.show_results,
        clear_evaluations=config.force,
        rich_print=config.rich_print,
        **{name: str(path) for name, path in csv_paths.items()},  # type: ignore[arg-type]
    )


def config_kwargs(config_class: type[BaseModel], cli_kwargs: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cli_kwargs.items() if k in config_class.model_fields}


def get_cli_llm_provider(name: str, cli_kwargs: dict[str, Any]) -> BaseLLMProvider:
    provider_kwargs, _ = split_llm_provider_kwargs(name, cli_kwargs)
    return get_llm_provider(name, **{option: value for option, value in provider_kwargs.items() if value is not None})
