import inspect
import re
from collections.abc import Mapping
from textwrap import shorten
from typing import Any

from pydantic.fields import FieldInfo
from rich.console import Console
from rich.table import Column, Table

from ragelo.evaluators.answer_evaluators import AnswerEvaluatorFactory
from ragelo.evaluators.base_evaluator import BaseEvaluator
from ragelo.evaluators.retrieval_evaluators import RetrievalEvaluatorFactory
from ragelo.types.configurations import BaseEvaluatorConfig


def describe_evaluators(name: str | None = None) -> None:
    """Prints the evaluators, or the options of one."""
    evaluators: dict[str, Mapping[Any, type[BaseEvaluator]]] = {
        "retrieval": RetrievalEvaluatorFactory.registry,
        "answer": AnswerEvaluatorFactory.registry,
    }
    if name is None:
        tables = [_build_evaluator_table(kind, by_name) for kind, by_name in evaluators.items()]
    else:
        tables = [
            _build_option_table(kind, name, by_name[name]) for kind, by_name in evaluators.items() if name in by_name
        ]
    if not tables:
        names = sorted({*evaluators["retrieval"], *evaluators["answer"]}, key=str.lower)
        raise ValueError(f"{name!r} is not one of the evaluators: {', '.join(names)}")
    Console(markup=False, emoji=False).print(*tables, sep="\n")


def _build_evaluator_table(kind: str, evaluators: Mapping[Any, type[BaseEvaluator]]) -> Table:
    table = Table("Name", "Description", "Required options", title=f"get_{kind}_evaluator(name)")
    for name, evaluator in sorted(evaluators.items(), key=lambda item: item[0].lower()):
        fields = evaluator.get_config_class().model_fields
        required = [option for option, field in fields.items() if field.is_required()]
        table.add_row(name, _summarize(evaluator), ", ".join(required))
    return table


def _build_option_table(kind: str, name: str, evaluator: type[BaseEvaluator]) -> Table:
    option_column = Column("Option", no_wrap=True)
    table = Table(option_column, "Type and default", "Description", title=f'get_{kind}_evaluator("{name}")')
    fields = evaluator.get_config_class().model_fields
    for option in sorted(fields, key=lambda o: (not fields[o].is_required(), o in BaseEvaluatorConfig.model_fields)):
        if option not in ("evaluator_name", "llm_provider_name"):
            table.add_row(option, _format_type(fields[option]), fields[option].description)
    return table


def _summarize(evaluator: type[BaseEvaluator]) -> str:
    first_paragraph = inspect.cleandoc(evaluator.__doc__ or "").split("\n\n")[0]
    return " ".join(first_paragraph.split())


def _format_type(field: FieldInfo) -> str:
    name = re.sub(r"\w+\.", "", inspect.formatannotation(field.annotation))
    if field.is_required():
        return f"{name}, required"
    return f"{name} = {shorten(repr(field.get_default(call_default_factory=True)), 60)}"
