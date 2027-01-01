import logging

import rich
from rich.text import Text

from ragelo.types.results import (
    AnswerEvaluatorResult,
    EloTournamentResult,
    EvaluatorResult,
    PairwiseGameEvaluatorResult,
    RetrievalComparisonResult,
    RetrievalEvaluatorResult,
)

logger = logging.getLogger(__name__)


def _print(rich_print: bool, title: str, text: object = "", style: str = "") -> None:
    """Prints a line. Only the title has a style."""
    if rich_print:
        rich.print(Text.assemble((title, style), str(text)))
    else:
        print(f"{title}{text}")


def render_evaluation(evaluation: EvaluatorResult | EloTournamentResult, rich_print: bool = True) -> None:
    if isinstance(evaluation, EloTournamentResult):
        _print(rich_print, "------- Agents Elo Ratings -------", style="bold white")
        for agent, rating in sorted(evaluation.scores.items(), key=lambda item: item[1], reverse=True):
            _print(
                rich_print, f"{agent:<15}", f": {rating:.1f}(±{evaluation.std_dev.get(agent, 0):.1f})", "bold white"
            )
        _print(rich_print, "± shows how much the rating changes with the order of the games.")
        return
    fields = {"🔎 Query ID": evaluation.qid}
    if isinstance(evaluation, RetrievalEvaluatorResult):
        fields["📜 Document ID"] = evaluation.did
    elif isinstance(evaluation, AnswerEvaluatorResult):
        fields["👤 Agent"] = evaluation.agent
    elif isinstance(evaluation, PairwiseGameEvaluatorResult):
        fields |= {"👤 Agent A": evaluation.agent_a, "👤 Agent B": evaluation.agent_b}
    fields["Parsed Answer"] = evaluation.strigify_answer()
    for name, value in fields.items():
        _print(rich_print, name, f": {value}", "bold blue")
    _print(rich_print, "")


def render_retrieval_summary(
    results: dict[str, dict[str, float]],
    metrics: list[str],
    relevance_threshold: int = 0,
    rich_print: bool = True,
) -> None:
    if not results:
        logger.warning(
            "No retrieval scores to report: no agent retrieved any document. Documents carry the "
            "agents that retrieved them in `retrieved_by`, so this is what an empty run looks like."
        )
        return
    agent_width = max(len(name) for name in ("Agent Name", *results)) + 3
    metric_width = max(len(metric) for metric in metrics)
    _print(rich_print, "--- Retrieval Scores ---", style="bold cyan")
    if relevance_threshold > 0:
        _print(rich_print, f"Relevance threshold: {relevance_threshold}", style="bold yellow")
    header = "\t".join(f"{metric:<{metric_width}}" for metric in metrics)
    _print(rich_print, f"{'Agent Name':<{agent_width}}{header}", style="bold magenta")
    for agent, scores in sorted(results.items(), key=lambda item: item[1][metrics[0]], reverse=True):
        row = "\t".join(f"{scores[metric]:<{metric_width},.4f}" for metric in metrics)
        _print(rich_print, f"{agent:<{agent_width}}", row, "bold white")


def render_retrieval_comparison(result: RetrievalComparisonResult, rich_print: bool = True) -> None:
    if not result.metrics:
        return
    metric_width = max(len(name) for name in result.metrics) + 3
    agent_width = max(len(result.agent_a), len(result.agent_b), 8) + 3
    _print(rich_print, f"--- Retrieval Comparison: {result.agent_a} vs {result.agent_b} ---", style="bold cyan")
    _print(rich_print, f"delta and W/T/L read as {result.agent_b} minus {result.agent_a}", style="dim")
    header = (
        f"{'Metric':<{metric_width}}{result.agent_a:<{agent_width}}{result.agent_b:<{agent_width}}"
        f"{'delta':<10}{'W/T/L':<12}{'p-value':<10}"
    )
    _print(rich_print, header, style="bold magenta")
    for name, comparison in result.metrics.items():
        row = (
            f"{comparison.mean_a:<{agent_width}.4f}{comparison.mean_b:<{agent_width}.4f}"
            f"{comparison.delta:<+10.4f}{f'{comparison.wins}/{comparison.ties}/{comparison.losses}':<12}"
            f"{comparison.p_value:<10.4f}"
        )
        _print(rich_print, f"{name:<{metric_width}}", row)


def render_failed_evaluations(total_evaluations: int, failed_evaluations: int, rich_print: bool = True) -> None:
    _print(rich_print, "✅ Done!")
    if failed_evaluations > 0:
        _print(rich_print, f"Failed evaluations: {failed_evaluations}", style="bold red")
    _print(rich_print, f"Total evaluations: {total_evaluations}", style="bold green")
