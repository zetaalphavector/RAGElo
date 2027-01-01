import logging

from rich.console import Console
from rich.logging import RichHandler


def configure_logging(level: int | str = "WARNING", *, rich: bool = True) -> None:
    """Sets how RAGElo prints its log messages.

    Args:
        level: The lowest level to print, such as "INFO" or `logging.INFO`.
        rich: Whether to print with colors.
    """
    if isinstance(level, str):
        numeric_level = logging.getLevelName(level.upper())
        level = numeric_level if isinstance(numeric_level, int) else logging.WARNING

    if rich:
        console = Console(soft_wrap=True, width=10_000)
        handler: logging.Handler = RichHandler(console=console, rich_tracebacks=True, show_time=False, show_path=False)
        handler.setFormatter(logging.Formatter("%(message)s"))
    else:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    lib_logger = logging.getLogger("ragelo")
    lib_logger.setLevel(level)
    lib_logger.handlers = [handler]
