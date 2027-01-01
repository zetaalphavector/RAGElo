import logging
import subprocess
import sys

import pytest
from rich.logging import RichHandler

from ragelo.logger import configure_logging

ADD_TWO_TEXTS = """
from ragelo import Experiment

experiment = Experiment("logs", save_on_disk=False)
experiment.add_query("What is the capital of Brazil?", query_id="q0")
for text in ("Brasília", {second!r}):
    experiment.add_agent_answer(text, agent="agent1", query_id="q0")
    experiment.add_retrieved_doc(text, query_id="q0", doc_id="doc1")
"""


@pytest.fixture
def lib_logger():
    logger = logging.getLogger("ragelo")
    handlers, level = logger.handlers, logger.level
    logger.handlers = []
    yield logger
    logger.handlers = handlers
    logger.setLevel(level)


def test_the_last_configuration_is_used(lib_logger):
    configure_logging(level="INFO")
    assert [type(handler) for handler in lib_logger.handlers] == [RichHandler]

    configure_logging(level="DEBUG", rich=False)
    assert [type(handler) for handler in lib_logger.handlers] == [logging.StreamHandler]
    assert lib_logger.level == logging.DEBUG


@pytest.mark.parametrize("second, is_warned", [("Rio de Janeiro", True), ("Brasília", False)])
def test_an_ignored_text_is_reported_without_configuration(second, is_warned):
    script = ADD_TWO_TEXTS.format(second=second)
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert ("agent1" in run.stderr, "doc1" in run.stderr) == (is_warned, is_warned)
