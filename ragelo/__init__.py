"""CLI for automatically evaluating Retrieval Augmented Generation (RAG) models."""

from importlib.metadata import version

from ragelo.agent_rankers.base_agent_ranker import get_agent_ranker
from ragelo.evaluators.answer_evaluators import AnswerEvaluatorFactory, get_answer_evaluator
from ragelo.evaluators.describe import describe_evaluators
from ragelo.evaluators.retrieval_evaluators import RetrievalEvaluatorFactory, get_retrieval_evaluator
from ragelo.generators import RubricGenerator, get_rubric_generator
from ragelo.llm_providers.base_llm_provider import get_llm_provider
from ragelo.logger import configure_logging
from ragelo.retrievers import FileRetriever, NamespacedRetriever, RetrievedDocument, Retriever, RunFile
from ragelo.types import AgentAnswer, ChatMessage, Criterion, Document, EvaluationAnswer, Experiment, Query, ToolCall

__all__ = [
    "AgentAnswer",
    "AnswerEvaluatorFactory",
    "ChatMessage",
    "Criterion",
    "Document",
    "EvaluationAnswer",
    "Experiment",
    "FileRetriever",
    "NamespacedRetriever",
    "Query",
    "RetrievalEvaluatorFactory",
    "RetrievedDocument",
    "Retriever",
    "RubricGenerator",
    "RunFile",
    "ToolCall",
    "configure_logging",
    "describe_evaluators",
    "get_agent_ranker",
    "get_answer_evaluator",
    "get_llm_provider",
    "get_retrieval_evaluator",
    "get_rubric_generator",
]

__version__ = version("ragelo")
__app_name__ = "ragelo"
__author__ = "Zeta Alpha"
__email__ = "camara@zeta-alpha.com"
__description__ = "CLI for automatically evaluating Retrieval Augmented Generation (RAG) models."
