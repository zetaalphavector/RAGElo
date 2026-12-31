import itertools
import random
from typing import Any

from ragelo.evaluators.answer_evaluators.answer_context import add_context
from ragelo.evaluators.answer_evaluators.base_answer_evaluator import AnswerEvaluatorFactory, BaseAnswerEvaluator
from ragelo.types.answer_formats import EvaluationAnswer, PairwiseEvaluationAnswer
from ragelo.types.configurations import PairwiseEvaluatorConfig
from ragelo.types.evaluables import ChatMessage, Evaluable, PairwiseGame
from ragelo.types.formats import LLMInputPrompt
from ragelo.types.query import Query
from ragelo.types.results import PairwiseGameEvaluatorResult
from ragelo.types.types import AnswerEvaluatorTypes
from ragelo.utils import string_to_template


@AnswerEvaluatorFactory.register(AnswerEvaluatorTypes.PAIRWISE)
class PairwiseAnswerEvaluator(BaseAnswerEvaluator[PairwiseEvaluatorConfig, PairwiseGameEvaluatorResult]):
    """Compares two answers and picks the better one, or a tie. The judge also explains the choice."""

    config: PairwiseEvaluatorConfig
    pairwise = True
    _required_input = "a query with answers from two agents"
    answer_format: type[EvaluationAnswer] = PairwiseEvaluationAnswer
    result_type = PairwiseGameEvaluatorResult
    user_prompt_document = "[{did}] {doc}"
    user_prompt_annotation = "[{did}] {annotation}"
    user_prompt_document_and_annotation = "[{{ d.did }}] Content: {{ d.text }}\n Evaluation: {{ d.evaluation.answer }}"

    system_prompt = string_to_template("""
        Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants tasked to answer the question of a user, based on a set of documents retrieved by a search engine that may or may not be relevant to the question. 
        When available, answers will cite specific documents by placing their IDs into square brackets.
        {%- if doc and (annotation or reasoning) %}
        You will be provided with the text of each reference document and its relevance evaluation.
        {%- elif doc %}
        You will be provided with the text of each reference document.
        {%- elif annotation or reasoning %}
        For each cited document, you will be provided with its relevance evaluation.
        {%- endif %}
        {%- if annotation %}
        Each document is scored in a scale of 0 to 2, where:
            - 0: the document is not relevant to the query
            - 1: the document is somewhat relevant to the query
            - 2: the document is highly relevant to the query
        {%- endif %}

        You should choose the assistant that best answers the user's question.

        ## Evaluation Guidelines
        - Your evaluation should consider factors such as {{ factors }}.
        - Details are only useful if they answer the user question.
        - If an answer contains non-relevant details, it should not be preferred over one that only use relevant information.
        - Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision.
        - Do not allow the length of the responses to influence your evaluation.
        - Be as objective as possible.

        ## Workflow
        First, you should analyze each of the two {% if is_conversation %}conversations{% else %}answers{% endif %}, explaining whether or not each of them correctly answers the user's question, based on the relevant documents retrieved.
        Then, you should compare the two {% if is_conversation %}conversations{% else %}responses{% endif %} and provide a short explanation on their differences, explaining in which aspects each {% if is_conversation %}conversation{% else %}answer{% endif %} is better or worse than the other.

        ## Output Constraints
        - In any free-text field, refer to the assistants only as [[A]] and [[B]].
        - Do not use phrases such as first answer, second answer, former, latter, this answer, or that answer.
        - Keep answer_a_analysis focused only on [[A]].
        - Keep answer_b_analysis focused only on [[B]].
        - Put side-specific evidence into the structured strengths and weaknesses fields.
        - Keep winner_reasoning concise and focused on the deciding factor.

        After providing your explanation, output your final verdict by strictly following this format: "A" if assistant A is better, "B" if assistant B is better, or "C" for a tie.""")

    user_prompt = string_to_template("""
        [User Question]
        {{ query.query }}
        {%- if documents %}
        [Reference Documents]
        {%- for d in documents %}
        {%- set evaluation = d.evaluation and d.evaluation.answer %}
        {%- if doc and (annotation or reasoning) and evaluation %}
            Document ID: [{{ d.did }}]
            Content: {{ d.text }}
            Relevance:  {% if annotation %}{{ evaluation.score }}{% endif %}{% if annotation and reasoning %} - {% endif %}{% if reasoning %}{{ evaluation.reasoning }}{% endif %} 
        ------------------
        {%- elif doc %}
            [{{ d.did }}]: {{ d.text }}
        {%- elif (annotation or reasoning) and evaluation %}
            [{{d.did }}]  {% if annotation %}{{ evaluation.score }}{% endif %}{% if annotation and reasoning %} - {% endif %}{% if reasoning %}{{ evaluation.reasoning }}{% endif %} 
        {% endif -%}
        {% endfor %}
        {% endif -%}

        [The Start of {% if game.agent_a_answer.conversation %}Conversation with{% else %}Answer from{% endif %} Assistant A]
        {% if game.agent_a_answer.conversation -%}
        {% for msg in game.agent_a_answer.conversation %}{{ msg }}
        {% endfor -%}
        {% else -%}
            {{ game.agent_a_answer.text }}
        {% endif -%}
        [The End of {% if game.agent_a_answer.conversation %}Conversation with{% else %}Answer from{% endif %} Assistant A]

        [The Start of {% if game.agent_b_answer.conversation %}Conversation with{% else %}Answer from{% endif %} Assistant B]
        {% if game.agent_b_answer.conversation -%}
        {% for msg in game.agent_b_answer.conversation %}{{ msg }}
        {% endfor -%}
        {% else -%}
            {{ game.agent_b_answer.text }}
        {% endif -%}
        [The End of {% if game.agent_b_answer.conversation %}Conversation with{% else %}Answer from{% endif %} Assistant B]""")

    def _prepare_evaluables(self, query: Query) -> list[Evaluable]:
        """Returns up to `n_games_per_query` games, after adding missing ones.

        The games that this evaluator already evaluated come first.
        """
        pairs = [p for p in itertools.combinations(query.answers, 2) if query.get_pairwise_game(*p) is None]
        random.shuffle(pairs)
        for agent_a, agent_b in pairs[: max(0, self.config.n_games_per_query - len(query.pairwise_games))]:
            query.add_pairwise_game(agent_a, agent_b)
        games: list[Evaluable] = sorted(
            query.pairwise_games.values(), key=lambda game: self.name not in game.evaluations
        )
        return games[: self.config.n_games_per_query]

    @staticmethod
    def _get_conversation_prefix(conversation: list[ChatMessage] | None) -> list[ChatMessage]:
        if not conversation:
            return []
        last_user_idx = None
        for idx, message in enumerate(conversation):
            if message.sender.lower() == "user":
                last_user_idx = idx
        if last_user_idx is None:
            return conversation
        return conversation[: last_user_idx + 1]

    def _get_conversation_context(self, query: Query) -> list[ChatMessage]:
        """The turns leading up to the question, shared by every agent answering this query."""
        for answer in query.answers.values():
            if answer.conversation:
                return self._get_conversation_prefix(answer.conversation)
        return []

    def _prompt_variables(self, query: Query, game: PairwiseGame) -> dict[str, Any]:
        return {
            "factors": self.config.factors,
            "query": query,
            "documents": self._filter_documents(query),
            "game": game,
            "doc": self.config.include_raw_documents,
            "annotation": self.config.include_relevance_score,
            "reasoning": self.config.include_relevance_reasoning,
            "is_conversation": bool(game.agent_a_answer.conversation or game.agent_b_answer.conversation),
        }

    def _build_message_pairwise(self, query: Query, game: PairwiseGame) -> LLMInputPrompt:
        variables = self._prompt_variables(query, game)
        prompt = LLMInputPrompt(
            system_prompt=self.system_prompt.render(**variables),
            user_message=self.user_prompt.render(**variables),
        )
        answers = {"Assistant A": game.agent_a_answer, "Assistant B": game.agent_b_answer}
        return add_context(prompt, [], answers, self.config.max_context_chars)
