import logging
from collections.abc import Callable, Iterable
from typing import Any, ClassVar, Generic, TypeVar, get_type_hints

from ragelo.types import Experiment
from ragelo.types.configurations.agent_ranker_configs import AgentRankerConfig
from ragelo.types.query import Query
from ragelo.types.types import AgentRankerTypes

logger = logging.getLogger(__name__)

T_RankerConfig = TypeVar("T_RankerConfig", bound=AgentRankerConfig)
T_Ranker = TypeVar("T_Ranker", bound="AgentRanker[Any]")


class AgentRanker(Generic[T_RankerConfig]):
    config: T_RankerConfig

    def __init__(
        self,
        config: T_RankerConfig,
    ):
        self.config = config
        self.name = self.config.ranker_name

    def run(self, experiment: Experiment) -> Any:
        """Computes a score for each agent in the experiment"""
        raise NotImplementedError

    @classmethod
    def from_config(cls, config: T_RankerConfig):
        return cls(config)

    def get_agents_ratings(self) -> dict[str, float]:
        """Returns the score of all players"""
        raise NotImplementedError

    @classmethod
    def get_config_class(cls) -> type[AgentRankerConfig]:
        return get_type_hints(cls)["config"]

    def _flatten_evaluations(self, queries: Iterable[Query], evaluator_name: str) -> list[tuple[str, str, str, str]]:
        """Returns the query, the agents and the winner of each game evaluated by one evaluator."""
        return [
            (query.qid, evaluation.agent_a, evaluation.agent_b, evaluation.winner)
            for query in queries
            for game in query.pairwise_games.values()
            if (evaluation := game.evaluations.get(evaluator_name)) and evaluation.winner
        ]

    def _find_evaluator_name(self, experiment: Experiment) -> str:
        """Returns the name of the evaluator to rank.

        Raises:
            ValueError: If the chosen evaluator does not have games, or if none is chosen and several have games.
        """
        games = [game for query in experiment for game in query.pairwise_games.values()]
        names = sorted({name for game in games for name, result in game.evaluations.items() if result.winner})
        errors = [result.exception for game in games for result in game.evaluations.values() if result.failed]
        if not names and errors:
            raise ValueError(f"All the games failed. Run the evaluator again. First error: {errors[0]}")
        if not names:
            raise ValueError("There are no evaluated games to rank. Run a pairwise evaluator on the experiment first.")
        name = self.config.evaluator_name
        if name is None and len(names) > 1:
            raise ValueError(f"Several evaluators have games: {', '.join(names)}. Choose one with `evaluator_name`.")
        if name is not None and name not in names:
            raise ValueError(f"There are no games evaluated by {name}. Evaluators with games: {', '.join(names)}.")
        return name or names[0]


class AgentRankerFactory:
    registry: ClassVar[dict[AgentRankerTypes, type[AgentRanker[Any]]]] = {}

    @classmethod
    def register(cls, name: AgentRankerTypes) -> Callable[[type[T_Ranker]], type[T_Ranker]]:
        def inner_wrapper(wrapped_class: type[T_Ranker]) -> type[T_Ranker]:
            if name in cls.registry:
                logger.warning(f"Overwriting {name} in Answer Evaluator registry")
            cls.registry[name] = wrapped_class
            return wrapped_class

        return inner_wrapper

    @classmethod
    def create(
        cls,
        ranker_name: AgentRankerTypes,
        config: AgentRankerConfig | None = None,
        **kwargs,
    ) -> AgentRanker[Any]:
        config = cls.registry[ranker_name].get_config_class().build(config, kwargs)
        return cls.registry[ranker_name].from_config(config)


def get_agent_ranker(
    ranker_name: AgentRankerTypes | str | None = None,
    config: AgentRankerConfig | None = None,
    **kwargs,
) -> AgentRanker[Any]:
    """Creates an agent ranker.

    Args:
        ranker_name: The name of the ranker, such as "elo". Defaults to the name in `config`.
        config: The options of the ranker as one object. Use this or `kwargs`.
        **kwargs: The options of the ranker, such as `tournaments`.
    """
    if ranker_name is None:
        if config is None:
            raise ValueError("Either ranker_name or config should be provided")
        ranker_name = config.ranker_name
    return AgentRankerFactory.create(AgentRankerTypes(ranker_name), config, **kwargs)
