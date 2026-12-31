from pydantic import Field

from ragelo.types.configurations.base_configs import OutputConfig


class AgentRankerConfig(OutputConfig):
    ranker_name: str = Field(default="elo", description="The name of the agent ranker")
    evaluator_name: str | None = Field(
        default=None,
        description="The name of the pairwise evaluator whose games are ranked. Required if more than one evaluated "
        "the games.",
    )
    verbose: bool = Field(default=False, description="Whether to print each game played")


class EloAgentRankerConfig(AgentRankerConfig):
    elo_k: int = Field(default=32, description="The K factor for the Elo ranking algorithm")
    initial_score: int = Field(default=1000, description="The initial score for each agent")
    tournaments: int = Field(
        default=10,
        ge=1,
        description="How many times the ranker replays the games, each time in a different order. The rating of an agent "
        "is the mean.",
    )
    seed: int = Field(
        default=42,
        description="The seed for the order of the games. The same games and the same seed give the same ratings.",
    )
    score_mapping: dict[str, float] = Field(
        default={"A": 1, "B": 0, "C": 0.5},
        description="The mapping of the evaluation answers to scores",
    )
