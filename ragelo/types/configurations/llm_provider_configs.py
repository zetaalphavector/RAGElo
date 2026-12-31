from typing import Literal

from pydantic import Field, SecretStr

from ragelo.types.configurations.base_configs import Configuration


class LLMProviderConfig(Configuration):
    temperature: float | None = Field(
        default=None, description="How random the responses are. By default, the provider sets it."
    )
    max_tokens: int = Field(default=4096, description="The maximum number of tokens in one response.")
    json_mode: bool = Field(
        default=False,
        description="Write the response schema into the prompt, for models that do not accept a schema. Only used by the "
        "openai, vercel and ollama providers.",
    )
    reasoning_effort: Literal["low", "medium", "high"] | None = Field(
        default=None,
        description="How much reasoning the model does before it answers. Only used by the openai, vercel and "
        "ollama providers.",
    )


class OpenAIConfiguration(LLMProviderConfig):
    api_key: SecretStr = Field(description="The API key. By default, it comes from an environment variable.")
    org: str | None = Field(default=None, description="The id of the OpenAI organization.")
    api_type: str | None = Field(default=None, description="Use 'azure' for Azure OpenAI.")
    api_base: str | None = Field(
        default=None, description="The URL of the API. Set it for Azure, or for another API that works like OpenAI."
    )
    api_version: str | None = Field(default=None, description="The version of the API. Only used for Azure.")
    model: str = Field(default="gpt-5.6-luna", description="The name of the model.")


class VercelConfiguration(OpenAIConfiguration):
    api_base: str | None = Field(default="https://ai-gateway.vercel.sh/v1", description="The URL of the API.")
    model: str = Field(description="The name of the model, such as anthropic/claude-haiku-4-5.")


class JevConfiguration(LLMProviderConfig):
    batch_size: int = Field(
        default=10,
        ge=1,
        description="The maximum number of documents, answers or games of one query in one request.",
    )
    batch_wait: float = Field(
        default=0.02, ge=0, description="Seconds a prompt waits for others to share its request."
    )
    api_key: SecretStr = Field(description="The API key. By default, it comes from an environment variable.")
    timeout: float = Field(default=60.0, description="The maximum number of seconds for one request.")
    max_retries: int = Field(default=2, description="How often a failed request is sent again.")


class VercelJevConfiguration(JevConfiguration):
    api_base: str = Field(
        default="https://ai-gateway.vercel.sh/v4/ai/evaluation-model", description="The URL of the API."
    )
    model: str = Field(default="typesafe-ai/jev", description="The name of the model.")


class TypeSafeConfiguration(JevConfiguration):
    api_base: str | None = Field(default=None, description="The URL of the API. By default, the SDK sets it.")
    model: str = Field(default="jev-latest", description="The name of the model.")


class OllamaConfiguration(LLMProviderConfig):
    api_base: str | None = Field(default="http://localhost:11434/v1/", description="The URL of the Ollama server.")
    model: str = Field(description="The name of the model, such as llama3.1.")
    seed: int | None = Field(default=42, description="The seed for the responses of the model.")


class InstructorConfiguration(LLMProviderConfig):
    model: str = Field(description="The provider and the model, such as openai/gpt-6-luna.")
    api_key: SecretStr | None = Field(
        default=None, description="The API key. By default, it comes from the environment variable of the provider."
    )
    max_retries: int = Field(default=3, description="How often a response with the wrong format is requested again.")
    use_cache: bool = Field(default=True, description="Whether to reuse the response to an equal request.")
    cache_size: int = Field(default=1000, description="The maximum number of responses in the cache.")
    model_kwargs: dict[str, str] = Field(
        default_factory=dict, description="Other options for the client and the requests."
    )
