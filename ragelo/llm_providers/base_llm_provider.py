from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from typing import Any, ClassVar, TypeVar, get_type_hints

from pydantic import BaseModel

from ragelo.types.configurations import LLMProviderConfig
from ragelo.types.formats import LLMInputPrompt, LLMResponseType
from ragelo.types.types import LLMProviderTypes
from ragelo.utils import RAGELO_LOOP, call_async_fn, warn_ignored_arguments

T_Schema = TypeVar("T_Schema", bound=BaseModel)


class BaseLLMProvider(ABC):
    config: LLMProviderConfig | None = None
    api_key_env_var: str = "OPENAI_API_KEY"

    def __init__(self, config: LLMProviderConfig | None = None, client: Any = None):
        self.config = config
        self.__user_client = client
        self.__clients = {} if client else {RAGELO_LOOP: self._create_client()}

    def _create_client(self) -> Any:
        """Creates a client from the config."""
        return None

    def _get_client(self) -> Any:
        """Returns the client for the running event loop.

        The connections of a client only work in the event loop that opened them. If the user passed a client,
        every loop gets that one.
        """
        if self.__user_client is not None:
            return self.__user_client
        loop = asyncio.get_running_loop()
        client = self.__clients.get(loop)
        if client is None:
            client = self._create_client()
            open_loops = {key: value for key, value in list(self.__clients.items()) if not key.is_closed()}
            self.__clients = {**open_loops, loop: client}
        return client

    def __call__(
        self,
        input: LLMInputPrompt,
        response_schema: type[T_Schema],
    ) -> LLMResponseType[T_Schema]:
        """Sends one prompt to the LLM."""
        return call_async_fn(self.call_async, input, response_schema)

    @abstractmethod
    async def call_async(
        self,
        input: LLMInputPrompt,
        response_schema: type[T_Schema],
    ) -> LLMResponseType[T_Schema]:
        """Sends one prompt to the LLM."""
        raise NotImplementedError

    @classmethod
    def from_config(
        cls,
        config: LLMProviderConfig,
    ) -> BaseLLMProvider:
        return cls(config)

    @classmethod
    def get_config_class(cls) -> type[LLMProviderConfig]:
        hint = get_type_hints(cls)["config"]
        if hasattr(hint, "__args__"):
            for arg in hint.__args__:
                if isinstance(arg, type) and issubclass(arg, LLMProviderConfig):
                    return arg
        return hint


class LLMProviderFactory:
    registry: ClassVar[dict[LLMProviderTypes, type[BaseLLMProvider]]] = {}

    @classmethod
    def register(cls, name: LLMProviderTypes):
        def inner_wrapper(
            wrapped_class: type[BaseLLMProvider],
        ) -> type[BaseLLMProvider]:
            cls.registry[name] = wrapped_class
            return wrapped_class

        return inner_wrapper

    @classmethod
    def create(
        cls,
        name: LLMProviderTypes,
        config: LLMProviderConfig | None = None,
        **kwargs,
    ) -> BaseLLMProvider:
        if config is None:
            class_ = cls.registry[name]
            type_config = class_.get_config_class()
            if "api_key" not in kwargs and "api_key" in type_config.model_fields:
                api_key = os.environ.get(class_.api_key_env_var)
                if not api_key:
                    # Check if the key is actually required
                    api_key_field = type_config.model_fields["api_key"]
                    is_required = api_key_field.is_required()
                    if is_required:
                        raise ValueError(f"API key not found in environment variable {class_.api_key_env_var}")
                    else:
                        api_key = api_key_field.default
                kwargs["api_key"] = api_key
            warn_ignored_arguments(f"The {name} LLM provider", type_config, kwargs)
            config = type_config(**kwargs)
        return cls.registry[name].from_config(config)


def split_llm_provider_kwargs(name: str, kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Splits kwargs shared with another component into the named provider's arguments and the rest."""
    fields = LLMProviderFactory.registry[LLMProviderTypes(name)].get_config_class().model_fields
    provider_kwargs = {k: v for k, v in kwargs.items() if k in fields}
    return provider_kwargs, {k: v for k, v in kwargs.items() if k not in fields}


def get_llm_provider(
    name: LLMProviderTypes | str,
    config: LLMProviderConfig | None = None,
    **kwargs,
) -> BaseLLMProvider:
    """Creates an LLM provider.

    Args:
        name: The name of the provider, such as "openai".
        config: The options of the provider as one object. Use this or `kwargs`.
        **kwargs: The options of the provider, such as `model`. Without `api_key`, the key comes from an environment
            variable, such as `OPENAI_API_KEY`.
    """
    return LLMProviderFactory.create(LLMProviderTypes(name), config, **kwargs)
