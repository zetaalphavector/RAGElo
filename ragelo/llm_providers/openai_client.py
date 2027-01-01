import json
from typing import Any, TypeVar

from openai import AsyncAzureOpenAI, AsyncOpenAI
from openai.types.responses import ResponseFormatTextJSONSchemaConfigParam, ResponseTextConfigParam
from pydantic import BaseModel, ValidationError

from ragelo.llm_providers.base_llm_provider import BaseLLMProvider, LLMProviderFactory
from ragelo.types import LLMInputPrompt, LLMResponseType
from ragelo.types.configurations import OpenAIConfiguration
from ragelo.types.formats import LLMUsage
from ragelo.types.types import LLMProviderTypes

T_Schema = TypeVar("T_Schema", bound=BaseModel)


@LLMProviderFactory.register(LLMProviderTypes.OPENAI)
class OpenAIProvider(BaseLLMProvider):
    config: OpenAIConfiguration
    api_key_env_var: str = "OPENAI_API_KEY"

    def __init__(self, config: OpenAIConfiguration, client: AsyncOpenAI | None = None) -> None:
        super().__init__(config, client)

    async def call_async(self, input: LLMInputPrompt, response_schema: type[T_Schema]) -> LLMResponseType[T_Schema]:
        llm_input: str | list[dict[str, str]]
        if input.messages:
            llm_input = input.messages
        elif input.user_message:
            llm_input = input.user_message
        else:
            raise ValueError("No input provided")
        optional_kwargs = {
            "instructions": input.system_prompt,
            "temperature": self.config.temperature,
            "reasoning": {"effort": self.config.reasoning_effort} if self.config.reasoning_effort else None,
        }
        call_kwargs: dict[str, Any] = {
            "model": self.config.model,
            "max_output_tokens": self.config.max_tokens,
            **{k: v for k, v in optional_kwargs.items() if v is not None},
        }

        if self.config.json_mode:
            schema_dict = response_schema.model_json_schema()
            schema = json.dumps(schema_dict, indent=4)
            suffix = (
                f"\n\nYour output should be a JSON string that STRICTLY adheres to the following schema:\n{schema}"
            )
            if isinstance(llm_input, str):
                llm_input += suffix
            else:
                last = llm_input[-1]
                llm_input = [*llm_input[:-1], {**last, "content": last["content"] + suffix}]
            try:
                answer = await self._get_client().responses.create(
                    input=llm_input,  # type: ignore
                    text=ResponseTextConfigParam(
                        format=ResponseFormatTextJSONSchemaConfigParam(
                            name=schema_dict.get("title", "response"),
                            schema=schema_dict,
                            type="json_schema",
                            strict=False,
                        )
                    ),
                    **call_kwargs,
                )
            except Exception as e:
                raise ValueError(f"OpenAI request failed: {e}") from e
            raw_answer = answer.output_text
            try:
                parsed_answer = response_schema.model_validate_json(raw_answer)
            except ValidationError as e:
                raise ValueError(self.__describe_invalid_answer(raw_answer, response_schema, e)) from e

        else:
            try:
                answer = await self._get_client().responses.parse(
                    text_format=response_schema,
                    input=llm_input,  # type: ignore
                    **call_kwargs,
                )
            except ValidationError as e:
                raw_answer = str(e.errors()[0]["input"])
                raise ValueError(self.__describe_invalid_answer(raw_answer, response_schema, e)) from e
            except Exception as e:
                raise ValueError(f"OpenAI request failed: {e}") from e
            if not isinstance(answer.output_parsed, response_schema):
                raise ValueError(self.__describe_invalid_answer(answer.output_text, response_schema))
            parsed_answer = answer.output_parsed
            raw_answer = answer.output_text

        usage = None
        if answer.usage:
            details = answer.usage.input_tokens_details
            usage = LLMUsage(
                input_tokens=answer.usage.input_tokens,
                output_tokens=answer.usage.output_tokens,
                cached_tokens=details.cached_tokens if details else 0,
            )
        return LLMResponseType(raw_answer=raw_answer, parsed_answer=parsed_answer, usage=usage)

    def __describe_invalid_answer(
        self, raw_answer: str, response_schema: type[BaseModel], error: ValidationError | None = None
    ) -> str:
        reason = f"If it is empty or cut, set a higher max_tokens (now {self.config.max_tokens})."
        if error and (detail := error.errors()[0])["type"] != "json_invalid":
            reason = f"The problem is in {'.'.join(map(str, detail['loc']))}: {detail['msg']}."
        return (
            f"The answer of the model does not have the format {response_schema.__name__}. {reason} The answer was: "
            f"{raw_answer}"
        )

    def _create_client(self) -> AsyncOpenAI:
        if self.config.api_type == "azure":
            if self.config.api_base is None:
                raise ValueError("Azure-OpenAI base url (api_base) not found in configuration.")
            return AsyncAzureOpenAI(
                azure_endpoint=self.config.api_base,
                api_key=self.config.api_key.get_secret_value(),
                api_version=self.config.api_version,
            )
        elif self.config.api_type in ("openai", "open_ai", None):
            return AsyncOpenAI(
                base_url=self.config.api_base,
                api_key=self.config.api_key.get_secret_value(),
                organization=self.config.org,
            )
        else:
            raise ValueError(f"Unknown OpenAI api type: {self.config.api_type}")
