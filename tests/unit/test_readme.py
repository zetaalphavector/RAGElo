import re
import shutil
from pathlib import Path
from types import CodeType, SimpleNamespace
from typing import Literal, get_args, get_origin

from pydantic import BaseModel

from ragelo import Experiment
from ragelo.llm_providers.openai_client import OpenAIProvider
from ragelo.types.formats import LLMResponseType

ROOT = Path(__file__).parents[2]


def readme_examples() -> list[CodeType]:
    """Returns the Python examples, compiled with their line numbers in the README."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.finditer(r"^```python\n(.*?)^```", text, re.DOTALL | re.MULTILINE)
    return [compile("\n" * text.count("\n", 0, block.start(1)) + block[1], "README.md", "exec") for block in blocks]


def fake_value(kind):
    if get_origin(kind) is Literal:
        return get_args(kind)[0]
    if get_origin(kind) is list:
        return [fake_value(get_args(kind)[0])]
    if isinstance(kind, type) and issubclass(kind, BaseModel):
        return kind(**{name: fake_value(field.annotation) for name, field in kind.model_fields.items()})
    return {int: 1, float: 1.0, bool: True, str: "text"}.get(kind)


async def my_search_api(endpoint: str, query: str, top_k: int) -> list[SimpleNamespace]:
    return [SimpleNamespace(id=f"d{i}", text=f"Document {i}", score=1 / (i + 1)) for i in range(3)]


def test_the_examples_in_the_readme_run(tmp_path, monkeypatch, mocker):
    async def answer(input, response_schema=None):
        return LLMResponseType(raw_answer="", parsed_answer=fake_value(response_schema))

    judge = mocker.patch.object(OpenAIProvider, "call_async", side_effect=answer)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")
    monkeypatch.chdir(tmp_path)
    shutil.copytree(ROOT / "tests/data", "tests/data")
    Experiment("tutorial", save_path="tests/data/tutorial.json").save()

    examples = readme_examples()
    names = {"my_search_api": my_search_api}
    for example in examples:
        exec(example, names)  # noqa: S102

    [csv_example] = [example for example in examples if "add_queries_from_csv" in example.co_names]
    calls = judge.call_count
    exec(csv_example, names)  # noqa: S102
    assert judge.call_count == calls > 0
