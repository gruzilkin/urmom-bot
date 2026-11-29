import pytest

from ai_client import AIClient
from conftest import provider_params
from schemas import YesNo

pytestmark = pytest.mark.parametrize(
    "ai_client",
    provider_params("claude", "claude-haiku", "codex", "codex-luna", "deepseek", "gemini", "gemma", "grok"),
    indirect=True,
)


@pytest.mark.parametrize(
    ("message", "expected_answer"),
    [("Is the sky blue?", "YES"), ("Is 2025 a leap year?", "NO")],
    ids=["yes", "no"],
)
async def test_yes_no_structured_output(ai_client: AIClient, message: str, expected_answer: str) -> None:
    result = await ai_client.generate_content(message=message, response_schema=YesNo)

    assert isinstance(result, YesNo)
    assert result.answer == expected_answer


async def test_string_output_without_schema(ai_client: AIClient) -> None:
    result = await ai_client.generate_content(message="What color is the sky?", prompt="Answer in one short sentence.")

    assert isinstance(result, str)
    assert "blue" in result.lower()
