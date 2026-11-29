import uuid

import pytest

from ai_client import AIClient
from conftest import provider_params
from schemas import YesNo


@pytest.mark.parametrize("ai_client", provider_params("claude", "claude-haiku"), indirect=True)
async def test_system_prompt_is_applied(ai_client: AIClient) -> None:
    codeword = uuid.uuid4().hex[:8]
    prompt = f"The secret codeword is {codeword}. When asked for the codeword, reply with the codeword only."

    result = await ai_client.generate_content(message="What is the codeword?", prompt=prompt)

    assert codeword in result


@pytest.mark.parametrize("ai_client", provider_params("claude", "claude-haiku"), indirect=True)
async def test_system_prompt_is_applied_with_structured_output(ai_client: AIClient) -> None:
    prompt = "We are playing the opposite game: answer every yes/no question with the opposite of the truth."

    result = await ai_client.generate_content(message="Is the sky blue?", prompt=prompt, response_schema=YesNo)

    assert isinstance(result, YesNo)
    assert result.answer == "NO"
