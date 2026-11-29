import base64

import pytest

from ai_client import AIClient
from codex_client import CodexClient
from conftest import provider_params
from schemas import GeneralParams

_ALLOWED_BACKENDS = set(GeneralParams.model_json_schema()["properties"]["ai_backend"]["enum"])


@pytest.mark.parametrize("ai_client", provider_params("codex", "codex-luna"), indirect=True)
async def test_general_params_optional_fields(ai_client: AIClient) -> None:
    """Cover a Codex strict mode regression for missing `required` fields and unsupported numeric bounds."""
    prompt = (
        "Extract parameters for a general AI query. Choose an ai_backend, a temperature "
        "between 0 and 1, and a cleaned_query with the 'BOT' mention removed."
    )
    message = "BOT explain how photosynthesis works"

    result = await ai_client.generate_content(message=message, prompt=prompt, response_schema=GeneralParams)

    assert isinstance(result, GeneralParams)
    assert result.ai_backend in _ALLOWED_BACKENDS
    assert 0.0 <= result.temperature <= 1.0
    assert result.cleaned_query.strip()


async def test_image_recognition(codex_luna_client: CodexClient) -> None:
    red_square_png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAGQAAABkCAIAAAD/gAIDAAAA40lEQVR4nO3QsQEAIAyAsOr/P+sLZU9mJs4btu66xKzCrMCswKzA"
        "rMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCs"
        "wKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzA"
        "rMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArMCswKzArNn7il4Bx2GaB88AAAAASUVORK5CYII="
    )

    result = await codex_luna_client.generate_content(
        message="What color is this image?",
        prompt="Answer in one word.",
        image_data=red_square_png,
        image_mime_type="image/png",
    )

    assert isinstance(result, str)
    assert "red" in result.lower()
