"""Unit tests for GrokClient."""

from collections.abc import Iterator
from unittest.mock import AsyncMock, Mock, patch

import pytest
from openai import PermissionDeniedError

from ai_client import BlockedException
from grok_client import GrokClient
from null_telemetry import NullTelemetry
from schemas import YesNo


@pytest.fixture
def mock_openai() -> Iterator[Mock]:
    with patch("openai_client.AsyncOpenAI") as mock_openai_cls:
        yield mock_openai_cls.return_value


@pytest.fixture
def client(mock_openai: Mock, telemetry: NullTelemetry) -> GrokClient:
    return GrokClient(
        api_key="test-api-key",
        model_name="test-model",
        telemetry=telemetry,
        temperature=0.1,
    )


@pytest.fixture
def permission_error() -> PermissionDeniedError:
    error_response = Mock()
    error_response.status_code = 403
    error_response.json.return_value = {
        "error": "Content violates usage guidelines",
        "code": "The caller does not have permission",
    }

    return PermissionDeniedError(
        "Error code: 403 - Content violates usage guidelines",
        response=error_response,
        body={"error": "Content violates usage guidelines"},
    )


async def test_permission_denied_error_structured_output(
    mock_openai: Mock, client: GrokClient, permission_error: PermissionDeniedError
) -> None:
    mock_openai.beta.chat.completions.parse = AsyncMock(side_effect=permission_error)

    with pytest.raises(BlockedException) as context:
        await client.generate_content(message="Test message", response_schema=YesNo)

    assert "Content violates safety guidelines" in str(context.value.reason)


async def test_permission_denied_error_non_structured_output(
    mock_openai: Mock, client: GrokClient, permission_error: PermissionDeniedError
) -> None:
    mock_openai.chat.completions.create = AsyncMock(side_effect=permission_error)

    with pytest.raises(BlockedException) as context:
        await client.generate_content(message="Test message")

    assert "Content violates safety guidelines" in str(context.value.reason)


async def test_generic_exception_not_converted(mock_openai: Mock, client: GrokClient) -> None:
    generic_error = ValueError("Some other error")
    mock_openai.chat.completions.create = AsyncMock(side_effect=generic_error)

    with pytest.raises(ValueError, match=r"\ASome other error\Z"):
        await client.generate_content(message="Test message")
