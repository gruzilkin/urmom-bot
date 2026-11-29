from unittest.mock import AsyncMock, Mock

import pytest

from discord_formatting import DISCORD_FORMATTING_INSTRUCTIONS
from null_telemetry import NullTelemetry
from response_summarizer import DISCORD_MESSAGE_LIMIT, ResponseSummarizer, is_unusable_summary


def test_normal_summary_is_usable() -> None:
    assert not is_unusable_summary("A concise summary.")


def test_summary_at_limit_is_usable() -> None:
    assert not is_unusable_summary("x" * DISCORD_MESSAGE_LIMIT)


def test_summary_over_limit_is_unusable() -> None:
    assert is_unusable_summary("x" * (DISCORD_MESSAGE_LIMIT + 1))


def test_empty_summary_is_unusable() -> None:
    assert is_unusable_summary("")


def test_whitespace_only_summary_is_unusable() -> None:
    assert is_unusable_summary("   \n\t  ")


@pytest.fixture
def mock_ai_client() -> Mock:
    mock_ai_client = Mock()
    mock_ai_client.generate_content = AsyncMock()
    return mock_ai_client


@pytest.fixture
def summarizer(mock_ai_client: Mock, telemetry: NullTelemetry) -> ResponseSummarizer:
    return ResponseSummarizer(mock_ai_client, telemetry)


async def test_short_response_passthrough(summarizer: ResponseSummarizer, mock_ai_client: Mock) -> None:
    short_response = "This is a short response"

    result = await summarizer.process_response(short_response, max_length=2000)

    assert result == short_response
    # AI client should not be called for short responses
    mock_ai_client.generate_content.assert_not_called()


async def test_successful_summarization(mock_ai_client: Mock, summarizer: ResponseSummarizer) -> None:
    long_response = "x" * 2500  # Response longer than 2000 chars
    summarized_response = "x" * 1500  # Summarized version within limit

    mock_ai_client.generate_content.return_value = summarized_response

    result = await summarizer.process_response(long_response, max_length=2000)

    assert result == summarized_response
    mock_ai_client.generate_content.assert_called_once()
    prompt = mock_ai_client.generate_content.await_args.kwargs["prompt"]
    assert DISCORD_FORMATTING_INSTRUCTIONS in prompt


async def test_summarization_still_too_long_fallback(mock_ai_client: Mock, summarizer: ResponseSummarizer) -> None:
    """Test fallback to truncation when summarization is still too long."""
    long_response = "x" * 2500  # Response longer than 2000 chars
    still_long_summary = "y" * 2100  # Summary still too long

    mock_ai_client.generate_content.return_value = still_long_summary

    result = await summarizer.process_response(long_response, max_length=2000)

    # Should fallback to truncation of original response
    expected_truncated = long_response[:1997] + "..."
    assert result == expected_truncated
    mock_ai_client.generate_content.assert_called_once()


async def test_summarization_exception_fallback(mock_ai_client: Mock, summarizer: ResponseSummarizer) -> None:
    """Test fallback to truncation when summarization raises exception."""
    long_response = "x" * 2500  # Response longer than 2000 chars

    mock_ai_client.generate_content.side_effect = Exception("API error")

    result = await summarizer.process_response(long_response, max_length=2000)

    # Should fallback to truncation of original response
    expected_truncated = long_response[:1997] + "..."
    assert result == expected_truncated
    mock_ai_client.generate_content.assert_called_once()
