from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest

from conversation_formatter import ConversationFormatter
from conversation_graph import ConversationMessage
from discord_formatting import DISCORD_FORMATTING_INSTRUCTIONS
from general_query_generator import GeneralQueryGenerator
from null_telemetry import NullTelemetry
from request_context import RequestContextBuilder
from request_helpers import make_request, utc_store
from research_handoff import (
    HANDOFF_CONTEXT_INSTRUCTIONS,
    HANDOFF_INSTRUCTIONS,
    ProcessorResult,
    ResearchHandoffService,
)
from schemas import GeneralParams, GeneralQueryResponse


REQUESTING_USER_ID = 123


@pytest.fixture
def mock_gemini_flash() -> Mock:
    return Mock(generate_content=AsyncMock())


@pytest.fixture
def mock_grok() -> Mock:
    return Mock(generate_content=AsyncMock())


@pytest.fixture
def mock_response_summarizer() -> Mock:
    def passthrough(response: str, **kwargs: object) -> str:
        return response

    return Mock(process_response=AsyncMock(side_effect=passthrough))


@pytest.fixture
def mock_conversation_formatter() -> Mock:
    formatter = Mock()
    formatter.format_to_xml = AsyncMock(
        return_value="<conversation_history>\n<message>Mock conversation</message>\n</conversation_history>"
    )
    formatter.format_request_message_xml = ConversationFormatter(Mock(), utc_store()).format_request_message_xml
    return formatter


@pytest.fixture
def mock_memory_manager() -> Mock:
    return Mock(get_memories=AsyncMock(return_value={}), build_memory_prompt=AsyncMock(return_value=""))


@pytest.fixture
def mock_bot_user() -> Mock:
    bot_user = Mock()
    bot_user.name = "urmom-bot"
    bot_user.id = 99999
    return bot_user


@pytest.fixture
def mock_handoff_service() -> Mock:
    return Mock(spec=ResearchHandoffService, load_for_conversation=AsyncMock(return_value={}))


@pytest.fixture
def generator(
    mock_gemini_flash: Mock,
    mock_grok: Mock,
    mock_response_summarizer: Mock,
    mock_conversation_formatter: Mock,
    mock_memory_manager: Mock,
    mock_handoff_service: Mock,
    telemetry: NullTelemetry,
) -> GeneralQueryGenerator:
    client_map = {
        "gemini_flash": mock_gemini_flash,
        "grok": mock_grok,
        "gemma": Mock(generate_content=AsyncMock()),
    }

    def selector(backend: str) -> Mock:
        try:
            return client_map[backend]
        except KeyError as exc:
            raise ValueError(f"Unknown ai_backend: {backend}") from exc

    return GeneralQueryGenerator(
        client_selector=selector,
        response_summarizer=mock_response_summarizer,
        telemetry=telemetry,
        store=Mock(get_user_facts=AsyncMock(return_value=None)),
        conversation_formatter=mock_conversation_formatter,
        user_resolver=Mock(get_display_name=AsyncMock(return_value="TestUser")),
        context_builder=RequestContextBuilder(
            mock_conversation_formatter,
            mock_memory_manager,
            mock_handoff_service,
            telemetry,
        ),
    )


def _conversation_fetcher(
    message_id: int, author_id: int, content: str, timestamp: datetime
) -> Callable[[], Awaitable[list[ConversationMessage]]]:
    async def fetch() -> list[ConversationMessage]:
        return [
            ConversationMessage(
                message_id=message_id,
                guild_id=12345,
                author_id=author_id,
                content=content,
                timestamp=timestamp,
                mentioned_user_ids=[],
            )
        ]

    return fetch


async def test_handle_request_with_gemini_flash(
    generator: GeneralQueryGenerator, mock_gemini_flash: Mock, mock_response_summarizer: Mock, mock_bot_user: Mock
) -> None:
    mock_gemini_flash.generate_content.return_value = GeneralQueryResponse(reply="Quick answer!")

    params = GeneralParams(ai_backend="gemini_flash", temperature=0.3, cleaned_query="Simple question?")

    mock_conversation_fetcher = _conversation_fetcher(
        message_id=12345,
        author_id=123,
        content="Test message",
        timestamp=datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc),
    )

    result = await generator.handle_request(
        params,
        make_request("q", author_id=REQUESTING_USER_ID, guild_id=12345),
        mock_conversation_fetcher,
        bot_user=mock_bot_user,
    )

    assert isinstance(result, ProcessorResult)
    assert result.text == "Quick answer!"
    assert result.handoff is None
    mock_gemini_flash.generate_content.assert_called_once()
    mock_response_summarizer.process_response.assert_called_once()
    call_kwargs = mock_gemini_flash.generate_content.await_args.kwargs
    assert DISCORD_FORMATTING_INSTRUCTIONS in call_kwargs["prompt"]
    assert HANDOFF_INSTRUCTIONS in call_kwargs["prompt"]
    assert HANDOFF_CONTEXT_INSTRUCTIONS in call_kwargs["prompt"]
    assert call_kwargs["response_schema"] is GeneralQueryResponse


async def test_handle_request_with_grok(
    generator: GeneralQueryGenerator, mock_grok: Mock, mock_response_summarizer: Mock, mock_bot_user: Mock
) -> None:
    mock_grok.generate_content.return_value = GeneralQueryResponse(reply="Creative response!")

    params = GeneralParams(ai_backend="grok", temperature=0.8, cleaned_query="Be creative!")

    mock_conversation_fetcher = _conversation_fetcher(
        message_id=10001,
        author_id=1000,
        content="Let's get creative",
        timestamp=datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc),
    )

    result = await generator.handle_request(
        params,
        make_request("q", author_id=REQUESTING_USER_ID, guild_id=12345),
        mock_conversation_fetcher,
        bot_user=mock_bot_user,
    )

    assert result.text == "Creative response!"
    mock_grok.generate_content.assert_called_once()
    mock_response_summarizer.process_response.assert_called_once()


async def test_handle_request_none_response(
    generator: GeneralQueryGenerator, mock_gemini_flash: Mock, mock_response_summarizer: Mock, mock_bot_user: Mock
) -> None:
    mock_gemini_flash.generate_content.return_value = None

    params = GeneralParams(ai_backend="gemini_flash", temperature=0.5, cleaned_query="Test query")

    mock_conversation_fetcher = _conversation_fetcher(
        message_id=12346,
        author_id=123,
        content="Test message",
        timestamp=datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc),
    )

    result = await generator.handle_request(
        params,
        make_request("q", author_id=REQUESTING_USER_ID, guild_id=12345),
        mock_conversation_fetcher,
        bot_user=mock_bot_user,
    )

    # Should return None when AI client returns None
    assert result is None
    mock_gemini_flash.generate_content.assert_called_once()
    # Response summarizer should not be called when response is None
    mock_response_summarizer.process_response.assert_not_called()


async def test_handle_request_error_handling(
    generator: GeneralQueryGenerator, mock_gemini_flash: Mock, mock_response_summarizer: Mock, mock_bot_user: Mock
) -> None:
    mock_gemini_flash.generate_content.side_effect = Exception("API error")

    params = GeneralParams(ai_backend="gemini_flash", temperature=0.5, cleaned_query="What's the weather today?")

    mock_conversation_fetcher = _conversation_fetcher(
        message_id=12347,
        author_id=123,
        content="Test message",
        timestamp=datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc),
    )

    # Exception should propagate instead of being caught
    with pytest.raises(Exception) as exc_info:
        await generator.handle_request(
            params,
            make_request("q", author_id=REQUESTING_USER_ID, guild_id=12345),
            mock_conversation_fetcher,
            bot_user=mock_bot_user,
        )

    assert str(exc_info.value) == "API error"
    # Response summarizer should not be called due to exception
    mock_response_summarizer.process_response.assert_not_called()


async def test_requesting_user_included_in_memory_lookup(
    generator: GeneralQueryGenerator, mock_gemini_flash: Mock, mock_bot_user: Mock, mock_memory_manager: Mock
) -> None:
    # The requesting user's facts must be loaded into the memory block even
    # when they have no recent message in the conversation — otherwise scheduled
    # tasks (where the creator is rarely present in recent history) lose all
    # personalization.
    params = GeneralParams(ai_backend="gemini_flash", temperature=0.3, cleaned_query="hi")
    mock_gemini_flash.generate_content.return_value = GeneralQueryResponse(reply="Hello")

    mock_conversation_fetcher = _conversation_fetcher(
        message_id=1,
        author_id=42,
        content="Hi",
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )

    await generator.handle_request(
        params,
        make_request("q", author_id=999, guild_id=1),  # requester not present in conversation
        mock_conversation_fetcher,
        bot_user=mock_bot_user,
    )

    mock_memory_manager.build_memory_prompt.assert_awaited_once()
    passed_user_ids = mock_memory_manager.build_memory_prompt.await_args.args[1]
    assert 999 in passed_user_ids


async def test_client_selector_called_with_backend(
    generator: GeneralQueryGenerator, mock_gemini_flash: Mock, mock_bot_user: Mock
) -> None:
    params = GeneralParams(ai_backend="gemini_flash", temperature=0.3, cleaned_query="Test selector")

    mock_conversation_fetcher = _conversation_fetcher(
        message_id=1,
        author_id=2,
        content="Hello",
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )

    mock_gemini_flash.generate_content.return_value = GeneralQueryResponse(reply="Hi")

    await generator.handle_request(
        params,
        make_request("q", author_id=REQUESTING_USER_ID, guild_id=1),
        mock_conversation_fetcher,
        bot_user=mock_bot_user,
    )

    mock_gemini_flash.generate_content.assert_called_once()


# ---- research handoff ----


async def _run(generator: GeneralQueryGenerator, mock_bot_user: Mock, params: GeneralParams) -> ProcessorResult | None:
    mock_conversation_fetcher = _conversation_fetcher(
        message_id=1,
        author_id=123,
        content="Question",
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )

    return await generator.handle_request(
        params,
        make_request("q", author_id=REQUESTING_USER_ID, guild_id=12345),
        mock_conversation_fetcher,
        bot_user=mock_bot_user,
    )


async def test_handoff_is_returned_alongside_reply(
    generator: GeneralQueryGenerator, mock_gemini_flash: Mock, mock_bot_user: Mock
) -> None:
    handoff = (
        "Verified: version B added it (release notes, https://example.com/notes)."
        " Unverified: behavior on the mobile client."
    )
    mock_gemini_flash.generate_content.return_value = GeneralQueryResponse(reply="Short answer", handoff=handoff)
    params = GeneralParams(ai_backend="gemini_flash", temperature=0.3, cleaned_query="Which version added it?")

    result = await _run(generator, mock_bot_user, params)

    assert result.text == "Short answer"
    assert result.handoff == handoff


async def test_summarization_affects_reply_only(
    generator: GeneralQueryGenerator, mock_gemini_flash: Mock, mock_response_summarizer: Mock, mock_bot_user: Mock
) -> None:
    handoff = "Kept intact"
    mock_gemini_flash.generate_content.return_value = GeneralQueryResponse(reply="A very long reply", handoff=handoff)
    mock_response_summarizer.process_response = AsyncMock(return_value="Condensed reply")
    params = GeneralParams(ai_backend="gemini_flash", temperature=0.3, cleaned_query="Explain")

    result = await _run(generator, mock_bot_user, params)

    mock_response_summarizer.process_response.assert_awaited_once_with("A very long reply")
    assert result.text == "Condensed reply"
    assert result.handoff == handoff


async def test_stored_handoffs_are_embedded_in_conversation(
    generator: GeneralQueryGenerator,
    mock_gemini_flash: Mock,
    mock_bot_user: Mock,
    mock_handoff_service: Mock,
    mock_conversation_formatter: Mock,
) -> None:
    handoffs = {42: "Verified: version B added it (https://example.com/notes)."}
    mock_handoff_service.load_for_conversation.return_value = handoffs
    mock_gemini_flash.generate_content.return_value = GeneralQueryResponse(reply="Follow-up answer")
    params = GeneralParams(ai_backend="gemini_flash", temperature=0.3, cleaned_query="And on mobile?")

    await _run(generator, mock_bot_user, params)

    (passed_conversation,) = mock_handoff_service.load_for_conversation.await_args.args
    assert len(passed_conversation) == 1
    # Handoffs travel into the conversation XML so each one sits inside its own message
    mock_conversation_formatter.format_to_xml.assert_awaited_once_with(passed_conversation, handoffs)


async def test_empty_reply_is_treated_as_no_response(
    generator: GeneralQueryGenerator, mock_gemini_flash: Mock, mock_response_summarizer: Mock, mock_bot_user: Mock
) -> None:
    mock_gemini_flash.generate_content.return_value = GeneralQueryResponse(reply="   ")
    params = GeneralParams(ai_backend="gemini_flash", temperature=0.3, cleaned_query="hi")

    result = await _run(generator, mock_bot_user, params)

    assert result is None
    mock_response_summarizer.process_response.assert_not_called()
