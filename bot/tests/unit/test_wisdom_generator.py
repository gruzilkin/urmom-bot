"""Unit tests for WisdomGenerator."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest

from conversation_formatter import ConversationFormatter
from conversation_graph import ConversationMessage
from null_telemetry import NullTelemetry
from request_context import RequestContextBuilder
from request_helpers import make_request, utc_store
from research_handoff import ResearchHandoffService
from schemas import WisdomResponse
from wisdom_generator import WisdomGenerator

BOT_USER_ID = 999


@pytest.fixture
def ai_client() -> Mock:
    ai_client = Mock()
    ai_client.generate_content = AsyncMock()
    return ai_client


@pytest.fixture
def language_detector() -> Mock:
    language_detector = Mock()
    language_detector.detect_language = AsyncMock(return_value="en")
    language_detector.get_language_name = AsyncMock(return_value="English")
    return language_detector


@pytest.fixture
def conversation_formatter() -> Mock:
    conversation_formatter = Mock()
    conversation_formatter.format_to_xml = AsyncMock(
        return_value="<conversation_history>\n<message>Mock conversation</message>\n</conversation_history>"
    )
    conversation_formatter.format_request_message_xml = ConversationFormatter(
        Mock(), utc_store()
    ).format_request_message_xml
    return conversation_formatter


@pytest.fixture
def response_summarizer() -> Mock:
    response_summarizer = Mock()
    response_summarizer.process_response = AsyncMock(side_effect=lambda x: x)
    return response_summarizer


@pytest.fixture
def memory_manager() -> Mock:
    memory_manager = Mock()
    memory_manager.get_memories = AsyncMock(return_value={})
    memory_manager.build_memory_prompt = AsyncMock(return_value="")
    return memory_manager


@pytest.fixture
def mock_trigger_message() -> ConversationMessage:
    return make_request("Test message", author_id=12345, guild_id=123)


@pytest.fixture
def generator(
    ai_client: Mock,
    language_detector: Mock,
    conversation_formatter: Mock,
    response_summarizer: Mock,
    memory_manager: Mock,
    telemetry: NullTelemetry,
) -> WisdomGenerator:
    handoff_service = Mock(spec=ResearchHandoffService)
    handoff_service.load_for_conversation = AsyncMock(return_value={})
    return WisdomGenerator(
        ai_client=ai_client,
        language_detector=language_detector,
        conversation_formatter=conversation_formatter,
        response_summarizer=response_summarizer,
        context_builder=RequestContextBuilder(conversation_formatter, memory_manager, handoff_service, telemetry),
        telemetry=telemetry,
    )


async def _empty_conversation() -> list[ConversationMessage]:
    return []


async def test_generate_wisdom_calls_ai_client(
    ai_client: Mock, mock_trigger_message: ConversationMessage, generator: WisdomGenerator
) -> None:
    ai_client.generate_content.return_value = WisdomResponse(
        answer="Thus spoke the sage.", reason="Referenced ancient wisdom traditions to add gravitas"
    )
    mock_trigger_message.content = "Hello world"

    result = await generator.generate_wisdom(
        trigger_message=mock_trigger_message,
        conversation_fetcher=_empty_conversation,
    )

    assert result == "Thus spoke the sage."
    ai_client.generate_content.assert_called_once()
    call_args = ai_client.generate_content.call_args
    assert call_args.kwargs["temperature"] == 0.8
    # Message should contain the member id and content
    message = call_args.kwargs["message"]
    assert "12345" in message  # member id
    assert "Hello world" in message  # content
    assert call_args.kwargs["response_schema"] == WisdomResponse
    assert "prompt" in call_args.kwargs


async def test_generate_wisdom_with_conversation_context(
    conversation_formatter: Mock, ai_client: Mock, mock_trigger_message: ConversationMessage, generator: WisdomGenerator
) -> None:
    # Update mock to return actual formatted conversation
    conversation_formatter.format_to_xml = AsyncMock(
        return_value=(
            "<conversation_history>\n<message><id>1</id><content>First message</content></message>"
            "\n<message><id>2</id><content>Second message</content></message>\n</conversation_history>"
        )
    )
    ai_client.generate_content.return_value = WisdomResponse(
        answer="Wisdom from context.", reason="Drew on the conversation thread about messaging"
    )

    async def mock_conversation() -> list[ConversationMessage]:
        return [
            ConversationMessage(
                message_id=1,
                guild_id=123,
                author_id=100,
                content="First message",
                timestamp=datetime(2023, 1, 1, 0, 0, tzinfo=timezone.utc),
                mentioned_user_ids=[],
            ),
            ConversationMessage(
                message_id=2,
                guild_id=123,
                author_id=101,
                content="Second message",
                timestamp=datetime(2023, 1, 1, 0, 1, tzinfo=timezone.utc),
                mentioned_user_ids=[],
                reply_to_id=1,
            ),
        ]

    mock_trigger_message.content = "Question?"
    result = await generator.generate_wisdom(
        trigger_message=mock_trigger_message,
        conversation_fetcher=mock_conversation,
    )

    assert result == "Wisdom from context."
    call_args = ai_client.generate_content.call_args
    prompt = call_args.kwargs["prompt"]
    assert "First message" in prompt
    assert "Second message" in prompt
    assert "<conversation_history>" in prompt


async def test_generate_wisdom_detects_language(
    language_detector: Mock, ai_client: Mock, mock_trigger_message: ConversationMessage, generator: WisdomGenerator
) -> None:
    language_detector.detect_language.return_value = "ru"
    language_detector.get_language_name.return_value = "Russian"
    ai_client.generate_content.return_value = WisdomResponse(
        answer="Мудрость", reason="Responded in Russian as detected"
    )

    mock_trigger_message.content = "Привет"
    result = await generator.generate_wisdom(
        trigger_message=mock_trigger_message,
        conversation_fetcher=_empty_conversation,
    )

    assert result == "Мудрость"
    language_detector.detect_language.assert_called_once_with("Привет")
    language_detector.get_language_name.assert_called_once_with("ru")

    call_args = ai_client.generate_content.call_args
    prompt = call_args.kwargs["prompt"]
    assert "Russian" in prompt


async def test_generate_wisdom_processes_response(
    ai_client: Mock, response_summarizer: Mock, mock_trigger_message: ConversationMessage, generator: WisdomGenerator
) -> None:
    long_wisdom = "A" * 3000
    summarized = "A" * 1000

    ai_client.generate_content.return_value = WisdomResponse(
        answer=long_wisdom, reason="Generated very long wisdom for testing"
    )
    response_summarizer.process_response = AsyncMock(return_value=summarized)

    mock_trigger_message.content = "Test"
    result = await generator.generate_wisdom(
        trigger_message=mock_trigger_message,
        conversation_fetcher=_empty_conversation,
    )

    assert result == summarized
    response_summarizer.process_response.assert_called_once_with(long_wisdom)


async def test_generate_wisdom_replaces_user_mentions(
    ai_client: Mock, mock_trigger_message: ConversationMessage, generator: WisdomGenerator, conversation_formatter: Mock
) -> None:
    ai_client.generate_content.return_value = WisdomResponse(answer="Wisdom", reason="Simple wisdom response")

    async def mock_conversation() -> list[ConversationMessage]:
        return [
            ConversationMessage(
                message_id=1,
                guild_id=123,
                author_id=100,
                content="Hello <@12345>",
                timestamp=datetime(2023, 1, 1, 0, 0, tzinfo=timezone.utc),
                mentioned_user_ids=[12345],
            ),
        ]

    mock_trigger_message.content = "Test"
    await generator.generate_wisdom(
        trigger_message=mock_trigger_message,
        conversation_fetcher=mock_conversation,
    )

    conversation_formatter.format_to_xml.assert_called_once()


async def test_generate_wisdom_handles_none_response(
    ai_client: Mock, response_summarizer: Mock, mock_trigger_message: ConversationMessage, generator: WisdomGenerator
) -> None:
    ai_client.generate_content.return_value = None
    response_summarizer.process_response = AsyncMock(return_value=None)

    mock_trigger_message.content = "Test"
    result = await generator.generate_wisdom(
        trigger_message=mock_trigger_message,
        conversation_fetcher=_empty_conversation,
    )

    assert result is None


async def test_generate_wisdom_includes_memories(
    memory_manager: Mock, ai_client: Mock, mock_trigger_message: ConversationMessage, generator: WisdomGenerator
) -> None:
    memory_block = (
        "<memories>\n<memory><member_id>42</member_id><member_name>User</member_name>"
        "<facts>Lives in Tokyo</facts></memory>\n</memories>"
    )
    memory_manager.build_memory_prompt = AsyncMock(return_value=memory_block)
    ai_client.generate_content.return_value = WisdomResponse(answer="Wisdom", reason="test")

    mock_trigger_message.content = "Test"
    await generator.generate_wisdom(
        trigger_message=mock_trigger_message,
        conversation_fetcher=AsyncMock(return_value=[]),
    )

    memory_manager.build_memory_prompt.assert_called_once()
    prompt = ai_client.generate_content.call_args.kwargs["prompt"]
    assert "Lives in Tokyo" in prompt
