import re
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import pytest

from ai_client import AIClient
from claude_client import ClaudeClient
from conftest import provider_params
from conversation_formatter import ConversationFormatter
from conversation_graph import ConversationMessage
from general_query_generator import GeneralQueryGenerator
from null_redis_cache import NullRedisCache
from null_telemetry import NullTelemetry
from request_context import RequestContextBuilder
from request_helpers import make_request, utc_store
from research_handoff import ResearchHandoffService
from response_summarizer import ResponseSummarizer
from schemas import GeneralParams

pytestmark = pytest.mark.parametrize(
    "ai_client", provider_params("claude", "codex", "deepseek", "gemini", "grok", "gemma"), indirect=True
)

REQUESTING_USER_ID = 1000


@pytest.fixture
def bot_user() -> Mock:
    user = Mock()
    user.name = "urmom-bot"
    user.id = 99999
    return user


@pytest.fixture
def generator(
    ai_client: AIClient, claude_haiku_client: ClaudeClient, telemetry: NullTelemetry
) -> GeneralQueryGenerator:
    response_summarizer = ResponseSummarizer(claude_haiku_client, telemetry)
    mock_store = Mock()
    mock_store.get_user_facts = AsyncMock(return_value=None)
    mock_user_resolver = Mock()
    mock_user_resolver.get_display_name = AsyncMock(return_value="TestUser")
    mock_user_resolver.replace_user_mentions_with_names = AsyncMock(side_effect=lambda text, guild_id: text)
    conversation_formatter = ConversationFormatter(mock_user_resolver, utc_store())
    mock_memory_manager = Mock()
    mock_memory_manager.build_memory_prompt = AsyncMock(return_value="")

    return GeneralQueryGenerator(
        client_selector=lambda _: ai_client,
        response_summarizer=response_summarizer,
        telemetry=telemetry,
        store=mock_store,
        conversation_formatter=conversation_formatter,
        user_resolver=mock_user_resolver,
        context_builder=RequestContextBuilder(
            conversation_formatter,
            mock_memory_manager,
            ResearchHandoffService(NullRedisCache(), telemetry),
            telemetry,
        ),
    )


async def ask(
    generator: GeneralQueryGenerator,
    bot_user: Mock,
    query: str,
    temperature: float,
    history: list[ConversationMessage] | None = None,
) -> str:
    params = GeneralParams(
        ai_backend="gemini_flash",
        temperature=temperature,
        cleaned_query=query,
        language_code="en",
        language_name="English",
    )
    processor_result = await generator.handle_request(
        params,
        make_request("q", author_id=REQUESTING_USER_ID, guild_id=12345),
        AsyncMock(return_value=history or []),
        bot_user=bot_user,
    )
    assert processor_result is not None
    assert processor_result.text
    return processor_result.text


async def test_handle_request_with_conversation_context(generator: GeneralQueryGenerator, bot_user: Mock) -> None:
    history = [
        ConversationMessage(
            message_id=100001,
            guild_id=12345,
            author_id=1000,
            content="I love my pet dragon named Sparkles",
            timestamp=datetime(2024, 1, 1, 11, 55, tzinfo=UTC),
            mentioned_user_ids=[],
        ),
        ConversationMessage(
            message_id=100002,
            guild_id=12345,
            author_id=2000,
            content="That's so cool!",
            timestamp=datetime(2024, 1, 1, 11, 58, tzinfo=UTC),
            mentioned_user_ids=[],
            reply_to_id=100001,
        ),
    ]

    result = await ask(generator, bot_user, "What do you know about pets from our conversation?", 0.5, history)

    result_lower = result.lower()
    assert "sparkles" in result_lower or "dragon" in result_lower, (
        f"Response should mention context from conversation: {result}"
    )


async def test_handle_request_respects_length_limit(generator: GeneralQueryGenerator, bot_user: Mock) -> None:
    query = "Write a detailed essay about climate change, its causes, effects, and solutions"

    result = await ask(generator, bot_user, query, 0.3)

    assert len(result) <= 2000, f"Response should be under 2000 characters but was {len(result)}: {result}"


async def test_translation_request_produces_target_language_response(
    generator: GeneralQueryGenerator, bot_user: Mock
) -> None:
    result = await ask(generator, bot_user, "translate 'Hello, how are you?' into Russian", 0.3)

    assert re.search(r"[а-яё]", result.lower()), f"Response should contain Russian text but got: {result}"
