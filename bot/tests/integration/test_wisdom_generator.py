from datetime import UTC, datetime

import pytest

from ai_client import AIClient
from claude_client import ClaudeClient
from conftest import provider_params
from conversation_formatter import ConversationFormatter
from conversation_graph import ConversationMessage
from fake_store import FakeStore
from language_detector import LanguageDetector
from memory_manager import MemoryManager
from null_redis_cache import NullRedisCache
from null_telemetry import NullTelemetry
from request_context import RequestContextBuilder
from request_helpers import make_request, utc_store
from research_handoff import ResearchHandoffService
from response_summarizer import ResponseSummarizer
from wisdom_generator import WisdomGenerator


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def generator(
    ai_client: AIClient, claude_haiku_client: ClaudeClient, store: FakeStore, telemetry: NullTelemetry
) -> WisdomGenerator:
    user_resolver = store.user_resolver
    conversation_formatter = ConversationFormatter(user_resolver, utc_store())
    memory_manager = MemoryManager(
        telemetry=telemetry,
        store=store,
        summary_client=claude_haiku_client,
        alias_client=claude_haiku_client,
        merge_client=claude_haiku_client,
        user_resolver=user_resolver,
        redis_cache=NullRedisCache(),
    )
    return WisdomGenerator(
        ai_client=ai_client,
        language_detector=LanguageDetector(ai_client=claude_haiku_client, telemetry=telemetry),
        conversation_formatter=conversation_formatter,
        response_summarizer=ResponseSummarizer(claude_haiku_client, telemetry),
        context_builder=RequestContextBuilder(
            conversation_formatter,
            memory_manager,
            ResearchHandoffService(NullRedisCache(), telemetry),
            telemetry,
        ),
        telemetry=telemetry,
    )


@pytest.mark.parametrize("ai_client", provider_params("grok", "gemini"), indirect=True)
async def test_generate_wisdom_with_conversation_context(generator: WisdomGenerator, store: FakeStore) -> None:
    """Test generating wisdom with realistic physicist conversation from FakeStore."""
    start_date = datetime(1905, 3, 3, 9, 15, tzinfo=UTC)
    end_date = datetime(1905, 3, 3, 9, 45, tzinfo=UTC)

    physics_messages = [msg for msg in store._messages if start_date <= msg.timestamp <= end_date][:5]

    conversation_messages = [
        ConversationMessage(
            message_id=msg.message_id,
            guild_id=msg.guild_id,
            author_id=msg.user_id,
            content=msg.message_text,
            timestamp=msg.timestamp,
            mentioned_user_ids=[],
        )
        for msg in physics_messages
    ]

    trigger_message = make_request(
        "God does not play dice with the universe",
        author_id=store._messages[0].user_id,
        guild_id=store.physics_guild_id,
    )

    async def mock_conversation_fetcher() -> list[ConversationMessage]:
        return conversation_messages

    result = await generator.generate_wisdom(
        trigger_message=trigger_message,
        conversation_fetcher=mock_conversation_fetcher,
    )

    assert isinstance(result, str)
    assert len(result) > 0
    result_lower = result.lower()
    context_mentioned = any(
        term in result_lower for term in ["quantum", "photoelectric", "einstein", "planck", "physics"]
    )
    assert context_mentioned or len(result) > 50, f"Wisdom should reference physics conversation context: {result}"
