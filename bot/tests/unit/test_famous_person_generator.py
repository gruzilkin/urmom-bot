"""Unit tests for FamousPersonGenerator: prompt has memories and shared instructions, no research handoffs."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest

from conversation_formatter import ConversationFormatter
from conversation_graph import ConversationMessage
from discord_formatting import DISCORD_FORMATTING_INSTRUCTIONS
from famous_person_generator import FamousPersonGenerator
from null_redis_cache import NullRedisCache
from null_telemetry import NullTelemetry
from request_context import RequestContextBuilder
from request_helpers import make_request, passthrough_user_resolver, utc_store
from research_handoff import ResearchHandoffService
from schemas import FamousParams

BOT_USER_ID = 999
GUILD_ID = 123
REQUEST_AUTHOR_ID = 42
MEMORIES_BLOCK = (
    "<memories>\n<memory><member_id>42</member_id><member_name>gruzilkin</member_name>"
    "<also_known_as>Медвед</also_known_as><facts>Lives in Tokyo</facts></memory>\n</memories>"
)


@pytest.fixture
def mock_ai_client() -> Mock:
    client = Mock()
    client.generate_content = AsyncMock()
    return client


@pytest.fixture
def memory_manager() -> Mock:
    manager = Mock()
    manager.build_memory_prompt = AsyncMock(return_value=MEMORIES_BLOCK)
    return manager


@pytest.fixture
async def generator(mock_ai_client: Mock, memory_manager: Mock, telemetry: NullTelemetry) -> FamousPersonGenerator:
    formatter = ConversationFormatter(passthrough_user_resolver(), utc_store())

    redis_cache = NullRedisCache()
    await redis_cache.set_handoff(2, "Kumagai pay FY2025: about ¥40M (securities filing)", ttl_seconds=60)
    context_builder = RequestContextBuilder(
        formatter, memory_manager, ResearchHandoffService(redis_cache, telemetry), telemetry
    )

    response_summarizer = Mock()
    response_summarizer.process_response = AsyncMock(side_effect=lambda text: text)
    return FamousPersonGenerator(mock_ai_client, response_summarizer, telemetry, formatter, context_builder)


async def test_famous_person_uses_shared_context(
    generator: FamousPersonGenerator, mock_ai_client: Mock, memory_manager: Mock
) -> None:
    mock_ai_client.generate_content.return_value = "Ah, my friend."
    request = make_request("what would Hesse say?", author_id=REQUEST_AUTHOR_ID, guild_id=GUILD_ID)
    conversation = [
        ConversationMessage(
            message_id=1,
            guild_id=GUILD_ID,
            author_id=REQUEST_AUTHOR_ID,
            content="how much does Kumagai make?",
            timestamp=datetime(2026, 11, 2, 8, 0, tzinfo=timezone.utc),
            mentioned_user_ids=[],
        ),
        ConversationMessage(
            message_id=2,
            guild_id=GUILD_ID,
            author_id=BOT_USER_ID,
            content="Very roughly ¥10M",
            timestamp=datetime(2026, 11, 2, 8, 1, tzinfo=timezone.utc),
            mentioned_user_ids=[],
            reply_to_id=1,
        ),
    ]

    async def fetch_conversation() -> list[ConversationMessage]:
        return conversation

    params = FamousParams(famous_person="Hermann Hesse", language_code="en", language_name="English")
    await generator.handle_request(params, request, fetch_conversation)

    mock_ai_client.generate_content.assert_awaited_once()
    prompt = mock_ai_client.generate_content.call_args.kwargs["prompt"]
    assert "Lives in Tokyo" in prompt
    assert "<also_known_as>Медвед</also_known_as>" in prompt
    assert "Very roughly ¥10M" in prompt
    assert "research_handoff" not in prompt
    assert "Kumagai pay FY2025" not in prompt
    assert DISCORD_FORMATTING_INSTRUCTIONS in prompt
    member_ids = memory_manager.build_memory_prompt.call_args.args[1]
    assert REQUEST_AUTHOR_ID in member_ids
    assert "Florent" not in prompt
    assert "Personalization:" in prompt
