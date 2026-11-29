"""Unit tests for RequestContextBuilder."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest

from conversation_formatter import ConversationFormatter
from conversation_graph import ConversationMessage
from null_redis_cache import NullRedisCache
from null_telemetry import NullTelemetry
from request_context import RequestContextBuilder, collect_member_ids
from request_helpers import make_request, passthrough_user_resolver, utc_store
from research_handoff import ResearchHandoffService

BOT_USER_ID = 999
GUILD_ID = 123


def message(message_id: int, author_id: int, content: str, mentioned: list[int] | None = None) -> ConversationMessage:
    return ConversationMessage(
        message_id=message_id,
        guild_id=GUILD_ID,
        author_id=author_id,
        content=content,
        timestamp=datetime(2026, 11, 2, 12, message_id, tzinfo=timezone.utc),
        mentioned_user_ids=mentioned or [],
    )


def test_includes_authors_mentions_and_request_author() -> None:
    conversation = [message(1, 10, "hi <@20>", mentioned=[20]), message(2, 30, "yo")]
    request = make_request("question", author_id=40, guild_id=GUILD_ID)

    assert collect_member_ids(conversation, request) == {10, 20, 30, 40}


@pytest.fixture
def memory_manager() -> Mock:
    memory_manager = Mock()
    memory_manager.build_memory_prompt = AsyncMock(return_value="<memories>Lives in Tokyo</memories>")
    return memory_manager


@pytest.fixture
def redis_cache() -> NullRedisCache:
    return NullRedisCache()


@pytest.fixture
def builder(memory_manager: Mock, redis_cache: NullRedisCache, telemetry: NullTelemetry) -> RequestContextBuilder:
    formatter = ConversationFormatter(passthrough_user_resolver(), utc_store())
    handoff_service = ResearchHandoffService(redis_cache, telemetry)
    return RequestContextBuilder(formatter, memory_manager, handoff_service, telemetry)


async def test_builds_memories_for_all_members(builder: RequestContextBuilder, memory_manager: Mock) -> None:
    conversation = [message(1, 10, "hi")]
    request = make_request("question", author_id=40, guild_id=GUILD_ID)

    context = await builder.build(request, conversation, extra_user_ids={50})

    memory_manager.build_memory_prompt.assert_awaited_once_with(GUILD_ID, {10, 40, 50})
    assert context.memories_block == "<memories>Lives in Tokyo</memories>"


async def test_embeds_handoffs_of_bot_messages(redis_cache: NullRedisCache, builder: RequestContextBuilder) -> None:
    await redis_cache.set_handoff(2, "Source: NTV, Nov 1", ttl_seconds=60)
    conversation = [message(1, 10, "what's new?"), message(2, BOT_USER_ID, "GMO update")]
    request = make_request("question", author_id=10, guild_id=GUILD_ID)

    context = await builder.build(request, conversation, include_handoffs=True)

    assert "<research_handoff>Source: NTV, Nov 1</research_handoff>" in context.conversation_block


async def test_omits_handoffs_by_default(redis_cache: NullRedisCache, builder: RequestContextBuilder) -> None:
    await redis_cache.set_handoff(2, "Source: NTV, Nov 1", ttl_seconds=60)
    conversation = [message(1, 10, "what's new?"), message(2, BOT_USER_ID, "GMO update")]
    request = make_request("question", author_id=10, guild_id=GUILD_ID)

    context = await builder.build(request, conversation)

    assert "GMO update" in context.conversation_block
    assert "research_handoff" not in context.conversation_block


async def test_empty_conversation(builder: RequestContextBuilder, memory_manager: Mock) -> None:
    request = make_request("question", author_id=10, guild_id=GUILD_ID)

    context = await builder.build(request, [])

    assert context.conversation_block == ""
    memory_manager.build_memory_prompt.assert_awaited_once_with(GUILD_ID, {10})
