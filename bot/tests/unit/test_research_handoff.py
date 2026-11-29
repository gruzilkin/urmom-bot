from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from conversation_graph import ConversationMessage
from null_telemetry import NullTelemetry
from redis_cache import RedisCache
from research_handoff import (
    HANDOFF_TTL_SECONDS,
    ProcessorResult,
    ResearchHandoffService,
)

BOT_ID = 999
HANDOFF = "Verified: found X (https://example.com/x)."


def _msg(message_id: int, author_id: int, reply_to_id: int | None = None) -> ConversationMessage:
    return ConversationMessage(
        message_id=message_id,
        guild_id=1,
        author_id=author_id,
        content=f"message {message_id}",
        timestamp=datetime(2026, 9, 20, 10, 0, tzinfo=timezone.utc),
        mentioned_user_ids=[],
        reply_to_id=reply_to_id,
    )


def _payload(note: str = "Found X") -> str:
    return f"Verified: {note} (https://example.com/x)."


def test_handoff_defaults_to_none() -> None:
    result = ProcessorResult(text="hello")
    assert result.handoff is None


@pytest.fixture
def redis_cache() -> MagicMock:
    cache = MagicMock(spec=RedisCache)
    cache.set_handoff = AsyncMock()
    return cache


@pytest.fixture
def service(redis_cache: MagicMock, telemetry: NullTelemetry) -> ResearchHandoffService:
    return ResearchHandoffService(redis_cache=redis_cache, telemetry=telemetry)


async def test_stores_text_under_sent_message_with_ttl(service: ResearchHandoffService, redis_cache: MagicMock) -> None:
    await service.save(555, HANDOFF)

    redis_cache.set_handoff.assert_awaited_once_with(555, HANDOFF, HANDOFF_TTL_SECONDS)


async def test_empty_handoff_is_not_stored(service: ResearchHandoffService, redis_cache: MagicMock) -> None:
    await service.save(555, None)
    await service.save(555, "")
    redis_cache.set_handoff.assert_not_called()


async def test_storage_failure_is_swallowed(redis_cache: MagicMock, service: ResearchHandoffService) -> None:
    redis_cache.set_handoff.side_effect = RuntimeError("redis down")
    await service.save(555, HANDOFF)  # must not raise


@pytest.fixture
def load_service(service: ResearchHandoffService, redis_cache: MagicMock) -> ResearchHandoffService:
    redis_cache.get_handoffs = AsyncMock(return_value={})
    return service


async def test_empty_conversation_skips_storage(load_service: ResearchHandoffService, redis_cache: MagicMock) -> None:
    handoffs = await load_service.load_for_conversation([])
    assert handoffs == {}
    redis_cache.get_handoffs.assert_not_called()


async def test_all_messages_are_looked_up(redis_cache: MagicMock, load_service: ResearchHandoffService) -> None:
    conversation = [_msg(1, BOT_ID), _msg(2, 5, reply_to_id=1), _msg(3, BOT_ID), _msg(4, 5)]
    redis_cache.get_handoffs.return_value = {1: _payload(note="first"), 3: _payload(note="third")}

    handoffs = await load_service.load_for_conversation(conversation)

    redis_cache.get_handoffs.assert_awaited_once_with([1, 2, 3, 4])
    assert handoffs == {1: _payload(note="first"), 3: _payload(note="third")}


async def test_missing_entries_yield_empty_mapping(load_service: ResearchHandoffService) -> None:
    handoffs = await load_service.load_for_conversation([_msg(1, BOT_ID), _msg(2, 5, reply_to_id=1)])
    assert handoffs == {}


async def test_retrieval_failure_degrades_to_empty_mapping(
    redis_cache: MagicMock, load_service: ResearchHandoffService
) -> None:
    redis_cache.get_handoffs.side_effect = RuntimeError("redis down")
    handoffs = await load_service.load_for_conversation([_msg(1, BOT_ID), _msg(2, 5)])
    assert handoffs == {}


@pytest.fixture
def cache(telemetry: NullTelemetry) -> RedisCache:
    cache = RedisCache.__new__(RedisCache)
    cache._redis = MagicMock()
    cache._redis.mget = AsyncMock()
    cache._redis.set = AsyncMock()
    cache._telemetry = telemetry
    return cache


async def test_get_handoffs_returns_hits_and_skips_misses(cache: RedisCache) -> None:
    cache._redis.mget.return_value = [_payload(), None, "   "]

    found = await cache.get_handoffs([1, 2, 3])

    cache._redis.mget.assert_awaited_once_with(["handoff:1", "handoff:2", "handoff:3"])
    assert found == {1: _payload()}


async def test_get_handoffs_with_no_ids_skips_redis(cache: RedisCache) -> None:
    assert await cache.get_handoffs([]) == {}
    cache._redis.mget.assert_not_called()


async def test_get_handoffs_failure_returns_empty(cache: RedisCache) -> None:
    cache._redis.mget.side_effect = ConnectionError("down")
    assert await cache.get_handoffs([1]) == {}


async def test_set_handoff_uses_message_key_and_expiry(cache: RedisCache) -> None:
    await cache.set_handoff(7, _payload(), 123)

    cache._redis.set.assert_awaited_once_with("handoff:7", _payload(), ex=123)


async def test_set_handoff_failure_is_swallowed(cache: RedisCache) -> None:
    cache._redis.set.side_effect = ConnectionError("down")
    await cache.set_handoff(7, _payload(), 123)  # must not raise
