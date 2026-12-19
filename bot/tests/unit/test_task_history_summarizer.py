from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import pytest

from ai_client import AIClient
from conversation_formatter import ConversationFormatter
from null_telemetry import NullTelemetry
from redis_cache import RedisCache
from schemas import TaskHistorySummary
from store import ChatMessage, ScheduledTask, Store
from task_history_summarizer import TaskHistorySummarizer, trim_to_budget
from request_helpers import passthrough_user_resolver

BOT_ID = 999
USER_ID = 300


def _msg(message_id: int, text: str, user_id: int = BOT_ID) -> ChatMessage:
    return ChatMessage(
        guild_id=100,
        channel_id=200,
        message_id=message_id,
        user_id=user_id,
        message_text=text,
        timestamp=datetime(2026, 5, 1, tzinfo=timezone.utc) + timedelta(days=message_id),
    )


def _task(chain: list[int]) -> ScheduledTask:
    now = datetime(2026, 5, 23, 12, 0, tzinfo=timezone.utc)
    return ScheduledTask(
        task_id=1,
        guild_id=100,
        channel_id=200,
        creator_user_id=USER_ID,
        prompt="teach a new japanese word",
        cron_expression="0 9 * * *",
        timezone="Asia/Tokyo",
        next_run_at=now,
        last_run_at=None,
        created_at=now,
        updated_at=now,
        chain_message_ids=chain,
    )


def test_keeps_everything_within_budget() -> None:
    messages = [_msg(1, "aaa"), _msg(2, "bbb")]
    kept = trim_to_budget(messages, 10)
    assert [m.message_id for m in kept] == [1, 2]


def test_drops_oldest_beyond_budget() -> None:
    messages = [_msg(1, "aaaa"), _msg(2, "bbbb"), _msg(3, "cccc")]
    kept = trim_to_budget(messages, 9)
    assert [m.message_id for m in kept] == [2, 3]


def test_drops_newest_when_it_alone_exceeds_budget() -> None:
    messages = [_msg(1, "old"), _msg(2, "x" * 50)]
    assert trim_to_budget(messages, 10) == []


def test_trim_to_budget_empty() -> None:
    assert trim_to_budget([], 10) == []


@pytest.fixture
def mock_ai() -> MagicMock:
    mock_ai = MagicMock(spec=AIClient)
    mock_ai.generate_content = AsyncMock(
        return_value=TaskHistorySummary(summary="- 猫 (cat)\n- 犬 (dog)", reason="vocabulary task")
    )
    return mock_ai


@pytest.fixture
def mock_store() -> MagicMock:
    mock_store = MagicMock(spec=Store)
    mock_store.get_guild_timezone = AsyncMock(return_value=ZoneInfo("Asia/Tokyo"))
    return mock_store


@pytest.fixture
def mock_cache() -> MagicMock:
    mock_cache = MagicMock(spec=RedisCache)
    mock_cache.get_task_history_summary = AsyncMock(return_value=None)
    mock_cache.set_task_history_summary = AsyncMock()
    return mock_cache


@pytest.fixture
def summarizer(
    mock_ai: MagicMock, mock_store: MagicMock, mock_cache: MagicMock, telemetry: NullTelemetry
) -> TaskHistorySummarizer:
    formatter = ConversationFormatter(passthrough_user_resolver(), mock_store)
    return TaskHistorySummarizer(mock_ai, mock_store, formatter, mock_cache, telemetry, char_budget=1000)


async def test_skips_when_few_previous_runs(
    mock_store: MagicMock, summarizer: TaskHistorySummarizer, mock_ai: MagicMock
) -> None:
    mock_store.get_task_chain_messages = AsyncMock(
        return_value=[_msg(1, "request", user_id=USER_ID), _msg(2, "run 1"), _msg(3, "run 2")]
    )

    result = await summarizer.summarize(_task([1, 2, 3]), BOT_ID)

    assert result is None
    mock_ai.generate_content.assert_not_called()


async def test_summarizes_chain_with_task_prompt(
    mock_store: MagicMock, summarizer: TaskHistorySummarizer, mock_ai: MagicMock
) -> None:
    mock_store.get_task_chain_messages = AsyncMock(
        return_value=[_msg(1, "request", user_id=USER_ID), _msg(2, "猫"), _msg(3, "犬"), _msg(4, "鳥")]
    )

    result = await summarizer.summarize(_task([1, 2, 3, 4]), BOT_ID)

    assert result == "- 猫 (cat)\n- 犬 (dog)"
    mock_store.get_task_chain_messages.assert_awaited_once_with(1)
    kwargs = mock_ai.generate_content.await_args.kwargs
    assert "teach a new japanese word" in kwargs["prompt"]
    assert f"member_id {BOT_ID}" in kwargs["prompt"]
    message = kwargs["message"]
    assert message.startswith("<conversation_history>")
    assert message.index("request") < message.index("鳥")
    assert f"<member_id>{USER_ID}</member_id>" in message
    assert "<timestamp>2026-05-02 Sat 09:00 +09:00</timestamp>" in message
    assert kwargs["response_schema"] is TaskHistorySummary


async def test_returns_none_on_ai_failure(
    mock_store: MagicMock, mock_ai: MagicMock, summarizer: TaskHistorySummarizer, mock_cache: MagicMock
) -> None:
    mock_store.get_task_chain_messages = AsyncMock(return_value=[_msg(i, f"run {i}") for i in range(1, 5)])
    mock_ai.generate_content.side_effect = Exception("all clients failed")

    result = await summarizer.summarize(_task([1, 2, 3, 4]), BOT_ID)

    assert result is None
    mock_cache.set_task_history_summary.assert_not_called()


async def test_cache_hit_skips_ai(
    mock_store: MagicMock, mock_cache: MagicMock, summarizer: TaskHistorySummarizer, mock_ai: MagicMock
) -> None:
    mock_store.get_task_chain_messages = AsyncMock(return_value=[_msg(i, f"run {i}") for i in range(1, 5)])
    mock_cache.get_task_history_summary = AsyncMock(return_value="cached summary")

    result = await summarizer.summarize(_task([1, 2, 3, 4]), BOT_ID)

    assert result == "cached summary"
    mock_ai.generate_content.assert_not_called()
    mock_cache.set_task_history_summary.assert_not_called()


async def test_cache_miss_stores_summary_under_same_key(
    mock_store: MagicMock, summarizer: TaskHistorySummarizer, mock_cache: MagicMock
) -> None:
    mock_store.get_task_chain_messages = AsyncMock(return_value=[_msg(i, f"run {i}") for i in range(1, 5)])

    result = await summarizer.summarize(_task([1, 2, 3, 4]), BOT_ID)

    assert result == "- 猫 (cat)\n- 犬 (dog)"
    get_args = mock_cache.get_task_history_summary.await_args.args
    set_args = mock_cache.set_task_history_summary.await_args.args
    assert set_args == (*get_args, "- 猫 (cat)\n- 犬 (dog)")


async def test_cache_key_depends_on_messages_and_prompt(
    mock_store: MagicMock, summarizer: TaskHistorySummarizer, mock_cache: MagicMock
) -> None:
    async def key_for(messages: list[ChatMessage], prompt: str) -> tuple[int, str, str]:
        mock_store.get_task_chain_messages = AsyncMock(return_value=messages)
        task = _task([m.message_id for m in messages])
        task.prompt = prompt
        await summarizer.summarize(task, BOT_ID)
        return mock_cache.get_task_history_summary.await_args.args

    base = [_msg(i, f"run {i}") for i in range(1, 5)]
    key = await key_for(base, "prompt a")
    assert key == await key_for(base, "prompt a")
    assert key != await key_for([*base, _msg(5, "run 5")], "prompt a")
    assert key != await key_for(base, "prompt b")
