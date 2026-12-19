import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ai_router import AiRouter
from general_query_generator import GeneralQueryGenerator
from null_telemetry import NullTelemetry
from research_handoff import ProcessorResult, ResearchHandoffService
from schedule_engine import CATCHUP_STALENESS, ScheduleEngine
from schemas import GeneralParams
from store import ScheduledTask, Store
from task_history_summarizer import TaskHistorySummarizer


def _make_task(
    task_id: int = 1,
    cron: str | None = "0 9 * * *",
    tz: str = "Asia/Tokyo",
    next_run_at: datetime | None = None,
    chain_message_ids: list[int] | None = None,
) -> ScheduledTask:
    now = datetime(2026, 5, 23, 12, 0, tzinfo=timezone.utc)
    return ScheduledTask(
        task_id=task_id,
        guild_id=100,
        channel_id=200,
        creator_user_id=300,
        prompt="ping",
        cron_expression=cron,
        timezone=tz,
        next_run_at=next_run_at or now,
        last_run_at=None,
        created_at=now,
        updated_at=now,
        chain_message_ids=chain_message_ids or [],
    )


@pytest.fixture
def mock_store() -> MagicMock:
    store = MagicMock(spec=Store)
    store.list_scheduled_tasks = AsyncMock(return_value=[])
    store.update_task_next_run_at = AsyncMock()
    store.delete_scheduled_task = AsyncMock(return_value=True)
    store.record_task_run = AsyncMock()
    store.list_active_user_ids = AsyncMock(return_value=[])
    return store


@pytest.fixture
def mock_gqg() -> MagicMock:
    generator = MagicMock(spec=GeneralQueryGenerator)
    generator.handle_request = AsyncMock(return_value=ProcessorResult(text="response text"))
    return generator


@pytest.fixture
def mock_handoff_service() -> MagicMock:
    service = MagicMock(spec=ResearchHandoffService)
    service.save = AsyncMock()
    return service


@pytest.fixture
def mock_router() -> MagicMock:
    router = MagicMock(spec=AiRouter)
    router.extract_general_params = AsyncMock(
        return_value=GeneralParams(
            ai_backend="grok",
            temperature=0.7,
            cleaned_query="post a haiku",
            language_code="en",
            language_name="English",
        )
    )
    return router


@pytest.fixture
def mock_summarizer() -> MagicMock:
    summarizer = MagicMock(spec=TaskHistorySummarizer)
    summarizer.summarize = AsyncMock(return_value=None)
    return summarizer


@pytest.fixture
def mock_channel() -> MagicMock:
    channel = MagicMock()
    channel.send = AsyncMock(return_value=SimpleNamespace(id=555))
    return channel


@pytest.fixture
def mock_bot(mock_channel: MagicMock) -> MagicMock:
    bot = MagicMock()
    bot.get_channel = MagicMock(return_value=mock_channel)
    bot.user = SimpleNamespace(id=999, name="bot")
    return bot


@pytest.fixture
async def engine(
    mock_store: MagicMock,
    mock_gqg: MagicMock,
    mock_handoff_service: MagicMock,
    mock_router: MagicMock,
    mock_summarizer: MagicMock,
    mock_bot: MagicMock,
    telemetry: NullTelemetry,
) -> AsyncIterator[ScheduleEngine]:
    engine = ScheduleEngine(
        store=mock_store,
        telemetry=telemetry,
        general_query_generator=mock_gqg,
        handoff_service=mock_handoff_service,
        task_history_summarizer=mock_summarizer,
        chain_max_messages=100,
    )
    engine.ai_router = mock_router
    engine.bot = mock_bot
    engine._channel_conversation_fetcher = AsyncMock(return_value=[])
    yield engine

    if engine._loop_task is not None:
        engine._loop_task.cancel()
        try:
            await engine._loop_task
        except (asyncio.CancelledError, BaseException):
            pass


# ---- _compute_next_after_fire ----


def test_compute_next_after_fire_recurring(engine: ScheduleEngine) -> None:
    task = _make_task(cron="0 9 * * *", tz="Asia/Tokyo")
    now = datetime(2026, 5, 23, 12, 0, tzinfo=timezone.utc)
    nxt = engine._compute_next_after_fire(task, now)
    assert nxt is not None
    assert nxt.tzinfo == timezone.utc
    assert nxt > now


def test_compute_next_after_fire_invalid_timezone_falls_back_to_utc(engine: ScheduleEngine) -> None:
    # cron "0 9 * * *" anchored at 12:00 UTC, with UTC fallback, should produce
    # tomorrow at 09:00 UTC. (If it had used Asia/Tokyo, it would be 00:00 UTC.)
    task = _make_task(cron="0 9 * * *", tz="Made/Up_Zone")
    now = datetime(2026, 5, 23, 12, 0, tzinfo=timezone.utc)
    nxt = engine._compute_next_after_fire(task, now)
    assert nxt == datetime(2026, 5, 24, 9, 0, tzinfo=timezone.utc)


# ---- _dispatch_due_task ----


async def test_dispatch_one_off_deletes_row(engine: ScheduleEngine, mock_store: MagicMock) -> None:
    task = _make_task(task_id=7, cron=None)
    now = datetime(2026, 5, 23, 12, 0, tzinfo=timezone.utc)

    engine._execute = AsyncMock()

    await engine._dispatch_due_task(task, now)

    mock_store.delete_scheduled_task.assert_awaited_once_with(7)
    mock_store.update_task_next_run_at.assert_not_called()


async def test_dispatch_skips_stale_recurring_firing(engine: ScheduleEngine, mock_store: MagicMock) -> None:
    # Intended fire was > CATCHUP_STALENESS ago
    intended = datetime(2026, 5, 22, 0, 0, tzinfo=timezone.utc)
    now = intended + CATCHUP_STALENESS + timedelta(hours=1)
    task = _make_task(task_id=9, cron="0 9 * * *", next_run_at=intended)

    engine._execute = AsyncMock()

    await engine._dispatch_due_task(task, now)

    # Schedule advanced, but execute should NOT have been called
    mock_store.update_task_next_run_at.assert_awaited_once()
    engine._execute.assert_not_called()


async def test_dispatch_one_off_fires_even_when_stale(engine: ScheduleEngine) -> None:
    # One-off tasks fire regardless of staleness (per spec)
    intended = datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc)
    now = datetime(2026, 5, 23, 12, 0, tzinfo=timezone.utc)
    task = _make_task(task_id=11, cron=None, next_run_at=intended)

    engine._execute = AsyncMock()

    await engine._dispatch_due_task(task, now)

    engine._execute.assert_called_once()


# ---- _execute ----


async def test_execute_skips_send_when_generator_returns_none(
    engine: ScheduleEngine, mock_store: MagicMock, mock_gqg: MagicMock, mock_channel: MagicMock
) -> None:
    mock_gqg.handle_request.return_value = None
    task = _make_task()

    await engine._execute(task, intended_run_at=task.next_run_at, scheduled=True)

    mock_channel.send.assert_not_called()
    mock_store.record_task_run.assert_not_awaited()


async def test_execute_handles_channel_unavailable(
    engine: ScheduleEngine, mock_gqg: MagicMock, mock_channel: MagicMock, mock_bot: MagicMock
) -> None:
    mock_bot.get_channel.return_value = None
    mock_bot.fetch_channel = AsyncMock(side_effect=Exception("404 not found"))
    task = _make_task()

    await engine._execute(task, intended_run_at=task.next_run_at, scheduled=True)

    # Should not crash; nothing sent
    mock_channel.send.assert_not_called()
    mock_gqg.handle_request.assert_not_called()


async def test_fire_task_does_not_advance_schedule(
    engine: ScheduleEngine, mock_store: MagicMock, mock_gqg: MagicMock
) -> None:
    task = _make_task(task_id=5)
    await engine.fire_task(task)

    # Neither the schedule-advance nor the one-off-delete path should fire for run_now
    mock_store.update_task_next_run_at.assert_not_called()
    mock_store.delete_scheduled_task.assert_not_called()
    # But the task should still be executed
    mock_gqg.handle_request.assert_awaited_once()


# ---- _tick ----


async def test_tick_no_due_tasks_returns_early(
    engine: ScheduleEngine, mock_store: MagicMock, mock_gqg: MagicMock
) -> None:
    mock_store.list_scheduled_tasks.return_value = []
    await engine._tick()
    # No dispatching, no execution
    mock_store.update_task_next_run_at.assert_not_called()
    mock_store.delete_scheduled_task.assert_not_called()
    mock_gqg.handle_request.assert_not_called()


async def test_tick_dispatches_each_due_task(engine: ScheduleEngine, mock_store: MagicMock) -> None:
    t1 = _make_task(task_id=1, cron="0 9 * * *")
    t2 = _make_task(task_id=2, cron=None)  # one-off
    mock_store.list_scheduled_tasks.return_value = [t1, t2]

    engine._dispatch_due_task = AsyncMock()
    await engine._tick()

    assert engine._dispatch_due_task.await_count == 2
    # Verify list call was filtered with due_before
    list_kwargs = mock_store.list_scheduled_tasks.await_args.kwargs
    assert "due_before" in list_kwargs
    assert list_kwargs["limit"] == 20


# ---- start() ----


async def test_start_launches_loop_and_is_idempotent(engine: ScheduleEngine, mock_bot: MagicMock) -> None:
    fetcher = AsyncMock(return_value=[])
    await engine.start(mock_bot, fetcher)
    assert engine._loop_task is not None
    first_task = engine._loop_task

    # Second call should NOT replace the running task
    await engine.start(mock_bot, fetcher)
    assert engine._loop_task is first_task


# ---- _execute edge cases ----


async def test_execute_returns_when_engine_not_started(
    engine: ScheduleEngine, mock_gqg: MagicMock, mock_channel: MagicMock
) -> None:
    engine.bot = None
    engine._channel_conversation_fetcher = None
    task = _make_task()

    await engine._execute(task, intended_run_at=task.next_run_at, scheduled=True)

    mock_gqg.handle_request.assert_not_called()
    mock_channel.send.assert_not_called()


async def test_execute_swallows_generator_failure(
    engine: ScheduleEngine, mock_store: MagicMock, mock_gqg: MagicMock, mock_channel: MagicMock
) -> None:
    mock_gqg.handle_request.side_effect = Exception("AI failed")
    task = _make_task()

    # Should not raise — outer catch logs and returns
    await engine._execute(task, intended_run_at=task.next_run_at, scheduled=True)

    mock_channel.send.assert_not_called()
    mock_store.record_task_run.assert_not_called()


async def test_execute_fetches_channel_via_api_when_cache_misses(
    engine: ScheduleEngine, mock_channel: MagicMock, mock_bot: MagicMock
) -> None:
    mock_bot.get_channel.return_value = None
    mock_bot.fetch_channel = AsyncMock(return_value=mock_channel)
    task = _make_task()

    await engine._execute(task, intended_run_at=task.next_run_at, scheduled=True)

    mock_bot.fetch_channel.assert_awaited_once_with(task.channel_id)
    mock_channel.send.assert_awaited_once_with("response text", suppress_embeds=True)


async def test_execute_saves_handoff_against_sent_message(
    engine: ScheduleEngine,
    mock_store: MagicMock,
    mock_gqg: MagicMock,
    mock_channel: MagicMock,
    mock_handoff_service: MagicMock,
) -> None:
    # The handoff must be associated with the message the engine actually sent,
    # not with the task or any triggering message.
    handoff = "Verified: X was introduced in version B (https://example.com/notes)."
    mock_gqg.handle_request.return_value = ProcessorResult(text="response text", handoff=handoff)
    task = _make_task()

    await engine._execute(task, intended_run_at=task.next_run_at, scheduled=True)

    mock_channel.send.assert_awaited_once_with("response text", suppress_embeds=True)
    mock_handoff_service.save.assert_awaited_once_with(555, handoff)
    mock_store.record_task_run.assert_awaited_once()


async def test_execute_sends_task_as_request_from_creator(
    engine: ScheduleEngine, mock_gqg: MagicMock, mock_router: MagicMock
) -> None:
    # The firing is answered as a request authored by the task creator, so
    # GeneralQueryGenerator loads the creator's memory and the guild's context.
    task = _make_task()

    await engine._execute(task, intended_run_at=task.next_run_at, scheduled=True)

    request = mock_gqg.handle_request.await_args.args[1]
    assert request.message_id is None
    assert request.author_id == task.creator_user_id
    assert request.guild_id == task.guild_id
    assert request.content == task.prompt
    assert mock_router.extract_general_params.await_args.args[0] is request


# ---- reply chain ----


async def test_execute_without_chain_posts_plain_message_from_latest_context(
    engine: ScheduleEngine, mock_gqg: MagicMock, mock_channel: MagicMock
) -> None:
    task = _make_task(chain_message_ids=[])

    await engine._execute(task, intended_run_at=task.next_run_at, scheduled=True)

    _params, request, fetch_conversation, _bot_user = mock_gqg.handle_request.await_args.args
    await fetch_conversation()
    engine._channel_conversation_fetcher.assert_awaited_once_with(task.channel_id, None)
    mock_channel.send.assert_awaited_once_with("response text", suppress_embeds=True)
    assert request.reply_to_id is None


async def test_execute_replies_to_last_chain_message(
    engine: ScheduleEngine, mock_gqg: MagicMock, mock_channel: MagicMock
) -> None:
    task = _make_task(task_id=3, chain_message_ids=[10, 20, 30])

    await engine._execute(task, intended_run_at=task.next_run_at, scheduled=True)

    _params, request, fetch_conversation, _bot_user = mock_gqg.handle_request.await_args.args
    await fetch_conversation()
    engine._channel_conversation_fetcher.assert_awaited_once_with(task.channel_id, 30)
    reference = mock_channel.send.await_args.kwargs["reference"]
    assert reference.message_id == 30
    assert reference.channel_id == task.channel_id
    assert not reference.fail_if_not_exists
    assert request.reply_to_id == 30


async def test_execute_records_sent_message_in_chain(engine: ScheduleEngine, mock_store: MagicMock) -> None:
    task = _make_task(task_id=3, chain_message_ids=[10])

    await engine._execute(task, intended_run_at=task.next_run_at, scheduled=True)

    task_id, _last_run_at, message_id, max_chain_ids = mock_store.record_task_run.await_args.args
    assert task_id == 3
    assert message_id == 555
    assert max_chain_ids == 100


async def test_execute_passes_task_history_to_generator(
    engine: ScheduleEngine, mock_gqg: MagicMock, mock_summarizer: MagicMock
) -> None:
    mock_summarizer.summarize.return_value = "- covered: 猫 (cat)"
    task = _make_task(chain_message_ids=[10, 20, 30, 40])

    await engine._execute(task, intended_run_at=task.next_run_at, scheduled=True)

    mock_summarizer.summarize.assert_awaited_once_with(task, 999)
    assert mock_gqg.handle_request.await_args.kwargs["task_history"] == "- covered: 猫 (cat)"


async def test_fire_task_also_extends_chain(
    engine: ScheduleEngine, mock_store: MagicMock, mock_channel: MagicMock
) -> None:
    task = _make_task(task_id=5, chain_message_ids=[10])

    await engine.fire_task(task)

    mock_store.record_task_run.assert_awaited_once()
    assert mock_channel.send.await_args.kwargs["reference"].message_id == 10


# ---- _dispatch_due_task error handling ----


async def test_dispatch_store_failure_skips_execution(engine: ScheduleEngine, mock_store: MagicMock) -> None:
    mock_store.update_task_next_run_at.side_effect = Exception("DB down")
    task = _make_task(task_id=5, cron="0 9 * * *")
    engine._execute = AsyncMock()

    await engine._dispatch_due_task(task, datetime.now(timezone.utc))

    engine._execute.assert_not_called()
