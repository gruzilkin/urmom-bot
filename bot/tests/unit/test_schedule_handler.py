from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import pytest

from ai_client import AIClient
from conversation_formatter import ConversationFormatter
from null_telemetry import NullTelemetry
from request_helpers import make_request
from schedule_handler import ScheduleHandler
from schemas import (
    ScheduleCreateParams,
    ScheduleEditParams,
    ScheduleListParams,
    ScheduleParams,
    ScheduleTaskResolution,
)
from store import GuildConfig, ScheduledTask, Store


def _make_task(
    task_id: int = 1,
    prompt: str = "do thing",
    cron: str | None = "0 9 * * 1",
    tz: str = "Asia/Tokyo",
    next_run_at: datetime | None = None,
) -> ScheduledTask:
    now = datetime(2026, 5, 23, 12, 0, tzinfo=timezone.utc)
    return ScheduledTask(
        task_id=task_id,
        guild_id=100,
        channel_id=200,
        creator_user_id=300,
        prompt=prompt,
        cron_expression=cron,
        timezone=tz,
        next_run_at=next_run_at or (now + timedelta(days=1)),
        last_run_at=None,
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def mock_ai() -> MagicMock:
    return MagicMock(spec=AIClient)


@pytest.fixture
def mock_store() -> MagicMock:
    store = MagicMock(spec=Store)
    store.get_guild_config = AsyncMock(return_value=GuildConfig(guild_id=100, default_timezone="Asia/Tokyo"))
    store.create_scheduled_task = AsyncMock(return_value=42)
    store.update_scheduled_task = AsyncMock(return_value=True)
    store.delete_scheduled_task = AsyncMock(return_value=True)
    store.list_scheduled_tasks = AsyncMock(return_value=[])
    return store


@pytest.fixture
def mock_engine() -> MagicMock:
    engine = MagicMock()
    engine.fire_task = AsyncMock()
    return engine


@pytest.fixture
def handler(
    mock_ai: MagicMock, mock_store: MagicMock, mock_engine: MagicMock, telemetry: NullTelemetry
) -> ScheduleHandler:
    conversation_formatter = MagicMock(spec=ConversationFormatter)
    conversation_formatter.format_to_xml = AsyncMock(return_value="")
    return ScheduleHandler(
        ai_client=mock_ai,
        store=mock_store,
        telemetry=telemetry,
        schedule_engine=mock_engine,
        conversation_formatter=conversation_formatter,
    )


# ---- _compute_next_run_at ----


def test_compute_next_run_at_pure_recurring(handler: ScheduleHandler) -> None:
    tz = ZoneInfo("Asia/Tokyo")
    nxt = handler._compute_next_run_at(cron="0 9 * * 1", first_run_phrase=None, tz=tz)
    assert nxt.tzinfo == timezone.utc
    # Should be a Monday 9am Tokyo in the future
    assert nxt > datetime.now(timezone.utc)


def test_compute_next_run_at_first_run_override(handler: ScheduleHandler) -> None:
    tz = ZoneInfo("Asia/Tokyo")
    nxt = handler._compute_next_run_at(cron="0 9 * * 1", first_run_phrase="in 5 minutes", tz=tz)
    assert nxt.tzinfo == timezone.utc
    delta = nxt - datetime.now(timezone.utc)
    assert delta.total_seconds() > 0
    assert delta.total_seconds() < 10 * 60


def test_compute_next_run_at_one_off(handler: ScheduleHandler) -> None:
    tz = ZoneInfo("Asia/Tokyo")
    nxt = handler._compute_next_run_at(cron=None, first_run_phrase="in 30 minutes", tz=tz)
    assert nxt.tzinfo == timezone.utc


def test_compute_next_run_at_both_null_raises(handler: ScheduleHandler) -> None:
    tz = ZoneInfo("UTC")
    with pytest.raises(ValueError):
        handler._compute_next_run_at(cron=None, first_run_phrase=None, tz=tz)


def test_compute_next_run_at_bad_cron_raises(handler: ScheduleHandler) -> None:
    tz = ZoneInfo("UTC")
    with pytest.raises(ValueError):
        handler._compute_next_run_at(cron="not a cron", first_run_phrase=None, tz=tz)


def test_compute_next_run_at_bad_cron_with_first_run_phrase_raises(handler: ScheduleHandler) -> None:
    # Cron must be validated even when first_run_phrase provides the first firing,
    # otherwise a malformed cron would only blow up at firing time in the engine
    # and leave the task permanently stuck.
    tz = ZoneInfo("UTC")
    with pytest.raises(ValueError):
        handler._compute_next_run_at(cron="not a cron", first_run_phrase="in 5 minutes", tz=tz)


def test_compute_next_run_at_past_phrase_raises(handler: ScheduleHandler) -> None:
    tz = ZoneInfo("UTC")
    with pytest.raises(ValueError):
        handler._compute_next_run_at(cron=None, first_run_phrase="yesterday", tz=tz)


# ---- _create ----


async def test_create_success(handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock) -> None:
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleCreateParams(
            answer="Scheduled a weekly summary every Monday at 9am Asia/Tokyo.",
            prompt="post a weekly summary",
            cron_expression="0 9 * * 1",
            first_run_phrase=None,
            timezone="Asia/Tokyo",
        )
    )
    params = ScheduleParams(operation="create", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("schedule a weekly summary every Monday 9am", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert "task #42" in response
    mock_store.create_scheduled_task.assert_awaited_once()
    kwargs = mock_store.create_scheduled_task.await_args.kwargs
    assert kwargs["prompt"] == "post a weekly summary"
    assert kwargs["cron_expression"] == "0 9 * * 1"
    assert kwargs["timezone"] == "Asia/Tokyo"
    # The request message seeds the task's reply chain so the first run replies to it
    assert kwargs["chain_message_ids"] == [1000]


async def test_create_llm_failure_returns_answer_without_persisting(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock
) -> None:
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleCreateParams(answer="I couldn't understand your schedule.")
    )
    params = ScheduleParams(operation="create", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("gibberish", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert response == "I couldn't understand your schedule."
    mock_store.create_scheduled_task.assert_not_awaited()


async def test_create_invalid_timezone_rejected(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock
) -> None:
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleCreateParams(
            answer="OK",
            prompt="do thing",
            cron_expression="0 9 * * *",
            first_run_phrase=None,
            timezone="Made/Up_Zone",
        )
    )
    params = ScheduleParams(operation="create", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("schedule", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert "timezone" in response.lower()
    mock_store.create_scheduled_task.assert_not_awaited()


async def test_create_invalid_cron_rejected(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock
) -> None:
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleCreateParams(
            answer="OK",
            prompt="do thing",
            cron_expression="not a cron",
            first_run_phrase=None,
            timezone="UTC",
        )
    )
    params = ScheduleParams(operation="create", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("schedule", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert "schedule" in response.lower()
    mock_store.create_scheduled_task.assert_not_awaited()


# ---- _list ----


async def test_list_empty(handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock) -> None:
    mock_store.list_scheduled_tasks.return_value = []
    params = ScheduleParams(operation="list", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("what's scheduled?", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert "No scheduled tasks" in response
    # Should NOT call AI when empty
    mock_ai.generate_content.assert_not_called()


async def test_list_returns_answer(handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock) -> None:
    mock_store.list_scheduled_tasks.return_value = [_make_task()]
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleListParams(answer="You have 1 task: weekly summary on Mondays.")
    )
    params = ScheduleParams(operation="list", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("what's scheduled?", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert response == "You have 1 task: weekly summary on Mondays."


# ---- _delete ----


async def test_delete_resolved(handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock) -> None:
    task = _make_task(task_id=5)
    mock_store.list_scheduled_tasks.return_value = [task]
    mock_ai.generate_content = AsyncMock(return_value=ScheduleTaskResolution(task_id=5, answer="Deleted task 5."))
    params = ScheduleParams(operation="delete", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("delete task 5", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert response == "Deleted task 5."
    mock_store.delete_scheduled_task.assert_awaited_once_with(5)


async def test_delete_unresolved(handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock) -> None:
    mock_store.list_scheduled_tasks.return_value = [_make_task(task_id=5)]
    mock_ai.generate_content = AsyncMock(return_value=ScheduleTaskResolution(answer="I couldn't find that task."))
    params = ScheduleParams(operation="delete", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("delete the foo", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert response == "I couldn't find that task."
    mock_store.delete_scheduled_task.assert_not_awaited()


async def test_delete_task_belongs_to_different_channel_rejected(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock
) -> None:
    # LLM hallucinates a task_id that's not in the channel list
    mock_store.list_scheduled_tasks.return_value = [_make_task(task_id=5)]
    mock_ai.generate_content = AsyncMock(return_value=ScheduleTaskResolution(task_id=999, answer="Deleting..."))
    params = ScheduleParams(operation="delete", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("delete task 999", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert "doesn't belong" in response
    mock_store.delete_scheduled_task.assert_not_awaited()


# ---- _run_now ----


async def test_run_now_dispatches_to_engine(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock, mock_engine: MagicMock
) -> None:
    task = _make_task(task_id=5)
    mock_store.list_scheduled_tasks.return_value = [task]
    mock_ai.generate_content = AsyncMock(return_value=ScheduleTaskResolution(task_id=5, answer="Running task 5 now."))
    params = ScheduleParams(operation="run_now", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("run task 5 now", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert response == "Running task 5 now."
    # asyncio.create_task wraps fire_task; allow the scheduled task to run
    import asyncio

    await asyncio.sleep(0)
    mock_engine.fire_task.assert_awaited_once_with(task)


# ---- _edit ----


async def test_edit_success(handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock) -> None:
    existing = _make_task(task_id=5, prompt="old prompt", cron="0 9 * * 1")
    mock_store.list_scheduled_tasks.return_value = [existing]
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleEditParams(
            answer="Updated task 5's prompt.",
            task_id=5,
            prompt="new prompt",
            cron_expression="0 9 * * 1",
            first_run_phrase=None,
            timezone="Asia/Tokyo",
        )
    )
    params = ScheduleParams(operation="edit", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("change task 5's prompt to new prompt", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert response == "Updated task 5's prompt."
    mock_store.update_scheduled_task.assert_awaited_once()
    kwargs = mock_store.update_scheduled_task.await_args.kwargs
    assert kwargs["task_id"] == 5
    assert kwargs["prompt"] == "new prompt"


async def test_edit_recurring_prompt_only_preserves_next_run_at(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock
) -> None:
    # Recurring task whose first firing was set by a first_run_phrase override
    # (cron="0 9 * * *", but next_run_at=tomorrow 10:00). A prompt-only edit must
    # keep next_run_at as-is; recomputing from cron would skip the intended first
    # firing forward to the next 09:00 occurrence.
    existing_next = datetime(2026, 5, 25, 1, 0, tzinfo=timezone.utc)  # 10:00 JST
    existing = _make_task(
        task_id=5,
        prompt="old prompt",
        cron="0 9 * * *",
        next_run_at=existing_next,
    )
    mock_store.list_scheduled_tasks.return_value = [existing]
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleEditParams(
            answer="Updated task 5's prompt.",
            task_id=5,
            prompt="new prompt",
            cron_expression="0 9 * * *",  # LLM copied verbatim from XML
            first_run_phrase=None,
            timezone="Asia/Tokyo",
        )
    )
    params = ScheduleParams(operation="edit", language_name="English")
    await handler.handle_request(
        params,
        request=make_request("change task 5's prompt to new prompt", author_id=300, guild_id=100),
        channel_id=200,
    )
    mock_store.update_scheduled_task.assert_awaited_once()
    kwargs = mock_store.update_scheduled_task.await_args.kwargs
    assert kwargs["prompt"] == "new prompt"
    assert kwargs["cron_expression"] == "0 9 * * *"
    assert kwargs["next_run_at"] == existing_next


async def test_edit_recurring_cron_change_recomputes_next_run_at(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock
) -> None:
    # Sanity check: when the LLM returns a different cron, next_run_at IS recomputed.
    existing_next = datetime(2026, 5, 25, 1, 0, tzinfo=timezone.utc)
    existing = _make_task(task_id=5, cron="0 9 * * *", next_run_at=existing_next)
    mock_store.list_scheduled_tasks.return_value = [existing]
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleEditParams(
            answer="Updated schedule.",
            task_id=5,
            prompt="do thing",
            cron_expression="0 9 * * 1",  # changed from daily to weekly
            first_run_phrase=None,
            timezone="Asia/Tokyo",
        )
    )
    params = ScheduleParams(operation="edit", language_name="English")
    await handler.handle_request(
        params,
        request=make_request("make it weekly on Mondays", author_id=300, guild_id=100),
        channel_id=200,
    )
    kwargs = mock_store.update_scheduled_task.await_args.kwargs
    assert kwargs["next_run_at"] != existing_next


async def test_edit_one_off_prompt_only_preserves_schedule(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock
) -> None:
    # One-off task: cron is null in storage and there's no first_run_phrase in the
    # XML for the LLM to copy. A prompt-only edit must preserve next_run_at instead
    # of rejecting the edit.
    existing_next = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    existing = _make_task(task_id=8, prompt="old prompt", cron=None, next_run_at=existing_next)
    mock_store.list_scheduled_tasks.return_value = [existing]
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleEditParams(
            answer="Updated task 8's prompt.",
            task_id=8,
            prompt="new prompt",
            cron_expression=None,
            first_run_phrase=None,
            timezone="Asia/Tokyo",
        )
    )
    params = ScheduleParams(operation="edit", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("change task 8's prompt to new prompt", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert response == "Updated task 8's prompt."
    mock_store.update_scheduled_task.assert_awaited_once()
    kwargs = mock_store.update_scheduled_task.await_args.kwargs
    assert kwargs["task_id"] == 8
    assert kwargs["prompt"] == "new prompt"
    assert kwargs["cron_expression"] is None
    assert kwargs["next_run_at"] == existing_next


async def test_edit_unresolved_task(handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock) -> None:
    mock_store.list_scheduled_tasks.return_value = [_make_task(task_id=5)]
    mock_ai.generate_content = AsyncMock(return_value=ScheduleEditParams(answer="Couldn't find the task."))
    params = ScheduleParams(operation="edit", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("edit the foo", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert response == "Couldn't find the task."
    mock_store.update_scheduled_task.assert_not_awaited()


# ---- _render_tasks_xml ----


def test_render_tasks_xml_recurring(handler: ScheduleHandler) -> None:
    rendered = handler._render_tasks_xml([_make_task(task_id=1)])
    assert "<scheduled_tasks>" in rendered
    assert "<task_id>1</task_id>" in rendered
    assert "<cron_expression>0 9 * * 1</cron_expression>" in rendered
    assert "<timezone>Asia/Tokyo</timezone>" in rendered
    assert "<next_run_at>" in rendered


def test_render_tasks_xml_one_off_emits_empty_cron_element(handler: ScheduleHandler) -> None:
    task = _make_task(task_id=1, cron=None, tz="UTC")
    rendered = handler._render_tasks_xml([task])
    # One-off tasks have a self-closing cron_expression element
    assert "<cron_expression/>" in rendered
    assert "<cron_expression>" not in rendered


def test_render_tasks_xml_empty_list(handler: ScheduleHandler) -> None:
    rendered = handler._render_tasks_xml([])
    assert rendered == "<scheduled_tasks/>"


def test_render_tasks_xml_invalid_timezone_falls_back_to_isoformat(handler: ScheduleHandler) -> None:
    task = _make_task(task_id=1, tz="Made/Up_Zone")
    rendered = handler._render_tasks_xml([task])
    assert "<task_id>1</task_id>" in rendered
    # Falls back to ISO datetime when tz can't be resolved
    assert "<next_run_at>" in rendered
    # ISO datetime contains 'T'
    next_run_segment = rendered.split("<next_run_at>")[1].split("</next_run_at>")[0]
    assert "T" in next_run_segment


# ---- discovery methods (used by AI router) ----


def test_discovery_methods(handler: ScheduleHandler) -> None:
    from schemas import ScheduleParams as SP

    assert handler.get_parameter_schema() is SP
    assert "SCHEDULE" in handler.get_route_description()
    no_context = handler.get_parameter_extraction_prompt()
    with_context = handler.get_parameter_extraction_prompt("<conversation>recent stuff</conversation>")
    assert "operation" in no_context
    assert "recent stuff" in with_context


# ---- _compute_next_run_at edge case ----


def test_compute_next_run_at_unparseable_phrase_raises(handler: ScheduleHandler) -> None:
    from zoneinfo import ZoneInfo as Z

    with pytest.raises(ValueError):
        handler._compute_next_run_at(cron=None, first_run_phrase="asdkfjasdkfj qwerty", tz=Z("UTC"))


# ---- _create edge cases ----


async def test_create_with_only_prompt_returns_answer_without_persisting(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock
) -> None:
    # LLM returns prompt + tz but NO cron and NO phrase — invalid combination.
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleCreateParams(
            answer="Need a schedule.",
            prompt="do thing",
            cron_expression=None,
            first_run_phrase=None,
            timezone="UTC",
        )
    )
    params = ScheduleParams(operation="create", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("ambiguous request", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert response == "Need a schedule."
    mock_store.create_scheduled_task.assert_not_awaited()


async def test_create_invalid_guild_default_timezone_falls_back_to_utc(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock
) -> None:
    # Guild config has an invalid timezone string
    mock_store.get_guild_config.return_value = GuildConfig(guild_id=100, default_timezone="Made/Up")
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleCreateParams(
            answer="Scheduled.",
            prompt="do thing",
            cron_expression="0 9 * * *",
            first_run_phrase=None,
            timezone="UTC",
        )
    )
    params = ScheduleParams(operation="create", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("schedule", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert "task #42" in response


# ---- _edit edge cases ----


async def test_edit_empty_list(handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock) -> None:
    mock_store.list_scheduled_tasks.return_value = []
    params = ScheduleParams(operation="edit", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("edit task 5", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert "No scheduled tasks" in response
    mock_ai.generate_content.assert_not_called()


async def test_edit_llm_returns_null_data_fields(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock
) -> None:
    existing = _make_task(task_id=5)
    mock_store.list_scheduled_tasks.return_value = [existing]
    mock_ai.generate_content = AsyncMock(return_value=ScheduleEditParams(answer="Edit unclear.", task_id=5))
    params = ScheduleParams(operation="edit", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("edit something", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert response == "Edit unclear."
    mock_store.update_scheduled_task.assert_not_awaited()


async def test_edit_resolved_to_wrong_channel_rejected(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock
) -> None:
    # LLM hallucinates a task_id that doesn't exist in this channel
    mock_store.list_scheduled_tasks.return_value = [_make_task(task_id=5)]
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleEditParams(
            answer="OK",
            task_id=999,
            prompt="new",
            cron_expression="0 9 * * *",
            first_run_phrase=None,
            timezone="UTC",
        )
    )
    params = ScheduleParams(operation="edit", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("edit task 999", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert "doesn't belong" in response
    mock_store.update_scheduled_task.assert_not_awaited()


async def test_edit_invalid_timezone_rejected(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock
) -> None:
    mock_store.list_scheduled_tasks.return_value = [_make_task(task_id=5)]
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleEditParams(
            answer="OK",
            task_id=5,
            prompt="new prompt",
            cron_expression="0 9 * * *",
            first_run_phrase=None,
            timezone="Made/Up_Zone",
        )
    )
    params = ScheduleParams(operation="edit", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("edit task 5", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert "timezone" in response.lower()
    mock_store.update_scheduled_task.assert_not_awaited()


async def test_edit_invalid_cron_rejected(handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock) -> None:
    mock_store.list_scheduled_tasks.return_value = [_make_task(task_id=5)]
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleEditParams(
            answer="OK",
            task_id=5,
            prompt="new prompt",
            cron_expression="not a cron",
            first_run_phrase=None,
            timezone="UTC",
        )
    )
    params = ScheduleParams(operation="edit", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("edit task 5", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert "schedule" in response.lower()
    mock_store.update_scheduled_task.assert_not_awaited()


async def test_edit_invalid_guild_default_timezone_falls_back_to_utc(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock
) -> None:
    mock_store.get_guild_config.return_value = GuildConfig(guild_id=100, default_timezone="Made/Up")
    mock_store.list_scheduled_tasks.return_value = [_make_task(task_id=5)]
    mock_ai.generate_content = AsyncMock(
        return_value=ScheduleEditParams(
            answer="Updated.",
            task_id=5,
            prompt="new prompt",
            cron_expression="0 9 * * *",
            first_run_phrase=None,
            timezone="UTC",
        )
    )
    params = ScheduleParams(operation="edit", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("edit task 5", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert response == "Updated."


# ---- _delete / _run_now edge cases ----


async def test_delete_empty_list(handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock) -> None:
    mock_store.list_scheduled_tasks.return_value = []
    params = ScheduleParams(operation="delete", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("delete task 5", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert "No scheduled tasks" in response
    mock_ai.generate_content.assert_not_called()


async def test_run_now_empty_list(handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock) -> None:
    mock_store.list_scheduled_tasks.return_value = []
    params = ScheduleParams(operation="run_now", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("run task 5 now", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert "No scheduled tasks" in response
    mock_ai.generate_content.assert_not_called()


async def test_run_now_unresolved(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock, mock_engine: MagicMock
) -> None:
    mock_store.list_scheduled_tasks.return_value = [_make_task(task_id=5)]
    mock_ai.generate_content = AsyncMock(return_value=ScheduleTaskResolution(answer="Not found."))
    params = ScheduleParams(operation="run_now", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("run the foo now", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert response == "Not found."
    mock_engine.fire_task.assert_not_called()


async def test_run_now_resolved_to_wrong_channel_rejected(
    handler: ScheduleHandler, mock_ai: MagicMock, mock_store: MagicMock, mock_engine: MagicMock
) -> None:
    mock_store.list_scheduled_tasks.return_value = [_make_task(task_id=5)]
    mock_ai.generate_content = AsyncMock(return_value=ScheduleTaskResolution(task_id=999, answer="OK"))
    params = ScheduleParams(operation="run_now", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("run task 999 now", author_id=300, guild_id=100),
        channel_id=200,
    )
    assert "doesn't belong" in response
    mock_engine.fire_task.assert_not_called()
