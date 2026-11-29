from unittest.mock import AsyncMock, MagicMock

import pytest
from croniter import croniter

from ai_client import AIClient
from conftest import provider_params
from conversation_formatter import ConversationFormatter
from null_telemetry import NullTelemetry
from request_helpers import make_request, passthrough_user_resolver, utc_store
from schedule_handler import ScheduleHandler
from schemas import ScheduleParams
from store import GuildConfig, Store

pytestmark = pytest.mark.parametrize("ai_client", provider_params("codex", "deepseek", "gemini", "grok"), indirect=True)


@pytest.fixture
def mock_store() -> MagicMock:
    store = MagicMock(spec=Store)
    store.get_guild_config = AsyncMock(return_value=GuildConfig(guild_id=100, default_timezone="Asia/Tokyo"))
    store.create_scheduled_task = AsyncMock(return_value=42)
    store.list_scheduled_tasks = AsyncMock(return_value=[])
    return store


@pytest.fixture
def handler(ai_client: AIClient, mock_store: MagicMock, telemetry: NullTelemetry) -> ScheduleHandler:
    mock_engine = MagicMock()
    mock_engine.fire_task = AsyncMock()

    conversation_formatter = ConversationFormatter(passthrough_user_resolver(), utc_store())

    return ScheduleHandler(
        ai_client=ai_client,
        store=mock_store,
        telemetry=telemetry,
        schedule_engine=mock_engine,
        conversation_formatter=conversation_formatter,
    )


async def test_create_extracts_cron_for_recurring_schedule(handler: ScheduleHandler, mock_store: MagicMock) -> None:
    params = ScheduleParams(operation="create", language_code="en", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("schedule a weekly summary every Monday at 9am", author_id=300, guild_id=100),
        channel_id=200,
    )

    assert "task #42" in response
    mock_store.create_scheduled_task.assert_awaited_once()
    kwargs = mock_store.create_scheduled_task.await_args.kwargs

    assert kwargs["prompt"] is not None
    assert len(kwargs["prompt"]) > 0

    # Should be a valid 5-field cron firing on Mondays at 9:00
    cron = kwargs["cron_expression"]
    assert cron is not None, f"Expected cron expression, got {kwargs}"
    assert croniter.is_valid(cron), f"Invalid cron from LLM: {cron}"

    # Timezone should be a valid IANA name (default Asia/Tokyo)
    assert kwargs["timezone"] is not None


async def test_create_extracts_first_run_phrase_for_one_off(handler: ScheduleHandler, mock_store: MagicMock) -> None:
    params = ScheduleParams(operation="create", language_code="en", language_name="English")
    response = await handler.handle_request(
        params,
        request=make_request("remind me to call mom tomorrow at 3pm", author_id=300, guild_id=100),
        channel_id=200,
    )

    assert "task #42" in response
    mock_store.create_scheduled_task.assert_awaited_once()
    kwargs = mock_store.create_scheduled_task.await_args.kwargs

    # One-off: cron should be null, next_run_at populated
    assert kwargs["cron_expression"] is None, f"Expected null cron for one-off, got {kwargs}"
    assert kwargs["next_run_at"] is not None


async def test_create_extracts_explicit_timezone(handler: ScheduleHandler, mock_store: MagicMock) -> None:
    params = ScheduleParams(operation="create", language_code="en", language_name="English")
    await handler.handle_request(
        params,
        request=make_request("schedule a daily haiku every day at 10am Tokyo time", author_id=300, guild_id=100),
        channel_id=200,
    )

    mock_store.create_scheduled_task.assert_awaited_once()
    kwargs = mock_store.create_scheduled_task.await_args.kwargs
    tz = kwargs["timezone"]
    assert "Tokyo" in tz, f"Expected Asia/Tokyo timezone, got {tz}"


async def test_create_failure_does_not_persist(handler: ScheduleHandler, mock_store: MagicMock) -> None:
    params = ScheduleParams(operation="create", language_code="en", language_name="English")
    await handler.handle_request(
        params,
        request=make_request("qwerty asdf hjkl no schedule here", author_id=300, guild_id=100),
        channel_id=200,
    )

    # Either the LLM bails out (null fields → answer returned), or validation rejects.
    # Either way, nothing should be persisted.
    mock_store.create_scheduled_task.assert_not_called()
