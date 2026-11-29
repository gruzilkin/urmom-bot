import logging
from datetime import date, datetime, timezone
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import pytest

from conversation_formatter import format_timestamp
from fake_store import FakeStore
from store import GuildConfig, local_day_bounds


def test_tokyo_day_starts_at_previous_utc_afternoon() -> None:
    start, end = local_day_bounds(date(2026, 10, 15), ZoneInfo("Asia/Tokyo"))

    assert start == datetime(2026, 10, 14, 15, 0, tzinfo=timezone.utc)
    assert end == datetime(2026, 10, 15, 15, 0, tzinfo=timezone.utc)


def test_dst_start_day_is_23_hours() -> None:
    start, end = local_day_bounds(date(2026, 3, 8), ZoneInfo("America/Los_Angeles"))

    assert start == datetime(2026, 3, 8, 8, 0, tzinfo=timezone.utc)
    assert end == datetime(2026, 3, 9, 7, 0, tzinfo=timezone.utc)


def test_utc_day_is_unchanged() -> None:
    start, end = local_day_bounds(date(2026, 10, 15), ZoneInfo("UTC"))

    assert start == datetime(2026, 10, 15, 0, 0, tzinfo=timezone.utc)
    assert end == datetime(2026, 10, 16, 0, 0, tzinfo=timezone.utc)


def test_renders_local_time_with_weekday_and_offset() -> None:
    timestamp = datetime(2026, 10, 15, 12, 42, tzinfo=timezone.utc)

    assert format_timestamp(timestamp, ZoneInfo("Asia/Tokyo")) == "2026-10-15 Thu 21:42 +09:00"


def test_negative_offset_crosses_into_previous_day() -> None:
    timestamp = datetime(2026, 10, 15, 2, 5, tzinfo=timezone.utc)

    assert format_timestamp(timestamp, ZoneInfo("America/Los_Angeles")) == "2026-10-14 Wed 19:05 -07:00"


async def test_returns_configured_zone() -> None:
    store = FakeStore()
    with patch.object(
        store, "get_guild_config", AsyncMock(return_value=GuildConfig(guild_id=1, default_timezone="Asia/Tokyo"))
    ):
        assert await store.get_guild_timezone(1) == ZoneInfo("Asia/Tokyo")


async def test_invalid_zone_falls_back_to_utc(caplog: pytest.LogCaptureFixture) -> None:
    store = FakeStore()
    caplog.clear()
    with (
        patch.object(
            store, "get_guild_config", AsyncMock(return_value=GuildConfig(guild_id=1, default_timezone="Made/Up"))
        ),
        caplog.at_level("ERROR", logger="store"),
    ):
        assert await store.get_guild_timezone(1) == ZoneInfo("UTC")

    assert any(
        (record.name == "store" or record.name.startswith("store.")) and record.levelno >= logging.ERROR
        for record in caplog.records
    )
