import asyncio
from datetime import date, datetime, timedelta, timezone
from functools import partial
from unittest.mock import AsyncMock, Mock, patch
from zoneinfo import ZoneInfo

import pytest

from ai_client import AIClient, BlockedException
from fake_store import FakeStore
from fake_user_resolver import FakeUserResolver
from memory_manager import MemoryManager
from message_node import MessageNode
from null_redis_cache import NullRedisCache
from null_telemetry import NullTelemetry
from schemas import DailySummaries, MemoryContext, UserAliases, UserSummary
from store import GuildConfig
from request_helpers import utc_store

UTC = ZoneInfo("UTC")
TOKYO = ZoneInfo("Asia/Tokyo")
PHYSICS_START_DATE = date(1905, 3, 3)
SUMMARY_WINDOW_END = date(1905, 3, 6)


@pytest.fixture
def fake_store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def mock_store() -> Mock:
    return utc_store()


@pytest.fixture
def user_resolver() -> FakeUserResolver:
    return FakeUserResolver()


@pytest.fixture
def redis_cache() -> NullRedisCache:
    return NullRedisCache()


@pytest.fixture
def mock_summary_client() -> Mock:
    return Mock(spec=AIClient)


@pytest.fixture
def mock_alias_client() -> Mock:
    return Mock(spec=AIClient)


@pytest.fixture
def mock_merge_client() -> Mock:
    return Mock(spec=AIClient)


@pytest.fixture
def memory_manager_factory(
    telemetry: NullTelemetry,
    mock_summary_client: Mock,
    mock_alias_client: Mock,
    mock_merge_client: Mock,
    redis_cache: NullRedisCache,
) -> partial[MemoryManager]:
    return partial(
        MemoryManager,
        telemetry=telemetry,
        summary_client=mock_summary_client,
        alias_client=mock_alias_client,
        merge_client=mock_merge_client,
        redis_cache=redis_cache,
    )


@pytest.fixture
def memory_manager(memory_manager_factory: partial[MemoryManager], fake_store: FakeStore) -> MemoryManager:
    return memory_manager_factory(store=fake_store, user_resolver=fake_store.user_resolver)


@pytest.fixture
def mock_memory_manager_factory(
    memory_manager_factory: partial[MemoryManager], mock_store: Mock, user_resolver: FakeUserResolver
) -> partial[MemoryManager]:
    return partial(memory_manager_factory, store=mock_store, user_resolver=user_resolver)


@pytest.fixture
def mock_memory_manager(mock_memory_manager_factory: partial[MemoryManager]) -> MemoryManager:
    return mock_memory_manager_factory()


def _make_summaries_response(summaries: dict[int, str]) -> DailySummaries:
    return DailySummaries(summaries=[UserSummary(user_id=uid, summary=text) for uid, text in summaries.items()])


@pytest.fixture
def tokyo_summaries(fake_store: FakeStore) -> dict[int, str]:
    return {fake_store.physicist_ids["Einstein"]: "Einstein talked physics"}


@pytest.fixture
def tokyo_memory_manager(
    memory_manager: MemoryManager,
    fake_store: FakeStore,
    mock_alias_client: Mock,
    mock_summary_client: Mock,
    tokyo_summaries: dict[int, str],
) -> MemoryManager:
    fake_store.get_guild_config = AsyncMock(
        side_effect=lambda guild_id: GuildConfig(guild_id=guild_id, default_timezone=TOKYO.key)
    )
    mock_alias_client.generate_content = AsyncMock(return_value=UserAliases(aliases=[]))
    mock_summary_client.generate_content = AsyncMock(return_value=_make_summaries_response(tokyo_summaries))
    return memory_manager


async def test_historical_daily_cache_hit(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    historical_date = date(1905, 3, 4)
    bohr_id = physicist_ids["Bohr"]
    expected_summary = "Bohr proposed quantized atomic energy levels to explain hydrogen spectra"
    expected_summaries = {bohr_id: expected_summary}

    await fake_store.save_daily_summaries(physics_guild_id, historical_date, expected_summaries)

    mock_summary_client.generate_content.reset_mock()

    with patch("memory_manager.datetime", side_effect=datetime) as mock_datetime:
        mock_datetime.now.return_value = datetime(1905, 3, 5, 12, 0, tzinfo=timezone.utc)

        daily_summaries = await memory_manager._daily_summary(physics_guild_id, historical_date)
        result = daily_summaries.get(bohr_id)

    assert result == expected_summary
    mock_summary_client.generate_content.assert_not_called()


async def test_context_cache_hit_identical_content(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_merge_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    facts = "Einstein is a theoretical physicist known for relativity theory and photoelectric effect work"
    current_day = "Einstein discussed quantum nature of light and challenged classical wave theory"
    historical = "Einstein has been developing revolutionary theories about space, time, and energy"

    mock_merge_client.generate_content = AsyncMock(
        return_value=MemoryContext(
            context=(
                "Einstein is a revolutionary physicist who challenges classical physics"
                " with quantum and relativity theories"
            )
        )
    )

    einstein_id = physicist_ids["Einstein"]
    daily_summaries = {date(2025, 1, 1): current_day, date(2025, 1, 2): historical}
    result1 = await memory_manager._merge_context(physics_guild_id, einstein_id, facts, daily_summaries)
    result2 = await memory_manager._merge_context(physics_guild_id, einstein_id, facts, daily_summaries)

    expected_context = (
        "Einstein is a revolutionary physicist who challenges classical physics with quantum and relativity theories"
    )
    assert result1 == expected_context
    assert result2 == expected_context
    mock_merge_client.generate_content.assert_called_once()


async def test_context_cache_miss_changed_facts(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_merge_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    original_facts = "Bohr is a physicist working on atomic structure"
    updated_facts = "Bohr is a physicist who proposed quantized electron orbits in atoms, explaining hydrogen spectra"
    current_day = "Bohr discussed revolutionary atomic models with quantized energy levels"
    historical = "Bohr has been developing new atomic theories that explain spectral lines"

    mock_merge_client.generate_content = AsyncMock(
        return_value=MemoryContext(context="Bohr is revolutionizing atomic physics with quantum orbital theory")
    )

    bohr_id = physicist_ids["Bohr"]
    daily_summaries_orig = {date(2025, 1, 1): current_day, date(2025, 1, 2): historical}
    daily_summaries_upd = {date(2025, 1, 1): current_day, date(2025, 1, 2): historical}
    await memory_manager._merge_context(physics_guild_id, bohr_id, original_facts, daily_summaries_orig)
    await memory_manager._merge_context(physics_guild_id, bohr_id, updated_facts, daily_summaries_upd)

    assert mock_merge_client.generate_content.call_count == 2


async def test_empty_messages_returns_empty_dict(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id

    no_message_date = date(1905, 3, 2)

    result = await memory_manager._create_daily_summaries(physics_guild_id, no_message_date, UTC)

    assert result == {}
    mock_summary_client.generate_content.assert_not_called()


async def test_no_memories_returns_none(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver, mock_store: Mock
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids

    mock_store.get_user_facts = AsyncMock(return_value=None)

    with patch.object(mock_memory_manager, "_daily_summary", return_value={}):
        result = await mock_memory_manager.get_memory(physics_guild_id, physicist_ids["Einstein"])

    assert result is None


async def test_facts_only_returns_facts_directly(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver, mock_store: Mock
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids

    facts = (
        "Einstein is the theoretical physicist who developed special relativity and explained the photoelectric effect"
    )
    mock_store.get_user_facts = AsyncMock(return_value=facts)

    with patch.object(mock_memory_manager, "_daily_summary", return_value={}):
        result = await mock_memory_manager.get_memory(physics_guild_id, physicist_ids["Einstein"])

    assert result == facts


async def test_current_day_only_returns_current_day_directly(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver, mock_store: Mock
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids

    current_summary = "Planck defended wave theory while questioning Einstein's quantum hypothesis about energy packets"
    mock_store.get_user_facts = AsyncMock(return_value=None)

    with patch.object(
        mock_memory_manager,
        "_daily_summary",
        side_effect=lambda guild_id, date: {physicist_ids["Planck"]: current_summary}
        if date == datetime.now(timezone.utc).date()
        else {},
    ):
        result = await mock_memory_manager.get_memory(physics_guild_id, physicist_ids["Planck"])

    assert result == current_summary


async def test_historical_only_returns_historical_directly(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver, mock_store: Mock
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids

    historical_summary = "User has been consistently active"
    mock_store.get_user_facts = AsyncMock(return_value=None)

    def daily_summary_side_effect(guild_id: int, for_date: date) -> dict[int, str]:
        if for_date == datetime.now(timezone.utc).date() - timedelta(days=1):
            return {physicist_ids["Bohr"]: historical_summary}
        return {}

    with patch.object(mock_memory_manager, "_daily_summary", side_effect=daily_summary_side_effect):
        result = await mock_memory_manager.get_memory(physics_guild_id, physicist_ids["Bohr"])

    assert result == historical_summary


async def test_multiple_sources_attempts_merge(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver, mock_store: Mock
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids

    facts = "User likes coffee"
    current_summary = "User worked today"
    historical_summary = "User programs regularly"
    merged_result = "Combined user context"

    mock_store.get_user_facts = AsyncMock(return_value=facts)

    with patch.object(
        mock_memory_manager,
        "_daily_summary",
        side_effect=lambda guild_id, date: {physicist_ids["Thomson"]: current_summary}
        if date == datetime.now(timezone.utc).date()
        else {physicist_ids["Thomson"]: historical_summary},
    ):
        with patch.object(mock_memory_manager, "_merge_context", return_value=merged_result) as mock_merge:
            result = await mock_memory_manager.get_memory(physics_guild_id, physicist_ids["Thomson"])

    assert result == merged_result
    assert len(mock_merge.call_args_list) == 1
    call_args = mock_merge.call_args_list[0]
    assert call_args[0][0] == physics_guild_id
    assert call_args[0][1] == physicist_ids["Thomson"]
    assert call_args[0][2] == facts
    daily_summaries = call_args[0][3]
    assert isinstance(daily_summaries, dict)
    assert datetime.now(timezone.utc).date() in daily_summaries
    assert daily_summaries[datetime.now(timezone.utc).date()] == current_summary


async def test_merge_failure_falls_back_to_facts(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver, mock_store: Mock
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids

    facts = "User likes coffee"
    current_summary = "User worked today"
    historical_summary = "User programs regularly"

    mock_store.get_user_facts = AsyncMock(return_value=facts)

    with patch.object(
        mock_memory_manager,
        "_daily_summary",
        side_effect=lambda guild_id, date: {physicist_ids["Rutherford"]: current_summary}
        if date == datetime.now(timezone.utc).date()
        else {physicist_ids["Rutherford"]: historical_summary},
    ):
        with patch.object(mock_memory_manager, "_merge_context", side_effect=Exception("AI service unavailable")):
            result = await mock_memory_manager.get_memory(physics_guild_id, physicist_ids["Rutherford"])

    assert result == facts


async def test_merge_failure_falls_back_to_current_day_when_no_facts(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver, mock_store: Mock
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids

    current_summary = "User worked today"
    historical_summary = "User programs regularly"

    mock_store.get_user_facts = AsyncMock(return_value=None)

    with patch.object(
        mock_memory_manager,
        "_daily_summary",
        side_effect=lambda guild_id, date: {physicist_ids["Schrödinger"]: current_summary}
        if date == datetime.now(timezone.utc).date()
        else {physicist_ids["Schrödinger"]: historical_summary},
    ):
        with patch.object(mock_memory_manager, "_merge_context", side_effect=Exception("AI service unavailable")):
            result = await mock_memory_manager.get_memory(physics_guild_id, physicist_ids["Schrödinger"])

    assert result == current_summary


async def test_merge_failure_falls_back_to_historical_when_no_facts_or_current(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver, mock_store: Mock
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids

    historical_summary = "User programs regularly"

    mock_store.get_user_facts = AsyncMock(return_value=None)

    with patch.object(
        mock_memory_manager,
        "_daily_summary",
        side_effect=lambda guild_id, date: {}
        if date == datetime.now(timezone.utc).date()
        else {physicist_ids["Heisenberg"]: historical_summary},
    ):
        with patch.object(mock_memory_manager, "_merge_context", side_effect=Exception("AI service unavailable")):
            result = await mock_memory_manager.get_memory(physics_guild_id, physicist_ids["Heisenberg"])

    assert result == historical_summary


async def test_store_failure_propagates_exception(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver, mock_store: Mock
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids

    mock_store.get_user_facts = AsyncMock(side_effect=Exception("Database connection failed"))

    with patch.object(mock_memory_manager, "_daily_summary", return_value={}):
        with pytest.raises(Exception) as exc_info:
            await mock_memory_manager.get_memory(physics_guild_id, physicist_ids["Born"])

        assert str(exc_info.value) == "Database connection failed"


async def test_current_day_summary_failure_handled_gracefully(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver, mock_store: Mock
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids

    facts = "User likes coffee"
    mock_store.get_user_facts = AsyncMock(return_value=facts)

    with patch.object(mock_memory_manager, "_daily_summary", side_effect=Exception("AI service error")):
        result = await mock_memory_manager.get_memory(physics_guild_id, physicist_ids["Curie"])

    assert result == facts


async def test_message_formatting_xml_structure(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    einstein_id = physicist_ids["Einstein"]

    mock_summary_client.generate_content = AsyncMock(
        return_value=DailySummaries(
            summaries=[UserSummary(user_id=einstein_id, summary="Einstein discussed quantum hypothesis with Planck")]
        )
    )

    await memory_manager._create_daily_summaries(physics_guild_id, PHYSICS_START_DATE, UTC)

    call_args = mock_summary_client.generate_content.call_args
    prompt = call_args[1]["message"]

    assert "<message>" in prompt
    assert "<timestamp>1905-03-03 Fri 09:15 +00:00</timestamp>" in prompt
    assert f"<member_id>{einstein_id}</member_id>" in prompt
    assert "<member_name>Einstein</member_name>" in prompt

    # This content comes directly from FakeStore's data for March 3rd, 1905
    expected_content = (
        "Good morning colleagues. I've been pondering the photoelectric effect."
        " Light seems to behave as discrete packets of energy,"
        " not continuous waves as we've long assumed."
    )
    assert f"<content>{expected_content}</content>" in prompt

    assert "</message>" in prompt


async def test_summaries_for_members_not_offered_are_discarded(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    einstein_id = physicist_ids["Einstein"]

    mock_summary_client.generate_content = AsyncMock(
        return_value=DailySummaries(
            summaries=[
                UserSummary(user_id=str(einstein_id), summary="Einstein discussed quantum theory"),
                UserSummary(user_id="285005165772406800", summary="Nobody discussed anything"),
            ]
        )
    )

    result = await memory_manager._create_daily_summaries(physics_guild_id, PHYSICS_START_DATE, UTC)

    assert result == {einstein_id: "Einstein discussed quantum theory"}


async def test_user_deduplication(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    einstein_id = physicist_ids["Einstein"]
    bohr_id = physicist_ids["Bohr"]

    mock_summary_client.generate_content = AsyncMock(
        return_value=DailySummaries(
            summaries=[
                UserSummary(user_id=einstein_id, summary="Einstein discussed quantum theory"),
                UserSummary(user_id=bohr_id, summary="Bohr proposed quantized energy levels"),
            ]
        )
    )

    await memory_manager._create_daily_summaries(physics_guild_id, PHYSICS_START_DATE, UTC)

    call_args = mock_summary_client.generate_content.call_args
    prompt = call_args[1]["message"]

    einstein_user_entries = prompt.count(f"<member><member_id>{einstein_id}</member_id>")
    bohr_user_entries = prompt.count(f"<member><member_id>{bohr_id}</member_id>")

    assert einstein_user_entries == 1, "Einstein should appear only once in user list despite multiple messages"

    assert bohr_user_entries == 1, "Bohr should appear only once in user list"

    assert prompt.count("<message>") == 10, "All 10 individual messages should be included"


async def test_ingest_message_adds_to_store(memory_manager: MemoryManager, fake_store: FakeStore) -> None:
    physics_guild_id = fake_store.physics_guild_id

    message_date = date(2025, 7, 1)
    message = MessageNode(
        id=12345,
        channel_id=67890,
        author_id=11111,
        guild_id=physics_guild_id,
        content="Test message content for state-based test",
        mentioned_user_ids=[],
        created_at=datetime(2025, 7, 1, 12, 0, tzinfo=timezone.utc),
    )

    initial_messages = await fake_store.get_chat_messages_for_date(physics_guild_id, message_date, UTC)
    initial_message_count = len(initial_messages)

    await memory_manager.ingest_message(message)

    final_messages = await fake_store.get_chat_messages_for_date(physics_guild_id, message_date, UTC)
    assert len(final_messages) == initial_message_count + 1

    added_message = final_messages[-1]

    assert added_message.guild_id == physics_guild_id
    assert added_message.channel_id == message.channel_id
    assert added_message.user_id == message.author_id
    assert added_message.message_text == message.content
    assert added_message.timestamp == message.created_at


async def test_get_memories_batch_processing_multiple_users(
    memory_manager: MemoryManager, fake_store: FakeStore
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    user_ids = [physicist_ids["Einstein"], physicist_ids["Bohr"], physicist_ids["Planck"]]

    with patch.object(memory_manager, "_build_member_memory", new_callable=AsyncMock) as mock_build:
        mock_build.side_effect = lambda guild_id, user_id: f"Combined memory for {user_id}"

        result = await memory_manager.get_memories(physics_guild_id, user_ids)

        assert isinstance(result, dict)
        assert len(result) == 3
        for user_id in user_ids:
            assert user_id in result
            assert result[user_id] == f"Combined memory for {user_id}"


async def test_get_memories_empty_user_list_returns_empty_dict(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock, mock_alias_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id

    result = await memory_manager.get_memories(physics_guild_id, [])

    assert result == {}
    mock_summary_client.generate_content.assert_not_called()
    mock_alias_client.generate_content.assert_not_called()


async def test_daily_summary_blocked_returns_empty(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id

    historical_date = date(1905, 3, 3)
    blocked_reason = "PROHIBITED_CONTENT"

    mock_summary_client.generate_content = AsyncMock(side_effect=BlockedException(reason=blocked_reason))

    result = await memory_manager._daily_summary(physics_guild_id, historical_date)

    assert result == {}, "Blocked summaries should return empty dict"
    mock_summary_client.generate_content.assert_awaited_once()
    stored = await fake_store.get_daily_summaries(physics_guild_id, historical_date)
    assert stored == {}


async def test_daily_summary_failure_doesnt_block_other_dates(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids
    all_dates = [SUMMARY_WINDOW_END - timedelta(days=i) for i in range(7)]

    failing_date = all_dates[1]
    successful_date = all_dates[2]

    async def daily_summary_side_effect(guild_id: int, for_date: date) -> dict[int, str]:
        if for_date == failing_date:
            raise ValueError("AI service unavailable for this date")
        elif for_date == successful_date:
            return {physicist_ids["Einstein"]: "Successful summary"}
        return {}

    with patch.object(mock_memory_manager, "_daily_summary", side_effect=daily_summary_side_effect):
        results = await mock_memory_manager._fetch_all_daily_summaries(physics_guild_id, all_dates)

        assert successful_date in results
        assert results[successful_date] == {physicist_ids["Einstein"]: "Successful summary"}
        if failing_date in results:
            assert results[failing_date] == {}


async def test_merge_failure_isolated_per_user(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver, mock_store: Mock
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids

    einstein_id = physicist_ids["Einstein"]
    bohr_id = physicist_ids["Bohr"]
    planck_id = physicist_ids["Planck"]
    user_ids = [einstein_id, bohr_id, planck_id]

    mock_store.get_user_facts = AsyncMock(
        side_effect=lambda guild_id, user_id: f"Facts for {user_id}" if user_id != bohr_id else "Bohr facts"
    )

    async def merge_context_side_effect(
        guild_id: int, user_id: int, facts: str | None, daily_summaries: dict[date, str]
    ) -> str:
        if user_id == bohr_id:
            raise ValueError("AI merge failed for Bohr")
        return f"Merged context for {user_id}"

    daily_summaries_by_date = {
        SUMMARY_WINDOW_END: {einstein_id: "Einstein today", planck_id: "Planck today"},
        SUMMARY_WINDOW_END - timedelta(days=1): {
            einstein_id: "Einstein yesterday",
            bohr_id: "Bohr yesterday",
            planck_id: "Planck yesterday",
        },
    }

    with (
        patch.object(
            mock_memory_manager,
            "_fetch_all_daily_summaries",
            new_callable=AsyncMock,
            return_value=daily_summaries_by_date,
        ),
        patch.object(mock_memory_manager, "_merge_context", side_effect=merge_context_side_effect),
    ):
        results = await mock_memory_manager.get_memories(physics_guild_id, user_ids)

        assert einstein_id in results
        assert results[einstein_id] == f"Merged context for {einstein_id}"
        assert planck_id in results
        assert results[planck_id] == f"Merged context for {planck_id}"
        assert bohr_id in results
        assert results[bohr_id] == "Bohr facts"


async def test_context_merge_failure_isolated_per_user(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids

    einstein_id = physicist_ids["Einstein"]
    bohr_id = physicist_ids["Bohr"]
    planck_id = physicist_ids["Planck"]

    async def merge_context_side_effect(
        guild_id: int, user_id: int, facts: str | None, daily_summaries: dict[date, str]
    ) -> str:
        if user_id == bohr_id:
            raise ValueError("AI merge failed for Bohr")
        return f"Merged context for {user_id}"

    with patch.object(mock_memory_manager, "_merge_context", side_effect=merge_context_side_effect):
        einstein_result = await mock_memory_manager._create_user_memory(
            physics_guild_id, einstein_id, "Einstein facts", {SUMMARY_WINDOW_END: "Einstein current"}
        )
        bohr_result = await mock_memory_manager._create_user_memory(
            physics_guild_id, bohr_id, "Bohr facts", {SUMMARY_WINDOW_END: "Bohr current"}
        )
        planck_result = await mock_memory_manager._create_user_memory(
            physics_guild_id, planck_id, "Planck facts", {SUMMARY_WINDOW_END: "Planck current"}
        )

        assert einstein_result == f"Merged context for {einstein_id}"
        assert bohr_result == "Bohr facts"
        assert planck_result == f"Merged context for {planck_id}"


async def test_current_day_vs_historical_day_cache_separation(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock, redis_cache: NullRedisCache
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    today = date(1905, 3, 6)
    yesterday = date(1905, 3, 5)
    einstein_id = physicist_ids["Einstein"]

    mock_summary_client.generate_content = AsyncMock(
        return_value=DailySummaries(summaries=[UserSummary(user_id=einstein_id, summary="Einstein discussed physics")])
    )

    with patch("memory_manager.datetime", side_effect=datetime) as mock_datetime:
        mock_datetime.now.return_value = datetime(1905, 3, 6, 12, 0, tzinfo=timezone.utc)

        await memory_manager._daily_summary(physics_guild_id, today)
        yesterday_result = await memory_manager._daily_summary(physics_guild_id, yesterday)

        redis_today = await redis_cache.get_daily_summary(physics_guild_id, today)
        assert redis_today is not None
        stored_today = await fake_store.get_daily_summaries(physics_guild_id, today)
        assert stored_today == {}

        redis_yesterday = await redis_cache.get_daily_summary(physics_guild_id, yesterday)
        assert redis_yesterday is None
        stored_yesterday = await fake_store.get_daily_summaries(physics_guild_id, yesterday)
        assert stored_yesterday == yesterday_result


async def test_context_merge_content_based_hashing(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_merge_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    daily_summaries = {date(1905, 3, 5): "Summary A", date(1905, 3, 4): "Summary B"}
    facts = "Test facts"
    user_id = physicist_ids["Einstein"]
    mock_merge_client.generate_content.return_value = MemoryContext(context="Merged Summary")

    await memory_manager._merge_context(physics_guild_id, user_id, facts, daily_summaries)
    await memory_manager._merge_context(physics_guild_id, user_id, facts, daily_summaries)

    mock_merge_client.generate_content.assert_called_once()


async def test_context_cache_with_content_hashing(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_merge_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    facts = "Facts"
    current_day = "Current Day"
    historical = "Historical"
    user_id = physicist_ids["Einstein"]
    mock_merge_client.generate_content.return_value = MemoryContext(context="Merged Context")

    daily_summaries = {
        datetime.now(timezone.utc).date(): current_day,
        datetime.now(timezone.utc).date() - timedelta(days=1): historical,
    }
    await memory_manager._merge_context(physics_guild_id, user_id, facts, daily_summaries)
    await memory_manager._merge_context(physics_guild_id, user_id, facts, daily_summaries)

    mock_merge_client.generate_content.assert_called_once()


async def test_single_source_memory_skips_ai_merge(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver, mock_merge_client: Mock
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids

    facts = "Just the facts"
    user_id = physicist_ids["Einstein"]

    result = await mock_memory_manager._create_user_memory(physics_guild_id, user_id, facts, {})

    assert result == facts
    mock_merge_client.generate_content.assert_not_called()


async def test_merge_failure_cascading_fallback_priority(
    mock_memory_manager: MemoryManager, user_resolver: FakeUserResolver, mock_merge_client: Mock
) -> None:
    """Test fallback hierarchy: facts -> most recent daily summary -> None."""
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids

    user_id = physicist_ids["Einstein"]
    facts = "Facts are most important"
    recent_summary = "Recent daily summary"
    older_summary = "Older daily summary"

    mock_merge_client.generate_content.side_effect = Exception("AI merge failed")

    daily_summaries = {date(2025, 1, 3): recent_summary, date(2025, 1, 1): older_summary}
    result1 = await mock_memory_manager._create_user_memory(physics_guild_id, user_id, facts, daily_summaries)
    assert result1 == facts

    result2 = await mock_memory_manager._create_user_memory(physics_guild_id, user_id, None, daily_summaries)
    assert result2 == recent_summary

    result3 = await mock_memory_manager._create_user_memory(physics_guild_id, user_id, None, {})
    assert result3 is None


async def test_fetch_all_daily_summaries_uses_asyncio_gather(
    memory_manager: MemoryManager, fake_store: FakeStore
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    all_dates = [SUMMARY_WINDOW_END - timedelta(days=i) for i in range(7)]

    async def slow_daily_summary(*args: object, **kwargs: object) -> dict[int, str]:
        await asyncio.sleep(0.1)
        return {}

    with patch.object(memory_manager, "_daily_summary", side_effect=slow_daily_summary) as mock_daily_summary:
        start_time = asyncio.get_event_loop().time()
        await memory_manager._fetch_all_daily_summaries(physics_guild_id, all_dates)
        end_time = asyncio.get_event_loop().time()

        assert mock_daily_summary.call_count == len(all_dates)
        assert end_time - start_time < 0.5


async def test_get_memories_merges_users_concurrently(memory_manager: MemoryManager, fake_store: FakeStore) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids
    all_dates = [SUMMARY_WINDOW_END - timedelta(days=i) for i in range(7)]

    user_ids = [physicist_ids["Einstein"], physicist_ids["Bohr"], physicist_ids["Planck"]]
    daily_summaries_by_date = {all_dates[1]: {uid: "Summary" for uid in user_ids}}

    fake_store.get_user_facts = AsyncMock(side_effect=lambda guild_id, user_id: f"Facts for {user_id}")

    async def slow_merge_context(*args: object, **kwargs: object) -> str:
        await asyncio.sleep(0.1)
        return "Merged context"

    with (
        patch.object(
            memory_manager,
            "_fetch_all_daily_summaries",
            new_callable=AsyncMock,
            return_value=daily_summaries_by_date,
        ),
        patch.object(memory_manager, "_merge_context", side_effect=slow_merge_context) as mock_merge,
    ):
        start_time = asyncio.get_event_loop().time()
        await memory_manager.get_memories(physics_guild_id, user_ids)
        end_time = asyncio.get_event_loop().time()

        assert mock_merge.call_count == len(user_ids)
        assert end_time - start_time < 0.2


async def test_user_memory_creation_concurrent(memory_manager: MemoryManager, fake_store: FakeStore) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    user_ids = [physicist_ids["Einstein"], physicist_ids["Bohr"], physicist_ids["Planck"]]

    async def slow_create_user_memory(
        guild_id: int, user_id: int, facts: str | None, daily_summaries: dict[date, str]
    ) -> str:
        await asyncio.sleep(0.1)
        return f"Memory for {user_id}"

    with (
        patch.object(memory_manager, "_fetch_all_daily_summaries", new_callable=AsyncMock, return_value={}),
        patch.object(memory_manager, "_create_user_memory", side_effect=slow_create_user_memory),
    ):
        start_time = asyncio.get_event_loop().time()
        await memory_manager.get_memories(physics_guild_id, user_ids)
        end_time = asyncio.get_event_loop().time()

        assert end_time - start_time < 0.2


async def test_complex_mixed_failure_scenario(memory_manager: MemoryManager, fake_store: FakeStore) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    user_ids = [physicist_ids["Einstein"], physicist_ids["Bohr"], physicist_ids["Planck"]]

    per_member = {
        physicist_ids["Einstein"]: "Einstein facts",
        physicist_ids["Bohr"]: "Bohr current day summary",
        physicist_ids["Planck"]: "Planck historical",
    }

    with patch.object(memory_manager, "_build_member_memory", new_callable=AsyncMock) as mock_build:
        mock_build.side_effect = lambda guild_id, user_id: per_member[user_id]

        results = await memory_manager.get_memories(physics_guild_id, user_ids)

        assert len(results) == 3
        assert results[physicist_ids["Einstein"]] == "Einstein facts"
        assert results[physicist_ids["Bohr"]] == "Bohr current day summary"
        assert results[physicist_ids["Planck"]] == "Planck historical"


async def test_daily_summary_cache_prevents_redundant_ai_calls(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    test_date = date(1905, 3, 3)

    mock_summary_client.generate_content = AsyncMock(
        return_value=DailySummaries(
            summaries=[
                UserSummary(
                    user_id=physicist_ids["Einstein"],
                    summary="Einstein discussed photoelectric effect and quantum theory",
                )
            ]
        )
    )

    with patch("memory_manager.datetime", side_effect=datetime) as mock_datetime:
        mock_datetime.now.return_value = datetime(1905, 3, 3, 11, 0, tzinfo=timezone.utc)
        await memory_manager._daily_summary(physics_guild_id, test_date)
        mock_summary_client.generate_content.assert_called_once()

        mock_summary_client.generate_content.reset_mock()

        mock_datetime.now.return_value = datetime(1905, 3, 3, 11, 30, tzinfo=timezone.utc)
        await memory_manager._daily_summary(physics_guild_id, test_date)
        await memory_manager._daily_summary(physics_guild_id, test_date)
        await memory_manager._daily_summary(physics_guild_id, test_date)

        mock_summary_client.generate_content.assert_not_called()


async def test_context_merge_cache_prevents_redundant_ai_calls(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_merge_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    facts = "Test facts"
    current_day = "Current day summary"
    historical = "Historical summary"
    user_id = physicist_ids["Einstein"]

    mock_merge_client.generate_content = AsyncMock(return_value=MemoryContext(context="Merged context"))

    daily_summaries = {
        datetime.now(timezone.utc).date(): current_day,
        datetime.now(timezone.utc).date() - timedelta(days=1): historical,
    }
    await memory_manager._merge_context(physics_guild_id, user_id, facts, daily_summaries)
    await memory_manager._merge_context(physics_guild_id, user_id, facts, daily_summaries)
    await memory_manager._merge_context(physics_guild_id, user_id, facts, daily_summaries)

    mock_merge_client.generate_content.assert_called_once()


async def test_cache_invalidation_on_content_change(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_merge_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    user_id = physicist_ids["Einstein"]
    original_facts = "Original facts"
    updated_facts = "Updated facts"
    current_day = "Current day summary"
    historical = "Historical summary"

    mock_merge_client.generate_content = AsyncMock(return_value=MemoryContext(context="Merged context"))

    daily_summaries = {
        datetime.now(timezone.utc).date(): current_day,
        datetime.now(timezone.utc).date() - timedelta(days=1): historical,
    }
    await memory_manager._merge_context(physics_guild_id, user_id, original_facts, daily_summaries)
    await memory_manager._merge_context(physics_guild_id, user_id, updated_facts, daily_summaries)

    assert mock_merge_client.generate_content.call_count == 2


async def test_date_transition_cache_behavior(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock, redis_cache: NullRedisCache
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    transition_date = date(1905, 3, 4)
    einstein_id = physicist_ids["Einstein"]
    expected_summaries = {einstein_id: "Einstein discussed relativity and mass-energy equivalence"}

    mock_summary_client.generate_content = AsyncMock(
        return_value=DailySummaries(
            summaries=[
                UserSummary(
                    user_id=einstein_id,
                    summary="Einstein discussed relativity and mass-energy equivalence",
                )
            ]
        )
    )

    with patch("memory_manager.datetime", side_effect=datetime) as mock_datetime:
        mock_datetime.now.return_value = datetime(1905, 3, 4, 23, 59, tzinfo=timezone.utc)
        result1 = await memory_manager._daily_summary(physics_guild_id, transition_date)
        assert result1 == expected_summaries

        redis_data = await redis_cache.get_daily_summary(physics_guild_id, transition_date)
        assert redis_data is not None
        assert redis_data[0] == expected_summaries

        mock_summary_client.generate_content.reset_mock()

        mock_datetime.now.return_value = datetime(1905, 3, 5, 0, 1, tzinfo=timezone.utc)
        result2 = await memory_manager._daily_summary(physics_guild_id, transition_date)
        assert result2 == expected_summaries

        mock_summary_client.generate_content.assert_called_once()

        db_data = await fake_store.get_daily_summaries(physics_guild_id, transition_date)
        assert db_data == expected_summaries


async def test_empty_date_range_handling(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id

    empty_dates = []

    result = await memory_manager._fetch_all_daily_summaries(physics_guild_id, empty_dates)
    assert result == {}
    mock_summary_client.generate_content.assert_not_called()


async def test_future_date_handling(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id

    future_date = date(2025, 12, 31)

    with patch("memory_manager.datetime", side_effect=datetime) as mock_datetime:
        mock_datetime.now.return_value = datetime(1905, 3, 3, 12, 0, tzinfo=timezone.utc)

        result = await memory_manager._daily_summary(physics_guild_id, future_date)

        assert result == {}
        mock_summary_client.generate_content.assert_not_called()


async def test_historical_date_database_hit(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    physics_date = date(1905, 3, 4)
    einstein_id = physicist_ids["Einstein"]
    expected_summaries = {einstein_id: "Einstein discussed photoelectric effect"}

    await fake_store.save_daily_summaries(physics_guild_id, physics_date, expected_summaries)

    with patch("memory_manager.datetime", side_effect=datetime) as mock_datetime:
        mock_datetime.now.return_value = datetime(1905, 3, 5, 12, 0, tzinfo=timezone.utc)

        result = await memory_manager._daily_summary(physics_guild_id, physics_date)

        assert result == expected_summaries
        mock_summary_client.generate_content.assert_not_called()


async def test_historical_date_database_miss_generates_and_saves(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    physics_discussion_date = date(1905, 3, 3)
    einstein_id = physicist_ids["Einstein"]
    generated_summaries = {einstein_id: "Einstein discussed photoelectric effect"}

    mock_summary_client.generate_content = AsyncMock(
        return_value=DailySummaries(
            summaries=[UserSummary(user_id=einstein_id, summary="Einstein discussed photoelectric effect")]
        )
    )

    with patch("memory_manager.datetime", side_effect=datetime) as mock_datetime:
        mock_datetime.now.return_value = datetime(1905, 3, 4, 12, 0, tzinfo=timezone.utc)

        result = await memory_manager._daily_summary(physics_guild_id, physics_discussion_date)

        assert result == generated_summaries
        mock_summary_client.generate_content.assert_called_once()

        saved_summaries = await fake_store.get_daily_summaries(physics_guild_id, physics_discussion_date)
        assert saved_summaries == generated_summaries


async def test_historical_date_no_messages_skips_database_and_llm(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id

    historical_date = date(1905, 3, 2)

    with patch("memory_manager.datetime", side_effect=datetime) as mock_datetime:
        mock_datetime.now.return_value = datetime(1905, 3, 3, 12, 0, tzinfo=timezone.utc)

        result = await memory_manager._daily_summary(physics_guild_id, historical_date)

        assert result == {}
        mock_summary_client.generate_content.assert_not_called()

        has_messages = await fake_store.has_chat_messages_for_date(physics_guild_id, historical_date, UTC)
        assert not has_messages


async def test_current_day_cold_miss_builds_synchronously(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock, redis_cache: NullRedisCache
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    today = date(1905, 3, 3)
    einstein_id = physicist_ids["Einstein"]
    generated = {einstein_id: "Einstein discussed photoelectric effect"}

    mock_summary_client.generate_content = AsyncMock(
        return_value=DailySummaries(
            summaries=[UserSummary(user_id=einstein_id, summary="Einstein discussed photoelectric effect")]
        )
    )

    with patch("memory_manager.datetime", side_effect=datetime) as mock_datetime:
        mock_datetime.now.return_value = datetime(1905, 3, 3, 12, 0, tzinfo=timezone.utc)

        result = await memory_manager._daily_summary(physics_guild_id, today)

        assert result == generated
        mock_summary_client.generate_content.assert_called_once()
        cached = await redis_cache.get_daily_summary(physics_guild_id, today)
        assert cached is not None
        assert cached[0] == generated


async def test_database_persistence_integration(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    physics_date = date(1905, 3, 3)
    einstein_id = physicist_ids["Einstein"]
    generated_summaries = {einstein_id: "Einstein discussed photoelectric effect"}

    mock_summary_client.generate_content = AsyncMock(
        return_value=DailySummaries(
            summaries=[UserSummary(user_id=einstein_id, summary="Einstein discussed photoelectric effect")]
        )
    )

    with patch("memory_manager.datetime", side_effect=datetime) as mock_datetime:
        mock_datetime.now.return_value = datetime(1905, 3, 4, 12, 0, tzinfo=timezone.utc)

        result1 = await memory_manager._daily_summary(physics_guild_id, physics_date)

        result2 = await memory_manager._daily_summary(physics_guild_id, physics_date)

        assert result1 == generated_summaries
        assert result2 == generated_summaries
        mock_summary_client.generate_content.assert_called_once()

        stored_summaries = await fake_store.get_daily_summaries(physics_guild_id, physics_date)
        assert stored_summaries == generated_summaries


async def test_fresh_cache_returns_immediately_no_rebuild(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock, redis_cache: NullRedisCache
) -> None:
    """A current-day entry fresher than the staleness threshold is reused without an AI call."""
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids
    einstein_id = physicist_ids["Einstein"]

    with patch("memory_manager.datetime", side_effect=datetime) as mock_datetime:
        await redis_cache.set_daily_summary(
            physics_guild_id,
            PHYSICS_START_DATE,
            {einstein_id: "Einstein discussed photoelectric effect"},
            datetime(1905, 3, 3, 10, 0, tzinfo=timezone.utc),
        )

        mock_datetime.now.return_value = datetime(1905, 3, 3, 10, 30, tzinfo=timezone.utc)
        result = await memory_manager._daily_summary(physics_guild_id, PHYSICS_START_DATE)

        assert result == {einstein_id: "Einstein discussed photoelectric effect"}
        mock_summary_client.generate_content.assert_not_called()


async def test_stale_cache_rebuilds_synchronously(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock, redis_cache: NullRedisCache
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids
    einstein_id = physicist_ids["Einstein"]

    with patch("memory_manager.datetime", side_effect=datetime) as mock_datetime:
        await redis_cache.set_daily_summary(
            physics_guild_id,
            PHYSICS_START_DATE,
            {einstein_id: "Stale summary"},
            datetime(1905, 3, 3, 9, 0, tzinfo=timezone.utc),
        )
        mock_summary_client.generate_content = AsyncMock(
            return_value=_make_summaries_response({einstein_id: "Fresh summary"})
        )

        mock_datetime.now.return_value = datetime(1905, 3, 3, 10, 30, tzinfo=timezone.utc)
        result = await memory_manager._daily_summary(physics_guild_id, PHYSICS_START_DATE)

        assert result == {einstein_id: "Fresh summary"}
        mock_summary_client.generate_content.assert_called_once()


async def test_concurrent_misses_coalesce_to_single_build(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids
    einstein_id = physicist_ids["Einstein"]

    async def slow_generate(*args: object, **kwargs: object) -> DailySummaries:
        await asyncio.sleep(0.1)
        return _make_summaries_response({einstein_id: "Built once"})

    mock_summary_client.generate_content = AsyncMock(side_effect=slow_generate)

    with patch("memory_manager.datetime", side_effect=datetime) as mock_datetime:
        mock_datetime.now.return_value = datetime(1905, 3, 3, 12, 0, tzinfo=timezone.utc)

        results = await asyncio.gather(
            memory_manager._daily_summary(physics_guild_id, PHYSICS_START_DATE),
            memory_manager._daily_summary(physics_guild_id, PHYSICS_START_DATE),
            memory_manager._daily_summary(physics_guild_id, PHYSICS_START_DATE),
        )

    for result in results:
        assert result == {einstein_id: "Built once"}
    assert mock_summary_client.generate_content.call_count == 1


async def test_timeout_serves_memory_latest(
    mock_memory_manager_factory: partial[MemoryManager], user_resolver: FakeUserResolver, redis_cache: NullRedisCache
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids
    einstein_id = physicist_ids["Einstein"]

    manager = mock_memory_manager_factory(timeout=0.05)
    await redis_cache.set_memory(physics_guild_id, einstein_id, "fh", "sh", "previous merged memory")

    async def slow_build(guild_id: int, user_id: int) -> str:
        await asyncio.sleep(0.3)
        return "fresh merged memory"

    with patch.object(manager, "_build_member_memory", side_effect=slow_build):
        result = await manager.get_memory(physics_guild_id, einstein_id)

    assert result == "previous merged memory"


async def test_timeout_without_latest_serves_facts(
    mock_memory_manager_factory: partial[MemoryManager], user_resolver: FakeUserResolver, mock_store: Mock
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids
    einstein_id = physicist_ids["Einstein"]

    manager = mock_memory_manager_factory(timeout=0.05)
    mock_store.get_user_facts = AsyncMock(return_value="raw facts")

    async def slow_build(guild_id: int, user_id: int) -> str:
        await asyncio.sleep(0.3)
        return "fresh merged memory"

    with patch.object(manager, "_build_member_memory", side_effect=slow_build):
        result = await manager.get_memory(physics_guild_id, einstein_id)

    assert result == "raw facts"


async def test_shielded_build_completes_after_timeout(
    mock_memory_manager_factory: partial[MemoryManager],
    user_resolver: FakeUserResolver,
    mock_store: Mock,
    redis_cache: NullRedisCache,
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids
    einstein_id = physicist_ids["Einstein"]

    manager = mock_memory_manager_factory(timeout=0.05)
    mock_store.get_user_facts = AsyncMock(return_value=None)
    completed = asyncio.Event()

    async def slow_build(guild_id: int, user_id: int) -> str:
        await asyncio.sleep(0.1)
        await redis_cache.set_memory(guild_id, user_id, "fh", "sh", "warmed memory")
        completed.set()
        return "warmed memory"

    with patch.object(manager, "_build_member_memory", side_effect=slow_build):
        first = await manager.get_memory(physics_guild_id, einstein_id)
        assert first is None
        await asyncio.wait_for(completed.wait(), timeout=1.0)

    latest = await redis_cache.get_memory_latest(physics_guild_id, einstein_id)
    assert latest == "warmed memory"


async def test_first_ever_user_returns_none(
    mock_memory_manager_factory: partial[MemoryManager], user_resolver: FakeUserResolver, mock_store: Mock
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids
    einstein_id = physicist_ids["Einstein"]

    manager = mock_memory_manager_factory(timeout=None)
    mock_store.get_user_facts = AsyncMock(return_value=None)

    with patch.object(manager, "_fetch_all_daily_summaries", new_callable=AsyncMock, return_value={}):
        result = await manager.get_memory(physics_guild_id, einstein_id)

    assert result is None


async def test_concurrent_member_reads_coalesce_to_single_build(
    mock_memory_manager_factory: partial[MemoryManager], user_resolver: FakeUserResolver
) -> None:
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids
    einstein_id = physicist_ids["Einstein"]

    manager = mock_memory_manager_factory(timeout=None)

    async def slow_build(guild_id: int, user_id: int) -> str:
        await asyncio.sleep(0.1)
        return "built"

    with patch.object(manager, "_build_member_memory", side_effect=slow_build) as mock_build:
        results = await asyncio.gather(
            manager.get_memory(physics_guild_id, einstein_id),
            manager.get_memory(physics_guild_id, einstein_id),
            manager.get_memory(physics_guild_id, einstein_id),
        )

    assert results == ["built", "built", "built"]
    assert mock_build.call_count == 1


async def test_merge_writes_both_keys_trivial_path_writes_neither(
    mock_memory_manager_factory: partial[MemoryManager],
    user_resolver: FakeUserResolver,
    mock_merge_client: Mock,
    redis_cache: NullRedisCache,
) -> None:
    """A real merge populates the memory: and memory_latest: cache keys."""
    physics_guild_id = user_resolver.physics_guild_id
    physicist_ids = user_resolver.physicist_ids
    einstein_id = physicist_ids["Einstein"]

    manager = mock_memory_manager_factory(timeout=None)
    mock_merge_client.generate_content = AsyncMock(return_value=MemoryContext(context="merged"))

    await manager._create_user_memory(
        physics_guild_id,
        einstein_id,
        "facts",
        {date(1905, 3, 3): "today", date(1905, 3, 2): "yesterday"},
    )
    assert await redis_cache.get_memory_latest(physics_guild_id, einstein_id) is not None

    bohr_id = physicist_ids["Bohr"]
    result = await manager._create_user_memory(physics_guild_id, bohr_id, "just facts", {})
    assert result == "just facts"
    assert await redis_cache.get_memory_latest(physics_guild_id, bohr_id) is None


async def test_coalesce_dedups_inflight_and_replaces_when_done(
    mock_memory_manager_factory: partial[MemoryManager],
) -> None:
    manager = mock_memory_manager_factory(timeout=1.0)
    registry: dict[tuple[str], asyncio.Task[str]] = {}
    started = 0

    async def factory() -> str:
        nonlocal started
        started += 1
        await asyncio.sleep(0.05)
        return "value"

    t1 = manager._coalesce(registry, ("k",), factory)
    t2 = manager._coalesce(registry, ("k",), factory)
    assert t1 is t2
    assert await t1 == "value"

    t3 = manager._coalesce(registry, ("k",), factory)
    assert t3 is not t1
    await t3
    assert started == 2


async def test_extract_aliases_returns_aliases_for_each_user(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_alias_client: Mock
) -> None:
    physicist_ids = fake_store.physicist_ids

    einstein_id = physicist_ids["Einstein"]
    bohr_id = physicist_ids["Bohr"]

    async def extract_aliases(message: str, **kwargs: object) -> UserAliases:
        if "Albert" in message:
            return UserAliases(aliases=["Albert"])
        return UserAliases(aliases=["Niels"])

    mock_alias_client.generate_content = AsyncMock(side_effect=extract_aliases)

    user_facts = {
        einstein_id: "He is Albert, a theoretical physicist",
        bohr_id: "He is Niels, works on atomic structure",
    }
    result = await memory_manager._extract_aliases(user_facts)

    assert result[einstein_id] == ["Albert"]
    assert result[bohr_id] == ["Niels"]
    assert mock_alias_client.generate_content.call_count == 2


async def test_extract_aliases_caches_by_facts_hash(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_alias_client: Mock
) -> None:
    physicist_ids = fake_store.physicist_ids

    einstein_id = physicist_ids["Einstein"]
    facts = "He is Albert, a theoretical physicist"

    mock_alias_client.generate_content = AsyncMock(return_value=UserAliases(aliases=["Albert"]))

    await memory_manager._extract_aliases({einstein_id: facts})
    await memory_manager._extract_aliases({einstein_id: facts})

    mock_alias_client.generate_content.assert_called_once()


async def test_extract_aliases_cache_invalidates_on_facts_change(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_alias_client: Mock
) -> None:
    physicist_ids = fake_store.physicist_ids

    einstein_id = physicist_ids["Einstein"]

    mock_alias_client.generate_content = AsyncMock(return_value=UserAliases(aliases=["Albert"]))

    await memory_manager._extract_aliases({einstein_id: "He is Albert"})
    await memory_manager._extract_aliases({einstein_id: "He is Albert Einstein, also known as Al"})

    assert mock_alias_client.generate_content.call_count == 2


async def test_extract_aliases_empty_input_returns_empty(
    memory_manager: MemoryManager, mock_alias_client: Mock
) -> None:
    result = await memory_manager._extract_aliases({})
    assert result == {}
    mock_alias_client.generate_content.assert_not_called()


async def test_extract_aliases_partial_failure_returns_successful(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_alias_client: Mock
) -> None:
    physicist_ids = fake_store.physicist_ids

    einstein_id = physicist_ids["Einstein"]
    bohr_id = physicist_ids["Bohr"]

    call_count = 0

    async def extract_aliases(message: str, **kwargs: object) -> UserAliases:
        nonlocal call_count
        call_count += 1
        if "fails" in message:
            raise ValueError("AI service unavailable")
        return UserAliases(aliases=["Albert"])

    mock_alias_client.generate_content = AsyncMock(side_effect=extract_aliases)

    user_facts = {
        einstein_id: "He is Albert",
        bohr_id: "This one fails",
    }
    result = await memory_manager._extract_aliases(user_facts)

    assert einstein_id in result
    assert result[einstein_id] == ["Albert"]
    assert bohr_id not in result


async def test_daily_summaries_include_aliases_in_prompt(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock, mock_alias_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id
    physicist_ids = fake_store.physicist_ids

    einstein_id = physicist_ids["Einstein"]
    test_date = date(1905, 3, 3)

    fake_store._user_facts[einstein_id] = "He is Albert, a theoretical physicist"

    mock_alias_client.generate_content = AsyncMock(return_value=UserAliases(aliases=["Albert"]))

    mock_summary_client.generate_content = AsyncMock(
        return_value=DailySummaries(summaries=[UserSummary(user_id=einstein_id, summary="Einstein discussed physics")])
    )

    await memory_manager._create_daily_summaries(physics_guild_id, test_date, UTC)

    summary_call_args = mock_summary_client.generate_content.call_args
    prompt = summary_call_args[1]["message"]
    assert "<also_known_as>Albert</also_known_as>" in prompt


async def test_extract_aliases_concurrent_processing(
    memory_manager: MemoryManager, fake_store: FakeStore, mock_alias_client: Mock
) -> None:
    physicist_ids = fake_store.physicist_ids

    async def slow_extract(message: str, **kwargs: object) -> UserAliases:
        await asyncio.sleep(0.1)
        return UserAliases(aliases=["Name"])

    mock_alias_client.generate_content = AsyncMock(side_effect=slow_extract)

    user_facts = {
        physicist_ids["Einstein"]: "Facts A",
        physicist_ids["Bohr"]: "Facts B",
        physicist_ids["Planck"]: "Facts C",
    }

    start_time = asyncio.get_event_loop().time()
    await memory_manager._extract_aliases(user_facts)
    elapsed = asyncio.get_event_loop().time() - start_time

    assert mock_alias_client.generate_content.call_count == 3
    assert elapsed < 0.2


async def test_local_today_is_current_day_while_utc_is_still_yesterday(
    tokyo_memory_manager: MemoryManager,
    fake_store: FakeStore,
    redis_cache: NullRedisCache,
    tokyo_summaries: dict[int, str],
) -> None:
    physics_guild_id = fake_store.physics_guild_id

    # 20:00 UTC on Mar 3 is already 05:00 on Mar 4 in Tokyo
    now_utc = datetime(1905, 3, 3, 20, 0, tzinfo=timezone.utc)
    with patch("memory_manager.datetime") as mock_datetime:
        mock_datetime.now.side_effect = lambda tz: now_utc.astimezone(tz)

        await tokyo_memory_manager._daily_summary(physics_guild_id, date(1905, 3, 4))
        await tokyo_memory_manager._daily_summary(physics_guild_id, date(1905, 3, 3))

    assert await redis_cache.get_daily_summary(physics_guild_id, date(1905, 3, 4)) is not None
    assert await fake_store.get_daily_summaries(physics_guild_id, date(1905, 3, 3)) == tokyo_summaries

    assert await fake_store.get_daily_summaries(physics_guild_id, date(1905, 3, 4)) == {}


async def test_summary_input_uses_guild_local_timestamps(
    tokyo_memory_manager: MemoryManager, fake_store: FakeStore, mock_summary_client: Mock
) -> None:
    physics_guild_id = fake_store.physics_guild_id

    await tokyo_memory_manager._create_daily_summaries(physics_guild_id, date(1905, 3, 3), TOKYO)

    summary_input = mock_summary_client.generate_content.call_args.kwargs["message"]
    assert "<timestamp>1905-03-03 Fri 18:15 +09:00</timestamp>" in summary_input
