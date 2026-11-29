from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

from ai_client import AIClient
from conftest import provider_params
from fake_store import FakeStore
from claude_client import ClaudeClient
from memory_manager import MemoryManager
from null_redis_cache import NullRedisCache
from null_telemetry import NullTelemetry

UTC = ZoneInfo("UTC")


@dataclass
class MemoryTestContext:
    memory_manager: MemoryManager
    store: FakeStore


def build_memory_context(
    summary_client: AIClient, merge_client: AIClient, telemetry: NullTelemetry
) -> MemoryTestContext:
    store = FakeStore()
    memory_manager = MemoryManager(
        telemetry=telemetry,
        store=store,
        summary_client=summary_client,
        alias_client=merge_client,
        merge_client=merge_client,
        user_resolver=store.user_resolver,
        redis_cache=NullRedisCache(),
        timeout=None,
    )
    return MemoryTestContext(memory_manager=memory_manager, store=store)


summary_clients = pytest.mark.parametrize(
    "ai_client", provider_params("claude-haiku", "codex-luna", "deepseek", "gemini"), indirect=True
)
merge_clients = pytest.mark.parametrize(
    "ai_client", provider_params("claude-haiku", "codex-luna", "gemma", "deepseek", "grok"), indirect=True
)


@pytest.fixture
def summary_context(
    ai_client: AIClient, claude_haiku_client: ClaudeClient, telemetry: NullTelemetry
) -> MemoryTestContext:
    return build_memory_context(ai_client, claude_haiku_client, telemetry)


@pytest.fixture
def merge_context(
    ai_client: AIClient, claude_haiku_client: ClaudeClient, telemetry: NullTelemetry
) -> MemoryTestContext:
    return build_memory_context(claude_haiku_client, ai_client, telemetry)


@pytest.fixture
def in_1905() -> Iterator[None]:
    """Make "today" fall inside the physics corpus so memory lookups reach the AI."""
    with patch("memory_manager.datetime") as mock_datetime:
        mock_datetime.now.return_value = datetime(1905, 3, 6, 14, 30, tzinfo=timezone.utc)
        mock_datetime.side_effect = lambda *args, **kw: datetime(*args, **kw)
        yield


class CountingClient:
    def __init__(self, delegate: AIClient) -> None:
        self.delegate = delegate
        self.calls = 0

    async def generate_content(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return await self.delegate.generate_content(*args, **kwargs)


@summary_clients
async def test_realistic_batch_processing_monday(summary_context: MemoryTestContext) -> None:
    test_date = date(1905, 3, 3)

    result = await summary_context.memory_manager._create_daily_summaries(
        summary_context.store.physics_guild_id, test_date, UTC
    )

    assert len(result) > 0, "Should generate summaries for active physicists"

    einstein_id = summary_context.store.physicist_ids["Einstein"]
    assert einstein_id in result, "Einstein should have a summary for Monday"

    einstein_summary = result[einstein_id].lower()
    physics_terms = [
        "photoelectric",
        "quantum",
        "light",
        "energy",
        "wave",
        "particle",
    ]
    assert any(term in einstein_summary for term in physics_terms), (
        f"Einstein's summary should contain physics terms. Got: {result[einstein_id]}"
    )

    expected_physicists = {"Einstein", "Planck", "Bohr", "Heisenberg"}
    actual_physicist_names = {
        name for name, user_id in summary_context.store.physicist_ids.items() if user_id in result
    }
    overlap = expected_physicists.intersection(actual_physicist_names)
    assert len(overlap) >= 3, f"Should include most key Monday physicists. Found: {actual_physicist_names}"


@merge_clients
async def test_realistic_multi_day_merge_integration(merge_context: MemoryTestContext) -> None:
    facts = "Einstein is a theoretical physicist known for his work on relativity and quantum theory"
    daily_summaries = {
        date(1905, 3, 5): "Einstein discussed wave-particle duality and quantum mechanics",
        date(1905, 3, 4): "Einstein explored photoelectric effect implications",
        date(1905, 3, 3): "Einstein proposed quantum energy packets theory",
    }

    einstein_id = merge_context.store.physicist_ids["Einstein"]
    result = await merge_context.memory_manager._merge_context(
        merge_context.store.physics_guild_id, einstein_id, facts, daily_summaries
    )

    assert result is not None, "Should generate multi-day context for Einstein"
    assert len(result) > 50, "Multi-day context should be substantial"

    result_lower = result.lower()
    einstein_themes = [
        "einstein",
        "quantum",
        "relativity",
        "determinism",
        "physics",
        "theory",
    ]
    themes_found = sum(1 for theme in einstein_themes if theme in result_lower)
    assert themes_found >= 3, f"Multi-day context should reflect Einstein's themes. Got: {result}"


@merge_clients
@pytest.mark.usefixtures("in_1905")
async def test_complete_memory_integration_with_facts_merge(merge_context: MemoryTestContext) -> None:
    einstein_facts = (
        "Einstein is a theoretical physicist known for developing the theory of relativity "
        "and quantum mechanics contributions"
    )

    einstein_id = merge_context.store.physicist_ids["Einstein"]
    merge_context.store.set_user_facts(merge_context.store.physics_guild_id, einstein_id, einstein_facts)

    result = await merge_context.memory_manager.get_memory(merge_context.store.physics_guild_id, einstein_id)

    assert result is not None, "Should generate complete memory context"
    assert len(result) > 100, "Complete memory should be substantial"

    result_lower = result.lower()

    fact_terms = ["einstein", "relativity", "physicist", "theory"]
    assert sum(1 for term in fact_terms if term in result_lower) >= 2, (
        f"Should contain factual information. Got: {result}"
    )

    current_terms = ["matter", "wave", "nuclear", "quantum"]
    assert sum(1 for term in current_terms if term in result_lower) >= 1, (
        f"Should contain current day themes. Got: {result}"
    )

    historical_terms = ["quantum", "determinism", "photoelectric"]
    assert sum(1 for term in historical_terms if term in result_lower) >= 1, (
        f"Should contain historical patterns. Got: {result}"
    )

    assert "No factual information available" not in result, "Should have processed facts"
    assert "No current day observations" not in result, "Should have processed current day"
    assert "No historical observations" not in result, "Should have processed historical data"


@merge_clients
@pytest.mark.usefixtures("in_1905")
async def test_batch_get_memories_multiple_physicists_real_ai(merge_context: MemoryTestContext) -> None:
    user_ids = [
        merge_context.store.physicist_ids["Einstein"],
        merge_context.store.physicist_ids["Bohr"],
        merge_context.store.physicist_ids["Planck"],
    ]

    results = await merge_context.memory_manager.get_memories(merge_context.store.physics_guild_id, user_ids)

    assert set(results) == set(user_ids)
    for user_id in user_ids:
        memory = results[user_id]
        assert isinstance(memory, str), f"Expected a memory for {user_id}, got {memory!r}"
        assert len(memory) > 50


@merge_clients
@pytest.mark.usefixtures("in_1905")
async def test_repeated_get_memories_is_served_from_cache(
    ai_client: AIClient, claude_haiku_client: ClaudeClient, telemetry: NullTelemetry
) -> None:
    summary_client = CountingClient(claude_haiku_client)
    merge_client = CountingClient(ai_client)
    context = build_memory_context(summary_client, merge_client, telemetry)
    user_ids = [context.store.physicist_ids["Einstein"], context.store.physicist_ids["Bohr"]]

    first = await context.memory_manager.get_memories(context.store.physics_guild_id, user_ids)
    calls_after_first = (summary_client.calls, merge_client.calls)
    second = await context.memory_manager.get_memories(context.store.physics_guild_id, user_ids)

    assert merge_client.calls > 0, "The first lookup should have reached the merge model"
    assert second == first
    assert (summary_client.calls, merge_client.calls) == calls_after_first
