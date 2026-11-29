"""Verify the FakeStore test double's representation of the physics chat history."""

from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from fake_store import FakeStore

UTC = ZoneInfo("UTC")


@pytest.fixture
def fake_store() -> FakeStore:
    return FakeStore()


def test_physics_guild_setup(fake_store: FakeStore) -> None:
    assert fake_store.physics_guild_id == 19001930
    assert "Einstein" in fake_store.physicist_ids
    assert "Planck" in fake_store.physicist_ids
    assert "Bohr" in fake_store.physicist_ids


def test_total_message_count(fake_store: FakeStore) -> None:
    assert fake_store.total_message_count == 60


def test_date_range(fake_store: FakeStore) -> None:
    start_date, end_date = fake_store.date_range
    assert start_date == date(1905, 3, 3)
    assert end_date == date(1905, 3, 9)


async def test_get_messages_for_first_day(fake_store: FakeStore) -> None:
    messages = await fake_store.get_chat_messages_for_date(fake_store.physics_guild_id, date(1905, 3, 3), UTC)

    assert len(messages) == 10

    first_message = messages[0]
    assert first_message.user_id == fake_store.physicist_ids["Einstein"]
    assert "photoelectric effect" in first_message.message_text
    assert first_message.timestamp.hour == 9
    assert first_message.timestamp.minute == 15


async def test_get_messages_for_last_day(fake_store: FakeStore) -> None:
    messages = await fake_store.get_chat_messages_for_date(fake_store.physics_guild_id, date(1905, 3, 9), UTC)

    assert len(messages) == 11

    last_message = messages[-1]
    assert last_message.user_id == fake_store.physicist_ids["Bohr"]
    assert "quantum world is strange" in last_message.message_text


async def test_get_messages_empty_date(fake_store: FakeStore) -> None:
    messages = await fake_store.get_chat_messages_for_date(
        fake_store.physics_guild_id,
        date(1905, 3, 10),
        UTC,
    )

    assert len(messages) == 0


async def test_get_messages_wrong_guild(fake_store: FakeStore) -> None:
    messages = await fake_store.get_chat_messages_for_date(
        12345,
        date(1905, 3, 3),
        UTC,
    )

    assert len(messages) == 0


def test_active_physicists_first_day(fake_store: FakeStore) -> None:
    active_physicists = fake_store.get_active_physicists_for_date(date(1905, 3, 3))

    expected_physicists = {
        "Einstein",
        "Planck",
        "Bohr",
        "Thomson",
        "Rutherford",
        "Schrödinger",
        "Heisenberg",
        "Born",
    }
    assert set(active_physicists) == expected_physicists


def test_active_physicists_second_day(fake_store: FakeStore) -> None:
    active_physicists = fake_store.get_active_physicists_for_date(date(1905, 3, 4))

    expected_physicists = {"Curie", "Einstein", "Lorentz", "Minkowski", "Planck", "Rutherford", "Bohr"}
    assert set(active_physicists) == expected_physicists


def test_message_count_by_date(fake_store: FakeStore) -> None:
    assert fake_store.get_message_count_for_date(date(1905, 3, 3)) == 10
    assert fake_store.get_message_count_for_date(date(1905, 3, 4)) == 8
    assert fake_store.get_message_count_for_date(date(1905, 3, 5)) == 8
    assert fake_store.get_message_count_for_date(date(1905, 3, 6)) == 8
    assert fake_store.get_message_count_for_date(date(1905, 3, 7)) == 7
    assert fake_store.get_message_count_for_date(date(1905, 3, 8)) == 8
    assert fake_store.get_message_count_for_date(date(1905, 3, 9)) == 11

    total = sum(fake_store.get_message_count_for_date(date(1905, 3, d)) for d in range(3, 10))
    assert total == fake_store.total_message_count


def test_mention_processing(fake_store: FakeStore) -> None:
    target_date = date(1905, 3, 3)
    einstein_id = fake_store.physicist_ids["Einstein"]

    # Look for the specific message: "Max, Werner, I remain uncomfortable..."
    target_message = None
    for message in fake_store._messages:
        if (
            message.timestamp.date() == target_date
            and message.user_id == einstein_id
            and "remain uncomfortable" in message.message_text
        ):
            target_message = message
            break

    assert target_message is not None, "Should find Einstein's message about being uncomfortable"

    assert f"<@{fake_store.physicist_ids['Planck']}>" in target_message.message_text
    assert f"<@{fake_store.physicist_ids['Heisenberg']}>" in target_message.message_text


async def test_user_facts_storage(fake_store: FakeStore) -> None:
    einstein_id = fake_store.physicist_ids["Einstein"]

    facts = await fake_store.get_user_facts(fake_store.physics_guild_id, einstein_id)
    assert facts is None

    test_facts = "Einstein is known for relativity theory and quantum mechanics contributions"
    fake_store.set_user_facts(fake_store.physics_guild_id, einstein_id, test_facts)

    facts = await fake_store.get_user_facts(fake_store.physics_guild_id, einstein_id)
    assert facts == test_facts


async def test_add_message(fake_store: FakeStore) -> None:
    initial_count = fake_store.total_message_count

    await fake_store.add_chat_message(
        fake_store.physics_guild_id,
        1905,
        99999,
        fake_store.physicist_ids["Einstein"],
        "This is a test message",
        datetime(1905, 3, 10, 12, 0, tzinfo=timezone.utc),
    )

    assert fake_store.total_message_count == initial_count + 1

    messages = await fake_store.get_chat_messages_for_date(fake_store.physics_guild_id, date(1905, 3, 10), UTC)
    assert len(messages) == 1
    assert messages[0].message_text == "This is a test message"
