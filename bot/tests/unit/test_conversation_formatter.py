from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock
from zoneinfo import ZoneInfo

import pytest

from conversation_formatter import ConversationFormatter
from conversation_graph import ConversationMessage
from request_helpers import make_request, passthrough_user_resolver, utc_store


def _msg(message_id: int, author_id: int, content: str) -> ConversationMessage:
    return ConversationMessage(
        message_id=message_id,
        guild_id=1,
        author_id=author_id,
        content=content,
        timestamp=datetime(2026, 9, 20, 10, 0, tzinfo=timezone.utc),
        mentioned_user_ids=[],
    )


@pytest.fixture
def user_resolver() -> Mock:
    return passthrough_user_resolver()


@pytest.fixture
def formatter(user_resolver: Mock) -> ConversationFormatter:
    return ConversationFormatter(user_resolver, utc_store())


async def test_empty_conversation_returns_empty_string(formatter: ConversationFormatter) -> None:
    assert await formatter.format_to_xml([]) == ""


async def test_messages_without_handoffs_have_no_handoff_element(formatter: ConversationFormatter) -> None:
    xml = await formatter.format_to_xml([_msg(10, 5, "hello"), _msg(11, 999, "answer")])

    assert "<content>hello</content>" in xml
    assert "<content>answer</content>" in xml
    assert "<research_handoff>" not in xml


async def test_handoff_is_embedded_inside_its_own_message(formatter: ConversationFormatter) -> None:
    conversation = [_msg(10, 5, "question"), _msg(11, 999, "short answer"), _msg(12, 5, "follow-up")]
    handoffs = {11: "Verified: version B added it (https://example.com/notes)."}

    xml = await formatter.format_to_xml(conversation, handoffs)

    messages = xml.split("<message>")[1:]
    assert len(messages) == 3
    assert "<research_handoff>" not in messages[0]
    assert "<id>11</id>" in messages[1]
    assert (
        "<content>short answer</content>\n<research_handoff>Verified: version B added it (https://example.com/notes).</research_handoff>"
        in messages[1]
    )
    assert "<research_handoff>" not in messages[2]


async def test_handoffs_for_unknown_messages_are_ignored(formatter: ConversationFormatter) -> None:
    xml = await formatter.format_to_xml([_msg(10, 5, "hi")], {77: "stale"})
    assert "<research_handoff>" not in xml


async def test_timestamps_render_in_guild_timezone(user_resolver: Mock) -> None:
    store = utc_store()
    store.get_guild_timezone = AsyncMock(return_value=ZoneInfo("Asia/Tokyo"))
    formatter = ConversationFormatter(user_resolver, store)
    request = make_request("hi")
    request.timestamp = datetime(2026, 10, 15, 12, 42, tzinfo=timezone.utc)

    history_xml = await formatter.format_to_xml([request])
    request_xml = await formatter.format_request_message_xml(request)

    assert "<timestamp>2026-10-15 Thu 21:42 +09:00</timestamp>" in history_xml
    assert "<timestamp>2026-10-15 Thu 21:42 +09:00</timestamp>" in request_xml
