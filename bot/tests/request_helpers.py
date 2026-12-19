from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock
from zoneinfo import ZoneInfo

from ai_client import AIClient
from conversation_graph import ConversationMessage
from store import Store
from user_resolver import UserResolver


def make_request(content: str, author_id: int = 1, guild_id: int = 12345) -> ConversationMessage:
    """Build the message being routed, as app.py does for a live Discord message."""
    return ConversationMessage(
        message_id=1000,
        guild_id=guild_id,
        author_id=author_id,
        content=content,
        timestamp=datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc),
        mentioned_user_ids=[],
    )


def utc_store() -> Mock:
    """Store mock for components that only need the guild timezone; every guild is on UTC."""
    store = Mock(spec=Store)
    store.get_guild_timezone = AsyncMock(return_value=ZoneInfo("UTC"))
    return store


def passthrough_user_resolver() -> Mock:
    """User resolver mock that leaves message content unchanged."""
    resolver = Mock(spec=UserResolver)
    resolver.replace_user_mentions_with_names = AsyncMock(side_effect=lambda content, guild_id: content)
    return resolver


def unused_ai_client(reason: str = "this client must not be called") -> Mock:
    """AI client for a role the test does not exercise; any call fails the test."""
    client = Mock(spec=AIClient)
    client.generate_content = AsyncMock(side_effect=AssertionError(reason))
    return client
