import datetime
from unittest.mock import AsyncMock, Mock

import nextcord
import pytest

from conversation_graph import CachedHistoryFetcher, ConversationGraphBuilder, MessageGraph
from message_node import MessageNode
from null_telemetry import NullTelemetry


def _make_discord_message(
    msg_id: int,
    content: str,
    author_id: int,
    created_at: datetime.datetime,
    reference_id: int | None = None,
    mentioned_user_ids: list[int] | None = None,
) -> Mock:
    message = Mock()
    message.id = msg_id
    message.content = content
    message.author = Mock()
    message.author.id = author_id
    message.created_at = created_at
    message.embeds = []

    # Mock mentions
    if mentioned_user_ids:
        message.mentions = [Mock(id=uid) for uid in mentioned_user_ids]
    else:
        message.mentions = []

    # Mock reference
    if reference_id:
        message.reference = Mock()
        message.reference.message_id = reference_id
    else:
        message.reference = None

    return message


class MessageHistory:
    def __init__(self, test_time: datetime.datetime) -> None:
        self.test_time = test_time
        self.messages: dict[int, Mock] = {}

    async def fetch_message(self, msg_id: int) -> Mock | None:
        return self.messages.get(msg_id)

    async def fetch_history(self, message_id: int | None) -> list[Mock]:
        # Simple mock: return messages older than message_id (fixed at 100 limit)
        if not message_id:
            return []

        before_msg = self.messages.get(message_id)
        if not before_msg:
            return []

        older_messages = [msg for msg in self.messages.values() if msg.created_at < before_msg.created_at]
        older_messages.sort(key=lambda m: m.created_at, reverse=True)
        return older_messages[:100]

    def add_message(self, msg_id: int, content: str, minutes_ago: int = 0, reference_id: int | None = None) -> None:
        self.messages[msg_id] = _make_discord_message(
            msg_id=msg_id,
            content=content,
            author_id=msg_id * 1000,  # Use a predictable author_id based on msg_id
            created_at=self.test_time - datetime.timedelta(minutes=minutes_ago),
            reference_id=reference_id,
        )


@pytest.fixture
def test_time() -> datetime.datetime:
    return datetime.datetime.now()


@pytest.fixture
def message_history(test_time: datetime.datetime) -> MessageHistory:
    return MessageHistory(test_time)


@pytest.fixture
def mock_fetch_history(message_history: MessageHistory) -> AsyncMock:
    return AsyncMock(side_effect=message_history.fetch_history)


@pytest.fixture
def graph() -> MessageGraph:
    return MessageGraph()


@pytest.fixture
def graph_builder(
    message_history: MessageHistory, mock_fetch_history: AsyncMock, telemetry: NullTelemetry
) -> ConversationGraphBuilder:
    return ConversationGraphBuilder(
        fetch_message=message_history.fetch_message, fetch_history=mock_fetch_history, telemetry=telemetry
    )


@pytest.fixture
def cached_fetcher(message_history: MessageHistory, mock_fetch_history: AsyncMock) -> CachedHistoryFetcher:
    return CachedHistoryFetcher(mock_fetch_history, message_history.fetch_message)


async def _message_to_node(discord_msg: nextcord.Message) -> MessageNode:
    return MessageNode(
        id=discord_msg.id,
        content=discord_msg.content,
        author_id=discord_msg.author.id,
        guild_id=1,
        channel_id=1000,
        mentioned_user_ids=[user.id for user in discord_msg.mentions],
        created_at=discord_msg.created_at,
        reference_id=discord_msg.reference.message_id if discord_msg.reference else None,
    )


def test_add_node_deduplication(test_time: datetime.datetime, graph: MessageGraph) -> None:
    msg = _make_discord_message(msg_id=1, content="test message", author_id=1000, created_at=test_time)

    # First add should succeed
    assert graph.add_node(msg)
    assert len(graph) == 1

    # Second add should fail (deduplication)
    assert not graph.add_node(msg)
    assert len(graph) == 1


def test_reference_tracking(test_time: datetime.datetime, graph: MessageGraph) -> None:
    msg_with_ref = _make_discord_message(
        msg_id=1, content="reply message", author_id=1000, created_at=test_time, reference_id=123
    )

    msg_without_ref = _make_discord_message(msg_id=2, content="regular message", author_id=2000, created_at=test_time)

    graph.add_node(msg_with_ref)
    graph.add_node(msg_without_ref)

    unexplored = graph.get_unexplored_references()
    assert len(unexplored) == 1
    assert unexplored[0].id == 1


def test_temporal_frontier_sorting(test_time: datetime.datetime, graph: MessageGraph) -> None:
    older_msg = _make_discord_message(
        msg_id=1, content="older", author_id=1000, created_at=test_time - datetime.timedelta(minutes=10)
    )

    newer_msg = _make_discord_message(
        msg_id=2, content="newer", author_id=2000, mentioned_user_ids=[], created_at=test_time
    )

    graph.add_node(older_msg)
    graph.add_node(newer_msg)

    frontier = graph.get_temporal_frontier()
    assert len(frontier) == 2
    # Should be sorted by recency (newest first)
    assert frontier[0].id == 2
    assert frontier[1].id == 1


async def test_chronological_conversation(test_time: datetime.datetime, graph: MessageGraph) -> None:
    msg1 = _make_discord_message(
        msg_id=1, content="first message", author_id=1000, created_at=test_time - datetime.timedelta(minutes=5)
    )

    msg2 = _make_discord_message(msg_id=2, content="second message", author_id=2000, created_at=test_time)

    graph.add_node(msg2)  # Add in reverse order
    graph.add_node(msg1)

    conversation = await graph.to_chronological_conversation(_message_to_node)

    assert len(conversation) == 2
    # Should be in chronological order
    assert conversation[0].author_id == 1000
    assert conversation[0].content == "first message"
    assert conversation[1].author_id == 2000
    assert conversation[1].content == "second message"
    assert conversation[0].timestamp == msg1.created_at
    assert conversation[1].timestamp == msg2.created_at


async def test_linear_history_fetching(
    message_history: MessageHistory, graph_builder: ConversationGraphBuilder
) -> None:
    # Create chain of messages
    message_history.add_message(3, "newest", 0)
    message_history.add_message(2, "middle", 5)
    message_history.add_message(1, "oldest", 10)

    trigger = message_history.messages[3]
    linear = await graph_builder.get_linear_history(trigger, 3)

    assert len(linear) == 3
    assert linear[0].id == 3  # trigger message first


async def test_reference_exploration(message_history: MessageHistory, graph_builder: ConversationGraphBuilder) -> None:
    # Create message with reference
    message_history.add_message(1, "original", 10)
    message_history.add_message(2, "reply", 5, reference_id=1)

    graph = MessageGraph()
    graph.add_node(message_history.messages[2])

    # Should find and add referenced message
    added = await graph_builder.explore_references(graph)

    assert added
    assert len(graph) == 2
    assert 1 in graph.nodes
    assert 2 in graph.nodes


async def test_temporal_sealing(message_history: MessageHistory, graph_builder: ConversationGraphBuilder) -> None:
    # Create messages with large time gap
    message_history.add_message(2, "recent", 5)
    message_history.add_message(1, "very old", 60)  # 60 minutes ago

    graph = MessageGraph()
    graph.add_node(message_history.messages[2])

    # Should seal path due to large time gap (threshold = 10 minutes)
    added = await graph_builder.explore_temporal_neighbors(graph, time_threshold_minutes=10)

    assert not added  # No messages added due to sealing
    assert len(graph) == 1
    # Message 2 should be removed from temporal frontier
    assert 2 not in graph.temporal_frontier


async def test_api_efficiency_with_200_messages(
    message_history: MessageHistory, graph_builder: ConversationGraphBuilder, mock_fetch_history: AsyncMock
) -> None:
    # Create a chain of 200 messages: 200 -> 199 -> 198 -> ... -> 2 -> 1
    for i in range(1, 201):
        message_history.add_message(i, f"message {i}", minutes_ago=200 - i)

    # Build conversation graph requesting all 200 messages starting from message 200
    trigger_message = message_history.messages[200]

    conversation = await graph_builder.build_conversation_graph(
        trigger_messages=[trigger_message],
        min_linear=10,
        max_total=200,  # Request all 200 messages
        time_threshold_minutes=300,  # Large threshold to include all messages
        discord_to_message_node_func=_message_to_node,
    )

    # Verify that conversation was built successfully with all 200 messages
    assert len(conversation) == 200

    # Key assertion: Should make exactly 2 API calls
    # 1. First fetch_history call gets messages 199-100 (100 messages)
    # 2. Second fetch_history call during temporal exploration gets messages 99-1 (99 messages)
    # Total: 199 messages + trigger message = 200 messages
    assert mock_fetch_history.await_count == 2, (
        f"Expected exactly 2 API calls but got {mock_fetch_history.await_count}. "
        f"With 200 messages, should need exactly 2 calls of 100 messages each."
    )


async def test_multiple_triggers_build_separate_clusters(
    message_history: MessageHistory, graph_builder: ConversationGraphBuilder
) -> None:
    """Each trigger seeds its own cluster, so distant parts of the channel both appear."""
    message_history.add_message(1, "task request", 3000)
    message_history.add_message(2, "chatter before run", 1442)
    message_history.add_message(3, "previous run", 1440, reference_id=1)
    message_history.add_message(10, "older recent chatter", 600)
    message_history.add_message(11, "recent chatter", 12)
    message_history.add_message(12, "latest chatter", 0)

    conversation = await graph_builder.build_conversation_graph(
        trigger_messages=[message_history.messages[12], message_history.messages[3]],
        min_linear=2,
        max_total=30,
        time_threshold_minutes=30,
        discord_to_message_node_func=_message_to_node,
    )

    assert [m.message_id for m in conversation] == [1, 2, 3, 11, 12]


async def test_overlapping_triggers_are_deduplicated(
    message_history: MessageHistory, graph_builder: ConversationGraphBuilder
) -> None:
    """Triggers whose histories overlap produce each message once."""
    message_history.add_message(1, "one", 3)
    message_history.add_message(2, "two", 2)
    message_history.add_message(3, "three", 1)

    conversation = await graph_builder.build_conversation_graph(
        trigger_messages=[message_history.messages[3], message_history.messages[2], message_history.messages[3]],
        min_linear=3,
        max_total=30,
        time_threshold_minutes=30,
        discord_to_message_node_func=_message_to_node,
    )

    assert [m.message_id for m in conversation] == [1, 2, 3]


async def test_intermediate_cache_population(
    message_history: MessageHistory, cached_fetcher: CachedHistoryFetcher, mock_fetch_history: AsyncMock
) -> None:
    # Set up message chain: 5 -> 4 -> 3 -> 2 -> 1
    message_history.add_message(5, "message 5", 0)
    message_history.add_message(4, "message 4", 1)
    message_history.add_message(3, "message 3", 2)
    message_history.add_message(2, "message 2", 3)
    message_history.add_message(1, "message 1", 4)

    # Request for message 5 should fetch bulk messages and populate cache
    await cached_fetcher.get_previous_message(5)
    initial_call_count = mock_fetch_history.await_count

    # Subsequent requests for messages 4 and 3 should hit cache
    result4 = await cached_fetcher.get_previous_message(4)
    result3 = await cached_fetcher.get_previous_message(3)

    assert mock_fetch_history.await_count == initial_call_count  # No additional API calls
    assert result4.id == 3  # Previous message to 4 is 3
    assert result3.id == 2  # Previous message to 3 is 2


async def test_no_previous_message(
    message_history: MessageHistory, cached_fetcher: CachedHistoryFetcher, mock_fetch_history: AsyncMock
) -> None:
    # Set up single message with no older messages
    message_history.add_message(1, "message 1", 0)

    result = await cached_fetcher.get_previous_message(1)

    assert result is None
    assert mock_fetch_history.await_count == 1  # API was called


async def test_nonexistent_message(cached_fetcher: CachedHistoryFetcher, mock_fetch_history: AsyncMock) -> None:
    result = await cached_fetcher.get_previous_message(999)

    assert result is None
    assert mock_fetch_history.await_count == 1  # API was called
