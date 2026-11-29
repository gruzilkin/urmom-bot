"""
Unit tests for AiRouter.

Tests NOTSURE fallback behavior and conversation context handling.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest

from ai_client_wrappers import CompositeAIClient
from ai_router import AiRouter
from conversation_formatter import ConversationFormatter
from conversation_graph import ConversationMessage
from null_telemetry import NullTelemetry
from request_helpers import make_request
from route_selector import LlmRouteSelector, build_route_descriptions
from schemas import GeneralParams, RouteSelection


@pytest.fixture
def primary_client() -> Mock:
    return Mock()


@pytest.fixture
def fallback_client() -> Mock:
    return Mock()


@pytest.fixture
def conversation_formatter() -> Mock:
    conversation_formatter = Mock(spec=ConversationFormatter)
    conversation_formatter.format_to_xml = AsyncMock(return_value="<conversation_history></conversation_history>")
    return conversation_formatter


@pytest.fixture
def general_generator() -> Mock:
    general_generator = Mock()
    general_generator.get_route_description.return_value = "GENERAL: For general AI queries"
    general_generator.get_parameter_schema.return_value = GeneralParams
    general_generator.get_parameter_extraction_prompt.return_value = "Extract parameters"
    return general_generator


@pytest.fixture
def router(
    primary_client: Mock,
    fallback_client: Mock,
    conversation_formatter: Mock,
    general_generator: Mock,
    telemetry: NullTelemetry,
) -> AiRouter:
    language_detector = Mock()
    language_detector.detect_language = AsyncMock(return_value="en")
    language_detector.get_language_name = AsyncMock(return_value="English")

    famous_generator = Mock()
    famous_generator.get_route_description.return_value = "FAMOUS: For impersonating famous people"

    fact_handler = Mock()
    fact_handler.get_route_description.return_value = "FACT: For memory operations"

    schedule_handler = Mock()
    schedule_handler.get_route_description.return_value = "SCHEDULE: For scheduled tasks"

    router_client = CompositeAIClient(
        [primary_client, fallback_client],
        telemetry=telemetry,
        is_bad_response=lambda r: hasattr(r, "route") and r.route == "NOTSURE",
    )

    memory_manager = Mock()
    memory_manager.build_memory_prompt = AsyncMock(return_value="")

    route_descriptions = build_route_descriptions(famous_generator, general_generator, fact_handler, schedule_handler)
    route_selector = LlmRouteSelector(router_client, route_descriptions, Mock(bot_user_id=999), telemetry)

    return AiRouter(
        ai_client=router_client,
        route_selector=route_selector,
        telemetry=telemetry,
        language_detector=language_detector,
        famous_generator=famous_generator,
        general_generator=general_generator,
        fact_handler=fact_handler,
        conversation_formatter=conversation_formatter,
        schedule_handler=schedule_handler,
        memory_manager=memory_manager,
    )


@pytest.fixture
def default_conversation_fetcher() -> AsyncMock:
    return AsyncMock(return_value=[])


async def test_notsure_triggers_fallback(
    primary_client: Mock, fallback_client: Mock, router: AiRouter, default_conversation_fetcher: AsyncMock
) -> None:
    primary_client.generate_content = AsyncMock(
        side_effect=[
            RouteSelection(route="NOTSURE", reason="Message is ambiguous"),
            GeneralParams(ai_backend="gemini_flash", temperature=0.5, cleaned_query="test query"),
        ]
    )

    fallback_client.generate_content = AsyncMock(
        return_value=RouteSelection(route="GENERAL", reason="Definitively a general query")
    )

    route, params = await router.route_request(
        make_request("What is the weather like?"),
        default_conversation_fetcher,
    )

    fallback_client.generate_content.assert_called_once()
    assert route == "GENERAL"
    assert primary_client.generate_content.call_count == 2


async def test_no_fallback_for_definitive_route(
    primary_client: Mock, router: AiRouter, default_conversation_fetcher: AsyncMock, fallback_client: Mock
) -> None:
    primary_client.generate_content = AsyncMock(
        side_effect=[
            RouteSelection(route="GENERAL", reason="Clear general query"),
            GeneralParams(ai_backend="gemini_flash", temperature=0.5, cleaned_query="test query"),
        ]
    )

    route, params = await router.route_request(
        make_request("What is the weather like?"),
        default_conversation_fetcher,
    )

    fallback_client.generate_content.assert_not_called()
    assert route == "GENERAL"
    assert primary_client.generate_content.call_count == 2


async def test_fallback_with_none_route(
    primary_client: Mock, fallback_client: Mock, router: AiRouter, default_conversation_fetcher: AsyncMock
) -> None:
    """
    Test that NOTSURE fallback works correctly when result is NONE
    (which doesn't require parameter extraction).
    """
    primary_client.generate_content = AsyncMock(return_value=RouteSelection(route="NOTSURE", reason="Unclear intent"))

    fallback_client.generate_content = AsyncMock(
        return_value=RouteSelection(route="NONE", reason="Just an acknowledgment")
    )

    route, params = await router.route_request(
        make_request("ok"),
        default_conversation_fetcher,
    )

    fallback_client.generate_content.assert_called_once()
    assert route == "NONE"
    assert params is None
    assert primary_client.generate_content.call_count == 1


async def test_routing_with_conversation_context(
    primary_client: Mock, router: AiRouter, conversation_formatter: Mock, general_generator: Mock
) -> None:
    primary_client.generate_content = AsyncMock(
        side_effect=[
            RouteSelection(route="GENERAL", reason="Follow-up question about previous topic"),
            GeneralParams(ai_backend="gemini_flash", temperature=0.5, cleaned_query="explain more"),
        ]
    )

    mock_conversation = [
        ConversationMessage(
            message_id=1,
            guild_id=12345,
            author_id=123,
            content="What is quantum physics?",
            timestamp=datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc),
            mentioned_user_ids=[],
        ),
        ConversationMessage(
            message_id=2,
            guild_id=12345,
            author_id=456,
            content="explain more",
            timestamp=datetime(2024, 1, 1, 12, 1, tzinfo=timezone.utc),
            mentioned_user_ids=[],
        ),
    ]
    mock_fetcher = AsyncMock(return_value=mock_conversation)

    route, params = await router.route_request(make_request("explain more"), mock_fetcher)

    assert route == "GENERAL"
    mock_fetcher.assert_called_once()
    conversation_formatter.format_to_xml.assert_called_once_with(mock_conversation)
    # Verify context is passed to parameter extraction
    general_generator.get_parameter_extraction_prompt.assert_called_once_with(
        "<conversation_history></conversation_history>"
    )
