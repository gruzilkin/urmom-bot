"""Unit tests for route selection: composite fallback behaviour and prompt completeness."""

from typing import get_args
from unittest.mock import AsyncMock, Mock

import pytest

from jev_client import Choice
from null_telemetry import NullTelemetry
from route_selector import CompositeRouteSelector, JevRouteSelector, LlmRouteSelector
from schemas import RouteName, RouteSelection


def test_prompt_offers_every_route(telemetry: NullTelemetry) -> None:
    descriptions = {route: f"{route}: description" for route in get_args(RouteName)}
    prompt = LlmRouteSelector(Mock(), descriptions, Mock(bot_user_id=999), telemetry).build_prompt("")

    for route in get_args(RouteName):
        assert f'<route route="{route}">\n{route}: description' in prompt


def test_prompt_with_context_names_bot_member_id(telemetry: NullTelemetry) -> None:
    descriptions = {route: f"{route}: description" for route in get_args(RouteName)}
    selector = LlmRouteSelector(Mock(), descriptions, Mock(bot_user_id=999), telemetry)

    prompt = selector.build_prompt("<conversation_history></conversation_history>")

    assert "Messages from member_id 999 are the bot's own messages." in prompt


def _jev_selector(probabilities: dict[str, float], telemetry: NullTelemetry) -> JevRouteSelector:
    descriptions = {route: f"{route}: description" for route in get_args(RouteName)}
    top = max(probabilities, key=probabilities.get)
    answer = Choice(choice=top, probabilities=probabilities, confidence=0.5)
    jev_client = Mock()
    jev_client.ask = AsyncMock(return_value=Mock(route=answer))
    return JevRouteSelector(jev_client, descriptions, Mock(bot_user_id=999), telemetry, min_probability=0.8)


async def test_confident_answer_is_returned(telemetry: NullTelemetry) -> None:
    selection = await _jev_selector({"SCHEDULE": 0.9, "GENERAL": 0.1}, telemetry).select("m", "")

    assert selection.route == "SCHEDULE"


async def test_low_top_probability_is_notsure(telemetry: NullTelemetry) -> None:
    selection = await _jev_selector({"GENERAL": 0.61, "SCHEDULE": 0.39}, telemetry).select("m", "")

    assert selection.route == "NOTSURE"
    assert selection.reason == "jev GENERAL=0.61, SCHEDULE=0.39"


async def test_bot_member_id_is_sent_with_conversation_context(telemetry: NullTelemetry) -> None:
    selector = _jev_selector({"GENERAL": 0.95, "NONE": 0.05}, telemetry)

    await selector.select("m", "<conversation_history></conversation_history>")

    state = selector.jev_client.ask.call_args.kwargs["state"]
    assert state["bot_member_id"] == "999"


def _fallback_selector(result: RouteSelection | Exception) -> Mock:
    selector = Mock()
    selector.select = AsyncMock(side_effect=result) if isinstance(result, Exception) else AsyncMock(return_value=result)
    return selector


async def test_first_definitive_answer_wins(telemetry: NullTelemetry) -> None:
    first = _fallback_selector(RouteSelection(route="GENERAL", reason="jev"))
    second = _fallback_selector(RouteSelection(route="NONE", reason="llm"))

    selection = await CompositeRouteSelector([first, second], telemetry).select("m", "")

    assert selection.route == "GENERAL"
    second.select.assert_not_called()


async def test_notsure_falls_through(telemetry: NullTelemetry) -> None:
    first = _fallback_selector(RouteSelection(route="NOTSURE", reason="jev"))
    second = _fallback_selector(RouteSelection(route="NONE", reason="llm"))

    selection = await CompositeRouteSelector([first, second], telemetry).select("m", "")

    assert selection.route == "NONE"


async def test_exception_falls_through(telemetry: NullTelemetry) -> None:
    first = _fallback_selector(RuntimeError("jev down"))
    second = _fallback_selector(RouteSelection(route="FACT", reason="llm"))

    selection = await CompositeRouteSelector([first, second], telemetry).select("m", "")

    assert selection.route == "FACT"


async def test_all_unsure_or_failing_raises(telemetry: NullTelemetry) -> None:
    first = _fallback_selector(RuntimeError("jev down"))
    second = _fallback_selector(RouteSelection(route="NOTSURE", reason="llm"))

    with pytest.raises(RuntimeError):
        await CompositeRouteSelector([first, second], telemetry).select("m", "")
