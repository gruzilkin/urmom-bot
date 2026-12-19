from unittest.mock import AsyncMock, Mock, patch

import pytest

from ai_client import AIClient, BlockedException
from ai_client_wrappers import CompositeAIClient, RetryAIClient
from null_telemetry import NullTelemetry


@pytest.fixture
def delegate() -> Mock:
    return Mock(spec=AIClient)


@pytest.mark.usefixtures("mock_sleep")
async def test_passes_through_success(delegate: Mock, telemetry: NullTelemetry) -> None:
    delegate.generate_content = AsyncMock(return_value="ok")
    client = RetryAIClient(delegate, telemetry=telemetry)

    result = await client.generate_content(message="hello", prompt="test")

    assert result == "ok"
    delegate.generate_content.assert_awaited_once()


@pytest.mark.usefixtures("mock_sleep")
async def test_retries_then_succeeds(delegate: Mock, telemetry: NullTelemetry) -> None:
    attempt_tracker = Mock(side_effect=[RuntimeError("temporary"), "recovered"])

    async def side_effect(*args: object, **kwargs: object) -> str:
        result = attempt_tracker()
        if isinstance(result, Exception):
            raise result
        return result

    delegate.generate_content = AsyncMock(side_effect=side_effect)
    client = RetryAIClient(delegate, telemetry=telemetry)

    result = await client.generate_content(message="retry")

    assert result == "recovered"
    assert delegate.generate_content.await_count == 2


@pytest.mark.usefixtures("mock_sleep")
async def test_raises_after_max_attempts(delegate: Mock, telemetry: NullTelemetry) -> None:
    delegate.generate_content = AsyncMock(side_effect=ConnectionError("boom"))
    client = RetryAIClient(delegate, telemetry=telemetry)

    with pytest.raises(ConnectionError):
        await client.generate_content(message="fail")

    assert delegate.generate_content.await_count == 3


@pytest.mark.usefixtures("mock_sleep")
async def test_max_tries_explicit(delegate: Mock, telemetry: NullTelemetry) -> None:
    delegate.generate_content = AsyncMock(side_effect=ConnectionError("boom"))
    client = RetryAIClient(delegate, telemetry=telemetry, max_tries=2)

    with pytest.raises(ConnectionError):
        await client.generate_content(message="fail")

    assert delegate.generate_content.await_count == 2


@pytest.mark.usefixtures("mock_sleep")
async def test_max_time_parameter(delegate: Mock, telemetry: NullTelemetry) -> None:
    delegate.generate_content = AsyncMock(return_value="ok")
    client = RetryAIClient(delegate, telemetry=telemetry, max_time=60, jitter=True)

    result = await client.generate_content(message="hello")

    assert result == "ok"
    delegate.generate_content.assert_awaited_once()


def test_both_max_time_and_max_tries_raises(delegate: Mock, telemetry: NullTelemetry) -> None:
    with pytest.raises(ValueError, match="Cannot specify both"):
        RetryAIClient(delegate, telemetry=telemetry, max_time=60, max_tries=3)


async def test_blocked_exception_not_retried(delegate: Mock, telemetry: NullTelemetry) -> None:
    blocked_error = BlockedException(reason="Content violates safety guidelines")
    delegate.generate_content = AsyncMock(side_effect=blocked_error)
    client = RetryAIClient(delegate, telemetry=telemetry, max_tries=5)

    with pytest.raises(BlockedException) as context:
        await client.generate_content(message="blocked content")

    # Should NOT retry - only called once
    assert delegate.generate_content.await_count == 1
    assert "Content violates safety guidelines" in str(context.value.reason)


@pytest.fixture
def client_a() -> Mock:
    client_a = Mock(spec=AIClient)
    client_a.generate_content = AsyncMock()
    return client_a


@pytest.fixture
def client_b() -> Mock:
    client_b = Mock(spec=AIClient)
    client_b.generate_content = AsyncMock()
    return client_b


async def test_primary_success(client_a: Mock, client_b: Mock, telemetry: NullTelemetry) -> None:
    client_a.generate_content.return_value = "alpha"
    composite = CompositeAIClient([client_a, client_b], telemetry=telemetry)

    result = await composite.generate_content(message="hi")

    assert result == "alpha"
    client_a.generate_content.assert_awaited_once()
    client_b.generate_content.assert_not_awaited()


async def test_fallback_success(client_a: Mock, client_b: Mock, telemetry: NullTelemetry) -> None:
    client_a.generate_content.side_effect = RuntimeError("boom")
    client_b.generate_content.return_value = "beta"
    composite = CompositeAIClient([client_a, client_b], telemetry=telemetry)

    result = await composite.generate_content(message="hi")

    assert result == "beta"
    assert client_a.generate_content.await_count == 1
    assert client_b.generate_content.await_count == 1


async def test_all_fail(client_a: Mock, client_b: Mock, telemetry: NullTelemetry) -> None:
    client_a.generate_content.side_effect = ValueError("one")
    client_b.generate_content.side_effect = RuntimeError("two")
    composite = CompositeAIClient([client_a, client_b], telemetry=telemetry)

    with pytest.raises(RuntimeError, match=r"All fallback clients failed"):
        await composite.generate_content(message="hi")

    assert client_a.generate_content.await_count == 1
    assert client_b.generate_content.await_count == 1


async def test_argument_passthrough(client_a: Mock, client_b: Mock, telemetry: NullTelemetry) -> None:
    payload = {
        "message": "msg",
        "prompt": "system",
        "samples": [("u", "a")],
        "enable_grounding": True,
        "response_schema": Mock(),
        "temperature": 0.5,
        "image_data": b"data",
        "image_mime_type": "image/png",
    }

    client_a.generate_content.side_effect = RuntimeError("boom")
    client_b.generate_content.return_value = "gamma"
    composite = CompositeAIClient([client_a, client_b], telemetry=telemetry)

    result = await composite.generate_content(**payload)

    assert result == "gamma"
    client_b.generate_content.assert_awaited_once_with(**payload)


async def test_fallback_on_bad_response_predicate(client_a: Mock, client_b: Mock, telemetry: NullTelemetry) -> None:
    composite = CompositeAIClient(
        [client_a, client_b],
        telemetry=telemetry,
        is_bad_response=lambda resp: len(resp) > 10,
    )

    client_a.generate_content.return_value = "0123456789A"
    client_b.generate_content.return_value = "fallback"

    result = await composite.generate_content(message="check-length")

    assert result == "fallback"
    client_a.generate_content.assert_awaited_once()
    client_b.generate_content.assert_awaited_once()


async def test_shuffle_false_maintains_order(client_a: Mock, client_b: Mock, telemetry: NullTelemetry) -> None:
    client_a.generate_content.side_effect = RuntimeError("boom")
    client_b.generate_content.return_value = "beta"

    composite = CompositeAIClient([client_a, client_b], telemetry=telemetry, shuffle=False)

    # Run multiple times to ensure order is consistent
    for _ in range(5):
        result = await composite.generate_content(message="hi")
        assert result == "beta"
        # Client A should always be tried first
        assert client_a.generate_content.await_count == _ + 1
        assert client_b.generate_content.await_count == _ + 1


async def test_shuffle_true_randomizes_order(client_a: Mock, client_b: Mock, telemetry: NullTelemetry) -> None:
    with patch("random.shuffle") as mock_shuffle:
        client_a.generate_content.return_value = "alpha"

        composite = CompositeAIClient([client_a, client_b], telemetry=telemetry, shuffle=True)

        result = await composite.generate_content(message="hi")

        # Shuffle should have been called once
        mock_shuffle.assert_called_once()
        # Result should still be returned correctly
        assert result == "alpha"


async def test_shuffle_doesnt_break_fallback(client_a: Mock, client_b: Mock, telemetry: NullTelemetry) -> None:
    client_c = Mock(spec=AIClient)
    client_c.generate_content = AsyncMock(side_effect=RuntimeError("boom"))

    client_a.generate_content.side_effect = RuntimeError("boom")
    client_b.generate_content.return_value = "success"

    composite = CompositeAIClient(
        [client_a, client_c, client_b],
        telemetry=telemetry,
        shuffle=True,
    )

    # Even with shuffling, one of the clients should succeed
    result = await composite.generate_content(message="hi")
    assert result == "success"
