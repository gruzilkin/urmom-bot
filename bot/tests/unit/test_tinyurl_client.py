from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from null_telemetry import NullTelemetry
from tinyurl_client import TinyURLClient


pytestmark = pytest.mark.usefixtures("mock_sleep")


class AsyncContextManager[T]:
    """Helper to mock async context managers."""

    def __init__(self, return_value: T) -> None:
        self.return_value = return_value

    async def __aenter__(self) -> T:
        return self.return_value

    async def __aexit__(self, *args: object) -> None:
        pass


async def test_shorten_retries_on_network_error_then_succeeds(telemetry: NullTelemetry) -> None:
    with patch("tinyurl_client.aiohttp.ClientSession") as mock_session_cls:
        success_response = {
            "code": 0,
            "data": {"tiny_url": "https://tinyurl.com/abc123"},
            "errors": [],
        }

        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.json = AsyncMock(return_value=success_response)

        call_count = 0

        def post_side_effect(*args: object, **kwargs: object) -> AsyncContextManager[AsyncMock]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise aiohttp.ClientError("Network error")
            return AsyncContextManager(mock_response)

        mock_session = MagicMock()
        mock_session.post = MagicMock(side_effect=post_side_effect)
        mock_session_cls.return_value = AsyncContextManager(mock_session)

        client = TinyURLClient(api_token="test", telemetry=telemetry, max_tries=3)
        result = await client.shorten("https://example.com/long")

        assert result == "https://tinyurl.com/abc123"
        assert call_count == 2
