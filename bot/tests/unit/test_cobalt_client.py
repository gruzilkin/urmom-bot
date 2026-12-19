from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from cobalt_client import CobaltClient, CobaltContentError
from null_telemetry import NullTelemetry


pytestmark = pytest.mark.usefixtures("mock_sleep")


class AsyncContextManager[T]:
    """Helper to mock async context managers."""

    def __init__(self, return_value: T) -> None:
        self.return_value = return_value

    async def __aenter__(self) -> T:
        return self.return_value

    async def __aexit__(self, *args: object) -> None:
        pass


@pytest.fixture
def mock_session_cls() -> Iterator[MagicMock]:
    with patch("cobalt_client.aiohttp.ClientSession") as session_cls:
        yield session_cls


async def test_extract_video_retries_on_network_error_then_succeeds(
    mock_session_cls: MagicMock, telemetry: NullTelemetry
) -> None:
    tunnel_response = {
        "status": "tunnel",
        "url": "https://cobalt.example.com/tunnel/abc123",
        "filename": "twitter_video.mp4",
    }

    mock_response = AsyncMock()
    mock_response.json = AsyncMock(return_value=tunnel_response)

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

    client = CobaltClient(base_url="http://cobalt:9000", telemetry=telemetry, max_tries=3)
    result = await client.extract_video("https://x.com/user/status/123")

    assert result.url == "https://cobalt.example.com/tunnel/abc123"
    assert result.filename == "twitter_video.mp4"
    assert call_count == 2


async def test_extract_video_skips_photos(mock_session_cls: MagicMock, telemetry: NullTelemetry) -> None:
    photo_response = {
        "status": "tunnel",
        "url": "https://cobalt.example.com/tunnel/abc123",
        "filename": "photo.jpg",
    }

    mock_response = AsyncMock()
    mock_response.json = AsyncMock(return_value=photo_response)

    mock_session = MagicMock()
    mock_session.post = MagicMock(return_value=AsyncContextManager(mock_response))
    mock_session_cls.return_value = AsyncContextManager(mock_session)

    client = CobaltClient(base_url="http://cobalt:9000", telemetry=telemetry)

    with pytest.raises(CobaltContentError) as ctx:
        await client.extract_video("https://x.com/user/status/123")

    assert ctx.value.code == "content.not_video"
