from collections.abc import Iterator
from unittest.mock import AsyncMock, Mock, patch

import pytest

from cobalt_client import CobaltClient, VideoResult
from null_telemetry import NullTelemetry
from tinyurl_client import TinyURLClient
from video_compressor import CropBox, VideoCompressor
from video_embedder import MAX_FILE_SIZE_BYTES, VideoEmbedder


@pytest.fixture
def mock_download() -> Iterator[AsyncMock]:
    with patch.object(VideoEmbedder, "_download_video") as download:
        yield download


@pytest.fixture
def embedder(telemetry: NullTelemetry) -> VideoEmbedder:
    return VideoEmbedder(Mock(), Mock(), Mock(), telemetry)


def test_find_twitter_url(embedder: VideoEmbedder) -> None:
    urls = embedder.find_video_urls("check this https://twitter.com/user/status/123")
    assert urls == ["https://twitter.com/user/status/123"]


def test_find_x_url(embedder: VideoEmbedder) -> None:
    urls = embedder.find_video_urls("look at https://x.com/user/status/456")
    assert urls == ["https://x.com/user/status/456"]


def test_find_instagram_reel(embedder: VideoEmbedder) -> None:
    urls = embedder.find_video_urls("https://www.instagram.com/reel/ABC123/")
    assert urls == ["https://www.instagram.com/reel/ABC123"]


def test_find_instagram_share(embedder: VideoEmbedder) -> None:
    urls = embedder.find_video_urls("https://www.instagram.com/share/_8_5a9XWx")
    assert urls == ["https://www.instagram.com/share/_8_5a9XWx"]


def test_find_no_urls(embedder: VideoEmbedder) -> None:
    urls = embedder.find_video_urls("no links here")
    assert urls == []


def test_find_reddit_url(embedder: VideoEmbedder) -> None:
    urls = embedder.find_video_urls("https://www.reddit.com/r/PublicFreakout/comments/1qwl6es/loud_fck_ice_chants/")
    assert urls == ["https://www.reddit.com/r/PublicFreakout/comments/1qwl6es/loud_fck_ice_chants/"]


def test_find_ignores_non_video_twitter(embedder: VideoEmbedder) -> None:
    urls = embedder.find_video_urls("https://twitter.com/user")
    assert urls == []


@pytest.fixture
def cobalt() -> Mock:
    return Mock(spec=CobaltClient)


@pytest.fixture
def compressor() -> Mock:
    return Mock(spec=VideoCompressor)


@pytest.fixture
def tinyurl() -> Mock:
    return Mock(spec=TinyURLClient)


@pytest.fixture
def video_embedder(cobalt: Mock, compressor: Mock, tinyurl: Mock, telemetry: NullTelemetry) -> VideoEmbedder:
    return VideoEmbedder(cobalt, compressor, tinyurl, telemetry)


async def test_download_returns_bytes_creates_attachment(
    video_embedder: VideoEmbedder, mock_download: AsyncMock, cobalt: Mock, compressor: Mock, tinyurl: Mock
) -> None:
    mock_download.return_value = b"video data"

    cobalt.extract_video = AsyncMock(
        return_value=VideoResult(
            url="https://cdn.example.com/video.mp4",
            filename="video.mp4",
        )
    )
    compressor.analyze_crop = AsyncMock(return_value=None)

    result = await video_embedder.process_url("https://x.com/user/status/123")

    assert result.file_data == b"video data"
    assert result.filename == "video.mp4"
    compressor.compress.assert_not_called()
    tinyurl.shorten.assert_not_called()


async def test_oversized_tunnel_video_compresses_successfully(
    video_embedder: VideoEmbedder, mock_download: AsyncMock, cobalt: Mock, compressor: Mock, tinyurl: Mock
) -> None:
    large_data = b"x" * (MAX_FILE_SIZE_BYTES + 1)
    mock_download.return_value = large_data

    cobalt.extract_video = AsyncMock(
        return_value=VideoResult(
            url="https://cobalt.internal/tunnel/abc",
            filename="video.webm",
            is_tunnel=True,
        )
    )
    compressed_data = b"small" * 100
    compressor.compress = AsyncMock(return_value=compressed_data)

    result = await video_embedder.process_url("https://x.com/user/status/123")

    assert result.file_data == compressed_data
    assert result.filename == "video.mp4"
    compressor.compress.assert_awaited_once_with(large_data, "video.webm")
    tinyurl.shorten.assert_not_called()


async def test_oversized_redirect_falls_back_to_tinyurl(
    video_embedder: VideoEmbedder, mock_download: AsyncMock, cobalt: Mock, compressor: Mock, tinyurl: Mock
) -> None:
    large_data = b"x" * (MAX_FILE_SIZE_BYTES + 1)
    mock_download.return_value = large_data

    cobalt.extract_video = AsyncMock(
        return_value=VideoResult(
            url="https://cdn.example.com/video.mp4",
            filename="video.mp4",
            is_tunnel=False,
        )
    )
    tinyurl.shorten = AsyncMock(return_value="https://tinyurl.com/abc123")

    result = await video_embedder.process_url("https://x.com/user/status/123")

    assert result.file_data is None
    assert result.short_url == "https://tinyurl.com/abc123"
    compressor.compress.assert_not_called()
    tinyurl.shorten.assert_awaited_once()


async def test_compression_fails_tunnel_returns_none(
    video_embedder: VideoEmbedder, mock_download: AsyncMock, cobalt: Mock, compressor: Mock, tinyurl: Mock
) -> None:
    large_data = b"x" * (MAX_FILE_SIZE_BYTES + 1)
    mock_download.return_value = large_data

    cobalt.extract_video = AsyncMock(
        return_value=VideoResult(
            url="https://cobalt.internal/tunnel/abc",
            filename="video.mp4",
            is_tunnel=True,
        )
    )
    compressor.compress = AsyncMock(return_value=None)

    result = await video_embedder.process_url("https://x.com/user/status/123")

    assert result is None
    compressor.compress.assert_awaited_once()
    tinyurl.shorten.assert_not_called()


async def test_download_returns_none_redirect_creates_short_url(
    video_embedder: VideoEmbedder, mock_download: AsyncMock, cobalt: Mock, compressor: Mock, tinyurl: Mock
) -> None:
    mock_download.return_value = None

    cobalt.extract_video = AsyncMock(
        return_value=VideoResult(
            url="https://cdn.example.com/video.mp4",
            filename="video.mp4",
            is_tunnel=False,
        )
    )
    tinyurl.shorten = AsyncMock(return_value="https://tinyurl.com/abc123")

    result = await video_embedder.process_url("https://x.com/user/status/123")

    assert result.file_data is None
    assert result.short_url == "https://tinyurl.com/abc123"
    tinyurl.shorten.assert_awaited_once()
    compressor.compress.assert_not_called()


async def test_download_returns_none_tunnel_returns_none(
    video_embedder: VideoEmbedder, mock_download: AsyncMock, cobalt: Mock, compressor: Mock, tinyurl: Mock
) -> None:
    mock_download.return_value = None

    cobalt.extract_video = AsyncMock(
        return_value=VideoResult(
            url="https://cobalt.internal/tunnel/abc",
            filename="video.mp4",
            is_tunnel=True,
        )
    )

    result = await video_embedder.process_url("https://x.com/user/status/123")

    assert result is None
    tinyurl.shorten.assert_not_called()
    compressor.compress.assert_not_called()


async def test_significant_bars_triggers_compression(
    video_embedder: VideoEmbedder, mock_download: AsyncMock, cobalt: Mock, compressor: Mock
) -> None:
    mock_download.return_value = b"video data"
    crop = CropBox(w=1920, h=800, x=0, y=140, pixel_reduction=0.26)
    compressed = b"cropped video"

    cobalt.extract_video = AsyncMock(
        return_value=VideoResult(url="https://cdn.example.com/video.mp4", filename="video.mp4")
    )
    compressor.analyze_crop = AsyncMock(return_value=crop)
    compressor.compress = AsyncMock(return_value=compressed)

    result = await video_embedder.process_url("https://x.com/user/status/123")

    assert result.file_data == compressed
    assert result.filename == "video.mp4"
    compressor.compress.assert_awaited_once_with(b"video data", "video.mp4", crop=crop)


async def test_minor_bars_returned_as_is(
    video_embedder: VideoEmbedder, mock_download: AsyncMock, cobalt: Mock, compressor: Mock
) -> None:
    mock_download.return_value = b"video data"
    crop = CropBox(w=1920, h=1026, x=0, y=27, pixel_reduction=0.05)

    cobalt.extract_video = AsyncMock(
        return_value=VideoResult(url="https://cdn.example.com/video.mp4", filename="video.mp4")
    )
    compressor.analyze_crop = AsyncMock(return_value=crop)

    result = await video_embedder.process_url("https://x.com/user/status/123")

    assert result.file_data == b"video data"
    assert result.filename == "video.mp4"
    compressor.compress.assert_not_called()


async def test_no_crop_detected_returned_as_is(
    video_embedder: VideoEmbedder, mock_download: AsyncMock, cobalt: Mock, compressor: Mock
) -> None:
    mock_download.return_value = b"video data"

    cobalt.extract_video = AsyncMock(
        return_value=VideoResult(url="https://cdn.example.com/video.mp4", filename="video.mp4")
    )
    compressor.analyze_crop = AsyncMock(return_value=None)

    result = await video_embedder.process_url("https://x.com/user/status/123")

    assert result.file_data == b"video data"
    assert result.filename == "video.mp4"
    compressor.compress.assert_not_called()


async def test_crop_compression_fails_returned_as_is(
    video_embedder: VideoEmbedder, mock_download: AsyncMock, cobalt: Mock, compressor: Mock
) -> None:
    mock_download.return_value = b"video data"
    crop = CropBox(w=1920, h=800, x=0, y=140, pixel_reduction=0.26)

    cobalt.extract_video = AsyncMock(
        return_value=VideoResult(url="https://cdn.example.com/video.mp4", filename="video.mp4")
    )
    compressor.analyze_crop = AsyncMock(return_value=crop)
    compressor.compress = AsyncMock(return_value=None)

    result = await video_embedder.process_url("https://x.com/user/status/123")

    assert result.file_data == b"video data"
    assert result.filename == "video.mp4"
