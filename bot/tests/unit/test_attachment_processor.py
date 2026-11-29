from unittest.mock import AsyncMock, Mock, patch

import pytest

from ai_client import AIClient
from attachment_processor import AttachmentData, AttachmentProcessor
from null_redis_cache import NullRedisCache
from null_telemetry import NullTelemetry


@pytest.fixture
def mock_ai_client() -> AsyncMock:
    return AsyncMock(spec=AIClient)


@pytest.fixture
def mock_goose() -> Mock:
    return Mock()


@pytest.fixture
def redis_cache() -> NullRedisCache:
    return NullRedisCache()


@pytest.fixture
def attachment_processor(
    mock_ai_client: AsyncMock, mock_goose: Mock, redis_cache: NullRedisCache, telemetry: NullTelemetry
) -> AttachmentProcessor:
    return AttachmentProcessor(
        ai_client=mock_ai_client,
        telemetry=telemetry,
        redis_cache=redis_cache,
        max_file_size_mb=1,  # 1MB for easier testing
        goose=mock_goose,
    )


def create_mock_attachment(filename: str, content_type: str, size: int, url: str, attachment_id: int = 1) -> Mock:
    attachment = Mock()
    attachment.filename = filename
    attachment.content_type = content_type
    attachment.size = size
    attachment.url = url
    attachment.id = attachment_id
    return attachment


def test_initialization(
    attachment_processor: AttachmentProcessor,
    mock_ai_client: AsyncMock,
    redis_cache: NullRedisCache,
    telemetry: NullTelemetry,
) -> None:
    assert attachment_processor.max_file_size_bytes == 1 * 1024 * 1024
    # Test with a different value
    processor_5mb = AttachmentProcessor(mock_ai_client, telemetry, redis_cache=redis_cache, max_file_size_mb=5)
    assert processor_5mb.max_file_size_bytes == 5 * 1024 * 1024


@pytest.mark.parametrize(
    ("content_type", "size", "expected"),
    [
        pytest.param("image/png", 500 * 1024, True, id="supported-within-limit"),
        pytest.param("image/jpeg", 1 * 1024 * 1024, True, id="supported-at-limit"),
        pytest.param("image/gif", 1 * 1024 * 1024 + 1, False, id="supported-over-limit"),
        pytest.param("application/pdf", 500 * 1024, False, id="unsupported-within-limit"),
    ],
)
def test_is_supported_image(
    attachment_processor: AttachmentProcessor, content_type: str, size: int, expected: bool
) -> None:
    attachment = create_mock_attachment("testfile", content_type, size, "url")
    assert attachment_processor._is_supported_image(attachment) == expected


async def test_download_attachment_success(attachment_processor: AttachmentProcessor) -> None:
    mock_response = AsyncMock()
    mock_response.status = 200
    mock_response.read.return_value = b"test_image_data"

    attachment = create_mock_attachment("test.png", "image/png", 500, "http://example.com/test.png")

    with patch("aiohttp.ClientSession.get") as mock_get:
        mock_get.return_value.__aenter__.return_value = mock_response
        result = await attachment_processor._download_attachment(attachment)

    assert result is not None
    assert result.binary_data == b"test_image_data"
    assert result.mime_type == "image/png"
    assert result.filename == "test.png"


async def test_download_attachment_http_error(attachment_processor: AttachmentProcessor) -> None:
    mock_response = AsyncMock()
    mock_response.status = 404

    attachment = create_mock_attachment("test.png", "image/png", 500, "http://example.com/notfound.png")

    with patch("aiohttp.ClientSession.get") as mock_get:
        mock_get.return_value.__aenter__.return_value = mock_response
        result = await attachment_processor._download_attachment(attachment)

    assert result is None


async def test_download_attachment_unsupported(attachment_processor: AttachmentProcessor) -> None:
    attachment = create_mock_attachment("test.pdf", "application/pdf", 500, "http://example.com/test.pdf")

    with patch.object(attachment_processor, "_download_from_url", new_callable=AsyncMock) as mock_download:
        result = await attachment_processor._download_attachment(attachment)
        assert result is None
        mock_download.assert_not_called()


async def test_analyze_image_success(attachment_processor: AttachmentProcessor, mock_ai_client: AsyncMock) -> None:
    attachment_data = AttachmentData(b"data", "image/png", "test.png", 4)
    mock_ai_client.generate_content.return_value = "A detailed description of the image."

    description = await attachment_processor._analyze_image(attachment_data)

    assert description == "A detailed description of the image."
    mock_ai_client.generate_content.assert_called_once()


async def test_analyze_image_failure(attachment_processor: AttachmentProcessor, mock_ai_client: AsyncMock) -> None:
    attachment_data = AttachmentData(b"data", "image/png", "test.png", 4)
    mock_ai_client.generate_content.side_effect = Exception("AI client failed")

    with pytest.raises(Exception) as exc_info:
        await attachment_processor._analyze_image(attachment_data)

    assert "AI client failed" in str(exc_info.value)


async def test_extract_article_success(attachment_processor: AttachmentProcessor, mock_goose: Mock) -> None:
    mock_article = Mock()
    mock_article.cleaned_text = "This is the article content."
    mock_goose.extract.return_value = mock_article

    url = "http://example.com/article"

    content = await attachment_processor._extract_article(url)

    assert content == "This is the article content."
    mock_goose.extract.assert_called_once_with(url=url)


async def test_extract_article_failure(attachment_processor: AttachmentProcessor, mock_goose: Mock) -> None:
    mock_goose.extract.side_effect = Exception("Goose failed")
    url = "http://example.com/failing-article"

    content = await attachment_processor._extract_article(url)

    assert content == ""


async def test_extract_article_caching(attachment_processor: AttachmentProcessor, mock_goose: Mock) -> None:
    mock_article = Mock()
    mock_article.cleaned_text = "Article content"
    mock_goose.extract.return_value = mock_article
    url = "http://example.com/cached-article"

    result1 = await attachment_processor._extract_article(url)
    result2 = await attachment_processor._extract_article(url)

    assert result1 == "Article content"
    assert result2 == "Article content"
    # goose.extract should only be called once due to caching
    mock_goose.extract.assert_called_once_with(url=url)


async def test_process_all_content_mixed(attachment_processor: AttachmentProcessor) -> None:
    # Mock attachment processing
    mock_attachment = create_mock_attachment("test.png", "image/png", 500, "http://example.com/test.png")
    with patch.object(attachment_processor, "_download_attachment", new_callable=AsyncMock) as mock_download:
        mock_download.return_value = AttachmentData(b"data", "image/png", "test.png", 4)

        with patch.object(attachment_processor, "_analyze_image", new_callable=AsyncMock) as mock_analyze:
            mock_analyze.return_value = "Image description"

            # Mock embed processing
            mock_embed = Mock()
            mock_embed.url = "http://example.com/article"
            with patch.object(attachment_processor, "_extract_article", new_callable=AsyncMock) as mock_extract:
                mock_extract.return_value = "Article content"

                result = await attachment_processor.process_all_content(
                    attachments=[mock_attachment], embeds=[mock_embed]
                )

    expected_result = (
        "<embeddings>"
        '<embedding type="article" url="http://example.com/article">Article content</embedding>'
        '<embedding type="image" filename="test.png">Image description</embedding>'
        "</embeddings>"
    )
    assert result == expected_result


async def test_process_all_content_empty(attachment_processor: AttachmentProcessor) -> None:
    result = await attachment_processor.process_all_content([], [])
    assert result == ""


async def test_processed_attachment_cache_hit_subsequent_calls(attachment_processor: AttachmentProcessor) -> None:
    attachment = create_mock_attachment(
        "test.png", "image/png", 1024 * 600, "http://example.com/test.png", attachment_id=42
    )

    with patch.object(attachment_processor, "_download_attachment", new_callable=AsyncMock) as mock_download:
        mock_download.return_value = AttachmentData(b"test_image_data" * 150, "image/png", "test.png", 1350)

        with patch.object(attachment_processor, "_analyze_image", new_callable=AsyncMock) as mock_analyze:
            mock_analyze.return_value = "Detailed image analysis"

            result1 = await attachment_processor._process_attachments([attachment])

            result2 = await attachment_processor._process_attachments([attachment])

            assert result1 == result2
            assert len(result1) == 1
            assert len(result2) == 1

            # Verify methods were only called once (first call)
            mock_download.assert_called_once_with(attachment)
            mock_analyze.assert_called_once()


async def test_processed_attachment_cache_failed_operations_not_cached(
    attachment_processor: AttachmentProcessor,
) -> None:
    attachment = create_mock_attachment(
        "test.png", "image/png", 1024 * 700, "http://example.com/test.png", attachment_id=99
    )

    with patch.object(attachment_processor, "_download_attachment", new_callable=AsyncMock) as mock_download:
        # First call fails
        mock_download.side_effect = Exception("Download failed")

        result1 = await attachment_processor._process_attachments([attachment])

        assert len(result1) == 0

        mock_download.side_effect = None
        mock_download.return_value = AttachmentData(b"recovered_image" * 180, "image/png", "test.png", 1620)

        with patch.object(attachment_processor, "_analyze_image", new_callable=AsyncMock) as mock_analyze:
            mock_analyze.return_value = "Recovery analysis"

            result2 = await attachment_processor._process_attachments([attachment])

            assert len(result2) == 1
            assert "Recovery analysis" in result2[0]

            # Verify download was called again (not cached)
            assert mock_download.call_count == 2
            mock_analyze.assert_called_once()
