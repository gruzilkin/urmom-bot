from unittest.mock import Mock

import pytest

from ai_client import AIClient
from attachment_processor import AttachmentProcessor
from conftest import provider_params
from null_redis_cache import NullRedisCache
from null_telemetry import NullTelemetry
from request_helpers import unused_ai_client


def build_processor(ai_client: AIClient, telemetry: NullTelemetry) -> AttachmentProcessor:
    return AttachmentProcessor(
        ai_client=ai_client, telemetry=telemetry, redis_cache=NullRedisCache(), max_file_size_mb=20
    )


@pytest.fixture
def attachment_processor(ai_client: AIClient, telemetry: NullTelemetry) -> AttachmentProcessor:
    return build_processor(ai_client, telemetry)


@pytest.fixture
def article_processor(telemetry: NullTelemetry) -> AttachmentProcessor:
    return build_processor(unused_ai_client("article extraction must not call the AI"), telemetry)


@pytest.mark.parametrize("ai_client", provider_params("codex-luna", "gemma"), indirect=True)
async def test_process_image_attachment_from_url(attachment_processor: AttachmentProcessor) -> None:
    image_url = (
        "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c2/"
        "2018_Shibuya_Crossing.jpg/1280px-2018_Shibuya_Crossing.jpg"
    )
    mock_attachment = Mock()
    mock_attachment.filename = "2018_Shibuya_Crossing.jpg"
    mock_attachment.content_type = "image/jpeg"
    mock_attachment.size = 5 * 1024 * 1024
    mock_attachment.url = image_url
    mock_attachment.id = "shibuya_image"

    embeddings = await attachment_processor._process_attachments([mock_attachment])

    assert len(embeddings) == 1
    embedding_text = embeddings[0]
    assert embedding_text.startswith('<embedding type="image"')
    assert 'filename="2018_Shibuya_Crossing.jpg"' in embedding_text
    assert embedding_text.endswith("</embedding>")

    description = embedding_text.split(">", 1)[1].rsplit("<", 1)[0].lower()
    assert len(description) > 100, "Description should be substantial."


async def test_process_article_embed_from_url(article_processor: AttachmentProcessor) -> None:
    article_url = "https://en.wikipedia.org/wiki/Tokyo"
    mock_embed = Mock()
    mock_embed.url = article_url

    embeddings = await article_processor._process_embeds([mock_embed])

    assert len(embeddings) == 1
    embedding_text = embeddings[0]
    assert embedding_text.startswith('<embedding type="article"')
    assert f'url="{article_url}"' in embedding_text
    assert embedding_text.endswith("</embedding>")

    article_content = embedding_text.split(">", 1)[1].rsplit("<", 1)[0].lower()
    assert len(article_content) > 1000, "Article content should be substantial."
    keywords = ["tokyo", "capital", "japan", "emperor", "government", "population"]
    found_keywords = [kw for kw in keywords if kw in article_content]
    assert len(found_keywords) >= 4, f"Expected to find at least 4 keywords, but found: {found_keywords}"
