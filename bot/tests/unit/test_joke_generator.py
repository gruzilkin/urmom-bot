from unittest.mock import AsyncMock, Mock

import pytest

from conversation_formatter import ConversationFormatter
from joke_generator import JokeDecision, JokeGenerator
from language_detector import LanguageDetector
from memory_manager import MemoryManager
from null_telemetry import NullTelemetry
from request_helpers import make_request, unused_ai_client
from schemas import YesNo


class MockStore:
    """Mock store for testing"""

    def __init__(self) -> None:
        self.saved_jokes: list[dict[str, object]] = []

    async def save(self, **kwargs: object) -> None:
        self.saved_jokes.append(kwargs)

    async def get_random_jokes(self, count: int) -> list[tuple[str, str]]:
        return [("test message", "test joke")]


@pytest.fixture
def ai_client() -> Mock:
    client = Mock()
    client.generate_content = AsyncMock()
    return client


@pytest.fixture
def store() -> MockStore:
    return MockStore()


@pytest.fixture
def language_detector(telemetry: NullTelemetry) -> LanguageDetector:
    return LanguageDetector(ai_client=unused_ai_client(), telemetry=telemetry)


@pytest.fixture
def joke_generator(
    ai_client: Mock, store: MockStore, language_detector: LanguageDetector, telemetry: NullTelemetry
) -> JokeGenerator:
    return JokeGenerator(
        joke_writer_client=ai_client,
        joke_classifier_client=ai_client,
        store=store,
        telemetry=telemetry,
        language_detector=language_detector,
        conversation_formatter=Mock(spec=ConversationFormatter),
        memory_manager=Mock(spec=MemoryManager),
    )


async def test_is_joke_returns_true_for_positive_response(joke_generator: JokeGenerator, ai_client: Mock) -> None:
    ai_client.generate_content.return_value = YesNo(answer="YES")

    result = await joke_generator.is_joke("original message", "funny response")

    assert result


async def test_is_joke_returns_false_for_negative_response(joke_generator: JokeGenerator, ai_client: Mock) -> None:
    ai_client.generate_content.return_value = YesNo(answer="NO")

    result = await joke_generator.is_joke("original message", "serious response")

    assert not result


def _generator_with_jev(
    jev_client: AsyncMock, telemetry: NullTelemetry, llm_answer: str = "NO"
) -> tuple[JokeGenerator, Mock]:
    ai_client = Mock()
    ai_client.generate_content = AsyncMock(return_value=YesNo(answer=llm_answer))
    language_detector = LanguageDetector(ai_client=Mock(), telemetry=telemetry)
    generator = JokeGenerator(
        joke_writer_client=ai_client,
        joke_classifier_client=ai_client,
        store=MockStore(),
        telemetry=telemetry,
        language_detector=language_detector,
        conversation_formatter=Mock(spec=ConversationFormatter),
        memory_manager=Mock(spec=MemoryManager),
        jev_client=jev_client,
    )
    return generator, ai_client


async def test_is_joke_uses_jev_probability_threshold(telemetry: NullTelemetry) -> None:
    """With Jev configured, the LLM is not consulted and 0.8 is the cut-off."""
    jev_client = AsyncMock()
    jev_client.ask.return_value = JokeDecision(is_joke={"probability": 0.81})
    generator, ai_client = _generator_with_jev(jev_client, telemetry)
    assert await generator.is_joke("o", "r")

    jev_client.ask.return_value = JokeDecision(is_joke={"probability": 0.79})
    assert not await generator.is_joke("o", "r")

    ai_client.generate_content.assert_not_called()


async def test_is_joke_falls_back_to_llm_when_jev_fails(telemetry: NullTelemetry) -> None:
    jev_client = AsyncMock()
    jev_client.ask.side_effect = RuntimeError("jev down")
    generator, ai_client = _generator_with_jev(jev_client, telemetry, llm_answer="YES")

    assert await generator.is_joke("o", "r")
    ai_client.generate_content.assert_called_once()


async def test_is_joke_caching(joke_generator: JokeGenerator, ai_client: Mock) -> None:
    ai_client.generate_content.return_value = YesNo(answer="YES")

    # First call should hit the AI
    result1 = await joke_generator.is_joke("original", "response", message_id=123)
    assert result1
    assert ai_client.generate_content.call_count == 1

    # Second call with same message_id should use cache
    result2 = await joke_generator.is_joke("original", "response", message_id=123)
    assert result2
    assert ai_client.generate_content.call_count == 1  # No additional call

    # Different message_id should hit AI again
    result3 = await joke_generator.is_joke("original", "response", message_id=456)
    assert result3
    assert ai_client.generate_content.call_count == 2


async def test_save_joke(joke_generator: JokeGenerator, ai_client: Mock, store: MockStore) -> None:
    ai_client.generate_content.return_value = "Test joke response"

    await joke_generator.save_joke(
        source_message_id=123,
        source_message_content="original message",
        joke_message_id=456,
        joke_message_content="funny joke",
        reaction_count=5,
    )

    assert len(store.saved_jokes) == 1
    saved = store.saved_jokes[0]
    assert saved["source_message_id"] == 123
    assert saved["joke_message_id"] == 456
    assert saved["source_message_content"] == "original message"
    assert saved["joke_message_content"] == "funny joke"
    assert saved["reaction_count"] == 5
    assert "source_language" in saved
    assert "joke_language" in saved


async def test_generate_joke_still_works(
    ai_client: Mock, store: MockStore, language_detector: LanguageDetector, telemetry: NullTelemetry
) -> None:
    ai_client.generate_content.return_value = "Test joke response"
    mock_formatter = Mock(spec=ConversationFormatter)
    mock_formatter.format_to_xml = AsyncMock(return_value="")
    mock_memory = Mock(spec=MemoryManager)
    mock_memory.build_memory_prompt = AsyncMock(return_value="")
    joke_generator = JokeGenerator(
        joke_writer_client=ai_client,
        joke_classifier_client=ai_client,
        store=store,
        telemetry=telemetry,
        language_detector=language_detector,
        conversation_formatter=mock_formatter,
        memory_manager=mock_memory,
    )

    conversation_fetcher = AsyncMock(return_value=[])
    result = await joke_generator.generate_joke(make_request("test message"), "en", conversation_fetcher)

    assert result == "Test joke response"


async def test_generate_country_joke_still_works(joke_generator: JokeGenerator, ai_client: Mock) -> None:
    ai_client.generate_content.return_value = "Test joke response"

    result = await joke_generator.generate_country_joke("test message", "USA")

    assert result == "Test joke response"
