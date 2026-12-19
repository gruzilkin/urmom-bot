from unittest.mock import AsyncMock

import pytest

from language_detector import LanguageCode, LanguageDecision, LanguageDetector
from null_telemetry import NullTelemetry


@pytest.fixture
def mock_ai_client() -> AsyncMock:
    return AsyncMock()


@pytest.fixture
def detector(mock_ai_client: AsyncMock, telemetry: NullTelemetry) -> LanguageDetector:
    return LanguageDetector(ai_client=mock_ai_client, telemetry=telemetry)


async def test_empty_string_raises_error(detector: LanguageDetector, mock_ai_client: AsyncMock) -> None:
    with pytest.raises(ValueError, match="empty"):
        await detector.detect_language("")
    mock_ai_client.generate_content.assert_not_called()


async def test_whitespace_only_raises_error(detector: LanguageDetector, mock_ai_client: AsyncMock) -> None:
    with pytest.raises(ValueError, match="whitespace"):
        await detector.detect_language("   \n\t  ")
    mock_ai_client.generate_content.assert_not_called()


async def test_ai_invalid_response_returns_english(mock_ai_client: AsyncMock, detector: LanguageDetector) -> None:
    mock_response = LanguageCode(language_code="invalid123")  # Invalid code
    mock_ai_client.generate_content.return_value = mock_response

    result = await detector.detect_language("Text")

    assert result == "en"


async def test_ai_exception_returns_english(mock_ai_client: AsyncMock, detector: LanguageDetector) -> None:
    mock_ai_client.generate_content.side_effect = Exception("AI failed")

    result = await detector.detect_language("Text")

    assert result == "en"


@pytest.mark.parametrize(
    ("code", "expected_name"),
    [
        pytest.param("en", "English", id="english"),
        pytest.param("zh", "Chinese", id="chinese"),
        pytest.param("es", "Spanish", id="spanish"),
        pytest.param("fr", "French", id="french"),
        pytest.param("ru", "Russian", id="russian"),
        pytest.param("ja", "Japanese", id="japanese"),
    ],
)
async def test_cached_language_names(
    detector: LanguageDetector, mock_ai_client: AsyncMock, code: str, expected_name: str
) -> None:
    result = await detector.get_language_name(code)

    assert result == expected_name
    mock_ai_client.generate_content.assert_not_called()


async def test_ai_name_resolution_failure_returns_fallback(
    mock_ai_client: AsyncMock, detector: LanguageDetector
) -> None:
    mock_ai_client.generate_content.side_effect = Exception("AI failed")

    result = await detector.get_language_name("xyz")

    assert result == "Language-xyz"


async def test_jev_answer_is_used_without_llm(mock_ai_client: AsyncMock, telemetry: NullTelemetry) -> None:
    jev_client = AsyncMock()
    jev_client.ask.return_value = LanguageDecision(
        language={"choice": "de", "probabilities": {"de": 0.97, "en": 0.03}, "confidence": 0.96}
    )
    detector = LanguageDetector(ai_client=mock_ai_client, telemetry=telemetry, jev_client=jev_client)

    result = await detector.detect_language("Guten Tag")

    assert result == "de"
    mock_ai_client.generate_content.assert_not_called()


async def test_jev_other_falls_back_to_llm(mock_ai_client: AsyncMock, telemetry: NullTelemetry) -> None:
    jev_client = AsyncMock()
    jev_client.ask.return_value = LanguageDecision(
        language={"choice": "OTHER", "probabilities": {"OTHER": 0.8, "en": 0.2}, "confidence": 0.7}
    )
    mock_ai_client.generate_content.return_value = LanguageCode(language_code="uk")
    detector = LanguageDetector(ai_client=mock_ai_client, telemetry=telemetry, jev_client=jev_client)

    result = await detector.detect_language("Привіт, як справи?")

    assert result == "uk"
    mock_ai_client.generate_content.assert_called_once()


async def test_jev_failure_falls_back_to_llm(mock_ai_client: AsyncMock, telemetry: NullTelemetry) -> None:
    jev_client = AsyncMock()
    jev_client.ask.side_effect = RuntimeError("jev down")
    mock_ai_client.generate_content.return_value = LanguageCode(language_code="fr")
    detector = LanguageDetector(ai_client=mock_ai_client, telemetry=telemetry, jev_client=jev_client)

    result = await detector.detect_language("Bonjour")

    assert result == "fr"
    mock_ai_client.generate_content.assert_called_once()
