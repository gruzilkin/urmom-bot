import asyncio

import pytest

from conftest import client_for, client_params
from language_detector import LanguageDetector
from null_telemetry import NullTelemetry

LLM_PROFILES = ("claude_haiku", "codex_luna", "deepseek", "grok")
JEV_FALLBACK_PROFILE = "claude_haiku"

detectors = pytest.mark.parametrize("language_detector", client_params(*LLM_PROFILES, "jev"), indirect=True)
llm_detectors = pytest.mark.parametrize("language_detector", client_params(*LLM_PROFILES), indirect=True)


@pytest.fixture
def language_detector(request: pytest.FixtureRequest, telemetry: NullTelemetry) -> LanguageDetector:
    if request.param == "jev":
        return LanguageDetector(
            ai_client=client_for(request, JEV_FALLBACK_PROFILE),
            telemetry=telemetry,
            jev_client=request.getfixturevalue("jev_client"),
        )
    return LanguageDetector(ai_client=client_for(request, request.param), telemetry=telemetry)


@detectors
@pytest.mark.parametrize(
    ("text", "expected_lang"),
    [
        pytest.param("ciao", "it", id="ciao"),
        pytest.param("你好", "zh", id="chinese-greeting"),
        pytest.param("Привет", "ru", id="russian-greeting"),
    ],
)
async def test_llm_fallback_for_short_ambiguous_text(
    language_detector: LanguageDetector, text: str, expected_lang: str
) -> None:
    detected_lang = await language_detector.detect_language(text)
    assert detected_lang == expected_lang


@detectors
async def test_llm_fallback_for_translation_request(language_detector: LanguageDetector) -> None:
    text = "répond en français: 'I love programming and I want to write a lot of code in Python.'"
    expected_lang = "fr"

    detected_lang = await language_detector.detect_language(text)
    assert detected_lang == expected_lang


@detectors
@pytest.mark.unreliable(reason="the quoted German phrase can outweigh the English frame")
async def test_llm_fallback_for_mixed_language_query(language_detector: LanguageDetector) -> None:
    text = "what does 'wie geht es Ihnen?' mean in English?"
    expected_lang = "en"

    detected_lang = await language_detector.detect_language(text)
    assert detected_lang == expected_lang


@detectors
@pytest.mark.parametrize(
    ("text", "expected_lang"),
    [
        pytest.param("are 舞茸 and 黒アワビ茸 related?", "en", id="mushrooms"),
        pytest.param("what is the difference between 寿司 and 刺身?", "en", id="sushi"),
        pytest.param("how do you pronounce Привет?", "en", id="pronunciation"),
        pytest.param("is 北京 the same as Beijing?", "en", id="beijing"),
        pytest.param(
            "explain what Bulgakov meant: "
            "'Никогда и ничего не просите! Никогда и ничего, "
            "и в особенности у тех, кто сильнее вас. "
            "Сами предложат и сами всё дадут!'",
            "en",
            id="bulgakov",
            marks=pytest.mark.unreliable(reason="the Russian quote is most of the message"),
        ),
    ],
)
async def test_english_with_embedded_non_latin_script(
    language_detector: LanguageDetector, text: str, expected_lang: str
) -> None:
    detected_lang = await language_detector.detect_language(text)
    assert detected_lang == expected_lang


@detectors
@pytest.mark.parametrize(
    ("text", "expected_lang"),
    [
        pytest.param("Hello, how are you today? This is a longer English text.", "en", id="english"),
        pytest.param("Hola, ¿cómo estás? Este es un texto en español más largo.", "es", id="spanish"),
        pytest.param("Bonjour, comment allez-vous? Ceci est un texte français.", "fr", id="french"),
        pytest.param("Guten Tag, wie geht es Ihnen? Dies ist ein deutscher Text.", "de", id="german"),
        pytest.param("Привет, как дела? Это русский текст для проверки.", "ru", id="russian"),
        pytest.param("こんにちは、元気ですか？これは日本語のテキストです。", "ja", id="japanese"),
    ],
)
async def test_comprehensive_language_detection(
    language_detector: LanguageDetector, text: str, expected_lang: str
) -> None:
    result = await language_detector.detect_language(text)
    assert result == expected_lang


@detectors
async def test_discord_message_scenario(language_detector: LanguageDetector) -> None:
    text = "did Putin bomb Kiev again?"
    expected_lang = "en"

    result = await language_detector.detect_language(text)
    assert result == expected_lang


@detectors
@pytest.mark.parametrize(
    ("text", "expected_lang"),
    [
        pytest.param("lol", "en", id="lol"),
        pytest.param("wtf", "en", id="wtf"),
        pytest.param("omg", "en", id="omg"),
        pytest.param("thx", "en", id="thx"),
        pytest.param("ok", "en", id="ok"),
    ],
)
async def test_very_short_discord_messages(language_detector: LanguageDetector, text: str, expected_lang: str) -> None:
    result = await language_detector.detect_language(text)
    assert result == expected_lang


@detectors
async def test_deterministic_behavior_with_real_ai(language_detector: LanguageDetector) -> None:
    text = "Hello world, this is a test of deterministic language detection."

    results = await asyncio.gather(*(language_detector.detect_language(text) for _ in range(3)))
    assert results == ["en", "en", "en"]


@llm_detectors
async def test_get_language_name_from_llm(language_detector: LanguageDetector) -> None:
    language_code = "sv"
    expected_name = "Swedish"

    language_detector._language_names.pop(language_code, None)

    language_name = await language_detector.get_language_name(language_code)
    assert language_name == expected_name
    assert language_detector._language_names[language_code] == expected_name


@llm_detectors
async def test_caching_behavior_with_real_ai(language_detector: LanguageDetector) -> None:
    language_code = "it"
    expected_name = "Italian"

    language_detector._language_names.pop(language_code, None)

    result1 = await language_detector.get_language_name(language_code)
    assert result1 == expected_name
    assert language_code in language_detector._language_names

    result2 = await language_detector.get_language_name(language_code)
    assert result1 == result2
