from unittest.mock import AsyncMock, Mock

import pytest

from ai_client import AIClient
from conftest import provider_params
from conversation_formatter import ConversationFormatter
from jev_client import JevClient
from joke_generator import JokeGenerator
from language_detector import LanguageDetector
from memory_manager import MemoryManager
from null_telemetry import NullTelemetry
from request_helpers import make_request, unused_ai_client
from store import Store

JOKE_SEED_DATA = [
    ("The switch is hard to use", "ur mom is hard to use"),
    ("I need more space in my room", "I need more space in ur mom"),
    ("This game is too expensive", "ur mom is too expensive"),
    ("The graphics are amazing", "ur mom's graphics are amazing"),
    ("I can't handle this level", "I can't handle ur mom"),
]

BORDERLINE = pytest.mark.unreliable(reason="borderline humor")

joke_cases = pytest.mark.parametrize(
    ("original", "response", "expected", "description"),
    [
        pytest.param("I haven't had that weird rash again", "TWSS", True, "TWSS joke", id="TWSS-joke"),
        pytest.param("I'm tired today", "That's what ur mom said last night", True, "ur mom joke", id="ur-mom-joke"),
        pytest.param(
            "This code is so confusing",
            "Just like your face",
            True,
            "insult humor",
            id="insult-humor",
            marks=BORDERLINE,
        ),
        pytest.param("How do I exit vim?", "You don't. Vim exits you.", True, "vim joke", id="vim-joke"),
        pytest.param(
            "Not enough to convince florent",
            "No shit...",
            False,
            "casual agreement",
            id="casual-agreement",
            marks=BORDERLINE,
        ),
        pytest.param("This is terrible", "Tell me about it", False, "commiseration", id="commiseration"),
        pytest.param("I'm going to the store", "Have fun, don't get lost", False, "banter", id="banter"),
        pytest.param(
            "I can't figure this out",
            "Have you tried reading the docs?",
            False,
            "helpful suggestion",
            id="helpful-suggestion",
        ),
    ],
)


@pytest.fixture
def language_detector(telemetry: NullTelemetry) -> LanguageDetector:
    return LanguageDetector(ai_client=unused_ai_client(), telemetry=telemetry)


def build_joke_generator(
    writer_client: AIClient,
    classifier_client: AIClient,
    language_detector: LanguageDetector,
    telemetry: NullTelemetry,
    jev_client: JevClient | None = None,
) -> JokeGenerator:
    store = Mock(spec=Store)
    store.get_random_jokes = AsyncMock(return_value=list(JOKE_SEED_DATA))

    mock_formatter = Mock(spec=ConversationFormatter)
    mock_formatter.format_to_xml = AsyncMock(return_value="")
    mock_memory = Mock(spec=MemoryManager)
    mock_memory.build_memory_prompt = AsyncMock(return_value="")

    return JokeGenerator(
        joke_writer_client=writer_client,
        joke_classifier_client=classifier_client,
        store=store,
        telemetry=telemetry,
        language_detector=language_detector,
        conversation_formatter=mock_formatter,
        memory_manager=mock_memory,
        jev_client=jev_client,
    )


@pytest.fixture
def joke_writer(ai_client: AIClient, language_detector: LanguageDetector, telemetry: NullTelemetry) -> JokeGenerator:
    return build_joke_generator(ai_client, unused_ai_client(), language_detector, telemetry)


@pytest.fixture
def joke_classifier(
    ai_client: AIClient, language_detector: LanguageDetector, telemetry: NullTelemetry
) -> JokeGenerator:
    return build_joke_generator(unused_ai_client(), ai_client, language_detector, telemetry)


@pytest.fixture
def jev_joke_generator(
    jev_client: JevClient, language_detector: LanguageDetector, telemetry: NullTelemetry
) -> JokeGenerator:
    return build_joke_generator(
        unused_ai_client(), unused_ai_client(), language_detector, telemetry, jev_client=jev_client
    )


@pytest.mark.parametrize("ai_client", provider_params("grok", "gemini"), indirect=True)
async def test_generate_joke(joke_writer: JokeGenerator) -> None:
    test_message = "tldr, it's basically switch 1 with some extra coloured plastic"

    result = await joke_writer.generate_joke(make_request(test_message), "en", AsyncMock(return_value=[]))
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.parametrize("ai_client", provider_params("grok", "gemini"), indirect=True)
async def test_generate_country_joke(joke_writer: JokeGenerator) -> None:
    test_message = "I like to eat"
    country = "France"

    result = await joke_writer.generate_country_joke(test_message, country)
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.parametrize(
    "ai_client", provider_params("claude-haiku", "codex-luna", "gemma", "deepseek", "grok"), indirect=True
)
@joke_cases
async def test_is_joke_realistic_pairs(
    joke_classifier: JokeGenerator, original: str, response: str, expected: bool, description: str
) -> None:
    result = await joke_classifier.is_joke(original, response)
    assert result == expected, description


@joke_cases
async def test_is_joke_realistic_pairs_with_jev(
    jev_joke_generator: JokeGenerator, original: str, response: str, expected: bool, description: str
) -> None:
    """The LLM classifier raises so every answer must come from Jev."""
    result = await jev_joke_generator.is_joke(original, response)
    assert result == expected, f"jev / {description}"
