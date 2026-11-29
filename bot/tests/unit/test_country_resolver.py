from unittest.mock import AsyncMock, Mock

import pytest

from country_resolver import CountryResolver
from null_telemetry import NullTelemetry


@pytest.fixture
def ai_client() -> Mock:
    ai_client = Mock()
    ai_client.generate_content = AsyncMock()
    return ai_client


@pytest.fixture
def resolver(ai_client: Mock, telemetry: NullTelemetry) -> CountryResolver:
    return CountryResolver(ai_client, telemetry)


@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        pytest.param("🇺🇸", "America", id="united-states"),
        pytest.param("🇬🇧", "Britain", id="united-kingdom"),
        pytest.param("🇷🇺", "Soviet Russia", id="russia"),
    ],
)
async def test_custom_names(resolver: CountryResolver, flag: str, expected: str) -> None:
    assert await resolver.get_country_from_flag(flag) == expected


async def test_non_flag_emoji(resolver: CountryResolver) -> None:
    assert await resolver.get_country_from_flag("😀") is None


async def test_empty_string(resolver: CountryResolver) -> None:
    assert await resolver.get_country_from_flag("") is None


async def test_non_emoji_string(resolver: CountryResolver) -> None:
    assert await resolver.get_country_from_flag("USA") is None


def test_is_flag_emoji(resolver: CountryResolver) -> None:
    assert resolver._is_flag_emoji("🇺🇸")
    assert resolver._is_flag_emoji("🇪🇬")
    assert not resolver._is_flag_emoji("😀")
    assert not resolver._is_flag_emoji("")
    assert not resolver._is_flag_emoji("🇺🇸🇬🇧")


async def test_gemini_resolution(ai_client: Mock, resolver: CountryResolver) -> None:
    ai_client.generate_content.return_value = "Egypt"

    result = await resolver.get_country_from_flag("🇪🇬")
    assert result == "Egypt"
    assert resolver.flag_to_country["🇪🇬"] == "Egypt"  # Check if cached
    ai_client.generate_content.assert_called_once()
