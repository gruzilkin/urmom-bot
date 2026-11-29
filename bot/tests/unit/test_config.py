import os
from unittest.mock import patch

import pytest

from config import AppConfig


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(AppConfig.model_config, "env_file", None)
    for field_name in AppConfig.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)


def test_config_validation_success() -> None:
    config = AppConfig(
        postgres_host="localhost",
        postgres_port=5432,
        postgres_user="test",
        postgres_password="test",
        postgres_db="test",
        gemini_api_key="test-key",
        gemma_api_key="test-gemma-key",
        gemma_model="gemma-3-27b-it",
        grok_api_key="test-grok-key",
        grok_model="grok-beta",
        deepseek_api_key="test-deepseek-key",
        discord_token="test-token",
        sample_jokes_count=5,
        sample_jokes_coef=1.0,
        tinyurl_api_token="test-tinyurl-token",
    )

    assert config.postgres_host == "localhost"
    assert config.postgres_port == 5432
    assert config.gemini_flash_model == "gemini-flash-latest"
    assert config.deepseek_model == "deepseek-flash"
    assert config.deepseek_base_url == "https://api.deepseek.com"


def test_port_validation() -> None:
    with pytest.raises(ValueError, match="POSTGRES_PORT must be between"):
        AppConfig(
            postgres_host="localhost",
            postgres_port=99999,  # Invalid port
            postgres_user="test",
            postgres_password="test",
            postgres_db="test",
            gemini_api_key="test-key",
            gemini_flash_model="gemini-1.5-flash",
            gemma_api_key="test-gemma-key",
            gemma_model="gemma-3-27b-it",
            grok_api_key="test-grok-key",
            grok_model="grok-beta",
            deepseek_api_key="test-deepseek-key",
            discord_token="test-token",
            sample_jokes_count=5,
            sample_jokes_coef=1.0,
            tinyurl_api_token="test-tinyurl-token",
        )


def test_temperature_validation() -> None:
    with pytest.raises(ValueError, match="Temperature must be between"):
        AppConfig(
            postgres_host="localhost",
            postgres_port=5432,
            postgres_user="test",
            postgres_password="test",
            postgres_db="test",
            gemini_api_key="test-key",
            gemini_flash_model="gemini-1.5-flash",
            gemma_api_key="test-gemma-key",
            gemma_model="gemma-3-27b-it",
            gemini_temperature=3.0,  # Invalid temperature
            grok_api_key="test-grok-key",
            grok_model="grok-beta",
            deepseek_api_key="test-deepseek-key",
            discord_token="test-token",
            sample_jokes_count=5,
            sample_jokes_coef=1.0,
            tinyurl_api_token="test-tinyurl-token",
        )


def test_from_env_method() -> None:
    with patch.dict(
        os.environ,
        {
            "POSTGRES_HOST": "test-host",
            "POSTGRES_PORT": "5433",
            "POSTGRES_USER": "test-user",
            "POSTGRES_PASSWORD": "test-pass",
            "POSTGRES_DB": "test-db",
            "GEMINI_API_KEY": "test-gemini-key",
            "GEMINI_FLASH_MODEL": "test-flash-model",
            "GEMMA_API_KEY": "test-gemma-key",
            "GEMMA_MODEL": "gemma-3-27b-it",
            "GROK_API_KEY": "test-grok-key",
            "GROK_MODEL": "test-grok-model",
            "DEEPSEEK_API_KEY": "test-deepseek-key",
            "DEEPSEEK_MODEL": "test-deepseek-model",
            "DISCORD_TOKEN": "test-discord-token",
            "SAMPLE_JOKES_COUNT": "10",
            "SAMPLE_JOKES_COEF": "2.5",
            "GEMINI_TEMPERATURE": "0.8",
            "GROK_TEMPERATURE": "0.9",
            "DEEPSEEK_TEMPERATURE": "0.6",
            "TINYURL_API_TOKEN": "test-tinyurl-token",
        },
    ):
        config = AppConfig()

        assert config.postgres_host == "test-host"
        assert config.postgres_port == 5433
        assert config.postgres_user == "test-user"
        assert config.postgres_password == "test-pass"
        assert config.postgres_db == "test-db"
        assert config.gemini_api_key == "test-gemini-key"
        assert config.gemini_flash_model == "test-flash-model"
        assert config.gemma_api_key == "test-gemma-key"
        assert config.gemma_model == "gemma-3-27b-it"
        assert config.grok_api_key == "test-grok-key"
        assert config.grok_model == "test-grok-model"
        assert config.deepseek_api_key == "test-deepseek-key"
        assert config.deepseek_model == "test-deepseek-model"
        assert config.discord_token == "test-discord-token"
        assert config.sample_jokes_count == 10
        assert config.sample_jokes_coef == 2.5
        assert config.gemini_temperature == 0.8
        assert config.grok_temperature == 0.9
        assert config.deepseek_temperature == 0.6
