import os
import re
import shutil
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from _pytest.mark.structures import ParameterSet
from dotenv import dotenv_values

from ai_client import AIClient
from claude_client import ClaudeClient
from codex_client import CodexClient
from deepseek_client import DeepSeekClient
from gemini_client import GeminiClient
from gemma_client import GemmaClient
from grok_client import GrokClient
from jev_client import JevClient
from null_redis_cache import NullRedisCache
from null_telemetry import NullTelemetry

REPO_ROOT = Path(__file__).resolve().parents[2]

TEST_TEMPERATURE = 0.1


@cache
def test_env() -> Mapping[str, str]:
    """Process environment layered over `.env`, without mutating os.environ."""
    file_values = {k: v for k, v in dotenv_values(REPO_ROOT / ".env").items() if v is not None}
    return {**file_values, **os.environ}


@dataclass(frozen=True)
class ClientProfile:
    """A concrete client configuration. Settings mirror container.py, at a low temperature."""

    mark: pytest.MarkDecorator
    description: str
    build: Callable[[Mapping[str, str], NullTelemetry], Any]
    required_env: tuple[str, ...] = ()
    required_binary: str | None = None

    @property
    def id(self) -> str:
        return self.mark.name

    @property
    def fixture(self) -> str:
        return f"{self.id}_client"

    def unavailable_reason(self) -> str | None:
        env = test_env()
        missing = [name for name in self.required_env if not env.get(name)]
        if missing:
            return f"{self.id}: {', '.join(missing)} not set"
        if self.required_binary and shutil.which(self.required_binary) is None:
            return f"{self.id}: `{self.required_binary}` not found on PATH"
        return None


PROFILES: dict[str, ClientProfile] = {
    p.id: p
    for p in [
        ClientProfile(
            pytest.mark.gemma,
            "uses the Gemma API",
            lambda env, t: GemmaClient(
                api_key=env["GEMMA_API_KEY"],
                model_name=env["GEMMA_MODEL"],
                telemetry=t,
                temperature=TEST_TEMPERATURE,
            ),
            required_env=("GEMMA_API_KEY", "GEMMA_MODEL"),
        ),
        ClientProfile(
            pytest.mark.gemini,
            "uses the Gemini Flash API",
            lambda env, t: GeminiClient(
                api_key=env["GEMINI_API_KEY"],
                model_name=env.get("GEMINI_FLASH_MODEL", "gemini-flash-latest"),
                telemetry=t,
                temperature=TEST_TEMPERATURE,
                thinking_level="low",
            ),
            required_env=("GEMINI_API_KEY",),
        ),
        ClientProfile(
            pytest.mark.claude,
            "Claude Opus via the Claude Code CLI",
            lambda env, t: ClaudeClient(telemetry=t, model_name="claude-opus-5-5", timeout_seconds=300),
            required_binary="claude",
        ),
        ClientProfile(
            pytest.mark.claude_haiku,
            "Claude Haiku via the Claude Code CLI",
            lambda env, t: ClaudeClient(
                telemetry=t, model_name="claude-haiku-5-5", enable_web_search=False, timeout_seconds=60
            ),
            required_binary="claude",
        ),
        ClientProfile(
            pytest.mark.codex,
            "gpt-6-astra via the Codex CLI",
            lambda env, t: CodexClient(telemetry=t, model_name="gpt-6-astra", model_reasoning_effort="low"),
            required_binary="codex",
        ),
        ClientProfile(
            pytest.mark.codex_luna,
            "gpt-6-luna via the Codex CLI",
            lambda env, t: CodexClient(
                telemetry=t, model_name="gpt-6-luna", model_reasoning_effort="high", enable_web_search=False
            ),
            required_binary="codex",
        ),
        ClientProfile(
            pytest.mark.grok,
            "uses the xAI Grok API",
            lambda env, t: GrokClient(
                api_key=env["GROK_API_KEY"],
                model_name=env["GROK_MODEL"],
                telemetry=t,
                temperature=TEST_TEMPERATURE,
                reasoning_effort="low",
            ),
            required_env=("GROK_API_KEY", "GROK_MODEL"),
        ),
        ClientProfile(
            pytest.mark.deepseek,
            "uses the DeepSeek API",
            lambda env, t: DeepSeekClient(
                api_key=env["DEEPSEEK_API_KEY"],
                model_name=env.get("DEEPSEEK_MODEL", "deepseek-flash"),
                telemetry=t,
                base_url=env.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
                temperature=TEST_TEMPERATURE,
                reasoning_effort="low",
            ),
            required_env=("DEEPSEEK_API_KEY",),
        ),
        ClientProfile(
            pytest.mark.jev,
            "uses the TypeSafe Jev API",
            lambda env, t: JevClient(
                api_key=env["JEV_API_KEY"],
                telemetry=t,
                model=env.get("JEV_MODEL", "jev-latest"),
                timeout_seconds=15.0,
            ),
            required_env=("JEV_API_KEY",),
        ),
    ]
}

PROFILES_BY_FIXTURE: dict[str, ClientProfile] = {p.fixture: p for p in PROFILES.values()}


def _check_profile_ids(profile_ids: tuple[str, ...]) -> None:
    if not profile_ids:
        raise ValueError("at least one profile id is required")
    unknown = [pid for pid in profile_ids if pid not in PROFILES]
    if unknown:
        raise ValueError(f"Unknown client profiles {unknown}; known: {sorted(PROFILES)}")


def client_params(*profile_ids: str) -> list[ParameterSet]:
    """Parametrize an indirect `ai_client` fixture over the named client profiles.

    @pytest.mark.parametrize("ai_client", client_params("gemma", "claude"), indirect=True)
    """
    _check_profile_ids(profile_ids)
    return [pytest.param(pid, id=pid, marks=PROFILES[pid].mark) for pid in profile_ids]


def pytest_configure(config: pytest.Config) -> None:
    for profile in PROFILES.values():
        config.addinivalue_line("markers", f"{profile.id}: {profile.description}")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    named = set(re.findall(r"\w+", config.getoption("markexpr")))
    for item in items:
        unreliable = item.get_closest_marker("unreliable")
        if unreliable is not None:
            reason = unreliable.kwargs.get("reason", "judgment call that models legitimately disagree on")
            item.add_marker(pytest.mark.xfail(reason=f"unreliable: {reason}", strict=False, raises=AssertionError))
        # Params name the client under test; client fixtures are then only helpers and need no mark.
        if not any(mark.name in PROFILES for mark in item.iter_markers()):
            for name in getattr(item, "fixturenames", ()):
                if name in PROFILES_BY_FIXTURE:
                    item.add_marker(PROFILES_BY_FIXTURE[name].mark)
        clients = {mark.name for mark in item.iter_markers() if mark.name in PROFILES}
        if not clients <= named:
            item.add_marker(
                pytest.mark.skip(reason=f"AI clients are opt-in; run with -m {' or '.join(sorted(clients))}")
            )


def client_for(request: pytest.FixtureRequest, profile_id: str) -> Any:
    profile = PROFILES[profile_id]
    reason = profile.unavailable_reason()
    if reason:
        pytest.skip(reason)
    return profile.build(test_env(), request.getfixturevalue("telemetry"))


@pytest.fixture
def telemetry() -> NullTelemetry:
    return NullTelemetry()


@pytest.fixture
def redis_cache() -> NullRedisCache:
    return NullRedisCache()


@pytest.fixture
def mock_sleep() -> Iterator[AsyncMock]:
    with patch("asyncio.sleep", new_callable=AsyncMock) as sleep:
        yield sleep


@pytest.fixture
def ai_client(request: pytest.FixtureRequest) -> AIClient:
    if not hasattr(request, "param"):
        raise pytest.UsageError("ai_client must be parametrized indirectly via client_params(...)")
    return client_for(request, request.param)


@pytest.fixture
def gemma_client(request: pytest.FixtureRequest) -> GemmaClient:
    return client_for(request, "gemma")


@pytest.fixture
def gemini_client(request: pytest.FixtureRequest) -> GeminiClient:
    return client_for(request, "gemini")


@pytest.fixture
def claude_client(request: pytest.FixtureRequest) -> ClaudeClient:
    return client_for(request, "claude")


@pytest.fixture
def claude_haiku_client(request: pytest.FixtureRequest) -> ClaudeClient:
    return client_for(request, "claude_haiku")


@pytest.fixture
def codex_client(request: pytest.FixtureRequest) -> CodexClient:
    return client_for(request, "codex")


@pytest.fixture
def codex_luna_client(request: pytest.FixtureRequest) -> CodexClient:
    return client_for(request, "codex_luna")


@pytest.fixture
def grok_client(request: pytest.FixtureRequest) -> GrokClient:
    return client_for(request, "grok")


@pytest.fixture
def deepseek_client(request: pytest.FixtureRequest) -> DeepSeekClient:
    return client_for(request, "deepseek")


@pytest.fixture
async def jev_client(request: pytest.FixtureRequest) -> AsyncIterator[JevClient]:
    client = client_for(request, "jev")
    yield client
    await client.aclose()
