import os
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
from null_telemetry import NullTelemetry

REPO_ROOT = Path(__file__).resolve().parents[2]
INTEGRATION_DIR = Path(__file__).resolve().parent / "integration"

TEST_TEMPERATURE = 0.1


@cache
def test_env() -> Mapping[str, str]:
    """Process environment layered over `.env`, without mutating os.environ."""
    file_values = {k: v for k, v in dotenv_values(REPO_ROOT / ".env").items() if v is not None}
    return {**file_values, **os.environ}


@dataclass(frozen=True)
class Gate:
    mark: pytest.MarkDecorator
    option: str


PAID = Gate(pytest.mark.paid, "--run-paid")
HEAVY = Gate(pytest.mark.heavy, "--run-heavy")
SLOW = Gate(pytest.mark.slow, "--run-gemma")
GATES: tuple[Gate, ...] = (PAID, HEAVY, SLOW)


@dataclass(frozen=True)
class Provider:
    mark: pytest.MarkDecorator
    gate: Gate | None = None
    required_env: tuple[str, ...] = ()
    required_binary: str | None = None

    @property
    def name(self) -> str:
        return self.mark.name

    def unavailable_reason(self) -> str | None:
        env = test_env()
        missing = [name for name in self.required_env if not env.get(name)]
        if missing:
            return f"{self.name}: {', '.join(missing)} not set"
        if self.required_binary and shutil.which(self.required_binary) is None:
            return f"{self.name}: `{self.required_binary}` not found on PATH"
        return None


GEMMA = Provider(pytest.mark.gemma, SLOW, required_env=("GEMMA_API_KEY", "GEMMA_MODEL"))
GEMINI = Provider(pytest.mark.gemini, PAID, required_env=("GEMINI_API_KEY",))
CLAUDE = Provider(pytest.mark.claude, required_binary="claude")
CODEX = Provider(pytest.mark.codex, required_binary="codex")
GROK = Provider(pytest.mark.grok, PAID, required_env=("GROK_API_KEY", "GROK_MODEL"))
DEEPSEEK = Provider(pytest.mark.deepseek, PAID, required_env=("DEEPSEEK_API_KEY",))
JEV = Provider(pytest.mark.jev, PAID, required_env=("JEV_API_KEY",))


@dataclass(frozen=True)
class ClientProfile:
    """A concrete client configuration. Settings mirror container.py, at a low temperature."""

    id: str
    provider: Provider
    build: Callable[[Mapping[str, str], NullTelemetry], Any]
    heavy: bool = False

    @property
    def fixture(self) -> str:
        return f"{self.id.replace('-', '_')}_client"

    @property
    def gates(self) -> list[Gate]:
        gates = [self.provider.gate] if self.provider.gate else []
        if self.heavy:
            gates.append(HEAVY)
        return gates


PROFILES: dict[str, ClientProfile] = {
    p.id: p
    for p in [
        ClientProfile(
            "gemma",
            GEMMA,
            lambda env, t: GemmaClient(
                api_key=env["GEMMA_API_KEY"],
                model_name=env["GEMMA_MODEL"],
                telemetry=t,
                temperature=TEST_TEMPERATURE,
            ),
        ),
        ClientProfile(
            "gemini",
            GEMINI,
            lambda env, t: GeminiClient(
                api_key=env["GEMINI_API_KEY"],
                model_name=env.get("GEMINI_FLASH_MODEL", "gemini-flash-latest"),
                telemetry=t,
                temperature=TEST_TEMPERATURE,
                thinking_level="low",
            ),
        ),
        ClientProfile(
            "claude",
            CLAUDE,
            lambda env, t: ClaudeClient(telemetry=t, model_name="claude-opus-5-5", timeout_seconds=300),
            heavy=True,
        ),
        ClientProfile(
            "claude-haiku",
            CLAUDE,
            lambda env, t: ClaudeClient(
                telemetry=t, model_name="claude-haiku-5-5", enable_web_search=False, timeout_seconds=60
            ),
        ),
        ClientProfile(
            "codex",
            CODEX,
            lambda env, t: CodexClient(telemetry=t, model_name="gpt-6-astra", model_reasoning_effort="low"),
            heavy=True,
        ),
        ClientProfile(
            "codex-luna",
            CODEX,
            lambda env, t: CodexClient(
                telemetry=t, model_name="gpt-6-luna", model_reasoning_effort="high", enable_web_search=False
            ),
        ),
        ClientProfile(
            "grok",
            GROK,
            lambda env, t: GrokClient(
                api_key=env["GROK_API_KEY"],
                model_name=env["GROK_MODEL"],
                telemetry=t,
                temperature=TEST_TEMPERATURE,
                reasoning_effort="low",
            ),
        ),
        ClientProfile(
            "deepseek",
            DEEPSEEK,
            lambda env, t: DeepSeekClient(
                api_key=env["DEEPSEEK_API_KEY"],
                model_name=env.get("DEEPSEEK_MODEL", "deepseek-flash"),
                telemetry=t,
                base_url=env.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
                temperature=TEST_TEMPERATURE,
                reasoning_effort="low",
            ),
        ),
        ClientProfile(
            "jev",
            JEV,
            lambda env, t: JevClient(
                api_key=env["JEV_API_KEY"],
                telemetry=t,
                model=env.get("JEV_MODEL", "jev-latest"),
                timeout_seconds=15.0,
            ),
        ),
    ]
}

PROFILES_BY_FIXTURE: dict[str, ClientProfile] = {p.fixture: p for p in PROFILES.values()}

PROVIDER_MARKS: frozenset[str] = frozenset(p.provider.name for p in PROFILES.values())


def _gate_marks(profile: ClientProfile) -> list[pytest.MarkDecorator]:
    return [pytest.mark.integration, *(gate.mark for gate in profile.gates)]


def _profile_marks(profile: ClientProfile) -> list[pytest.MarkDecorator]:
    return [profile.provider.mark, *_gate_marks(profile)]


def _check_profile_ids(profile_ids: tuple[str, ...]) -> None:
    if not profile_ids:
        raise ValueError("at least one profile id is required")
    unknown = [pid for pid in profile_ids if pid not in PROFILES]
    if unknown:
        raise ValueError(f"Unknown client profiles {unknown}; known: {sorted(PROFILES)}")


def provider_params(*profile_ids: str) -> list[ParameterSet]:
    """Parametrize an indirect `ai_client` fixture over the named client profiles.

    @pytest.mark.parametrize("ai_client", provider_params("gemma", "claude"), indirect=True)
    """
    _check_profile_ids(profile_ids)
    return [pytest.param(pid, id=pid, marks=_profile_marks(PROFILES[pid])) for pid in profile_ids]


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-paid", action="store_true", default=False, help="run tests against metered providers")
    parser.addoption(
        "--run-heavy", action="store_true", default=False, help="run tests against heavy models (Opus, gpt-6-astra)"
    )
    parser.addoption("--run-gemma", action="store_true", default=False, help="run tests against Gemma (slow, flaky)")


def _closed_gate(config: pytest.Config, mark_names: set[str]) -> str | None:
    for gate in GATES:
        if gate.mark.name in mark_names and not config.getoption(gate.option):
            return f"{gate.mark.name} tests are opt-in; pass {gate.option} to run"
    return None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        unreliable = item.get_closest_marker("unreliable")
        if unreliable is not None:
            reason = unreliable.kwargs.get("reason", "judgment call that models legitimately disagree on")
            item.add_marker(pytest.mark.xfail(reason=f"unreliable: {reason}", strict=False, raises=AssertionError))
        # When params already name the provider under test, fixture clients are supporting roles:
        # they gate the test but must not make `-m <provider>` select it.
        has_subject = any(mark.name in PROVIDER_MARKS for mark in item.iter_markers())
        for name in getattr(item, "fixturenames", ()):
            profile = PROFILES_BY_FIXTURE.get(name)
            if profile is not None:
                for mark in _gate_marks(profile) if has_subject else _profile_marks(profile):
                    item.add_marker(mark)
        if INTEGRATION_DIR in Path(str(item.path)).parents:
            item.add_marker(pytest.mark.integration)
        reason = _closed_gate(config, {mark.name for mark in item.iter_markers()})
        if reason:
            item.add_marker(pytest.mark.skip(reason=reason))


def build_client(profile_id: str, telemetry: NullTelemetry, config: pytest.Config) -> Any:
    profile = PROFILES[profile_id]
    reason = _closed_gate(config, {gate.mark.name for gate in profile.gates})
    if reason:
        pytest.skip(reason)
    reason = profile.provider.unavailable_reason()
    if reason:
        pytest.skip(reason)
    return profile.build(test_env(), telemetry)


@pytest.fixture
def telemetry() -> NullTelemetry:
    return NullTelemetry()


@pytest.fixture
def mock_sleep() -> Iterator[AsyncMock]:
    with patch("asyncio.sleep", new_callable=AsyncMock) as sleep:
        yield sleep


@pytest.fixture
def ai_client(request: pytest.FixtureRequest, telemetry: NullTelemetry) -> AIClient:
    if not hasattr(request, "param"):
        raise pytest.UsageError("ai_client must be parametrized indirectly via provider_params(...)")
    return build_client(request.param, telemetry, request.config)


def client_for(request: pytest.FixtureRequest, profile_id: str) -> Any:
    return build_client(profile_id, request.getfixturevalue("telemetry"), request.config)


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
    return client_for(request, "claude-haiku")


@pytest.fixture
def codex_client(request: pytest.FixtureRequest) -> CodexClient:
    return client_for(request, "codex")


@pytest.fixture
def codex_luna_client(request: pytest.FixtureRequest) -> CodexClient:
    return client_for(request, "codex-luna")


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
