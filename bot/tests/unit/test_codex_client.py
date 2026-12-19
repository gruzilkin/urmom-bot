from unittest.mock import AsyncMock, Mock, patch

import tomllib

from codex_client import _MAX_CLI_ARG_BYTES, CodexClient, _developer_instructions_arg
from null_telemetry import NullTelemetry


def test_value_round_trips_through_toml() -> None:
    prompt = 'Line "one"\nLine two with \\backslash, tab\t, emoji 🐻 and Кириллица'
    arg = _developer_instructions_arg(prompt)
    assert arg is not None
    assert tomllib.loads(arg)["developer_instructions"] == prompt


def test_oversized_prompt_returns_none() -> None:
    assert _developer_instructions_arg("x" * _MAX_CLI_ARG_BYTES) is None


async def _run(prompt: str, telemetry: NullTelemetry) -> tuple[list[str], str]:
    """Run generate_content against a fake CLI; return the command args and the stdin text."""
    process = Mock(returncode=0)
    process.communicate = AsyncMock(return_value=(b"ok", b""))
    with patch("codex_client.asyncio.create_subprocess_exec", AsyncMock(return_value=process)) as exec_mock:
        client = CodexClient(telemetry, enable_web_search=False)
        await client.generate_content(message="<request>hi</request>", prompt=prompt)
    return list(exec_mock.await_args.args), process.communicate.await_args.kwargs["input"].decode("utf-8")


async def test_prompt_passed_as_developer_instructions(telemetry: NullTelemetry) -> None:
    args, stdin = await _run("Be brief.", telemetry)
    assert 'developer_instructions="Be brief."' in args
    assert stdin == "<request>hi</request>"


async def test_oversized_prompt_inlined_as_xml(telemetry: NullTelemetry) -> None:
    prompt = "x" * _MAX_CLI_ARG_BYTES
    args, stdin = await _run(prompt, telemetry)
    assert not any(arg.startswith("developer_instructions=") for arg in args)
    assert stdin == f"<system>{prompt}</system>\n<user_message><request>hi</request></user_message>"
