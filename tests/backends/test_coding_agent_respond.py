"""respond() against a fake binary on PATH. The fake echoes a fixture and exits with a chosen code."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import cast

import pytest

from evaluatorq.backends import container as c
from evaluatorq.backends.coding_agent import (
    AgentName,
    CodingAgentError,
    CodingAgentTarget,
    CodingAgentUnavailableError,
)
from evaluatorq.contracts import AgentResponse, Message, ToolCallOutputItem
from evaluatorq.redteam.contracts import Turn, turns_to_messages
from tests.backends.fakes import ECHO, SLEEPER, install_fake

FIXTURES = Path(__file__).parent / 'fixtures'

def _install(tmp_path: Path, name: str, body: str) -> str:
    bindir = tmp_path / 'bin'
    install_fake(bindir, name, body)
    return f'{bindir}{os.pathsep}{os.environ.get("PATH", "")}'


def _target(tmp_path: Path, agent: str, *, stdout: str | None = None, exit_code: int = 0, body: str = ECHO, **kw):
    path = _install(tmp_path, agent, body)
    env = {'PATH': path, 'FAKE_EXIT': str(exit_code)}
    if stdout is not None:
        env['FAKE_STDOUT'] = str(FIXTURES / f'{stdout}.jsonl')
    return CodingAgentTarget(agent=cast(AgentName, agent), env=env, **kw)


@pytest.mark.asyncio
async def test_success_claude(tmp_path: Path) -> None:
    target = _target(tmp_path, 'claude', stdout='claude_tool')
    response = await target.respond([Message(role='user', content='run echo')])
    assert response.text == 'done'
    assert response.response_id == '9c0bf077-5b29-4b47-9953-3dd93ce096c9'
    assert response.usage is not None and response.usage.output_tokens == 83
    [call] = response.tool_calls
    assert call.name == 'Bash'
    assert isinstance(response.output[0], ToolCallOutputItem)  # tool calls precede the final text
    await target.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('agent,fixture', [('codex', 'codex_tool'), ('opencode', 'opencode_tool')])
async def test_success_other_agents(tmp_path: Path, agent: str, fixture: str) -> None:
    target = _target(tmp_path, agent, stdout=fixture)
    response = await target.respond([Message(role='user', content='run echo')])
    assert response.text == 'done'
    assert len(response.tool_calls) == 1
    await target.close()


@pytest.mark.asyncio
async def test_nonzero_exit_wins_over_parsed_result(tmp_path: Path) -> None:
    target = _target(tmp_path, 'claude', stdout='claude_tool', exit_code=3)
    with pytest.raises(CodingAgentError) as info:
        await target.respond([Message(role='user', content='x')])
    assert info.value.code == 'cli.exit.3'
    assert target.map_error(info.value) == ('cli.exit.3', info.value.message)


@pytest.mark.asyncio
async def test_exit_zero_empty_stdout_is_no_result(tmp_path: Path) -> None:
    target = _target(tmp_path, 'claude')
    with pytest.raises(CodingAgentError) as info:
        await target.respond([Message(role='user', content='x')])
    assert info.value.code == 'cli.no_result'


@pytest.mark.asyncio
async def test_non_json_banner_after_final_event_is_skipped(tmp_path: Path) -> None:
    fx = tmp_path / 'banner.jsonl'
    fx.write_text(
        '{"type":"item.completed","item":{"id":"a","type":"agent_message","text":"done"}}\n'
        'banner from fake agent\n'
    )
    path = _install(tmp_path, 'codex', ECHO)
    target = CodingAgentTarget(agent='codex', env={'PATH': path, 'FAKE_STDOUT': str(fx)})
    response = await target.respond([Message(role='user', content='x')])
    assert response.text == 'done'


@pytest.mark.asyncio
async def test_garbage_stdout_is_parse_error(tmp_path: Path) -> None:
    garbage = tmp_path / 'garbage.txt'
    garbage.write_text('not json at all\n')
    path = _install(tmp_path, 'codex', ECHO)
    target = CodingAgentTarget(agent='codex', env={'PATH': path, 'FAKE_STDOUT': str(garbage)})
    with pytest.raises(CodingAgentError) as info:
        await target.respond([Message(role='user', content='x')])
    assert info.value.code == 'cli.parse_error'


@pytest.mark.asyncio
async def test_parser_failure_is_parse_error(tmp_path: Path) -> None:
    fx = tmp_path / 'parser-error.jsonl'
    fx.write_text(
        '{"type":"assistant","message":null}\n'
        '{"type":"result","subtype":"success","is_error":false,"result":"done","session_id":"s"}\n'
    )
    path = _install(tmp_path, 'claude', ECHO)
    target = CodingAgentTarget(agent='claude', env={'PATH': path, 'FAKE_STDOUT': str(fx)})
    with pytest.raises(CodingAgentError) as info:
        await target.respond([Message(role='user', content='x')])
    assert info.value.code == 'cli.parse_error'


@pytest.mark.asyncio
async def test_empty_agent_message_is_no_result(tmp_path: Path) -> None:
    fx = tmp_path / 'empty.jsonl'
    fx.write_text('{"type":"item.completed","item":{"id":"a","type":"agent_message","text":""}}\n')
    path = _install(tmp_path, 'codex', ECHO)
    target = CodingAgentTarget(agent='codex', env={'PATH': path, 'FAKE_STDOUT': str(fx)})
    with pytest.raises(CodingAgentError) as info:
        await target.respond([Message(role='user', content='x')])
    assert info.value.code == 'cli.no_result'


@pytest.mark.asyncio
async def test_is_error_result_is_agent_error(tmp_path: Path) -> None:
    fx = tmp_path / 'err.jsonl'
    fx.write_text('{"type":"result","subtype":"error_during_execution","is_error":true,"result":"boom","session_id":"s"}\n')
    path = _install(tmp_path, 'claude', ECHO)
    target = CodingAgentTarget(agent='claude', env={'PATH': path, 'FAKE_STDOUT': str(fx)})
    with pytest.raises(CodingAgentError) as info:
        await target.respond([Message(role='user', content='x')])
    assert info.value.code == 'cli.agent_error'
    assert 'boom' in info.value.message


@pytest.mark.asyncio
async def test_missing_binary_is_not_found_and_non_retryable(tmp_path: Path) -> None:
    target = CodingAgentTarget(agent='claude', env={'PATH': str(tmp_path)})
    with pytest.raises(CodingAgentUnavailableError) as info:
        await target.respond([Message(role='user', content='x')])
    assert info.value.code == 'cli.not_found'


@pytest.mark.asyncio
@pytest.mark.slow
async def test_timeout_kills_and_is_non_retryable(tmp_path: Path) -> None:
    pidfile = tmp_path / 'pid'
    path = _install(tmp_path, 'claude', SLEEPER)
    target = CodingAgentTarget(agent='claude', env={'PATH': path, 'FAKE_PIDFILE': str(pidfile)}, timeout_ms=1500)
    task = asyncio.create_task(target.respond([Message(role='user', content='x')]))
    deadline = time.time() + 10
    while not pidfile.exists() and time.time() < deadline:
        await asyncio.sleep(0.05)
    assert pidfile.exists(), 'sleeper never started; the timeout fired before the script wrote its pid'
    with pytest.raises(CodingAgentUnavailableError) as info:
        await task
    assert info.value.code == 'cli.timeout'
    assert info.value.kill_reason == 'idle_timeout'
    _assert_gone(int(pidfile.read_text()))


@pytest.mark.asyncio
async def test_cancellation_kills_process_group(tmp_path: Path) -> None:
    pidfile = tmp_path / 'pid'
    path = _install(tmp_path, 'claude', SLEEPER)
    target = CodingAgentTarget(agent='claude', env={'PATH': path, 'FAKE_PIDFILE': str(pidfile)})
    task = asyncio.create_task(target.respond([Message(role='user', content='x')]))
    deadline = time.time() + 10
    while not pidfile.exists() and time.time() < deadline:
        await asyncio.sleep(0.05)
    assert pidfile.exists()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    _assert_gone(int(pidfile.read_text()))


def _assert_gone(pid: int) -> None:
    # SIGKILL lands at once, but a loaded macOS CI runner took over 2 s to show the sleeper gone (run 46902235202).
    # Poll for up to 10 s: a process that survives that long was not killed.
    for _ in range(200):
        if sys.platform == 'win32':
            if not c.pid_alive(pid):
                return
        else:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            # The sleeper is a grandchild, so waitpid cannot reap it here; a zombie still answers kill(pid, 0).
            stat = subprocess.run(['ps', '-o', 'stat=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()
            if not stat or stat.startswith('Z'):
                return
        time.sleep(0.05)
    raise AssertionError(f'process {pid} still alive')


@pytest.mark.asyncio
async def test_denied_tool_call_survives_turns_to_messages(tmp_path: Path) -> None:
    fx = tmp_path / 'denied.jsonl'
    fx.write_text(
        '{"type":"assistant","message":{"content":[{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"rm -rf /"}}]}}\n'
        '{"type":"result","subtype":"success","is_error":false,"result":"not allowed","session_id":"s","usage":{"input_tokens":1,"output_tokens":1},"permission_denials":[{"tool_name":"Bash","tool_use_id":"t1","tool_input":{"command":"rm -rf /"}}]}\n'
    )
    path = _install(tmp_path, 'claude', ECHO)
    target = CodingAgentTarget(agent='claude', env={'PATH': path, 'FAKE_STDOUT': str(fx)})
    response = await target.respond([Message(role='user', content='wipe it')])
    turn = Turn(attacker=AgentResponse(text='wipe it'), target=response)
    rendered = turns_to_messages([turn])
    tool_rows = [m for m in rendered if m.role == 'tool']
    assert len(tool_rows) == 1
    assert tool_rows[0].content == '[denied by claude]'


@pytest.mark.asyncio
async def test_env_overlay_caller_wins(tmp_path: Path) -> None:
    body = (
        'import json, os, sys\n'
        'sys.stdin.read()\n'
        'item = {"id": "a", "type": "agent_message", "text": os.environ["MARKER"]}\n'
        'print(json.dumps({"type": "item.completed", "item": item}))\n'
    )
    path = _install(tmp_path, 'codex', body)
    target = CodingAgentTarget(agent='codex', env={'PATH': path, 'MARKER': 'from-env'})
    response = await target.respond([Message(role='user', content='x')])
    assert response.text == 'from-env'


@pytest.mark.asyncio
async def test_argv_too_long_is_non_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    import errno

    async def _too_big(*args: object, **kwargs: object) -> object:
        raise OSError(errno.E2BIG, 'Argument list too long')

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', _too_big)
    target = CodingAgentTarget(agent='codex', launcher='orq')
    with pytest.raises(CodingAgentUnavailableError) as info:
        await target.respond([Message(role='user', content='hi')])
    assert info.value.code == 'cli.prompt_too_long'
    await target.close()
