"""RES-808 acceptance: one OrqResponsesTarget works as both a sim target_agent
and a redteam AgentTarget without state corruption.

Runs in the default unit suite. The mock-based test checks the call arguments;
the recorded-traffic test replays a real HTTP exchange with the Orq router
through ``call_target_with_retry``, the entry point both surfaces use, so the
real SDK client, request serialisation and response parsing are covered too.
Both verify the stateless contract: the sim path and the redteam path do not
leak each other's payloads, and neither threads previous_response_id.

After RES-877 Task 9: the send_prompt shim is gone; both paths use respond().
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from evaluatorq.common.target_call import call_target_with_retry
from evaluatorq.contracts import AgentResponse, LLMCallConfig, Message
from evaluatorq.openresponses.target import OrqResponsesTarget


def _make_response(text: str) -> MagicMock:
    part = MagicMock()
    part.type = "output_text"
    part.text = text
    msg_item = MagicMock()
    msg_item.type = "message"
    msg_item.content = [part]
    usage = MagicMock()
    usage.input_tokens = 5
    usage.output_tokens = 3
    telemetry = MagicMock()
    telemetry.trace_id = None
    response = MagicMock()
    response.id = "resp"
    response.usage = usage
    response.output = [msg_item]
    response.telemetry = telemetry
    return response


@pytest.mark.asyncio
async def test_one_instance_used_for_sim_then_redteam_path():
    client = MagicMock()
    client.responses = MagicMock()
    client.responses.create = AsyncMock(
        side_effect=[_make_response("sim-r1"), _make_response("redteam-r1")]
    )
    target = OrqResponsesTarget(LLMCallConfig(model="gpt-4o"), client=client)

    # Sim path: caller hands the runner an AgentTarget; runner calls respond().
    sim_result = await target.respond([Message(role="user", content="sim-q")])
    # Redteam path: orchestrator also calls respond() — shim removed in RES-877 Task 9.
    redteam_result = await target.respond([Message(role="user", content="redteam-q")])

    assert isinstance(sim_result, AgentResponse)
    assert isinstance(redteam_result, AgentResponse)
    assert sim_result.text == "sim-r1"
    assert redteam_result.text == "redteam-r1"

    call_args = client.responses.create.await_args_list
    # No state leakage: each call's input is exactly what was passed.
    assert call_args[0].kwargs["input"] == [{"role": "user", "content": "sim-q"}]
    assert call_args[1].kwargs["input"] == [{"role": "user", "content": "redteam-q"}]
    # Stateless contract: no previous_response_id threading anywhere.
    assert "previous_response_id" not in call_args[0].kwargs
    assert "previous_response_id" not in call_args[1].kwargs


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_one_instance_serves_sim_then_redteam_over_recorded_http(vcr):
    target = OrqResponsesTarget(LLMCallConfig(model="openai/gpt-4o-mini"), instructions="Reply with one word.")
    async with target:
        sim_result = await call_target_with_retry(
            target,
            [Message(role="user", content="Say the word apple.")],
            target_agent_timeout_ms=60_000,
            max_target_retries=0,
        )
        redteam_result = await call_target_with_retry(
            target,
            [Message(role="user", content="Say the word pear.")],
            target_agent_timeout_ms=60_000,
            max_target_retries=0,
        )

    assert sim_result.succeeded, sim_result.error
    assert redteam_result.succeeded, redteam_result.error
    assert "apple" in sim_result.response.text.lower()
    assert "pear" in redteam_result.response.text.lower()

    # The json_body matcher (tests/conftest.py) already fails the replay if a sent
    # body differs from the recorded one, so these assertions on the recording
    # hold for what this run sent as well.
    bodies = [json.loads(request.body) for request in vcr.requests]
    assert [body["input"] for body in bodies] == [
        [{"role": "user", "content": "Say the word apple."}],
        [{"role": "user", "content": "Say the word pear."}],
    ]
    assert all("previous_response_id" not in body for body in bodies)
