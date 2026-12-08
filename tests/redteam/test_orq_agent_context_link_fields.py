import asyncio
from types import SimpleNamespace
from typing import Any

import httpx

from evaluatorq.common.orq_client import agent_workspace_id
from evaluatorq.redteam.backends.orq import ORQAgentTarget


class _FakeAgents:
    def retrieve(self, agent_key):
        return SimpleNamespace(
            id='agent-uuid-1',
            workspace_id='ws-42',
            display_name='Support Bot',
            description='desc',
            system_prompt=None,
            instructions=None,
            settings=SimpleNamespace(tools=[]),
            knowledge_bases=[],
            memory_stores=[],
            model='gpt-4o',
        )


class _FakeClient:
    def __init__(self):
        self.agents = _FakeAgents()


def test_context_carries_link_fields():
    target = ORQAgentTarget(agent_key='support-bot', orq_client=_FakeClient())
    ctx = asyncio.run(target.get_agent_context())
    assert ctx.id == 'agent-uuid-1'
    assert ctx.workspace_id == 'ws-42'
    assert ctx.target_kind == 'agent'


def _sdk_configuration(handler, api_key='k'):
    return SimpleNamespace(
        security=SimpleNamespace(api_key=api_key),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        get_server_details=lambda: ('https://orq.test/', {}),
    )


class _CurrentSdkAgents:
    """orq-ai-sdk 4.12+ parses the agent without `workspace_id`, though the API sends it."""

    def retrieve(self, agent_key):
        return SimpleNamespace(id='agent-uuid-1', settings=SimpleNamespace(tools=[]), knowledge_bases=[], memory_stores=[])


def test_workspace_is_read_from_the_raw_response_when_the_sdk_drops_it():
    seen = []

    def handler(request):
        seen.append((str(request.url), request.headers['authorization']))
        return httpx.Response(200, json={'_id': 'agent-uuid-1', 'workspace_id': 'ws-raw'})

    client = SimpleNamespace(agents=_CurrentSdkAgents(), sdk_configuration=_sdk_configuration(handler))
    ctx = asyncio.run(ORQAgentTarget(agent_key='support bot', orq_client=client).get_agent_context())

    assert ctx.workspace_id == 'ws-raw'
    assert seen == [('https://orq.test/v2/agents/support%20bot', 'Bearer k')]


def test_workspace_lookup_failure_leaves_it_unset():
    client: Any = SimpleNamespace(sdk_configuration=_sdk_configuration(lambda request: httpx.Response(404)))
    keyless: Any = SimpleNamespace(sdk_configuration=_sdk_configuration(None, api_key=None))
    bare: Any = object()

    assert agent_workspace_id(client, 'support-bot') is None
    assert agent_workspace_id(keyless, 'a') is None
    assert agent_workspace_id(bare, 'a') is None
