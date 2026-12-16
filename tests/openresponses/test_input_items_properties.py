"""Property tests for `messages_to_responses_input`: any transcript renders as Responses input the router accepts."""

from __future__ import annotations

import json
from collections import Counter

from hypothesis import given

from evaluatorq.common.messages import drop_unreplayable_tool_records
from evaluatorq.openresponses.input_items import messages_to_responses_input
from tests.common.message_strategies import transcripts


@given(messages=transcripts)
def test_every_item_has_a_shape_the_responses_api_accepts(messages):
    items = messages_to_responses_input(messages)

    for item in items:
        assert item.get('role') != 'tool' and 'tool_calls' not in item, 'chat-completions shapes are rejected'
        if item.get('role') == 'assistant':
            # A bare string or input_text parts are silently dropped by the router (RES-1308).
            assert item['content'], 'an assistant turn has at least one part'
            assert all(part['type'] == 'output_text' and isinstance(part['text'], str) for part in item['content'])
        if item.get('type') == 'function_call':
            assert isinstance(json.loads(item['arguments']), dict), 'wired arguments are always a JSON object'
            assert item.get('id', 'fc_').startswith('fc_'), 'only a Responses item id is echoed'
        if item.get('type') == 'function_call_output':
            assert item['call_id'], 'an output always names the call it answers'
    # No call is lost: one function_call per recorded call, one output per tool row that names its call.
    assert sum(item.get('type') == 'function_call' for item in items) == sum(
        len(m.tool_calls or []) for m in messages if m.role == 'assistant'
    )
    assert sum(item.get('type') == 'function_call_output' for item in items) == sum(
        bool(m.tool_call_id) for m in messages if m.role == 'tool'
    )


@given(messages=transcripts)
def test_a_replay_copy_answers_every_function_call_exactly_once(messages):
    items = messages_to_responses_input(drop_unreplayable_tool_records(messages))

    open_calls: Counter[str] = Counter()
    for item in items:
        if item.get('type') == 'function_call':
            open_calls[item['call_id']] += 1
        elif item.get('type') == 'function_call_output':
            assert open_calls[item['call_id']] > 0, 'an output never precedes or outnumbers its call'
            open_calls[item['call_id']] -= 1
    assert not +open_calls, 'every call has an output'
