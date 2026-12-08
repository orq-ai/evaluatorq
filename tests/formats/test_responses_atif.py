"""Responses <-> ATIF conversion."""

# ruff: noqa: S101

from __future__ import annotations

import json
import typing
from pathlib import Path
from typing import Any

import pytest
from loguru import logger
from openai.types.responses import Response, ResponseError

from evaluatorq.formats.atif import AtifTrajectory
from evaluatorq.formats.responses import ResponsesConversation

FIXTURES = Path(__file__).parent / 'fixtures' / 'atif'

_ITEMS: list[dict[str, Any]] = [
    {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'weather in Berlin?'}]},
    {'type': 'reasoning', 'id': 'rs_1', 'summary': [{'type': 'summary_text', 'text': 'need the tool'}]},
    {'type': 'function_call', 'id': 'fc_1', 'call_id': 'c1', 'name': 'get_weather', 'arguments': '{"city":"Berlin"}'},
    {'type': 'function_call_output', 'call_id': 'c1', 'output': '12C'},
    {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'It is 12C.'}]},
]


def _response(model: str, usage: dict[str, Any] | None) -> Response:
    return Response.model_validate({
        'id': 'resp_1', 'created_at': 1_776_679_200.0, 'model': model, 'object': 'response', 'output': [],
        'parallel_tool_calls': False, 'tool_choice': 'auto', 'tools': [], 'status': 'completed', 'usage': usage,
    })


def test_items_become_user_and_two_agent_steps() -> None:
    traj = ResponsesConversation(items=_ITEMS).to_atif()
    assert [s.source for s in traj.steps] == ['user', 'agent', 'agent']
    first = traj.steps[1]
    assert first.reasoning_content == 'need the tool'
    assert first.tool_calls is not None and first.tool_calls[0].arguments == {'city': 'Berlin'}
    assert first.observation is not None and first.observation.results[0].source_call_id == 'c1'
    assert traj.steps[2].message == 'It is 12C.'


def test_usage_maps_to_metrics_and_extra() -> None:
    usage = {'input_tokens': 100, 'output_tokens': 20, 'total_tokens': 120,
             'input_tokens_details': {'cached_tokens': 40, 'cache_write_tokens': 800}, 'output_tokens_details': {'reasoning_tokens': 7}}
    conv = ResponsesConversation(items=_ITEMS, responses=[_response('gpt-x', usage), _response('gpt-x', None)])
    steps = conv.to_atif().steps
    metrics = steps[1].metrics
    assert metrics is not None
    assert (metrics.prompt_tokens, metrics.completion_tokens, metrics.cached_tokens) == (100, 20, 40)
    assert metrics.extra == {'reasoning_tokens': 7, 'total_tokens': 120, 'cache_write_tokens': 800}
    assert steps[1].model_name == 'gpt-x' and steps[1].llm_call_count == 1
    assert steps[2].metrics is None


def test_response_count_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match='1 responses with no output for 2 runs'):
        ResponsesConversation(items=_ITEMS, responses=[_response('gpt-x', None)])


def test_response_output_holds_the_output_items_of_each_step() -> None:
    conv = ResponsesConversation(items=_ITEMS, responses=[_response('gpt-x', None), _response('gpt-y', None)])
    assert conv.responses is not None
    dumped = [[o.model_dump(mode='json', exclude_none=True) for o in r.output] for r in conv.responses]
    assert [[o['type'] for o in out] for out in dumped] == [['reasoning', 'function_call'], ['message']]
    assert dumped[0][1]['call_id'] == 'c1' and dumped[1][0]['content'][0]['text'] == 'It is 12C.'
    back = conv.to_atif().to_responses()
    assert back.responses is not None
    assert [[o.type for o in r.output] for r in back.responses] == [['reasoning', 'function_call'], ['message']]


def test_sdk_output_type_outside_legacy_allowlist_keeps_response_boundary_and_roundtrip() -> None:
    mcp_tools = {'type': 'mcp_list_tools', 'id': 'mt_1', 'server_label': 'remote', 'tools': []}
    call = {'type': 'function_call', 'call_id': 'c1', 'name': 'lookup', 'arguments': '{}'}
    call_result = {'type': 'function_call_output', 'call_id': 'c1', 'output': 'found'}
    first_usage = {
        'input_tokens': 3,
        'output_tokens': 2,
        'total_tokens': 5,
        'input_tokens_details': {'cached_tokens': 1, 'cache_write_tokens': 0},
        'output_tokens_details': {'reasoning_tokens': 0},
    }
    second_usage = {
        'input_tokens': 7,
        'output_tokens': 4,
        'total_tokens': 11,
        'input_tokens_details': {'cached_tokens': 2, 'cache_write_tokens': 0},
        'output_tokens_details': {'reasoning_tokens': 1},
    }
    responses = [
        Response.model_validate({
            **_response('gpt-first', first_usage).model_dump(mode='json'),
            'id': 'resp_first',
            'output': [mcp_tools],
        }),
        Response.model_validate({
            **_response('gpt-second', second_usage).model_dump(mode='json'),
            'id': 'resp_second',
            'output': [call],
        }),
    ]

    conversation = ResponsesConversation(items=[mcp_tools, call, call_result], responses=responses)
    trajectory = conversation.to_atif()
    assert len(trajectory.steps) == 2
    first, second = trajectory.steps
    assert first.extra is not None
    assert first.extra['evaluatorq.responses_output_items'] == [mcp_tools]
    assert first.extra['response_id'] == 'resp_first'
    assert first.model_name == 'gpt-first'
    assert first.metrics is not None
    assert first.metrics.prompt_tokens == 3
    assert second.extra is not None
    assert second.extra['response_id'] == 'resp_second'
    assert second.model_name == 'gpt-second'
    assert second.metrics is not None
    assert second.metrics.prompt_tokens == 7
    assert second.tool_calls is not None and second.tool_calls[0].tool_call_id == 'c1'

    back = trajectory.to_responses()
    assert back.items == [mcp_tools, call, call_result]
    assert back.responses is not None
    assert [[item.type for item in response.output] for response in back.responses] == [
        ['mcp_list_tools'],
        ['function_call'],
    ]
    assert [response.id for response in back.responses] == ['resp_first', 'resp_second']
    assert [response.usage.input_tokens for response in back.responses if response.usage is not None] == [3, 7]


def test_response_tool_definitions_are_kept_with_their_response() -> None:
    items = [
        {'type': 'function_call', 'call_id': 'a', 'name': 'lookup', 'arguments': '{"a": 1}'},
        {'type': 'function_call_output', 'call_id': 'a', 'output': 'one'},
        {'type': 'function_call', 'call_id': 'b', 'name': 'lookup', 'arguments': '{"b": 1}'},
    ]
    first_tools = [{'type': 'function', 'name': 'lookup', 'parameters': {'type': 'object', 'required': ['a']}}]
    second_tools = [{'type': 'function', 'name': 'lookup', 'parameters': {'type': 'object', 'required': ['b']}}]
    conv = ResponsesConversation(items=items, responses=[
        Response.model_validate({**_response('gpt-x', None).model_dump(mode='json'), 'output': [items[0]], 'tools': first_tools}),
        Response.model_validate({**_response('gpt-x', None).model_dump(mode='json'), 'id': 'resp_2', 'output': [items[2]], 'tools': second_tools}),
    ])

    trajectory = conv.to_atif()
    assert trajectory.steps[0].extra is not None
    assert trajectory.steps[0].extra['evaluatorq.responses_tools'] == first_tools
    assert trajectory.steps[1].extra is not None
    assert trajectory.steps[1].extra['evaluatorq.responses_tools'] == second_tools
    back = trajectory.to_responses()
    assert back.responses is not None
    assert [response.model_dump(mode='json', exclude_none=True)['tools'] for response in back.responses] == [
        first_tools, second_tools
    ]


def test_placeholder_response_preserves_nonempty_tool_definitions() -> None:
    item = {'type': 'function_call', 'call_id': 'c', 'name': 'lookup', 'arguments': '{}'}
    tool = {'type': 'function', 'name': 'lookup', 'parameters': {'type': 'object'}}
    placeholder = Response.model_validate({
        **_response('', None).model_dump(mode='json'),
        'created_at': 0,
        'output': [item],
        'tools': [tool],
    })

    trajectory = ResponsesConversation(items=[item], responses=[placeholder]).to_atif()
    assert trajectory.steps[0].extra is not None
    assert trajectory.steps[0].extra['evaluatorq.responses_tools'] == [tool]
    back = trajectory.to_responses()
    assert back.responses is not None and back.responses[0].tools[0].model_dump().get('name') == 'lookup'


def test_real_response_preserves_explicit_empty_tool_definitions() -> None:
    item = {'type': 'function_call', 'call_id': 'c', 'name': 'lookup', 'arguments': '{}'}
    response = Response.model_validate({
        **_response('gpt-x', None).model_dump(mode='json'),
        'output': [item],
        'tools': [],
    })

    trajectory = ResponsesConversation(items=[item], responses=[response]).to_atif()
    assert trajectory.steps[0].extra is not None
    assert trajectory.steps[0].extra['evaluatorq.responses_tools'] == []
    back = trajectory.to_responses()
    assert back.responses is not None and back.responses[0].tools == []


def test_response_output_that_disagrees_with_items_is_rejected() -> None:
    conv = ResponsesConversation(items=_ITEMS, responses=[_response('gpt-x', None), _response('gpt-y', None)])
    assert conv.responses is not None
    swapped = [conv.responses[1], conv.responses[0]]
    with pytest.raises(ValueError, match='does not match'):
        ResponsesConversation(items=_ITEMS, responses=swapped)


def test_orphan_function_call_output_warns_and_attaches(caplog: pytest.LogCaptureFixture) -> None:
    items = [*_ITEMS[:1], {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'a'}]},
             {'type': 'function_call_output', 'call_id': 'ghost', 'output': 'r'}]
    traj = ResponsesConversation(items=items).to_atif()
    result = typing.cast(typing.Any, traj.steps[1].observation).results[0]
    assert result.source_call_id is None and result.extra == {'orphan_call_id': 'ghost'}
    assert 'ghost' in caplog.text


def test_custom_tool_call_without_call_id_is_skipped_and_roundtrips(caplog: pytest.LogCaptureFixture) -> None:
    items = [
        {'type': 'custom_tool_call', 'name': 'lookup', 'input': '{}'},
        {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'done'}]},
    ]
    trajectory = ResponsesConversation(items=items).to_atif()
    assert trajectory.steps[0].extra is None
    assert 'custom_tool_call' in caplog.text and 'no call_id' in caplog.text
    assert trajectory.to_responses().items[0]['type'] == 'message'


def test_orphan_custom_result_after_malformed_call_roundtrips() -> None:
    items = [
        {'type': 'custom_tool_call', 'name': 'lookup', 'input': '{}'},
        {'type': 'custom_tool_call_output', 'call_id': 'c1', 'output': 'result'},
    ]
    conversation = ResponsesConversation(items=items).to_atif().to_responses()
    assert conversation.items == [items[-1]]
    assert conversation.responses is None


def test_agent_step_with_only_unmapped_result_does_not_emit_empty_assistant_turn() -> None:
    items = [{'type': 'custom_tool_call_output', 'call_id': 'orphan', 'output': 'result'}]
    conversation = ResponsesConversation(items=items).to_atif().to_responses()
    assert conversation.items == items
    assert conversation.responses is None


def test_agent_step_with_only_orphan_function_result_does_not_emit_empty_assistant_turn() -> None:
    items = [{'type': 'function_call_output', 'call_id': 'orphan', 'output': 'result'}]
    conversation = ResponsesConversation(items=items).to_atif().to_responses()
    assert conversation.items == []
    assert conversation.responses is None


def test_reasoning_only_agent_step_does_not_emit_empty_assistant_turn() -> None:
    trajectory = AtifTrajectory.model_validate({
        'schema_version': 'ATIF-v1.7',
        'agent': {'name': 'a', 'version': '1'},
        'steps': [{'step_id': 1, 'source': 'agent', 'message': '', 'reasoning_content': 'think'}],
    })
    conversation = trajectory.to_responses()
    assert [item['type'] for item in conversation.items] == ['reasoning']
    assert conversation.responses is not None
    assert [item.type for item in conversation.responses[0].output] == ['reasoning']


def test_custom_and_function_results_keep_their_shared_order() -> None:
    items = [
        {'type': 'function_call', 'call_id': 'f', 'name': 'ordinary', 'arguments': '{}'},
        {'type': 'custom_tool_call', 'call_id': 'c', 'name': 'custom', 'input': '{}'},
        {'type': 'custom_tool_call_output', 'call_id': 'c', 'output': 'first'},
        {'type': 'function_call_output', 'call_id': 'f', 'output': 'second'},
    ]
    roundtrip = ResponsesConversation(items=items).to_atif().to_responses()
    results = [item for item in roundtrip.items if item['type'] in ('custom_tool_call_output', 'function_call_output')]
    assert [(item['type'], item.get('output')) for item in results] == [
        ('custom_tool_call_output', 'first'), ('function_call_output', 'second')
    ]


def test_duplicate_result_order_metadata_warns_and_keeps_all_results(caplog: pytest.LogCaptureFixture) -> None:
    items = [
        {'type': 'function_call', 'call_id': 'f', 'name': 'ordinary', 'arguments': '{}'},
        {'type': 'computer_call', 'id': 'cc_1', 'call_id': 'c', 'pending_safety_checks': [], 'status': 'completed',
         'action': {'type': 'screenshot'}},
        {'type': 'computer_call_output', 'call_id': 'c', 'output': {'type': 'computer_screenshot'}},
        {'type': 'function_call_output', 'call_id': 'f', 'output': 'function'},
    ]
    trajectory = ResponsesConversation(items=items).to_atif()
    assert trajectory.steps[0].extra is not None
    trajectory.steps[0].extra['evaluatorq.responses_result_order'] = [
        {'type': 'function', 'index': 0}, {'type': 'function', 'index': 0}
    ]
    roundtrip = trajectory.to_responses()
    results = [item for item in roundtrip.items if item['type'].endswith('_call_output')]
    assert [item['type'] for item in results] == ['function_call_output', 'computer_call_output']
    assert 'Malformed Responses result order metadata' in caplog.text


def test_custom_call_stays_before_function_result_in_response_output() -> None:
    items = [
        {'type': 'function_call', 'call_id': 'f', 'name': 'ordinary', 'arguments': '{}'},
        {'type': 'custom_tool_call', 'call_id': 'c', 'name': 'custom', 'input': '{}'},
        {'type': 'function_call_output', 'call_id': 'f', 'output': 'done'},
    ]
    conversation = ResponsesConversation(items=items).to_atif().to_responses()
    assert conversation.responses is not None
    assert [item.type for item in conversation.responses[0].output] == [
        'function_call', 'custom_tool_call'
    ]
    assert [item['type'] for item in conversation.items] == [
        'function_call', 'custom_tool_call', 'function_call_output'
    ]


def test_tool_output_after_intervening_user_is_orphaned() -> None:
    items: list[dict[str, Any]] = [
        {'type': 'function_call', 'call_id': 'c', 'name': 'f', 'arguments': '{}'},
        {'type': 'message', 'role': 'user', 'content': 'new question'},
        {'type': 'function_call_output', 'call_id': 'c', 'output': 'late result'},
    ]
    traj = ResponsesConversation(items=items).to_atif()
    assert [step.source for step in traj.steps] == ['agent', 'user', 'agent']
    assert traj.steps[0].observation is None
    assert traj.steps[2].observation is not None
    result = traj.steps[2].observation.results[0]
    assert result.source_call_id is None and result.extra == {'orphan_call_id': 'c'}


def test_empty_items_raise_value_error() -> None:
    with pytest.raises(ValueError, match='no items'):
        ResponsesConversation(items=[]).to_atif()


def test_developer_message_becomes_system_step_with_original_role() -> None:
    items: list[dict[str, Any]] = [{'type': 'message', 'role': 'developer', 'content': 'rules'}, *_ITEMS]
    step = ResponsesConversation(items=items).to_atif().steps[0]
    assert step.source == 'system' and step.extra == {'original_role': 'developer'}


def test_non_json_arguments_survive_via_raw_wrapper(caplog: pytest.LogCaptureFixture) -> None:
    items: list[dict[str, Any]] = [
        {'type': 'function_call', 'call_id': 'c', 'name': 'f', 'arguments': 'not json'},
        {'type': 'function_call_output', 'call_id': 'c', 'output': 'r'},
    ]
    traj = ResponsesConversation(items=items).to_atif()
    assert traj.steps[0].tool_calls is not None
    assert traj.steps[0].tool_calls[0].arguments == {}
    assert traj.steps[0].tool_calls[0].extra == {'evaluatorq.raw_arguments': 'not json'}
    back = traj.to_responses()
    assert next(i for i in back.items if i['type'] == 'function_call')['arguments'] == 'not json'


def test_json_raw_key_arguments_and_typed_tool_output_survive() -> None:
    items: list[dict[str, Any]] = [
        {'type': 'function_call', 'call_id': 'c', 'name': 'f', 'arguments': '{"_raw":"literal"}'},
        {'type': 'function_call_output', 'call_id': 'c', 'output': [
            {'type': 'input_text', 'text': 'found'},
            {'type': 'input_image', 'image_url': 'https://x/image.png'},
            {'type': 'input_file', 'file_id': 'file_1'},
        ]},
    ]
    trajectory = ResponsesConversation(items=items).to_atif()
    call = typing.cast(typing.Any, trajectory.steps)[0].tool_calls[0]
    assert call.arguments == {'_raw': 'literal'}
    result = typing.cast(typing.Any, trajectory.steps[0].observation).results[0]
    assert isinstance(result.content, list)
    assert [part.type for part in result.content] == ['text', 'image', 'text']
    back = trajectory.to_responses()
    call_item = next(item for item in back.items if item['type'] == 'function_call')
    assert call_item['arguments'] == '{"_raw":"literal"}'


def test_nested_raw_sentinel_shaped_json_arguments_do_not_collide() -> None:
    raw_arguments = '{"_raw":{"evaluatorq_raw_value":"literal"}}'
    items: list[dict[str, Any]] = [
        {'type': 'function_call', 'call_id': 'c', 'name': 'f', 'arguments': raw_arguments},
        {'type': 'function_call_output', 'call_id': 'c', 'output': 'done'},
    ]
    trajectory = ResponsesConversation(items=items).to_atif()
    call = typing.cast(typing.Any, trajectory.steps)[0].tool_calls[0]
    assert call.arguments == {'_raw': {'evaluatorq_raw_value': 'literal'}}
    assert call.extra is None
    back = trajectory.to_responses()
    assert next(item for item in back.items if item['type'] == 'function_call')['arguments'] == raw_arguments


def test_data_url_image_survives_as_path() -> None:
    url = 'data:image/png;base64,AAAA'
    items: list[dict[str, Any]] = [{'type': 'message', 'role': 'user', 'content': [{'type': 'input_image', 'image_url': url}]}]
    step = ResponsesConversation(items=items).to_atif().steps[0]
    assert isinstance(step.message, list) and step.message[0].source is not None and step.message[0].source.path == url


def test_audio_part_becomes_marker_in_chat(caplog: pytest.LogCaptureFixture) -> None:
    part = {'type': 'audio', 'source': {'media_type': 'audio/wav', 'path': 'a.wav'}}
    traj = AtifTrajectory.model_validate({
        'schema_version': 'ATIF-v1.8', 'agent': {'name': 'a', 'version': '1'},
        'steps': [{'step_id': 1, 'source': 'user', 'message': [part]}]})
    content = traj.to_responses().to_chat().messages[0].content
    assert 'audio' in str(content) and 'a.wav' in str(content)  # marker text
    assert 'audio' in caplog.text


def test_null_source_call_id_dropped_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    traj = AtifTrajectory.model_validate({
        'schema_version': 'ATIF-v1.7', 'agent': {'name': 'a', 'version': '1'},
        'steps': [{'step_id': 1, 'source': 'agent', 'message': 'x', 'observation': {'results': [{'content': 'r'}]}}]})
    items = traj.to_responses().items
    assert all(i.get('type') != 'function_call_output' for i in items)
    assert 'source_call_id' in caplog.text


def test_atif_to_responses_carries_metrics_into_response() -> None:
    traj = AtifTrajectory.model_validate({
        'schema_version': 'ATIF-v1.7', 'agent': {'name': 'a', 'version': '1'}, 'session_id': 's',
        'steps': [{'step_id': 1, 'source': 'agent', 'message': 'x', 'model_name': 'gpt-x', 'llm_call_count': 1,
                   'metrics': {'prompt_tokens': 5, 'completion_tokens': 2, 'cached_tokens': 1}}]})
    responses = traj.to_responses().responses
    assert responses is not None and responses[0].usage is not None
    assert (responses[0].usage.input_tokens, responses[0].usage.input_tokens_details.cached_tokens) == (5, 1)


def test_responses_atif_responses_roundtrip_preserves_transcript() -> None:
    conv = ResponsesConversation(items=_ITEMS)
    back = conv.to_atif().to_responses()
    assert [i.get('type', 'message') for i in back.items] == [i.get('type', 'message') for i in _ITEMS]
    call = next(i for i in back.items if i['type'] == 'function_call')
    assert call['call_id'] == 'c1' and call['id'] == 'fc_1' and call['arguments'] == '{"city":"Berlin"}'


def test_fixture_trajectory_converts_to_responses_and_back() -> None:
    traj = AtifTrajectory.from_json((FIXTURES / 'harbor_invalid_json_v18.json').read_text())
    again = traj.to_responses().to_atif()
    assert len(again.steps) >= 1


def test_response_timing_status_and_final_metrics() -> None:
    usage = {'input_tokens': 10, 'output_tokens': 2, 'total_tokens': 12,
             'input_tokens_details': {'cached_tokens': 4, 'cache_write_tokens': 0}, 'output_tokens_details': {'reasoning_tokens': 0}}
    failed = _response('gpt-x', usage).model_copy(update={'status': 'incomplete', 'id': 'resp_2'})
    conv = ResponsesConversation(items=_ITEMS, responses=[_response('gpt-x', usage), failed])
    traj = conv.to_atif()
    assert traj.steps[1].timestamp == '2026-04-20T10:00:00+00:00'
    assert traj.steps[1].extra == {
        'fc_item_ids': {'c1': 'fc_1'}, 'response_id': 'resp_1', 'evaluatorq.responses_tools': [],
    }
    assert traj.steps[2].extra == {
        'response_id': 'resp_2', 'status': 'incomplete', 'evaluatorq.responses_tools': [],
    }
    assert traj.final_metrics is not None
    assert (traj.final_metrics.total_prompt_tokens, traj.final_metrics.total_cached_tokens) == (20, 8)
    back = traj.to_responses().responses
    assert back is not None and [r.id for r in back] == ['resp_1', 'resp_2']
    assert back[1].status == 'incomplete' and back[0].created_at == 1_776_679_200.0


def test_encrypted_only_reasoning_is_flagged_not_invented() -> None:
    items: list[dict[str, Any]] = [
        {'type': 'reasoning', 'id': 'rs_x', 'summary': [], 'encrypted_content': 'opaque'},
        {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'hi'}]},
    ]
    step = ResponsesConversation(items=items).to_atif().steps[0]
    assert step.reasoning_content is None and step.extra == {'encrypted_reasoning': True}


def test_input_file_becomes_marker_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    items: list[dict[str, Any]] = [{'type': 'message', 'role': 'user', 'content': [
        {'type': 'input_text', 'text': 'see'}, {'type': 'input_file', 'filename': 'a.pdf', 'file_data': 'x'}]}]
    assert ResponsesConversation(items=items).to_atif().steps[0].message == 'see\n[file: a.pdf]'
    assert 'input_file' in caplog.text


def test_developer_role_survives_the_round_trip() -> None:
    items: list[dict[str, Any]] = [{'type': 'message', 'role': 'developer', 'content': 'rules'}, *_ITEMS]
    back = ResponsesConversation(items=items).to_atif().to_responses()
    assert back.items[0] == {'type': 'message', 'role': 'developer', 'content': 'rules'}


def test_embedded_subagent_is_warned_as_lost(caplog: pytest.LogCaptureFixture) -> None:
    traj = AtifTrajectory.from_json((FIXTURES / 'phoenix_v17_embedded_subagents.json').read_text())
    traj.to_responses()
    assert 'not representable in Responses' in caplog.text


def test_one_response_per_agent_step_keeps_metadata_aligned(caplog: pytest.LogCaptureFixture) -> None:
    traj = AtifTrajectory.model_validate({
        'schema_version': 'ATIF-v1.7', 'agent': {'name': 'a', 'version': '1'}, 'session_id': 's',
        'steps': [
            {'step_id': 1, 'source': 'user', 'message': 'weather?'},
            {'step_id': 2, 'source': 'agent', 'message': '',
             'tool_calls': [{'tool_call_id': 'c1', 'function_name': 'get_weather', 'arguments': {'city': 'Berlin'}}],
             'observation': {'results': [{'source_call_id': 'c1', 'content': '12C'}]}},
            {'step_id': 3, 'source': 'agent', 'message': 'It is 12C.', 'model_name': 'gpt-x', 'llm_call_count': 1,
             'metrics': {'prompt_tokens': 5, 'completion_tokens': 2, 'cached_tokens': 1}},
        ]})
    conv = traj.to_responses()
    assert conv.responses is not None and len(conv.responses) == 2
    again = conv.to_atif()
    assert [s.model_name for s in again.steps] == [None, None, 'gpt-x']
    assert again.steps[1].metrics is None
    metrics = again.steps[2].metrics
    assert metrics is not None and (metrics.prompt_tokens, metrics.completion_tokens, metrics.cached_tokens) == (5, 2, 1)
    assert again.steps[1].timestamp is None
    assert not [r for r in caplog.records if r.levelname == 'WARNING']


def test_foreign_step_extra_values_are_dropped_not_crashing(caplog: pytest.LogCaptureFixture) -> None:
    traj = AtifTrajectory.model_validate({
        'schema_version': 'ATIF-v1.7', 'agent': {'name': 'a', 'version': '1'}, 'session_id': 's',
        'steps': [{'step_id': 1, 'source': 'agent', 'message': 'x', 'model_name': 'gpt-x',
                   'tool_calls': [{'tool_call_id': 'c1', 'function_name': 'f', 'arguments': {}}],
                   'metrics': {'prompt_tokens': 5, 'extra': {'total_tokens': 'many', 'reasoning_tokens': 1.5}},
                   'extra': {'error': 'boom', 'status': 'error', 'incomplete_details': {'reason': 7},
                             'response_id': 3, 'fc_item_ids': ['fc_1']}}]})
    conv = traj.to_responses()
    assert conv.responses is not None
    response = conv.responses[0]
    assert (response.status, response.error, response.incomplete_details) == ('completed', None, None)
    assert response.id.startswith('resp_') and response.usage is not None
    assert (response.usage.total_tokens, response.usage.output_tokens_details.reasoning_tokens) == (5, 0)
    assert 'id' not in next(i for i in conv.items if i['type'] == 'function_call')
    for key in ('error', 'status', 'incomplete_details', 'response_id', 'fc_item_ids', 'total_tokens', 'reasoning_tokens'):
        assert f'extra.{key}' in caplog.text


def _agent_step_with_extra(extra: dict[str, Any]) -> AtifTrajectory:
    return AtifTrajectory.model_validate({
        'schema_version': 'ATIF-v1.7', 'agent': {'name': 'a', 'version': '1'}, 'session_id': 's',
        'steps': [{'step_id': 1, 'source': 'agent', 'message': 'x', 'model_name': 'gpt-x', 'extra': extra}]})


def test_unhashable_status_is_dropped_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    responses = _agent_step_with_extra({'status': ['x']}).to_responses().responses
    assert responses is not None and responses[0].status == 'completed'
    assert 'extra.status' in caplog.text


def test_valid_status_error_and_incomplete_details_pass_through() -> None:
    error = {'code': 'server_error', 'message': 'boom'}
    incomplete = {'reason': 'max_output_tokens'}
    traj = _agent_step_with_extra({'status': 'failed', 'error': error, 'incomplete_details': incomplete})
    responses = traj.to_responses().responses
    assert responses is not None
    response = responses[0]
    assert response.status == 'failed'
    assert response.error is not None and response.error.model_dump(exclude_none=True) == error
    assert response.incomplete_details is not None and response.incomplete_details.model_dump() == incomplete


@pytest.mark.parametrize(
    ('extra', 'status', 'error', 'incomplete', 'metadata'),
    [
        ({'error_type': 'timeout'}, 'failed', {'code': 'server_error', 'message': 'timeout'}, None,
         {'atif_error_type': 'timeout'}),
        ({'error_type': 'rate_limit_exceeded'}, 'failed',
         {'code': 'rate_limit_exceeded', 'message': 'rate_limit_exceeded'}, None, None),
        ({'invocation': {'status': 'error'}}, 'failed', {'code': 'server_error', 'message': 'error'}, None,
         {'atif_error_type': ''}),
        ({'finish_reasons': ['length']}, 'incomplete', None, {'reason': 'max_output_tokens'}, None),
        ({'finish_reasons': ['stop']}, 'completed', None, None, {'atif_finish_reasons': '["stop"]'}),
    ],
    ids=['error-type', 'responses-error-code', 'failed-span', 'length', 'stop'],
)
def test_step_outcome_becomes_response_status_and_reads_back(
    extra: dict[str, Any], status: str, error: dict[str, str] | None, incomplete: dict[str, str] | None,
    metadata: dict[str, str] | None,
) -> None:
    conversation = _agent_step_with_extra(extra).to_responses()
    assert conversation.responses is not None
    response = conversation.responses[0]
    assert response.status == status
    assert (response.error.model_dump(exclude_none=True) if response.error else None) == error
    assert (response.incomplete_details.model_dump() if response.incomplete_details else None) == incomplete
    assert response.metadata == metadata
    back = conversation.to_atif().steps[0].extra or {}
    for key in ('error_type', 'finish_reasons'):
        assert back.get(key) == extra.get(key)


def test_failed_response_round_trips_without_duplicating_its_outcome() -> None:
    usage = {'input_tokens': 1, 'output_tokens': 1, 'total_tokens': 2,
             'input_tokens_details': {'cached_tokens': 0, 'cache_write_tokens': 0}, 'output_tokens_details': {'reasoning_tokens': 0}}
    failed = _response('gpt-x', usage).model_copy(update={
        'id': 'resp_2', 'status': 'failed', 'error': ResponseError(code='rate_limit_exceeded', message='slow down')})
    traj = ResponsesConversation(items=_ITEMS, responses=[_response('gpt-x', usage), failed]).to_atif()

    assert traj.steps[2].extra == {
        'response_id': 'resp_2', 'error_type': 'rate_limit_exceeded',
        'error': {'code': 'rate_limit_exceeded', 'message': 'slow down'},
        'evaluatorq.responses_tools': [],
    }
    back = traj.to_responses().responses
    assert back is not None
    assert (back[1].status, back[1].error, back[1].metadata) == ('failed', failed.error, None)


# --- ATIF -> Responses -> ATIF does not invent data ---


def _agent_traj(**step: Any) -> AtifTrajectory:
    return AtifTrajectory.model_validate({
        'agent': {'name': 'a', 'version': '1'}, 'session_id': 's',
        'steps': [{'step_id': 1, 'source': 'user', 'message': 'q'},
                  {'step_id': 2, 'source': 'agent', 'message': 'x', **step}]})


def test_placeholder_response_reads_back_as_absent() -> None:
    traj = _agent_traj(llm_call_count=0)
    back = traj.to_responses().to_atif().steps[1]
    assert (back.llm_call_count, back.model_name, back.timestamp, back.metrics, back.extra) == (None,) * 5


def test_unset_token_counts_stay_unset() -> None:
    traj = _agent_traj(model_name='gpt-x', metrics={'prompt_tokens': 10})
    responses = traj.to_responses().responses
    assert responses is not None and responses[0].metadata is not None
    back = traj.to_responses().to_atif().steps[1].metrics
    assert back is not None
    assert (back.prompt_tokens, back.completion_tokens, back.cached_tokens, back.extra) == (10, None, None, None)



def test_cache_writes_survive_the_round_trip_through_atif() -> None:
    usage = {'input_tokens': 1000, 'output_tokens': 20, 'total_tokens': 1020,
             'input_tokens_details': {'cached_tokens': 0, 'cache_write_tokens': 800}, 'output_tokens_details': {'reasoning_tokens': 0}}
    conv = ResponsesConversation(items=_ITEMS, responses=[_response('gpt-x', usage), _response('gpt-x', None)])
    back = conv.to_atif().to_responses().responses
    assert back is not None and back[0].usage is not None
    assert getattr(back[0].usage.input_tokens_details, 'cache_write_tokens', None) == 800


def test_a_step_without_a_cache_write_count_reads_back_as_unset_not_zero() -> None:
    traj = _agent_traj(model_name='gpt-x', metrics={'prompt_tokens': 10, 'completion_tokens': 2, 'cached_tokens': 0,
                                                    'extra': {'reasoning_tokens': 0, 'total_tokens': 12}})
    responses = traj.to_responses().responses
    assert responses is not None and responses[0].metadata == {'atif_unset_usage': 'cache_write_tokens'}
    back = traj.to_responses().to_atif().steps[1].metrics
    assert back is not None and back.extra == {'reasoning_tokens': 0, 'total_tokens': 12}

def test_known_token_counts_including_zero_survive() -> None:
    metrics = {'prompt_tokens': 0, 'completion_tokens': 3, 'cached_tokens': 0,
               'extra': {'reasoning_tokens': 0, 'total_tokens': 3, 'cache_write_tokens': 0}}
    traj = _agent_traj(model_name='gpt-x', metrics=metrics)
    responses = traj.to_responses().responses
    assert responses is not None and responses[0].metadata is None
    back = traj.to_responses().to_atif().steps[1].metrics
    assert back is not None and back.model_dump(exclude_none=True) == metrics


def test_cost_and_token_ids_are_dropped_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    traj = _agent_traj(model_name='gpt-x', metrics={'prompt_tokens': 1, 'completion_tokens': 1, 'cost_usd': 0.5,
                                                    'logprobs': [-0.1]})
    back = traj.to_responses().to_atif().steps[1].metrics
    assert back is not None and back.cost_usd is None and back.logprobs is None
    assert "'cost_usd': 1" in caplog.text and "'logprobs': 1" in caplog.text


def test_nanosecond_timestamp_converts_to_created_at() -> None:
    traj = _agent_traj(model_name='gpt-x', timestamp='2026-04-20T10:00:00.123456789Z')
    responses = traj.to_responses().responses
    assert responses is not None and responses[0].created_at == pytest.approx(1_776_679_200.123456)


def test_session_id_is_passed_through() -> None:
    assert ResponsesConversation(items=_ITEMS).to_atif(session_id='mine').session_id == 'mine'


# --- one text-joining rule on every route ---


def test_multi_part_messages_agree_across_routes() -> None:
    parts = [{'type': 'output_text', 'text': 'a'}, {'type': 'output_text', 'text': ''},
             {'type': 'output_text', 'text': 'b'}]
    conv = ResponsesConversation(items=[
        {'type': 'message', 'role': 'user', 'content': [{**p, 'type': 'input_text'} for p in parts]},
        {'type': 'message', 'role': 'assistant', 'content': parts},
    ])
    direct = [(m.role, m.content) for m in conv.to_chat().messages]
    assert direct == [('user', 'a\nb'), ('assistant', 'a\nb')]
    assert [(m.role, m.content) for m in conv.to_atif().to_chat().messages] == direct


def test_multi_part_text_tool_result_joins_with_newlines() -> None:
    traj = AtifTrajectory.model_validate({
        'schema_version': 'ATIF-v1.7', 'agent': {'name': 'a', 'version': '1'},
        'steps': [{'step_id': 1, 'source': 'agent', 'message': '', 'tool_calls': [
            {'tool_call_id': 'c', 'function_name': 'f', 'arguments': {}}],
            'observation': {'results': [{'source_call_id': 'c', 'content': [
                {'type': 'text', 'text': 'a'}, {'type': 'text', 'text': 'b'}]}]}}]})
    output = next(i for i in traj.to_responses().items if i.get('type') == 'function_call_output')
    assert output['output'] == 'a\nb'


def test_malformed_assistant_text_part_is_warned_not_repr_ed(caplog: pytest.LogCaptureFixture) -> None:
    conv = ResponsesConversation(items=[
        {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': {'bad': 1}}]},
        {'type': 'message', 'role': 'assistant', 'content': [
            {'type': 'output_text', 'text': 'ok'}, {'type': 'output_text', 'text': ['bad']}]},
    ])
    traj = conv.to_atif()
    assert traj.steps[0].message == ''
    assert traj.steps[1].message == 'ok'
    assert caplog.text.count('carries no text') == 2


def test_compaction_item_becomes_a_marked_system_step(caplog: pytest.LogCaptureFixture) -> None:
    compaction = {'type': 'compaction', 'id': 'cmp_1', 'encrypted_content': 'gAAA'}
    traj = ResponsesConversation(items=[*_ITEMS, compaction]).to_atif()
    step = traj.steps[-1]
    assert (step.source, step.message) == ('system', '')
    assert step.extra == {'context_management': {'type': 'compaction', 'boundary': 'replace'},
                          'evaluatorq.compaction': [compaction]}
    assert 'compaction' not in caplog.text


def test_compaction_item_round_trips_through_atif() -> None:
    compaction = {'type': 'compaction', 'id': 'cmp_1', 'encrypted_content': 'gAAA'}
    items = [*_ITEMS, compaction, {'type': 'message', 'role': 'user', 'content': 'next'}]
    back = ResponsesConversation(items=items).to_atif().to_responses()
    assert back.items[-2:] == items[-2:]


def test_compaction_response_output_is_rejected_before_alignment() -> None:
    compaction = {'type': 'compaction', 'id': 'cmp_1', 'encrypted_content': 'gAAA'}
    response = Response.model_validate({**_response('gpt-x', None).model_dump(), 'output': [compaction]})
    with pytest.raises(ValueError, match=r"Response.output item types \['compaction'\] are not supported"):
        ResponsesConversation(items=[compaction], responses=[response])


def test_custom_and_mcp_calls_belong_to_response_and_agent_step() -> None:
    custom = {'type': 'custom_tool_call', 'call_id': 'c2', 'name': 'search', 'input': 'query'}
    mcp = {'type': 'mcp_call', 'id': 'mcp_1', 'arguments': '{}', 'name': 'lookup', 'server_label': 'srv'}
    items = [_ITEMS[0], custom, mcp]
    conv = ResponsesConversation(items=items, responses=[_response('gpt-x', None)])
    assert conv.responses is not None
    assert [item.type for item in conv.responses[0].output] == ['custom_tool_call', 'mcp_call']
    step = conv.to_atif().steps[1]
    assert step.source == 'agent' and step.model_name == 'gpt-x'
    assert [(call.tool_call_id, call.arguments) for call in step.tool_calls or []] == [('c2', {'input': 'query'})]
    assert step.extra is not None and step.extra['evaluatorq.responses_output_items'] == [mcp]
    back = conv.to_atif().to_responses()
    assert back.items[1:] == [custom, mcp]


def test_builtin_tool_call_roundtrips_and_is_reported_as_unmapped_activity() -> None:
    from evaluatorq.signals import compute_signals

    item = {'type': 'file_search_call', 'id': 'fs_1', 'queries': ['find'], 'status': 'completed'}
    trajectory = ResponsesConversation(items=[item]).to_atif()

    assert trajectory.steps[0].extra is not None
    assert trajectory.steps[0].extra['evaluatorq.responses_output_items'] == [item]
    assert trajectory.to_responses().items == [item]
    signal = compute_signals(trajectory, only=['tool_call_count']).results['tool_call_count']
    assert signal.value is None
    assert 'file_search_call' in (signal.no_basis or '')


def test_builtin_tool_result_roundtrips_and_invalidates_tool_coverage() -> None:
    from evaluatorq.signals import compute_signals

    call = {
        'type': 'computer_call', 'id': 'cc_1', 'call_id': 'c1', 'pending_safety_checks': [],
        'status': 'completed', 'action': {'type': 'screenshot'},
    }
    result = {
        'type': 'computer_call_output', 'id': 'cco_1', 'call_id': 'c1', 'status': 'completed',
        'output': {'type': 'computer_screenshot'},
    }
    trajectory = ResponsesConversation(items=[call, result]).to_atif()

    assert trajectory.steps[0].extra is not None
    assert trajectory.steps[0].extra['evaluatorq.responses_result_items'] == [result]
    assert trajectory.to_responses().items == [call, result]
    signal = compute_signals(trajectory, only=['tool_call_count']).results['tool_call_count']
    assert signal.value is None
    assert 'computer_call_output' in (signal.no_basis or '')


def test_orphan_builtin_tool_result_is_preserved_and_invalidates_coverage() -> None:
    from evaluatorq.signals import compute_signals

    result = {'type': 'computer_call_output', 'call_id': 'orphan', 'output': {'type': 'screenshot'}}
    trajectory = ResponsesConversation(items=[result]).to_atif()

    assert trajectory.steps[0].extra is not None
    assert trajectory.steps[0].extra['evaluatorq.responses_result_items'] == [result]
    assert trajectory.to_responses().items == [result]
    signal = compute_signals(trajectory, only=['tool_call_count']).results['tool_call_count']
    assert signal.value is None
    assert 'computer_call_output' in (signal.no_basis or '')


def test_builtin_custom_and_function_results_keep_source_order() -> None:
    builtin_call = {
        'type': 'computer_call', 'id': 'cc_1', 'call_id': 'computer-1', 'pending_safety_checks': [],
        'status': 'completed', 'action': {'type': 'screenshot'},
    }
    custom_call = {'type': 'custom_tool_call', 'call_id': 'custom-1', 'name': 'lookup', 'input': 'query'}
    function_call = {'type': 'function_call', 'call_id': 'function-1', 'name': 'lookup', 'arguments': '{}'}
    builtin_result = {
        'type': 'computer_call_output', 'id': 'cco_1', 'call_id': 'computer-1', 'status': 'completed',
        'output': {'type': 'computer_screenshot'},
    }
    function_result = {'type': 'function_call_output', 'call_id': 'function-1', 'output': 'function result'}
    custom_result = {'type': 'custom_tool_call_output', 'call_id': 'custom-1', 'output': 'custom result'}
    items = [builtin_call, custom_call, function_call, builtin_result, function_result, custom_result]

    back = ResponsesConversation(items=items).to_atif().to_responses()

    assert [item for item in back.items if item.get('type', '').endswith('_call_output')] == [
        builtin_result, function_result, custom_result,
    ]


def test_function_call_without_valid_call_id_is_preserved_and_invalidates_tool_coverage() -> None:
    from evaluatorq.signals import compute_signals

    assistant = {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'done'}]}
    invalid_call = {'type': 'function_call', 'name': 'lookup', 'arguments': '{}'}
    trajectory = ResponsesConversation(items=[assistant, invalid_call]).to_atif()
    step = trajectory.steps[0]
    assert step.tool_calls is None
    assert step.extra is not None
    assert step.extra['evaluatorq.responses_output_items'] == [invalid_call]
    signal = compute_signals(trajectory, only=['tool_call_count']).results['tool_call_count']
    assert signal.value is None
    assert 'lookup' in (signal.no_basis or '')
    assert trajectory.to_responses().items == [assistant, invalid_call]


def test_function_call_with_non_string_call_id_is_unmapped() -> None:
    invalid_call = {'type': 'function_call', 'call_id': 42, 'name': 'lookup', 'arguments': '{}'}
    trajectory = ResponsesConversation(items=[invalid_call]).to_atif()
    step = trajectory.steps[0]
    assert step.tool_calls is None
    assert step.extra is not None
    assert step.extra['evaluatorq.responses_output_items'] == [invalid_call]
    assert trajectory.to_responses().items == [invalid_call]


def test_sdk_output_type_probe_reads_known_current_or_minimum_union_members() -> None:
    from openai.types.responses import ResponseOutputItem

    from evaluatorq.formats.responses import _sdk_output_item_types

    output_types = _sdk_output_item_types(ResponseOutputItem)
    assert {'function_call', 'message'} <= output_types


def test_sdk_output_type_probe_skips_non_model_union_members_and_wrappers() -> None:
    from types import SimpleNamespace
    from typing import Annotated, Literal, Union

    from evaluatorq.formats.responses import _sdk_output_item_types

    model_member = type(
        'FakeOutputItem',
        (),
        {'model_fields': {'type': SimpleNamespace(annotation=Literal['known_call'])}},
    )
    bad_fields_member = type('BadFieldsOutputItem', (), {'model_fields': []})
    missing_type_member = type('MissingTypeOutputItem', (), {'model_fields': {}})
    wrapped_union = Annotated[
        Union[model_member, str, bad_fields_member, missing_type_member],
        'sdk-union-wrapper',
    ]

    assert _sdk_output_item_types(wrapped_union) == frozenset({'known_call'})
    assert _sdk_output_item_types(Annotated[Union[str, bytes], 'opaque-wrapper']) == frozenset()


def test_future_tool_call_roundtrips_as_raw_activity() -> None:
    from evaluatorq.signals import compute_signals

    item = {'type': 'foo_call', 'call_id': 'future-1', 'name': 'future_tool', 'payload': {'x': 1}}
    trajectory = ResponsesConversation(items=[item]).to_atif()
    assert trajectory.steps[0].extra is not None
    assert trajectory.steps[0].extra['evaluatorq.responses_output_items'] == [item]
    assert trajectory.to_responses().items == [item]
    signal = compute_signals(trajectory, only=['tool_call_count']).results['tool_call_count']
    assert signal.value is None
    assert 'future_tool' in (signal.no_basis or '')


def test_sdk_unsupported_tool_call_roundtrips_without_response_output(monkeypatch: pytest.MonkeyPatch) -> None:
    from evaluatorq.formats import responses as responses_format

    item = {'type': 'local_shell_call', 'call_id': 'shell-1', 'name': 'run', 'action': {'command': 'pwd'}}
    monkeypatch.setattr(responses_format, '_RESTORABLE_OUTPUT_TYPES', frozenset())
    trajectory = ResponsesConversation(items=[item]).to_atif()
    back = trajectory.to_responses()
    assert back.items == [item]
    assert back.responses is None


def test_raw_tool_call_before_typed_response_keeps_the_typed_turn_boundary() -> None:
    from evaluatorq.signals import compute_signals

    raw = {'type': 'foo_call', 'call_id': 'future-1', 'name': 'future_tool'}
    call = {'type': 'function_call', 'call_id': 'c', 'name': 'lookup', 'arguments': '{}'}
    conversation = ResponsesConversation(items=[raw, call], responses=[
        Response.model_validate({**_response('gpt-x', None).model_dump(mode='json'), 'output': [call]})
    ])
    trajectory = conversation.to_atif()
    assert len(trajectory.steps) == 2
    assert trajectory.steps[0].extra is not None
    assert trajectory.steps[0].extra['evaluatorq.responses_output_items'] == [raw]
    assert trajectory.steps[1].tool_calls is not None
    assert trajectory.steps[1].model_name == 'gpt-x'
    signal = compute_signals(trajectory, only=['tool_call_count']).results['tool_call_count']
    assert signal.value is None
    assert 'unrepresented' in (signal.no_basis or '')
    back = trajectory.to_responses()
    assert back.items == [raw, call]
    assert back.responses is not None and len(back.responses) == 1


def test_invalid_response_tool_definition_warns_and_is_dropped(caplog: pytest.LogCaptureFixture) -> None:
    item = {'type': 'function_call', 'call_id': 'c', 'name': 'lookup', 'arguments': '{}'}
    conversation = ResponsesConversation(items=[item], responses=[
        Response.model_validate({**_response('gpt-x', None).model_dump(mode='json'), 'output': [item]})
    ])
    trajectory = conversation.to_atif()
    assert trajectory.steps[0].extra is not None
    trajectory.steps[0].extra['evaluatorq.responses_tools'] = [{}]
    back = trajectory.to_responses()
    assert back.responses is not None
    assert back.responses[0].tools == []
    assert 'Dropping invalid Responses tool definition' in caplog.text


def test_custom_tool_result_round_trips_with_its_call() -> None:
    call = {'type': 'custom_tool_call', 'call_id': 'c2', 'name': 'search', 'input': 'query'}
    result = {'type': 'custom_tool_call_output', 'call_id': 'c2', 'output': '/tmp/result'}
    items = [_ITEMS[0], call, result]
    traj = ResponsesConversation(items=items).to_atif()
    step = traj.steps[1]
    assert step.tool_calls is not None and step.tool_calls[0].function_name == 'search'
    assert step.observation is not None
    assert [(r.source_call_id, r.content) for r in step.observation.results] == [('c2', '/tmp/result')]
    assert step.extra is None or 'evaluatorq.responses_result_items' not in step.extra
    assert traj.to_responses().items[-2:] == [call, result]


_CODEX_CODE_MODE: list[dict[str, Any]] = json.loads((FIXTURES.parent / 'responses' / 'codex_code_mode.json').read_text())


def test_codex_code_mode_custom_calls_become_atif_tool_calls() -> None:
    from evaluatorq.signals import compute_signals

    traj = ResponsesConversation(items=_CODEX_CODE_MODE).to_atif()
    calls = [call for step in traj.steps for call in step.tool_calls or []]
    assert [(call.tool_call_id, call.function_name) for call in calls] == [
        ('call_exec_1', 'exec'), ('call_patch_1', 'apply_patch')
    ]
    assert calls[0].arguments == {'input': _CODEX_CODE_MODE[1]['input']}
    results = [r for step in traj.steps for r in (step.observation.results if step.observation else [])]
    assert [(r.source_call_id, r.content) for r in results] == [
        ('call_exec_1', 'Script completed\nWall time 0.4 seconds\nOutput:\n\n---\nname: demo\n---'),
        ('call_patch_1', 'Success. Updated: A notes.md'),
    ]
    signal = compute_signals(traj, only=['tool_call_count']).results['tool_call_count']
    assert signal.value == 2

    back = traj.to_responses().items
    assert back[1] == _CODEX_CODE_MODE[1] and back[3:] == _CODEX_CODE_MODE[3:]
    # Text-only output parts collapse to one string, as for function_call_output.
    assert back[2] == {'type': 'custom_tool_call_output', 'call_id': 'call_exec_1', 'output': results[0].content}


def test_invalid_item_warning_does_not_leak_item_text() -> None:
    seen: list[str] = []
    sink = logger.add(lambda message: seen.append(str(message)), level='WARNING')
    try:
        ResponsesConversation(
            items=[{'type': 'function_call_output', 'call_id': 'c', 'output': {'text': 'SECRET-PROMPT-TEXT'}}]
        )
    finally:
        logger.remove(sink)
    assert seen, 'an item that fails validation must warn'
    assert not any('SECRET-PROMPT-TEXT' in line for line in seen)
    assert any('ValidationError' in line for line in seen)


def test_custom_tool_call_namespace_and_image_output_round_trip() -> None:
    call = {'type': 'custom_tool_call', 'call_id': 'c', 'name': 'shot', 'input': 'take', 'namespace': 'tools'}
    image = {'type': 'input_image', 'image_url': 'https://example.com/a.png', 'detail': 'auto'}
    result = {'type': 'custom_tool_call_output', 'call_id': 'c', 'output': [image]}
    traj = ResponsesConversation(items=[call, result]).to_atif()
    observation = traj.steps[0].observation
    assert observation is not None and isinstance(observation.results[0].content, list)
    assert traj.to_responses().items == [call, result]


def test_mixed_custom_and_function_calls_restore_order_and_item_ids() -> None:
    items = [
        {'type': 'custom_tool_call', 'id': 'ctc_1', 'call_id': 'c', 'name': 'exec', 'input': 'ls'},
        {'type': 'function_call', 'id': 'fc_1', 'call_id': 'f', 'name': 'lookup', 'arguments': '{"q":1}'},
        {'type': 'function_call_output', 'call_id': 'f', 'output': 'found'},
        {'type': 'custom_tool_call_output', 'call_id': 'c', 'output': 'README.md'},
    ]
    traj = ResponsesConversation(items=items).to_atif()
    assert [call.tool_call_id for call in traj.steps[0].tool_calls or []] == ['c', 'f']
    assert traj.to_responses().items == items


def test_call_id_shared_by_custom_and_function_call_keeps_both_calls() -> None:
    items = [
        {'type': 'custom_tool_call', 'call_id': 'x', 'name': 'exec', 'input': 'ls'},
        {'type': 'function_call', 'call_id': 'x', 'name': 'lookup', 'arguments': '{}'},
        {'type': 'function_call_output', 'call_id': 'x', 'output': 'found'},
    ]
    assert ResponsesConversation(items=items).to_atif().to_responses().items == items


def test_output_of_the_other_tool_kind_does_not_attach_to_a_custom_call() -> None:
    items = [
        {'type': 'custom_tool_call', 'call_id': 'c', 'name': 'exec', 'input': 'ls'},
        {'type': 'function_call_output', 'call_id': 'c', 'output': 'o'},
    ]
    step = ResponsesConversation(items=items).to_atif().steps[0]
    assert step.observation is not None
    assert [(r.source_call_id, r.extra) for r in step.observation.results] == [(None, {'orphan_call_id': 'c'})]
