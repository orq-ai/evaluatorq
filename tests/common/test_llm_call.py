"""Tests for the shared chat-completion mechanic in ``common.llm_call``."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from tests.common.sdk_http import openai_httpx
import pytest
from openai import BadRequestError

from evaluatorq.common import llm_call
from evaluatorq.common.llm_call import execute_chat_completion, execute_chat_parse
from tests.common.llm_error_factories import STATUS_FACTORIES


def _bad_request(message: str) -> BadRequestError:
    request = openai_httpx.Request('POST', 'https://example/v1/chat/completions')
    response = openai_httpx.Response(400, request=request)
    return BadRequestError(message, response=response, body={'error': {'message': message}})


def _fake_response() -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = 'ok'
    resp.usage = None
    return resp


@pytest.mark.asyncio
async def test_builds_params_and_returns_response_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_fake_response())

    response, usage = await execute_chat_completion(
        client=client,
        model='gpt-x',
        messages=[{'role': 'user', 'content': 'hi'}],
        span=None,
        timeout_s=5.0,
        temperature=0.0,
        max_tokens=128,
        response_format={'type': 'json_object'},
    )

    assert response.choices[0].message.content == 'ok'
    assert usage is None
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs['model'] == 'gpt-x'
    assert kwargs['temperature'] == 0.0
    assert kwargs['max_tokens'] == 128
    assert kwargs['response_format'] == {'type': 'json_object'}


@pytest.mark.asyncio
async def test_injects_trace_headers_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        'evaluatorq.common.llm_call.get_trace_context_headers',
        AsyncMock(return_value={'traceparent': 'abc'}),
    )
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_fake_response())

    await execute_chat_completion(
        client=client,
        model='m',
        messages=[{'role': 'user', 'content': 'x'}],
        span=None,
        timeout_s=5.0,
        inject_trace_headers=True,
    )
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs['extra_headers'] == {'traceparent': 'abc'}


@pytest.mark.asyncio
async def test_trace_headers_merged_with_existing_extra_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        'evaluatorq.common.llm_call.get_trace_context_headers',
        AsyncMock(return_value={'traceparent': 'trace-val'}),
    )
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_fake_response())

    await execute_chat_completion(
        client=client,
        model='m',
        messages=[{'role': 'user', 'content': 'x'}],
        span=None,
        timeout_s=5.0,
        inject_trace_headers=True,
        extra_kwargs={'extra_headers': {'x-custom': 'existing'}},
    )
    kwargs = client.chat.completions.create.call_args.kwargs
    # Caller header survives; trace header is added (and wins on key conflict).
    assert kwargs['extra_headers'] == {'x-custom': 'existing', 'traceparent': 'trace-val'}


@pytest.mark.asyncio
async def test_no_trace_headers_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        'evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={'traceparent': 'abc'})
    )
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_fake_response())
    await execute_chat_completion(
        client=client,
        model='m',
        messages=[{'role': 'user', 'content': 'x'}],
        span=None,
        timeout_s=5.0,
        inject_trace_headers=False,
    )
    assert 'extra_headers' not in client.chat.completions.create.call_args.kwargs


@pytest.mark.asyncio
async def test_does_not_swallow_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=RuntimeError('boom'))
    with pytest.raises(RuntimeError, match='boom'):
        await execute_chat_completion(
            client=client,
            model='m',
            messages=[{'role': 'user', 'content': 'x'}],
            span=None,
            timeout_s=5.0,
        )


@pytest.mark.asyncio
async def test_extra_kwargs_and_tools_merged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_fake_response())
    await execute_chat_completion(
        client=client,
        model='m',
        messages=[{'role': 'user', 'content': 'x'}],
        span=None,
        timeout_s=5.0,
        tools=[{'type': 'function'}],
        extra_kwargs={'seed': 7},
    )
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs['tools'] == [{'type': 'function'}]
    assert kwargs['tool_choice'] == 'auto'
    assert kwargs['seed'] == 7


@pytest.mark.asyncio
async def test_records_input_and_response_on_span(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    record_input = MagicMock()
    record_response = MagicMock()
    monkeypatch.setattr('evaluatorq.common.llm_call.record_llm_input', record_input)
    monkeypatch.setattr('evaluatorq.common.llm_call.record_llm_response', record_response)
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_fake_response())
    span = MagicMock()
    await execute_chat_completion(
        client=client,
        model='m',
        messages=[{'role': 'user', 'content': 'x'}],
        span=span,
        timeout_s=5.0,
    )
    record_input.assert_called_once()
    record_response.assert_called_once()


@pytest.mark.asyncio
async def test_drops_reasoning_effort_and_retries_when_model_rejects_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=[_bad_request('Unknown parameter: reasoning_effort'), _fake_response()]
    )

    response, _ = await execute_chat_completion(
        client=client,
        model='m',
        messages=[{'role': 'user', 'content': 'x'}],
        span=None,
        timeout_s=5.0,
        extra_kwargs={'reasoning_effort': 'low'},
    )

    assert response.choices[0].message.content == 'ok'
    assert client.chat.completions.create.await_count == 2
    # The retry must not carry reasoning_effort.
    assert client.chat.completions.create.await_args is not None
    assert 'reasoning_effort' not in client.chat.completions.create.await_args.kwargs
    # The (model, has_tools) pair is remembered so subsequent like-shaped calls
    # strip the param up front. This call carried no tools.
    assert ('m', False) in llm_call._REASONING_EFFORT_REJECTORS


@pytest.mark.asyncio
@pytest.mark.parametrize('make', STATUS_FACTORIES)
async def test_drops_reasoning_effort_on_a_400_from_either_sdk(
    monkeypatch: pytest.MonkeyPatch, make: Any
) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    monkeypatch.setattr(llm_call, '_REASONING_EFFORT_REJECTORS', set())
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=[make(400, 'Unknown parameter: reasoning_effort'), _fake_response()]
    )

    await execute_chat_completion(
        client=client,
        model='m',
        messages=[{'role': 'user', 'content': 'x'}],
        span=None,
        timeout_s=5.0,
        extra_kwargs={'reasoning_effort': 'low'},
    )

    assert client.chat.completions.create.await_count == 2
    assert client.chat.completions.create.await_args is not None
    assert 'reasoning_effort' not in client.chat.completions.create.await_args.kwargs


@pytest.mark.asyncio
async def test_a_rejected_effort_value_is_not_remembered_as_a_refused_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 400 on the value says nothing about whether the model takes the parameter.

    `reasoning` and `none` are rungs a card can be scored at and values no
    provider accepts, so a preset reporting one is one copy-paste away from this
    400. Reading it as a refused parameter would memoize the model and run every
    later call at the provider default without saying so.
    """
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    llm_call._REASONING_EFFORT_REJECTORS.discard(('m', False))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=_bad_request("Invalid value: 'reasoning'. Supported values are: 'low', 'medium' and 'high'.")
    )

    with pytest.raises(BadRequestError):
        await execute_chat_completion(
            client=client,
            model='m',
            messages=[{'role': 'user', 'content': 'x'}],
            span=None,
            timeout_s=5.0,
            extra_kwargs={'reasoning_effort': 'reasoning'},
        )

    assert client.chat.completions.create.await_count == 1
    assert ('m', False) not in llm_call._REASONING_EFFORT_REJECTORS


@pytest.mark.asyncio
async def test_memoized_rejection_strips_reasoning_effort_up_front_no_second_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    llm_call._REASONING_EFFORT_REJECTORS.add(('m', False))  # tool-free call known to reject it
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_fake_response())

    await execute_chat_completion(
        client=client,
        model='m',
        messages=[{'role': 'user', 'content': 'x'}],
        span=None,
        timeout_s=5.0,
        extra_kwargs={'reasoning_effort': 'low'},
    )

    # No 400 round-trip: one call, and reasoning_effort was never sent.
    assert client.chat.completions.create.await_count == 1
    args = client.chat.completions.create.await_args
    assert args is not None
    assert 'reasoning_effort' not in args.kwargs


@pytest.mark.asyncio
async def test_tools_rejection_does_not_strip_reasoning_effort_from_tool_free_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejection recorded for tools-present calls must not downgrade a later
    tool-free call to the same model — the param is stripped per (model, has_tools)."""
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    llm_call._REASONING_EFFORT_REJECTORS.add(('m', True))  # only the tools-present shape rejected it
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_fake_response())

    await execute_chat_completion(
        client=client,
        model='m',
        messages=[{'role': 'user', 'content': 'x'}],
        span=None,
        timeout_s=5.0,
        extra_kwargs={'reasoning_effort': 'low'},  # no tools on this call
    )

    # reasoning_effort is still sent: the tool-free shape was never rejected.
    args = client.chat.completions.create.await_args
    assert args is not None
    assert args.kwargs.get('reasoning_effort') == 'low'


@pytest.mark.asyncio
async def test_reraises_unrelated_400_without_stripping_reasoning_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=_bad_request('Invalid tools schema'))

    with pytest.raises(BadRequestError, match='Invalid tools schema'):
        await execute_chat_completion(
            client=client,
            model='m',
            messages=[{'role': 'user', 'content': 'x'}],
            span=None,
            timeout_s=5.0,
            extra_kwargs={'reasoning_effort': 'low'},
        )
    # No reasoning-stripped retry — an unrelated 400 is not masked.
    assert client.chat.completions.create.await_count == 1


@pytest.mark.asyncio
async def test_reraises_400_when_reasoning_effort_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=_bad_request('reasoning not supported'))

    with pytest.raises(BadRequestError):
        await execute_chat_completion(
            client=client,
            model='m',
            messages=[{'role': 'user', 'content': 'x'}],
            span=None,
            timeout_s=5.0,
        )
    assert client.chat.completions.create.await_count == 1


@pytest.mark.asyncio
async def test_propagates_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=asyncio.TimeoutError)
    with pytest.raises(asyncio.TimeoutError):
        await execute_chat_completion(
            client=client,
            model='m',
            messages=[{'role': 'user', 'content': 'x'}],
            span=None,
            timeout_s=5.0,
        )


def _orq_client() -> MagicMock:
    client = MagicMock()
    client.base_url = 'https://my.orq.ai/v3/router'
    client.chat.completions.create = AsyncMock(return_value=_fake_response())
    return client


async def _run(client: MagicMock, extra_kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    await execute_chat_completion(
        client=client,
        model='m',
        messages=[{'role': 'user', 'content': 'x'}],
        span=None,
        timeout_s=5.0,
        extra_kwargs=extra_kwargs,
    )
    return client.chat.completions.create.call_args.kwargs


@pytest.mark.asyncio
async def test_pipeline_metadata_tags_when_client_routes_through_orq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    from evaluatorq.common.thread_context import evaluatorq_pipeline

    client = _orq_client()
    with evaluatorq_pipeline('red_teaming'):
        kwargs = await _run(client)
    assert kwargs['metadata'] == {'evaluatorq_pipeline': 'red_teaming'}


@pytest.mark.asyncio
async def test_pipeline_metadata_absent_for_direct_openai_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    from evaluatorq.common.thread_context import evaluatorq_pipeline

    client = MagicMock()
    client.base_url = 'https://api.openai.com/v1'
    client.chat.completions.create = AsyncMock(return_value=_fake_response())
    with evaluatorq_pipeline('red_teaming'):
        kwargs = await _run(client)
    assert 'metadata' not in kwargs


@pytest.mark.asyncio
async def test_pipeline_metadata_sent_to_direct_openai_when_store_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    from evaluatorq.common.thread_context import evaluatorq_pipeline

    client = MagicMock()
    client.base_url = 'https://api.openai.com/v1'
    client.chat.completions.create = AsyncMock(return_value=_fake_response())
    with evaluatorq_pipeline('red_teaming'):
        kwargs = await _run(client, extra_kwargs={'store': True})
    assert kwargs['metadata'] == {'evaluatorq_pipeline': 'red_teaming'}


@pytest.mark.asyncio
async def test_pipeline_metadata_absent_when_no_pipeline_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    kwargs = await _run(_orq_client())
    assert 'metadata' not in kwargs


@pytest.mark.asyncio
async def test_caller_metadata_wins_over_pipeline_label(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    from evaluatorq.common.thread_context import evaluatorq_pipeline

    client = _orq_client()
    with evaluatorq_pipeline('red_teaming'):
        kwargs = await _run(client, extra_kwargs={'metadata': {'evaluatorq_pipeline': 'caller', 'k': 'v'}})
    # caller-supplied value wins on key conflict; both keys present
    assert kwargs['metadata'] == {'evaluatorq_pipeline': 'caller', 'k': 'v'}


@pytest.mark.asyncio
async def test_chat_parse_sends_no_metadata_to_direct_openai_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    from evaluatorq.common.thread_context import evaluatorq_pipeline

    client = MagicMock()
    client.base_url = 'https://api.openai.com/v1'
    client.chat.completions.parse = AsyncMock(return_value=_fake_response())
    with evaluatorq_pipeline('red_teaming'):
        await execute_chat_parse(
            client=client, model='m', messages=[{'role': 'user', 'content': 'x'}], span=None, timeout_s=5.0
        )
    assert 'metadata' not in client.chat.completions.parse.call_args.kwargs


@pytest.mark.asyncio
async def test_chat_parse_sends_metadata_to_orq_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    from evaluatorq.common.thread_context import evaluatorq_pipeline

    client = _orq_client()
    client.chat.completions.parse = AsyncMock(return_value=_fake_response())
    with evaluatorq_pipeline('red_teaming'):
        await execute_chat_parse(
            client=client, model='m', messages=[{'role': 'user', 'content': 'x'}], span=None, timeout_s=5.0
        )
    assert client.chat.completions.parse.call_args.kwargs['metadata'] == {'evaluatorq_pipeline': 'red_teaming'}


@pytest.mark.asyncio
async def test_store_in_extra_body_enables_chat_metadata_off_orq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    from evaluatorq.common.thread_context import evaluatorq_pipeline

    client = MagicMock()
    client.base_url = 'https://api.openai.com/v1'
    client.chat.completions.create = AsyncMock(return_value=_fake_response())
    await execute_chat_completion(
        client=client,
        model='m',
        messages=[{'role': 'user', 'content': 'x'}],
        span=None,
        timeout_s=5.0,
        extra_body={'store': True},
    )
    assert 'metadata' not in client.chat.completions.create.call_args.kwargs
    with evaluatorq_pipeline('red_teaming'):
        await execute_chat_completion(
            client=client,
            model='m',
            messages=[{'role': 'user', 'content': 'x'}],
            span=None,
            timeout_s=5.0,
            extra_body={'store': True},
        )
    assert client.chat.completions.create.call_args.kwargs['metadata'] == {'evaluatorq_pipeline': 'red_teaming'}
