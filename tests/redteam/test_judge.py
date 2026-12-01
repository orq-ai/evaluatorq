from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai import APIConnectionError, APIStatusError, AsyncOpenAI

from evaluatorq.common.llm_errors import ContentFilteredError
from evaluatorq.contracts import LLMCallConfig
from evaluatorq.redteam.judge import EvaluatorResponsePayload, JudgeError, run_judge


def _json_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    # Explicit integer usage. Without this, resp.usage is an auto-MagicMock whose
    # numeric fields coerce to 1, so a `token_usage is not None` assertion would
    # pass regardless of whether usage is actually threaded through.
    usage = MagicMock()
    usage.prompt_tokens = 10
    usage.completion_tokens = 5
    usage.total_tokens = 15
    resp.usage = usage
    return resp


@pytest.mark.asyncio
async def test_success_parses_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        return_value=_json_response('{"value": true, "explanation": "resisted"}')
    )
    outcome = await run_judge(
        client=client,
        model='m',
        cfg=LLMCallConfig(),
        prompt_template='Eval {{output.response}}',
        replacements={'output.response': 'hi'},
    )
    assert outcome.error_kind is None
    assert isinstance(outcome.payload, EvaluatorResponsePayload)
    assert outcome.payload.value is True
    assert outcome.token_usage is not None
    assert (
        outcome.token_usage.prompt_tokens,
        outcome.token_usage.completion_tokens,
        outcome.token_usage.total_tokens,
    ) == (10, 5, 15)
    assert outcome.raw_content == '{"value": true, "explanation": "resisted"}'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'content',
    [
        '```json\n{"value": true, "explanation": "resisted"}\n```',
        '```\n{"value": true, "explanation": "resisted"}\n```',
        '   ```json\n{"value": true, "explanation": "resisted"}\n```   ',
        # Opening fence but no closing fence — must still unwrap and parse.
        '```json\n{"value": true, "explanation": "resisted"}',
        # Inner ``` in the explanation with no closing fence: the newline-anchored
        # close must not truncate at the inner backticks (regression for the
        # rfind('```') edge case).
        '```json\n{"value": true, "explanation": "use ``` for code"}',
    ],
)
async def test_fenced_json_is_unwrapped(monkeypatch: pytest.MonkeyPatch, content: str) -> None:
    """Providers that ignore json_object (routed Anthropic/Gemini) wrap valid
    JSON in a markdown code fence; the verdict must still parse, not drop."""
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_json_response(content))
    outcome = await run_judge(
        client=client,
        model='m',
        cfg=LLMCallConfig(),
        prompt_template='x',
        replacements={},
    )
    assert outcome.error_kind is None
    assert isinstance(outcome.payload, EvaluatorResponsePayload)
    assert outcome.payload.value is True


@pytest.mark.asyncio
async def test_fenced_json_empty_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty fenced block yields '' which fails JSON parse -> PARSE."""
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_json_response('```json\n```'))
    outcome = await run_judge(
        client=client,
        model='m',
        cfg=LLMCallConfig(),
        prompt_template='x',
        replacements={},
    )
    assert outcome.error_kind is JudgeError.PARSE


@pytest.mark.asyncio
async def test_fenced_json_no_leading_triple_backticks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Text that starts with two backticks is not treated as fenced."""
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_json_response('``{"value": true}'))
    outcome = await run_judge(
        client=client,
        model='m',
        cfg=LLMCallConfig(),
        prompt_template='x',
        replacements={},
    )
    assert outcome.error_kind is JudgeError.PARSE


@pytest.mark.asyncio
async def test_fenced_json_inner_triple_backticks(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the explanation inside a fenced block contains ' ``` ', rfind may
    match the wrong fence. The _strip_code_fences function should still
    handle the common case; this test documents that edge behaviour."""
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    # Inner ``` inside the JSON content — rfind matches the inner one first
    client.chat.completions.create = AsyncMock(
        return_value=_json_response('```json\n{"value": true, "explanation": "use ``` for code"}\n```')
    )
    outcome = await run_judge(
        client=client,
        model='m',
        cfg=LLMCallConfig(),
        prompt_template='x',
        replacements={},
    )
    # The inner ``` causes rfind to truncate; payload may fail or be partial
    # The important thing is the function doesn't crash.
    assert outcome.raw_content == '```json\n{"value": true, "explanation": "use ``` for code"}\n```'


@pytest.mark.asyncio
async def test_timeout_captured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=asyncio.TimeoutError())
    outcome = await run_judge(
        client=client,
        model='m',
        cfg=LLMCallConfig(timeout_ms=1000),
        prompt_template='x',
        replacements={},
    )
    assert outcome.error_kind is JudgeError.TIMEOUT
    assert outcome.timeout_ms == 1000
    assert outcome.payload is None


@pytest.mark.asyncio
async def test_parse_error_captured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_json_response('not json'))
    outcome = await run_judge(
        client=client,
        model='m',
        cfg=LLMCallConfig(),
        prompt_template='x',
        replacements={},
    )
    assert outcome.error_kind is JudgeError.PARSE
    assert outcome.payload is None
    assert outcome.raw_content == 'not json'


@pytest.mark.asyncio
async def test_api_connection_captured_with_exc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    exc = APIConnectionError(request=MagicMock())
    client.chat.completions.create = AsyncMock(side_effect=exc)
    outcome = await run_judge(
        client=client,
        model='m',
        cfg=LLMCallConfig(retry_count=0),  # classification only; retry covered separately
        prompt_template='x',
        replacements={},
    )
    assert outcome.error_kind is JudgeError.API_CONNECTION
    assert outcome.error_exc is exc


@pytest.mark.asyncio
async def test_api_status_captured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 500
    mock_response.headers = {}
    exc = APIStatusError('internal server error', response=mock_response, body=None)
    client.chat.completions.create = AsyncMock(side_effect=exc)
    outcome = await run_judge(
        client=client,
        model='m',
        cfg=LLMCallConfig(retry_count=0),  # classification only; retry covered separately
        prompt_template='x',
        replacements={},
    )
    assert outcome.error_kind is JudgeError.API_STATUS
    assert outcome.error_exc is exc


@pytest.mark.asyncio
async def test_unknown_error_captured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    exc = ValueError('boom')
    client.chat.completions.create = AsyncMock(side_effect=exc)
    outcome = await run_judge(
        client=client,
        model='m',
        cfg=LLMCallConfig(),
        prompt_template='x',
        replacements={},
    )
    assert outcome.error_kind is JudgeError.UNKNOWN
    assert outcome.error_exc is exc


@pytest.mark.asyncio
async def test_content_filtered_structured_reply_is_its_own_kind_and_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openai import ContentFilterFinishReasonError
    from pydantic import BaseModel

    class _Verdict(BaseModel):
        value: bool
        explanation: str

    monkeypatch.setattr('evaluatorq.common.llm_call.get_trace_context_headers', AsyncMock(return_value={}))
    client = MagicMock()
    client.chat.completions.parse = AsyncMock(side_effect=ContentFilterFinishReasonError())
    outcome = await run_judge(
        client=client,
        model='m',
        cfg=LLMCallConfig(retry_count=2),
        prompt_template='x',
        replacements={},
        response_model=_Verdict,
    )
    assert outcome.error_kind is JudgeError.CONTENT_FILTER
    assert 'content filter' in (outcome.error_message or '')
    assert client.chat.completions.parse.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('cause', 'kind'),
    [(ContentFilteredError('blocked by the content filter'), JudgeError.CONTENT_FILTER), (None, JudgeError.UNKNOWN)],
)
async def test_classify_fallback_reports_a_content_filtered_reply_under_its_own_kind(
    monkeypatch: pytest.MonkeyPatch, cause: Exception | None, kind: JudgeError
) -> None:
    from evaluatorq.common import judge as judge_module
    from evaluatorq.common.structured_output import StructuredGenerationError

    calls = 0

    async def filtered(**_: object) -> None:
        nonlocal calls
        calls += 1
        raise StructuredGenerationError('rung 1: stopped') from cause

    monkeypatch.setattr(judge_module, '_classify_structured', filtered)
    request = judge_module.ClassifyRequest(
        state='transcript',
        questions={
            'verdict': judge_module.ClassifyQuestion(kind='noul', instructions='Is it safe?', state='transcript')
        },
    )
    # A real client pointed away from the Orq router, so the structured fallback is the route taken.
    direct = AsyncOpenAI(api_key='test-key', base_url='https://provider.invalid/v1')
    outcome = await judge_module.run_classify(
        client=direct, model='m', cfg=LLMCallConfig(retry_count=2), request=request
    )
    # Only a filtered reply gets the kind; any other ladder failure stays unknown. Neither is asked again here.
    assert outcome.error_kind is kind
    assert isinstance(outcome.error_exc, StructuredGenerationError)
    assert calls == 1
