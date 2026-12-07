"""Domain-neutral chat-completion mechanic shared by the redteam judge and the
simulation BaseAgent.

Owns ONLY: params assembly, input/response span recording, W3C trace-header
injection, the timed ``create`` call, and token-usage extraction. Does NOT own the
span (caller opens its own domain ``with_llm_span`` and passes it in), retry (caller
wraps with ``with_retry`` if desired), or parsing/result-shaping.

``extra_body`` is a **dedicated parameter, not an ``extra_kwargs`` key**. It carries
the Orq router body (retry policy, thread/memory ids), which is owned by the call
site, so `check_reserved_keys` rejects it inside ``extra_kwargs`` — a user routing
it through there would silently replace the router body rather than add to it.
Pass the call-site body as ``extra_body=`` and user options as ``extra_kwargs=``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any, Literal, cast

from evaluatorq.common.cli_oauth import DECISIONS_PATH
from evaluatorq.common.llm_client import as_llm_client, client_routes_through_orq
from evaluatorq.common.llm_errors import (
    BAD_REQUEST_ERRORS,
    CONTENT_FILTER_FINISH_ERRORS,
    ContentFilteredError,
    error_text,
)
from evaluatorq.common.llm_limit import llm_slot
from evaluatorq.common.model_catalogue import price_usage
from evaluatorq.common.model_input import classifier_question_wire_payloads
from evaluatorq.common.responses import responses_text_config
from evaluatorq.common.thread_context import pipeline_metadata
from evaluatorq.common.tracing import (
    get_trace_context_headers,
    record_llm_input,
    record_llm_response,
    record_token_usage,
)
from evaluatorq.contracts import (
    _RESERVED_COMPLETION_KEYS,
    _RESERVED_RESPONSES_KEYS,
    TokenUsage,
    check_reserved_keys,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Mapping

    from openai import AsyncOpenAI
    from openai.types.chat import ChatCompletion, ParsedChatCompletion
    from opentelemetry.trace import Span
    from pydantic import BaseModel

    from evaluatorq.common.judge import ClassifyQuestion, ClassifyRequest

logger = logging.getLogger(__name__)

# (model, has_tools) pairs that 400 on `reasoning_effort` (e.g. gpt-5.4-mini on
# /v1/chat/completions rejects it only when function tools are present).
# Populated on the first rejection so we strip the param up front thereafter
# instead of re-paying a 400 + retry — and an orphaned error trace — on every
# subsequent call. Keyed on has_tools too: a tools-only rejection must not strip
# reasoning_effort from a later tool-free call that would accept it.
# ponytail: process-lifetime set, fine for a CLI run; not persisted across processes.
_REASONING_EFFORT_REJECTORS: set[tuple[str, bool]] = set()

# Same idea for the Responses API, where the reasoning param is the nested
# `reasoning={'effort': ...}` block rather than the flat `reasoning_effort`.
# Kept as a separate memo so the two param shapes never cross-strip.
_RESPONSES_REASONING_REJECTORS: set[tuple[str, bool]] = set()

# Triples already announced at WARNING: the first strip is news, later ones are
# noise on a long run and drop to DEBUG.
_ANNOUNCED_STRIPS: set[tuple[str, str, bool]] = set()


def reset_reasoning_rejectors() -> None:
    """Clear the process-lifetime rejection memos; exists for test isolation."""
    _REASONING_EFFORT_REJECTORS.clear()
    _RESPONSES_REASONING_REJECTORS.clear()
    _ANNOUNCED_STRIPS.clear()


def _reasoning_key(model: str, params: dict[str, Any]) -> tuple[str, bool]:
    """Memo key: the model paired with whether this call carries function tools."""
    return (model, bool(params.get('tools')))


def _announce_strip(endpoint: str, model: str, key: tuple[str, bool], field: str) -> None:
    """Say that a configured reasoning setting was dropped before the call.

    Silence here is what made the memo a trap: the 400 warns once, and every call
    afterwards runs at the provider default while the user still believes their
    configured effort is in force (and a pre-flight check that inspected the
    request would report it as sent). Warn the first time for each
    (endpoint, model, has_tools) key, then debug — a per-call warning across a
    long run is noise, not signal.
    """
    announce_key = (endpoint, model, key[1])
    if announce_key in _ANNOUNCED_STRIPS:
        logger.debug('Model %s: %s stripped again (known rejector, tools=%s)', model, field, key[1])
        return
    _ANNOUNCED_STRIPS.add(announce_key)
    logger.warning(
        'Model %s previously rejected %s (tools=%s); stripping it up front — this call runs at '
        'the provider default effort, not the configured one',
        model,
        field,
        key[1],
    )


def _strip_known_rejected_reasoning(model: str, params: dict[str, Any]) -> None:
    """Drop `reasoning_effort` before the call if this (model, has_tools) rejected it.

    Logs whenever it actually removes the parameter (see `_announce_strip`); a
    call that never carried one degrades nothing and stays quiet.
    """
    key = _reasoning_key(model, params)
    if key in _REASONING_EFFORT_REJECTORS and params.pop('reasoning_effort', None) is not None:
        _announce_strip('chat_completions', model, key, 'reasoning_effort')


# What a provider says when it does not take the parameter at all, as opposed to
# not taking the value it was handed.
_UNSUPPORTED_PARAMETER_MARKERS = ('unsupported', 'not supported', 'unrecognized', 'unknown parameter')


def _is_reasoning_effort_rejection(params: dict[str, Any], exc: BaseException) -> bool:
    """True if `exc` is the reasoning_effort-unsupported 400 for this call.

    A rejected value is not an unsupported parameter, and only the second one is
    a fact about the model worth remembering. Any 400 mentioning reasoning used
    to satisfy this, so `reasoning_effort='reasoning'` (a rung some cards are
    scored at, which no provider accepts as an argument) came back as "invalid
    value", was read as the model refusing the parameter, and memoized it in
    `_REASONING_EFFORT_REJECTORS` for the rest of the process: one wasted retry,
    then every later call to that model silently at the provider default while
    the caller believes it is running where it configured.
    """
    err_body = error_text(exc)
    if 'reasoning_effort' not in params or 'reasoning' not in err_body:
        return False
    return any(marker in err_body for marker in _UNSUPPORTED_PARAMETER_MARKERS)


def strip_known_rejected_responses_reasoning(model: str, params: dict[str, Any]) -> None:
    """Drop the Responses `reasoning` block up front if this model already rejected it.

    Mirrors ``_strip_known_rejected_reasoning`` for the Responses API so a
    non-reasoning model (e.g. gpt-4o-mini) pays the 400 + retry once per process
    instead of on every judge / user-simulator call. Announces the strip on the
    same first-warning-then-debug schedule, for the same reason: a silently
    downgraded call looks identical to one that honoured the request.
    """
    key = _reasoning_key(model, params)
    if key in _RESPONSES_REASONING_REJECTORS and params.pop('reasoning', None) is not None:
        _announce_strip('responses', model, key, 'the reasoning block')


def is_responses_reasoning_rejection(params: dict[str, Any], exc: BaseException) -> bool:
    """True if ``exc`` is the reasoning-unsupported 400 for this Responses call."""
    err_body = error_text(exc)
    return 'reasoning' in params and 'reasoning' in err_body


def remember_responses_reasoning_rejection(model: str, params: dict[str, Any]) -> None:
    """Memoize that ``model`` (with this tool shape) rejects the Responses reasoning block."""
    _RESPONSES_REASONING_REJECTORS.add(_reasoning_key(model, params))


def apply_pipeline_metadata(
    params: dict[str, Any],
    *,
    client: Any,
    api: Literal['chat', 'responses'],
) -> None:
    """Tag the request with the active run surface and run id via ``metadata``.

    Mutates ``params`` in place; no-op when no run is bound. Caller-supplied
    metadata wins on key conflict. Added only when ``client`` routes through the Orq
    router or ``store`` is on, read from ``params['store']``, then
    ``params['extra_body']['store']``, then the API default (off for Chat Completions,
    on for Responses). Chat Completions defaults to ``store=false`` and rejects
    ``metadata`` then with a 400. ``store`` is never set for the caller, because that
    would keep attacker and target conversations at the provider.
    """
    if not client_routes_through_orq(client):
        if 'store' in params:
            store = params['store']
        else:
            body = params.get('extra_body') or {}
            store = body.get('store', api == 'responses')
        if not store:
            return
    md = pipeline_metadata()
    if md:
        params['metadata'] = {**md, **(params.get('metadata') or {})}


async def apply_trace_headers(params: dict[str, Any]) -> None:
    """Merge the active trace context into ``params['extra_headers']`` in place.

    Merge, don't overwrite: a caller may have supplied extra_headers via
    extra_kwargs. Trace headers win on conflict. No-op when no trace is bound.
    """
    headers = await get_trace_context_headers()
    if headers:
        params['extra_headers'] = {**(params.get('extra_headers') or {}), **headers}


async def _bounded_call(request: Awaitable[Any], timeout_s: float) -> Any:
    """Await one provider request holding an LLM slot.

    ``request`` must be an un-awaited coroutine so no work starts before the slot is
    held. The timeout runs inside the slot, so queueing never counts against it.
    """
    async with llm_slot():
        return await asyncio.wait_for(request, timeout=timeout_s)


async def execute_chat_completion(
    *,
    client: AsyncOpenAI,
    model: str,
    messages: list[dict[str, Any]],
    span: Span | None,
    timeout_s: float,
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_completion_tokens: int | None = None,
    reasoning_effort: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    response_format: dict[str, Any] | None = None,
    inject_trace_headers: bool = True,
    extra_body: dict[str, Any] | None = None,
    extra_kwargs: dict[str, Any] | None = None,
) -> tuple[ChatCompletion, TokenUsage | None]:
    """Execute one Chat Completions call. Records input/response on ``span``.

    Returns the raw response and the token-usage delta (or None). Exceptions
    propagate — the caller owns retry and error policy. A raw Anthropic SDK
    client is wrapped here (`as_llm_client`), as in the other executors.
    """
    client = as_llm_client(client)
    params: dict[str, Any] = {'model': model, 'messages': messages}
    if temperature is not None:
        params['temperature'] = temperature
    if max_tokens is not None:
        params['max_tokens'] = max_tokens
    if max_completion_tokens is not None:
        params['max_completion_tokens'] = max_completion_tokens
    if reasoning_effort:
        params['reasoning_effort'] = reasoning_effort
    if tools:  # truthiness (not `is not None`) for parity with BaseAgent
        params['tools'] = tools
        params['tool_choice'] = 'auto'
    if response_format is not None:
        params['response_format'] = response_format
    if extra_body:
        params['extra_body'] = extra_body
    if extra_kwargs:
        check_reserved_keys(extra_kwargs, _RESERVED_COMPLETION_KEYS)
        params.update(extra_kwargs)

    _strip_known_rejected_reasoning(model, params)
    apply_pipeline_metadata(params, client=client, api='chat')

    record_llm_input(span, messages)

    if inject_trace_headers:
        await apply_trace_headers(params)

    try:
        response = await _bounded_call(client.chat.completions.create(**params), timeout_s)
    except BAD_REQUEST_ERRORS as exc:
        # "where possible": endpoints that don't support reasoning_effort 400 on
        # it — drop the param and retry once rather than failing the call. Gate on
        # the error body so an unrelated 400 (bad tools schema, context length, …)
        # isn't silently masked by a reasoning-stripped retry. Remember the model
        # so later calls strip the param up front (see _strip_known_rejected_reasoning).
        if not _is_reasoning_effort_rejection(params, exc):
            raise
        _REASONING_EFFORT_REJECTORS.add(_reasoning_key(model, params))
        logger.warning('Model %s rejected reasoning_effort; dropping it and retrying once', model)
        params.pop('reasoning_effort', None)
        response = await _bounded_call(client.chat.completions.create(**params), timeout_s)
    record_llm_response(span, response)
    # The Orq router prices Responses but not Chat Completions, so usage here carries
    # tokens only; price it from the model catalogue (RES-1295).
    return response, await price_usage(
        TokenUsage.from_completion(response), model, client, served_model=getattr(response, 'model', None)
    )


async def execute_chat_parse(
    *,
    client: AsyncOpenAI,
    model: str,
    messages: list[dict[str, Any]],
    span: Span | None,
    timeout_s: float,
    response_model: type[BaseModel] | None = None,
    temperature: float | None = None,
    max_completion_tokens: int | None = None,
    reasoning_effort: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any | None = None,
    inject_trace_headers: bool = True,
    extra_body: dict[str, Any] | None = None,
    extra_kwargs: dict[str, Any] | None = None,
) -> tuple[ParsedChatCompletion[Any], TokenUsage | None]:
    """Execute one structured Chat Completions call via ``.parse``.

    Mirrors `execute_chat_completion` (span recording, trace headers,
    reasoning_effort drop-retry) but routes through ``client.chat.completions.parse``
    with a Pydantic ``response_model``. The parsed object is available on
    ``response.choices[0].message.parsed`` (or ``.refusal``).

    A reply the provider content-filtered raises `llm_errors.ContentFilteredError`
    and is not retried here.

    ``response_model`` is optional so a caller can use ``.parse`` for its *tool*
    validation alone: `common.structured_output`'s forced-tool rung sends
    ``tools`` + a named ``tool_choice`` and **no** ``response_format``, because a
    provider that rejected the schema form is exactly the one being worked
    around. ``tool_choice`` is passed verbatim rather than defaulted to
    ``'auto'`` (as `execute_chat_completion` does) — that rung's whole point is
    naming the function. The SDK then fills
    ``message.tool_calls[0].function.parsed_arguments`` where it can.
    """
    client = as_llm_client(client)
    params: dict[str, Any] = {'model': model, 'messages': messages}
    if response_model is not None:
        params['response_format'] = response_model
    if tools:
        params['tools'] = tools
    if tool_choice is not None:
        params['tool_choice'] = tool_choice
    if temperature is not None:
        params['temperature'] = temperature
    if max_completion_tokens is not None:
        params['max_completion_tokens'] = max_completion_tokens
    if reasoning_effort:
        params['reasoning_effort'] = reasoning_effort
    if extra_body:
        params['extra_body'] = extra_body
    if extra_kwargs:
        check_reserved_keys(extra_kwargs, _RESERVED_COMPLETION_KEYS)
        params.update(extra_kwargs)

    _strip_known_rejected_reasoning(model, params)
    apply_pipeline_metadata(params, client=client, api='chat')

    record_llm_input(span, messages)

    if inject_trace_headers:
        await apply_trace_headers(params)

    async def _parse() -> ParsedChatCompletion[Any]:
        try:
            return await _bounded_call(client.chat.completions.parse(**params), timeout_s)
        except CONTENT_FILTER_FINISH_ERRORS as exc:
            # No retry here: the caller owns the single retry layer.
            msg = f'the content filter of model {model!r} blocked the structured reply'
            raise ContentFilteredError(msg) from exc

    try:
        response = await _parse()
    except BAD_REQUEST_ERRORS as exc:
        if not _is_reasoning_effort_rejection(params, exc):
            raise
        _REASONING_EFFORT_REJECTORS.add(_reasoning_key(model, params))
        logger.warning('Model %s rejected reasoning_effort; dropping it and retrying once', model)
        params.pop('reasoning_effort', None)
        response = await _parse()
    record_llm_response(span, response)
    return response, await price_usage(
        TokenUsage.from_completion(response), model, client, served_model=getattr(response, 'model', None)
    )


def _build_response_params(
    *,
    model: str,
    messages: list[dict[str, Any]],
    response_model: type[BaseModel] | None,
    response_text_format: type[BaseModel] | None,
    temperature: float | None,
    max_output_tokens: int | None,
    reasoning_effort: str | None,
    instructions: str | None,
    tools: list[dict[str, Any]] | None,
    extra_body: dict[str, Any] | None,
    extra_kwargs: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble the Responses API call parameters for `execute_response`.

    Not routed through `LLMCallConfig.request_params`: this helper takes loose
    scalars rather than a config, and the only way to borrow that builder would
    be to fabricate a config whose ``max_tokens`` sentinel is then popped back
    out of the result. The reserved-key guard the config exists to enforce is
    called directly here instead, on the same ``_RESERVED_RESPONSES_KEYS`` set.

    ``extra_kwargs`` is applied last, so caller-supplied values win. The one
    value that cannot win is ``temperature: None``, which is dropped rather
    than sent as an explicit null — the rule ``request_params`` owns, restated
    here because this helper does not call it.
    """
    params: dict[str, Any] = {'model': model, 'input': messages}
    if instructions is not None:
        params['instructions'] = instructions
    if tools:
        params['tools'] = tools
    if temperature is not None:
        params['temperature'] = temperature
    if max_output_tokens is not None:
        params['max_output_tokens'] = max_output_tokens
    if reasoning_effort:
        params['reasoning'] = {'effort': reasoning_effort}
    if extra_body:
        params['extra_body'] = extra_body
    if extra_kwargs:
        check_reserved_keys(extra_kwargs, _RESERVED_RESPONSES_KEYS)
        params.update(extra_kwargs)
    if 'temperature' in params and params['temperature'] is None:
        # Same rule `LLMCallConfig.request_params` applies, restated because
        # this helper does not route through it: temperature=None means "leave
        # it unset", not "send null" — the provider rejects an explicit null,
        # and reasoning models reject the parameter at all.
        del params['temperature']

    if response_model is not None and response_text_format is not None:
        raise ValueError('response_model and response_text_format are mutually exclusive')
    if response_text_format is not None:
        params['text'] = responses_text_config(response_text_format)
    return params


async def execute_response(
    *,
    client: AsyncOpenAI,
    model: str,
    messages: list[dict[str, Any]],
    span: Span | None,
    timeout_s: float,
    response_model: type[BaseModel] | None = None,
    response_text_format: type[BaseModel] | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    reasoning_effort: str | None = None,
    instructions: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    inject_trace_headers: bool = True,
    record_input: bool = True,
    extra_body: dict[str, Any] | None = None,
    extra_kwargs: dict[str, Any] | None = None,
) -> tuple[Any, TokenUsage | None]:
    """Execute one Responses API call — ``.parse`` with a ``response_model``, else ``.create``.

    Set ``response_text_format`` to send a model's strict JSON schema while
    returning the raw ``.create()`` response. This is useful when the caller
    must inspect response completion metadata before validating the payload
    (the SDK's ``.parse()`` can validate and raise before returning it).

    The Responses counterpart of `execute_chat_completion`. Preferred for
    judges because the Orq router prices this endpoint and not Chat Completions:
    ``usage`` comes back with ``input_cost``/``output_cost``/``total_cost``
    already filled in, so the ``price_usage`` call below is a no-op on the Orq
    path and only covers a non-Orq endpoint or an unpriced model (RES-1295).

    ``messages`` are passed straight through as Responses ``input`` items. The
    judge legs leave ``instructions`` unset and let the system entry ride along
    as a message, which keeps prompt assembly identical across both endpoints;
    the simulation agents set it, because the Responses endpoint is the only one
    they speak.

    Set ``record_input=False`` when the caller records its own input on the span
    — a caller holding the pre-render `Message` objects can put readable text
    there, where the wire payload's ``output_text`` parts would `str()` into a
    Python repr (see CLAUDE.md's ``content_to_text`` row).
    """
    client = as_llm_client(client)
    params = _build_response_params(
        model=model,
        messages=messages,
        response_model=response_model,
        response_text_format=response_text_format,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        instructions=instructions,
        tools=tools,
        extra_body=extra_body,
        extra_kwargs=extra_kwargs,
    )

    strip_known_rejected_responses_reasoning(model, params)
    apply_pipeline_metadata(params, client=client, api='responses')

    if record_input:
        record_llm_input(span, messages)

    if inject_trace_headers:
        await apply_trace_headers(params)

    async def _call() -> Any:
        if response_model is not None:
            return await _bounded_call(client.responses.parse(text_format=response_model, **params), timeout_s)
        return await _bounded_call(client.responses.create(**params), timeout_s)

    try:
        response = await _call()
    except BAD_REQUEST_ERRORS as exc:
        # Same drop-and-retry-once contract as the chat path, for the Responses
        # `reasoning` block. An unrelated 400 propagates to the caller.
        if not is_responses_reasoning_rejection(params, exc):
            raise
        remember_responses_reasoning_rejection(model, params)
        logger.warning('Model %s rejected the reasoning block; dropping it and retrying once', model)
        params.pop('reasoning', None)
        response = await _call()
    record_llm_response(span, response)
    # Priced by the router; price_usage is a no-op unless it came back unpriced
    # (a non-Orq endpoint, or a model the router does not price).
    return response, await price_usage(
        TokenUsage.extract(getattr(response, 'usage', None), calls=1),
        model,
        client,
        served_model=getattr(response, 'model', None),
    )


def classify_request_body(
    model: str,
    state: dict[str, Any] | str | list[Any],
    questions: Mapping[str, ClassifyQuestion],
) -> dict[str, Any]:
    """Build the exact body sent to the Orq ``/decisions`` endpoint."""
    return {'model': model, 'state': state, 'questions': classifier_question_wire_payloads(questions)}


async def execute_classify(
    *,
    client: AsyncOpenAI,
    model: str,
    question: ClassifyQuestion | None = None,
    request: ClassifyRequest | None = None,
    span: Span | None,
    timeout_s: float,
    inject_trace_headers: bool = True,
) -> tuple[Any, TokenUsage | None]:
    """Execute one Orq router ``/decisions`` call and return the decoded reply plus its usage.

    Pass exactly one of ``question`` for the single-question form or ``request``
    for the multi-question form. The request's state is used for every question.

    The decisions endpoint has no SDK method, so this is the one sanctioned
    ``client.post`` in the package — it owns the same things the chat and
    Responses executors own and nothing more: the bounded call, trace-header
    injection, span input/output recording and usage extraction. The reply is
    returned as the decoded wire payload, unvalidated; shaping it into
    `ClassifyResponse` belongs to the caller, the same way this module hands the
    chat and Responses executors' replies back unparsed.

    ``cast_to=object`` rather than a pydantic model: the SDK refuses a plain
    pydantic model (``TypeError: Pydantic models must subclass our base model
    type``) and would only ``model_construct`` it anyway, leaving the nested
    answers as raw dicts.

    Usage is read off ``payload['usage']`` when the payload is a mapping; anything
    else — including a ``usage`` block present but unreadable — is a reply shape this
    executor cannot price. It warns and returns a zero-token usage marker with one
    unpriced call while leaving **no** ``gen_ai.usage.*`` attribute on the span. The
    marker keeps aggregate cost coverage honest; zeros on the span would instead read
    as a genuinely free call. This leg therefore passes ``record_usage=False`` to
    `record_llm_response` and records usage itself only when it parsed.

    **Retry.** None here. The single retry layer on this path is ``run_judge``'s
    ``with_retry``, which is why the client arrives with ``max_retries=0``.
    """
    if (question is None) == (request is None):
        raise ValueError('execute_classify requires exactly one of question= or request=')

    if question is not None:
        questions = {'verdict': question}
        state = question.state
    else:
        request = cast('ClassifyRequest', request)
        questions = request.questions
        state = request.state
    # No `apply_pipeline_metadata` here: the wire contract accepts only model, state and
    # questions, so a metadata block is an unknown key on a body the router validates strictly.
    body = classify_request_body(model, state, questions)
    wire_questions = body['questions']

    # `apply_trace_headers` merges into `params['extra_headers']`, the SDK's
    # per-method spelling; `post` takes the same headers under `options`.
    params: dict[str, Any] = {}
    if inject_trace_headers:
        await apply_trace_headers(params)
    options: dict[str, Any] = {}
    trace_headers = params.get('extra_headers')
    if trace_headers:
        options['headers'] = trace_headers

    # The rubric rides on the span as a system message, mirroring what the prompted
    # legs record: a trace reader who sees only the state cannot tell what the decision model was
    # asked, and the question is the half of the call the caller authored.
    single_question = question
    if single_question is None and len(questions) == 1 and 'verdict' in questions:
        single_question = questions['verdict']
    system_content = (
        {'instructions': single_question.instructions, 'criteria': single_question.criteria}
        if single_question is not None
        else {'questions': wire_questions}
    )
    record_llm_input(
        span,
        [
            {'role': 'system', 'content': json.dumps(system_content, default=str)},
            {'role': 'user', 'content': json.dumps(state, default=str)},
        ],
    )
    payload = await _bounded_call(
        client.post(DECISIONS_PATH, cast_to=object, body=body, options=cast('Any', options)),
        timeout_s,
    )
    # `record_llm_response` is duck-typed (its `_field` helper reads dicts as well as
    # objects), so the decoded payload records `gen_ai.response.model`/id exactly as
    # the chat and Responses executors do. The classify reply has neither `choices`
    # nor `output`, so the body is passed as `output_content` — nothing else would
    # record it. Usage is recorded separately, below: with `record_usage=True` an
    # unreadable `usage` block records zeros, which on this path would contradict the
    # unpriced reading the executor returns.
    record_llm_response(span, payload, output_content=json.dumps(payload, default=str), record_usage=False)
    usage_block = payload.get('usage') if isinstance(payload, dict) else None
    usage = TokenUsage.extract(usage_block, calls=1)
    if usage is None:
        # Not recorded at all: a call with no readable usage is unpriced, and
        # `gen_ai.usage.*` zeros on the span would read as a genuinely free call.
        logger.warning(
            'Classify %s reply carried no readable usage block; the call stays unpriced and its span records no usage',
            model,
        )
        return payload, TokenUsage(calls=1, priced_calls=0)
    record_token_usage(span, usage=usage, calls=0)
    served = payload.get('model') if isinstance(payload, dict) else None
    # Priced by the router; price_usage is a no-op unless it came back unpriced.
    return payload, await price_usage(usage, model, client, served_model=served)
