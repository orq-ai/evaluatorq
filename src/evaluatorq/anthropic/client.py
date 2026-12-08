"""An OpenAI-shaped facade over an Anthropic SDK client."""

from __future__ import annotations

import inspect
import weakref
from dataclasses import dataclass
from typing import Any

from loguru import logger

from evaluatorq.anthropic.convert import build_messages_request, to_chat_completion, to_parsed_chat_completion
from evaluatorq.anthropic.responses import build_responses_request, to_parsed_response, to_response
from evaluatorq.common.llm_client import LLMConfigurationError
from evaluatorq.tracing.setup import is_tracing_enabled

FALLBACK_BETA = 'server-side-fallback-2026-07-01'
_PLATFORMS_WITHOUT_FALLBACKS = ('Bedrock', 'Vertex', 'Foundry')
_SAMPLING_KEYS = ('temperature', 'top_p')
"""Sampling parameters the Anthropic SDK dropped from ``messages.create`` in 2.0."""


@dataclass
class _RefusalLog:
    """Which once-per-client warnings were logged. One instance is shared by every clone `with_options` makes."""

    logged: bool = False
    sampling_logged: bool = False


def _accepts_keyword(fn: Any, *, name: str) -> bool:
    """True when ``fn`` takes ``name`` as a keyword, or any keyword; ``True`` when its signature cannot be read."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return True
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _sdk_records_its_own_spans(client: Any) -> bool:
    """True when ``client`` is an SDK 2.x client whose own OpenTelemetry spans are on; SDK 0.x has no such spans."""
    options = getattr(client, 'open_telemetry', None)
    if not isinstance(options, dict):
        return False
    traces = options.get('traces')
    return isinstance(traces, dict) and traces.get('enabled') is True


_SPAN_WARNED: weakref.WeakSet[Any] = weakref.WeakSet()
"""SDK clients already warned about, so wrapping the same client again does not repeat the warning."""


def _warn_if_sdk_records_its_own_spans(client: Any) -> None:
    """Warn once per SDK client when evaluatorq traces and the client records a second LLM span of its own.

    Without evaluatorq tracing there is no ``chat <model>`` span for the SDK's span to duplicate, so nothing is logged.
    """
    if not is_tracing_enabled() or not _sdk_records_its_own_spans(client):
        return
    try:
        if client in _SPAN_WARNED:
            return
        _SPAN_WARNED.add(client)
    except TypeError:  # not weak-referenceable: warn without remembering it
        pass
    logger.warning(
        'This {} records its own OpenTelemetry span with token usage for every call, and evaluatorq already records '
        "the same usage on its own 'chat <model>' span, so traces show a second LLM span and count those tokens "
        'twice. Build the client with open_telemetry=False, or set ANTHROPIC_OPEN_TELEMETRY=false before creating it. '
        'Shown once per client.',
        type(client).__name__,
    )


class _Sender:
    """Sends one built request to Anthropic and logs a refusal once; shared by the Chat Completions and Responses faces."""

    def __init__(self, client: Any, refusal_log: _RefusalLog) -> None:
        self._client = client
        self._refusal_log = refusal_log

    async def send(self, request: dict[str, Any]) -> Any:
        """Send ``request`` through ``messages.create`` (or the beta endpoint for fallbacks) and return the raw Anthropic message."""
        if 'fallbacks' in request.get('extra_body', {}):
            platform = type(self._client).__name__
            hierarchy = [cls.__name__ for cls in type(self._client).__mro__]
            if any(name in cls for cls in hierarchy for name in _PLATFORMS_WITHOUT_FALLBACKS):
                raise LLMConfigurationError(
                    f'Server-side fallbacks are available on the Claude API only, not on {platform} '
                    '(Amazon Bedrock, Google Vertex AI and Microsoft Foundry). Remove extra_kwargs={"fallbacks": ...} from the LLMCallConfig.'
                )
            create = self._client.beta.messages.create
            request = self._without_unsupported_sampling(create, request=request)
            message = await create(**request, betas=[FALLBACK_BETA])
        else:
            create = self._client.messages.create
            request = self._without_unsupported_sampling(create, request=request)
            message = await create(**request)
        if message.stop_reason == 'refusal' and not self._refusal_log.logged:
            self._refusal_log.logged = True
            logger.warning(
                'The Anthropic model refused a request (stop_reason "refusal"). '
                'Server-side fallbacks can retry it on another model: pass extra_kwargs={"fallbacks": "default"} '
                "on the role's LLMCallConfig (Claude API only)."
            )
        return message

    def _without_unsupported_sampling(self, create: Any, *, request: dict[str, Any]) -> dict[str, Any]:
        """Return ``request`` without the sampling keys ``create`` does not accept, warning once per client.

        Anthropic SDK 2.x removed ``temperature`` and ``top_p`` from ``messages.create``, so passing them raises ``TypeError``. Older SDKs still take them and get them unchanged.
        """
        dropped = [key for key in _SAMPLING_KEYS if key in request and not _accepts_keyword(create, name=key)]
        if not dropped:
            return request
        if not self._refusal_log.sampling_logged:
            self._refusal_log.sampling_logged = True
            logger.warning(
                'Anthropic deprecated {} and the installed SDK no longer accepts them on messages.create, so the '
                'Anthropic adapter left {} out of the request to {}; the model uses its own sampling defaults. '
                'Shown once per client.',
                ' and '.join(dropped),
                ', '.join(f'{key}={request[key]!r}' for key in dropped),
                request.get('model', 'the model'),
            )
        return {key: value for key, value in request.items() if key not in dropped}


class _ChatCompletions:
    def __init__(self, sender: _Sender) -> None:
        self._sender = sender

    async def _send(self, params: dict[str, Any]) -> Any:
        return await self._sender.send(build_messages_request(params))

    async def create(self, **params: Any) -> Any:
        """Call ``messages.create`` and return a ``ChatCompletion``."""
        return to_chat_completion(await self._send(params))

    async def parse(self, **params: Any) -> Any:
        """Call ``messages.create`` with ``output_config.format`` and return a ``ParsedChatCompletion``."""
        completion = to_chat_completion(await self._send(params))
        return to_parsed_chat_completion(
            completion, response_format=params.get('response_format'), tools=params.get('tools')
        )


class _Chat:
    def __init__(self, sender: _Sender) -> None:
        self.completions = _ChatCompletions(sender)


class _Responses:
    def __init__(self, sender: _Sender) -> None:
        self._sender = sender

    async def create(self, **params: Any) -> Any:
        """Call ``messages.create`` and return an ``openai.types.responses.Response``."""
        return to_response(await self._sender.send(build_responses_request(params)))

    async def parse(self, *, text_format: Any, **params: Any) -> Any:
        """Like ``create`` with ``text.format`` built from ``text_format``; returns a ``ParsedResponse`` with ``output_parsed``."""
        request = build_responses_request(params, text_format=text_format)
        return to_parsed_response(await self._sender.send(request), text_format=text_format, tools=params.get('tools'))


class _Embeddings:
    @property
    def create(self) -> Any:
        raise NotImplementedError(
            'Anthropic has no embeddings API. Pass an OpenAI-compatible client as embedding_client= '
            '(Insights) to embed text.'
        )


def _creates_asynchronously(create: Any) -> bool:
    """True when ``messages.create`` is a coroutine function; the SDK wraps it in a plain function, so look through ``__wrapped__``."""
    try:
        return inspect.iscoroutinefunction(inspect.unwrap(create))
    except ValueError:
        return False


class AnthropicLLMClient:
    """Wraps ``AsyncAnthropic``, ``AsyncAnthropicBedrock``, ``AsyncAnthropicVertex`` or ``AsyncAnthropicFoundry``.

    Exposes the attributes evaluatorq reads from an ``AsyncOpenAI`` client: ``chat.completions.create`` and ``parse``, ``responses.create`` and ``parse``, ``base_url``, ``api_key``, ``max_retries``, ``with_options`` and ``close``.
    """

    evaluatorq_provider = 'anthropic'
    api_key = None

    def __init__(self, client: Any, *, _refusal_log: _RefusalLog | None = None, _warn_sdk_spans: bool = True) -> None:
        if not hasattr(getattr(client, 'messages', None), 'create'):
            raise TypeError(
                f'AnthropicLLMClient needs an Anthropic SDK client with messages.create, got {type(client).__name__}.'
            )
        if not _creates_asynchronously(client.messages.create):
            raise TypeError(
                f'AnthropicLLMClient needs an async Anthropic client, got {type(client).__name__}. '
                'Use AsyncAnthropic, AsyncAnthropicBedrock, AsyncAnthropicVertex or AsyncAnthropicFoundry.'
            )
        self._client = client
        if _refusal_log is None and _warn_sdk_spans:
            # A `with_options` clone shares its parent's log; only a newly wrapped client is checked.
            _warn_if_sdk_records_its_own_spans(client)
        self._refusal_log = _refusal_log if _refusal_log is not None else _RefusalLog()
        sender = _Sender(client, self._refusal_log)
        self.chat = _Chat(sender)
        self.responses = _Responses(sender)
        self.embeddings = _Embeddings()

    @property
    def base_url(self) -> Any:
        return getattr(self._client, 'base_url', None)

    @property
    def max_retries(self) -> Any:
        return getattr(self._client, 'max_retries', 0)

    def with_options(self, **kwargs: Any) -> AnthropicLLMClient:
        """Wrap ``client.with_options(**kwargs)``; the wrapped client is never mutated."""
        return AnthropicLLMClient(self._client.with_options(**kwargs), _refusal_log=self._refusal_log)

    async def close(self) -> None:
        closer = getattr(self._client, 'close', None)
        if closer is None:
            return
        result = closer()
        if inspect.isawaitable(result):
            await result


def wrap_anthropic_client(client: Any) -> AnthropicLLMClient:
    """Return ``client`` as an `AnthropicLLMClient`; an already-wrapped client is returned unchanged."""
    if isinstance(client, AnthropicLLMClient):
        return client
    return AnthropicLLMClient(client)
