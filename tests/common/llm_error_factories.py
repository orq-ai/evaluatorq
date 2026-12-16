"""Builders for LLM SDK errors from both the OpenAI and the Anthropic SDK, so a test can run against each."""

from __future__ import annotations

import anthropic
from tests.common.sdk_http import openai_httpx
import httpx2
import openai

# Each SDK checks the type it is handed. The OpenAI SDK's library depends on its version (see sdk_http); the
# Anthropic SDK is built on httpx2.
_REQUEST = openai_httpx.Request('POST', 'https://example.test/v1')
_ANTHROPIC_REQUEST = httpx2.Request('POST', 'https://example.test/v1')


def _response(code: int) -> openai_httpx.Response:
    return openai_httpx.Response(code, request=_REQUEST)


def _anthropic_response(code: int) -> httpx2.Response:
    return httpx2.Response(code, request=_ANTHROPIC_REQUEST)


def openai_status(code: int, message: str = 'boom') -> openai.APIStatusError:
    cls = openai.BadRequestError if code == 400 else openai.APIStatusError
    return cls(message, response=_response(code), body=None)


def anthropic_status(code: int, message: str = 'boom') -> anthropic.APIStatusError:
    cls = anthropic.BadRequestError if code == 400 else anthropic.APIStatusError
    return cls(message, response=_anthropic_response(code), body=None)


def openai_connection() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=_REQUEST)


def anthropic_connection() -> anthropic.APIConnectionError:
    return anthropic.APIConnectionError(request=_ANTHROPIC_REQUEST)


def openai_timeout() -> openai.APITimeoutError:
    return openai.APITimeoutError(request=_REQUEST)


def anthropic_timeout() -> anthropic.APITimeoutError:
    return anthropic.APITimeoutError(request=_ANTHROPIC_REQUEST)


STATUS_FACTORIES = [openai_status, anthropic_status]
CONNECTION_FACTORIES = [openai_connection, anthropic_connection]
# APITimeoutError subclasses APIConnectionError in both SDKs, so only clause order tells a timeout from a connection error.
TIMEOUT_FACTORIES = [openai_timeout, anthropic_timeout]
