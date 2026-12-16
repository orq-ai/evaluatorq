"""Provider fallback diagnostics must not echo request content into logs."""

from __future__ import annotations

from tests.common.sdk_http import openai_httpx

from openai import BadRequestError

from evaluatorq.common.structured_output import _rejection_message


def test_rejection_message_names_schema_clue_without_logging_provider_body() -> None:
    secret = 'private customer transcript\nFAKE LOG ENTRY'
    error = BadRequestError(
        'invalid request',
        response=openai_httpx.Response(400, request=openai_httpx.Request('POST', 'https://llm.test/v1')),
        body={'error': {'message': f'Invalid schema for response_format: oneOf is not permitted. {secret}'}},
    )

    diagnostic = _rejection_message(error)

    assert diagnostic == 'schema uses oneOf, which the provider rejected'
    assert secret not in diagnostic
