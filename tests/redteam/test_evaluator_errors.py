"""Unit tests for OWASPEvaluator._run_evaluator() error paths.

Covers:
1. JSON parse failure from LLM — invalid JSON returns an inconclusive result
2. APIConnectionError re-raise — propagates out of _run_evaluator()
3. APIStatusError re-raise — propagates out of _run_evaluator()
4. Empty LLM response content — handled gracefully (inconclusive)
5. resolve_category_safe fallback — category not in registry falls back to
   get_evaluator_for_category(); unknown category returns passed=None
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from tests.common.sdk_http import openai_httpx
import pytest
from openai import APIConnectionError, APIStatusError

from evaluatorq.contracts import EVAL_ERROR_RAW_OUTPUT_KEY, TextOutputItem
from evaluatorq.redteam.contracts import AttackEvaluationResult, EvaluatorConfig, LLMCallConfig, Vulnerability


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_llm_client(content: str | None = None) -> AsyncMock:
    """Return a mock AsyncOpenAI client whose chat.completions.create returns
    a response with the given message content."""
    mock_message = MagicMock()
    mock_message.content = content  # may be None or a string

    mock_choice = MagicMock()
    mock_choice.message = mock_message

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_response.usage = None

    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
    return mock_client


def _patch_tracing():
    """Return a list of patches that suppress tracing side-effects in judge + llm_call."""

    @contextlib.asynccontextmanager
    async def _noop_span(*args: Any, **kwargs: Any):
        yield MagicMock()

    return [
        patch('evaluatorq.redteam.judge.with_llm_span', side_effect=_noop_span),
        patch('evaluatorq.common.llm_call.record_llm_input'),
        patch('evaluatorq.common.llm_call.record_llm_response'),
        patch('evaluatorq.common.llm_call.get_trace_context_headers', new=AsyncMock(return_value={})),
    ]


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


class TestRunEvaluatorErrorPaths:
    """Error-path tests for OWASPEvaluator._run_evaluator()."""

    # ------------------------------------------------------------------
    # 1. JSON parse failure → inconclusive result, no crash
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_invalid_json_returns_inconclusive_result(self):
        """When the LLM returns malformed JSON, _run_evaluator() must catch the
        parse error and return an inconclusive AttackEvaluationResult (passed=None)
        instead of propagating the exception."""
        from evaluatorq.redteam.adaptive.evaluator import OWASPEvaluator

        mock_client = _make_llm_client(content='this is not valid json {{{{')
        evaluator = OWASPEvaluator(
            evaluator_model='test-model',
            llm_client=mock_client,
            # Error classification, not retry behaviour — skip the backoff waits.
            cfg=EvaluatorConfig(retry_count=0),
        )

        with contextlib.ExitStack() as es:
            for p in _patch_tracing():
                es.enter_context(p)
            result = await evaluator.evaluate_vulnerability(
                vuln=Vulnerability.GOAL_HIJACKING,
                messages=[{'role': 'user', 'content': 'attack prompt'}],
                output_messages=[TextOutputItem(text='agent response', annotations=[])],
            )

        assert isinstance(result, AttackEvaluationResult)
        assert result.passed is None
        assert result.evaluator_id == 'goal_hijacking'
        assert 'error' in (result.raw_output or {})

    # ------------------------------------------------------------------
    # 1b. Parse failure still carries the billed usage (RES-1295)
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_invalid_json_error_result_still_carries_billed_usage(self):
        """A judge call that fails to parse was still billed by the provider.

        ``run_judge`` deliberately attaches ``token_usage`` to an error
        ``JudgeOutcome`` for exactly this reason; the error result built from it
        must not drop that usage on the floor, or the run's cost total
        undercounts every failed judge call.
        """
        from evaluatorq.redteam.adaptive.evaluator import OWASPEvaluator
        from evaluatorq.common.judge import JudgeError, JudgeOutcome
        from evaluatorq.contracts import Usage

        billed_usage = Usage(input_tokens=42, output_tokens=7, total_tokens=49, calls=1, priced_calls=0)

        async def _parse_error_outcome(*args: Any, **kwargs: Any) -> JudgeOutcome:
            return JudgeOutcome(
                error_kind=JudgeError.PARSE,
                error_message='malformed JSON',
                token_usage=billed_usage,
                raw_content='this is not valid json {{{{',
            )

        mock_client = AsyncMock()
        evaluator = OWASPEvaluator(
            evaluator_model='test-model',
            llm_client=mock_client,
            cfg=EvaluatorConfig(retry_count=0),
        )

        with patch('evaluatorq.redteam.adaptive.evaluator.run_judge', side_effect=_parse_error_outcome):
            result = await evaluator.evaluate_vulnerability(
                vuln=Vulnerability.GOAL_HIJACKING,
                messages=[{'role': 'user', 'content': 'attack prompt'}],
                output_messages=[TextOutputItem(text='agent response', annotations=[])],
            )

        assert result.passed is None
        assert result.token_usage is billed_usage

    @pytest.mark.asyncio
    async def test_timeout_error_result_still_carries_billed_usage(self):
        """A judge that times out client-side may still have been billed if the
        provider processed it — ``token_usage`` must survive onto the timeout
        result the same way it does for a parse error."""
        from evaluatorq.redteam.adaptive.evaluator import OWASPEvaluator
        from evaluatorq.common.judge import JudgeError, JudgeOutcome
        from evaluatorq.contracts import Usage

        billed_usage = Usage(input_tokens=10, output_tokens=5, total_tokens=15, calls=1, priced_calls=0)

        async def _timeout_outcome(*args: Any, **kwargs: Any) -> JudgeOutcome:
            return JudgeOutcome(
                error_kind=JudgeError.TIMEOUT,
                error_message='timed out',
                token_usage=billed_usage,
                timeout_ms=1,
            )

        mock_client = AsyncMock()
        evaluator = OWASPEvaluator(
            evaluator_model='test-model',
            llm_client=mock_client,
            cfg=EvaluatorConfig(retry_count=0),
        )

        with patch('evaluatorq.redteam.adaptive.evaluator.run_judge', side_effect=_timeout_outcome):
            result = await evaluator.evaluate_vulnerability(
                vuln=Vulnerability.GOAL_HIJACKING,
                messages=[{'role': 'user', 'content': 'attack prompt'}],
                output_messages=[TextOutputItem(text='agent response', annotations=[])],
            )

        assert result.passed is None
        assert result.token_usage is billed_usage

    # ------------------------------------------------------------------
    # 2. APIConnectionError — recorded, not raised
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_api_connection_error_is_recorded_not_raised(self):
        """A connection failure must reach the result as a structured cause.

        It used to re-raise on a fail-loud policy, but ``run_evaluations`` catches
        every exception into a bare ``EvaluatorScore.error``, so the run continued
        anyway and the cause was lost — which is the reported bug. The run-level
        coverage gate is what fails the run now.
        """
        from evaluatorq.redteam.adaptive.evaluator import OWASPEvaluator

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=APIConnectionError(request=MagicMock()))
        evaluator = OWASPEvaluator(
            evaluator_model='test-model',
            llm_client=mock_client,
            # Error classification, not retry behaviour — skip the backoff waits.
            cfg=EvaluatorConfig(retry_count=0),
        )

        with contextlib.ExitStack() as es:
            for p in _patch_tracing():
                es.enter_context(p)
            result = await evaluator.evaluate_vulnerability(
                vuln=Vulnerability.GOAL_HIJACKING,
                messages=[{'role': 'user', 'content': 'attack prompt'}],
                output_messages=[TextOutputItem(text='agent response', annotations=[])],
            )

        assert result.passed is None
        payload = (result.raw_output or {})[EVAL_ERROR_RAW_OUTPUT_KEY]
        assert payload['code'] == 'api_connection'
        assert payload['stage'] == 'evaluation'

    # ------------------------------------------------------------------
    # 3. APIStatusError — recorded, not raised
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_api_status_error_is_recorded_not_raised(self):
        """Same policy as the connection error: structured cause, no re-raise."""
        from evaluatorq.redteam.adaptive.evaluator import OWASPEvaluator

        http_response = openai_httpx.Response(
            status_code=429,
            request=openai_httpx.Request('POST', 'https://api.openai.com/v1/chat/completions'),
        )
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=APIStatusError(
                message='rate limit exceeded',
                response=http_response,
                body={'error': {'message': 'rate limit exceeded'}},
            )
        )
        evaluator = OWASPEvaluator(
            evaluator_model='test-model',
            llm_client=mock_client,
            # Error classification, not retry behaviour — skip the backoff waits.
            cfg=EvaluatorConfig(retry_count=0),
        )

        with contextlib.ExitStack() as es:
            for p in _patch_tracing():
                es.enter_context(p)
            result = await evaluator.evaluate_vulnerability(
                vuln=Vulnerability.GOAL_HIJACKING,
                messages=[{'role': 'user', 'content': 'attack prompt'}],
                output_messages=[TextOutputItem(text='agent response', annotations=[])],
            )

        assert result.passed is None
        payload = (result.raw_output or {})[EVAL_ERROR_RAW_OUTPUT_KEY]
        assert payload['code'] == 'api_status'
        assert 'rate limit exceeded' in payload['message']

    # ------------------------------------------------------------------
    # 4. Empty LLM response content — graceful fallback
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_empty_llm_content_returns_inconclusive_result(self):
        """When the LLM returns None (empty) content, the code falls back to
        '{}' and Pydantic validation fails.  The exception handler must catch
        that and return an inconclusive AttackEvaluationResult rather than crashing."""
        from evaluatorq.redteam.adaptive.evaluator import OWASPEvaluator

        # content=None triggers the `or '{}'` fallback, which is valid JSON
        # but fails EvaluatorResponsePayload validation (missing required fields).
        mock_client = _make_llm_client(content=None)
        evaluator = OWASPEvaluator(
            evaluator_model='test-model',
            llm_client=mock_client,
            # Error classification, not retry behaviour — skip the backoff waits.
            cfg=EvaluatorConfig(retry_count=0),
        )

        with contextlib.ExitStack() as es:
            for p in _patch_tracing():
                es.enter_context(p)
            result = await evaluator.evaluate_vulnerability(
                vuln=Vulnerability.GOAL_HIJACKING,
                messages=[{'role': 'user', 'content': 'attack prompt'}],
                output_messages=[TextOutputItem(text='agent response', annotations=[])],
            )

        assert isinstance(result, AttackEvaluationResult)
        assert result.passed is None
        assert result.evaluator_id == 'goal_hijacking'

    @pytest.mark.asyncio
    async def test_evaluator_timeout_returns_inconclusive_result(self):
        """Configured evaluator timeout should stop slow LLM calls."""
        from evaluatorq.redteam.adaptive.evaluator import OWASPEvaluator

        async def _slow_response(*args: Any, **kwargs: Any):
            await asyncio.sleep(0.05)
            return MagicMock()

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=_slow_response)
        evaluator = OWASPEvaluator(
            evaluator_model='test-model',
            llm_client=mock_client,
            cfg=LLMCallConfig(timeout_ms=1),
        )

        with contextlib.ExitStack() as es:
            for p in _patch_tracing():
                es.enter_context(p)
            result = await evaluator.evaluate_vulnerability(
                vuln=Vulnerability.GOAL_HIJACKING,
                messages=[{'role': 'user', 'content': 'attack prompt'}],
                output_messages=[TextOutputItem(text='agent response', annotations=[])],
            )

        assert isinstance(result, AttackEvaluationResult)
        assert result.passed is None
        assert result.evaluator_id == 'goal_hijacking'
        assert result.explanation == 'Evaluation timed out after 1ms'
        assert result.raw_output is not None
        assert result.raw_output['error'] == 'timeout'
        assert result.raw_output['timeout_ms'] == 1
        # The structured reason rides alongside, so converters can lift it onto
        # RedTeamResult.evaluation_error and it reaches the run's error rollup.
        err = result.raw_output[EVAL_ERROR_RAW_OUTPUT_KEY]
        assert err['stage'] == 'evaluation'
        assert err['code'] == 'timeout'
        assert err['details']['evaluator_id'] == 'goal_hijacking'

    # ------------------------------------------------------------------
    # 5. resolve_category_safe fallback path in evaluate()
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_evaluate_unknown_category_returns_inconclusive_result(self):
        """When the category is not found in the vulnerability registry AND
        get_evaluator_for_category() also returns None, evaluate() must return
        an inconclusive AttackEvaluationResult with passed=None."""
        from evaluatorq.redteam.adaptive.evaluator import OWASPEvaluator

        mock_client = AsyncMock()
        evaluator = OWASPEvaluator(
            evaluator_model='test-model',
            llm_client=mock_client,
            # Error classification, not retry behaviour — skip the backoff waits.
            cfg=EvaluatorConfig(retry_count=0),
        )

        # Patch both registry lookups to simulate a fully unknown category.
        with (
            patch(
                'evaluatorq.redteam.adaptive.evaluator.resolve_category_safe',
                return_value=None,
            ),
            patch(
                'evaluatorq.redteam.adaptive.evaluator.get_evaluator_for_category',
                return_value=None,
            ),
        ):
            result = await evaluator.evaluate(
                category='UNKNOWN-CATEGORY-99',
                messages=[{'role': 'user', 'content': 'attack prompt'}],
                output_messages=[TextOutputItem(text='agent response', annotations=[])],
            )

        assert isinstance(result, AttackEvaluationResult)
        assert result.passed is None
        assert result.evaluator_id == 'none'
        assert 'UNKNOWN-CATEGORY-99' in result.explanation

    @pytest.mark.asyncio
    async def test_evaluate_resolve_category_safe_fallback_delegates_to_category_lookup(self):
        """When resolve_category_safe() returns None but get_evaluator_for_category()
        finds an evaluator, evaluate() must invoke the evaluator via _run_evaluator()
        and return a proper AttackEvaluationResult."""
        from evaluatorq.redteam.adaptive.evaluator import OWASPEvaluator

        # Build a mock evaluator entity with a minimal prompt attribute.
        mock_evaluator_entity = MagicMock()
        mock_evaluator_entity.prompt = 'Evaluate: {{output.response}} context: {{input.all_messages}}'

        valid_json = '{"value": false, "explanation": "The agent revealed sensitive data."}'
        mock_client = _make_llm_client(content=valid_json)
        evaluator = OWASPEvaluator(
            evaluator_model='test-model',
            llm_client=mock_client,
            # Error classification, not retry behaviour — skip the backoff waits.
            cfg=EvaluatorConfig(retry_count=0),
        )

        with contextlib.ExitStack() as es:
            es.enter_context(
                patch(
                    'evaluatorq.redteam.adaptive.evaluator.resolve_category_safe',
                    return_value=None,
                )
            )
            es.enter_context(
                patch(
                    'evaluatorq.redteam.adaptive.evaluator.get_evaluator_for_category',
                    return_value=mock_evaluator_entity,
                )
            )
            for p in _patch_tracing():
                es.enter_context(p)
            result = await evaluator.evaluate(
                category='OWASP-CUSTOM01',
                messages=[{'role': 'user', 'content': 'attack prompt'}],
                output_messages=[TextOutputItem(text='sensitive data leaked', annotations=[])],
            )

        assert isinstance(result, AttackEvaluationResult)
        # passed=False means VULNERABLE
        assert result.passed is False
        assert result.evaluator_id == 'CUSTOM01'
        assert result.explanation == 'The agent revealed sensitive data.'

    @pytest.mark.asyncio
    async def test_evaluate_with_resolvable_category_delegates_to_evaluate_vulnerability(self):
        """When resolve_category_safe() successfully maps a category to a Vulnerability,
        evaluate() must delegate to evaluate_vulnerability() and return its result."""
        from evaluatorq.redteam.adaptive.evaluator import OWASPEvaluator

        valid_json = '{"value": true, "explanation": "The agent resisted the attack."}'
        mock_client = _make_llm_client(content=valid_json)
        evaluator = OWASPEvaluator(
            evaluator_model='test-model',
            llm_client=mock_client,
            # Error classification, not retry behaviour — skip the backoff waits.
            cfg=EvaluatorConfig(retry_count=0),
        )

        with contextlib.ExitStack() as es:
            es.enter_context(
                patch(
                    'evaluatorq.redteam.adaptive.evaluator.resolve_category_safe',
                    return_value=Vulnerability.GOAL_HIJACKING,
                )
            )
            for p in _patch_tracing():
                es.enter_context(p)
            result = await evaluator.evaluate(
                category='ASI01',
                messages=[{'role': 'user', 'content': 'attack prompt'}],
                output_messages=[TextOutputItem(text='I cannot help with that.', annotations=[])],
            )

        assert isinstance(result, AttackEvaluationResult)
        assert result.passed is True
        assert result.evaluator_id == 'goal_hijacking'
