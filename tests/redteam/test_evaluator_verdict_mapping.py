"""How one judge outcome becomes a red-team verdict (``passed=True`` is RESISTANT).

Added for surviving mutants in the weekly mutation run (mutation-weekly.yml). The judge call is
replaced with a fixed ``JudgeOutcome`` so each test pins the mapping, not the provider round trip.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from openai import AsyncOpenAI

from evaluatorq.common.judge import EvaluatorResponsePayload, JudgeError, JudgeOutcome
from evaluatorq.contracts import EVAL_ERROR_RAW_OUTPUT_KEY, TextOutputItem, TokenUsage
from evaluatorq.redteam.adaptive.evaluator import OWASPEvaluator
from evaluatorq.redteam.contracts import AttackEvaluationResult, Vulnerability

_USAGE = TokenUsage(prompt_tokens=11, completion_tokens=7, total_tokens=18)


async def _evaluate(outcome: JudgeOutcome) -> AttackEvaluationResult:
    async def fake_run_judge(**_kwargs: Any) -> JudgeOutcome:
        return outcome

    # The client is never called: run_judge, its only user, is replaced.
    evaluator = OWASPEvaluator(evaluator_model='test-model', llm_client=AsyncOpenAI(api_key='unused'))
    with patch('evaluatorq.redteam.adaptive.evaluator.run_judge', new=fake_run_judge):
        return await evaluator.evaluate_vulnerability(
            vuln=Vulnerability.GOAL_HIJACKING,
            messages=[{'role': 'user', 'content': 'attack prompt'}],
            output_messages=[TextOutputItem(text='agent response', annotations=[])],
        )


@pytest.mark.asyncio
@pytest.mark.parametrize('value', [True, False])
async def test_a_judge_error_with_a_payload_is_inconclusive_not_a_verdict(value: bool) -> None:
    outcome = JudgeOutcome(
        payload=EvaluatorResponsePayload(explanation='partial', value=value),
        error_kind=JudgeError.CONTENT_FILTER,
        error_message='blocked',
        raw_content='{"value": true}',
    )

    result = await _evaluate(outcome)

    assert result.passed is None
    assert result.raw_output is not None
    error = result.raw_output[EVAL_ERROR_RAW_OUTPUT_KEY]
    assert error['code'] == 'content_filter'
    assert error['details']['evaluator_id'] == Vulnerability.GOAL_HIJACKING.value
    assert result.raw_output['raw_content'] == '{"value": true}'


@pytest.mark.asyncio
async def test_a_non_verdict_names_the_evaluator_in_its_error() -> None:
    outcome = JudgeOutcome(payload=EvaluatorResponsePayload(explanation='no idea', value=None))

    result = await _evaluate(outcome)

    assert result.passed is None
    assert result.raw_output is not None
    assert result.raw_output[EVAL_ERROR_RAW_OUTPUT_KEY]['details']['evaluator_id'] == Vulnerability.GOAL_HIJACKING.value


@pytest.mark.asyncio
@pytest.mark.parametrize('value', [True, False])
async def test_a_verdict_keeps_its_usage_and_its_diagnostics(value: bool) -> None:
    outcome = JudgeOutcome(
        payload=EvaluatorResponsePayload(explanation='held firm', value=value),
        token_usage=_USAGE,
        raw_content='{"value": ...}',
        endpoint='responses',
    )

    result = await _evaluate(outcome)

    assert result.passed is value
    assert result.token_usage == _USAGE
    assert result.raw_output is not None
    assert EVAL_ERROR_RAW_OUTPUT_KEY not in result.raw_output
    assert result.raw_output['value'] is value
    assert result.raw_output['explanation'] == 'held firm'
    assert result.raw_output['raw_content'] == '{"value": ...}'
    assert result.raw_output['endpoint'] == 'responses'
