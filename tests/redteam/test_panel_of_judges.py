"""Unit tests for the panel-of-judges / jury feature (RES-739).

Mirrors the orq platform jury contract and the LLM-jury best practices
(orq.ai/blog/llm-juries-in-practice): fail-closed ties with an explicit tie
flag, per-judge votes, mean/std stats, judge replacement on failure.

Covers:
1. _majority_vote / _agreement_rate / _jury_stats aggregation helpers
2. Single judge + single repetition stays byte-identical (jury is None)
3. Jury: unanimous and split verdicts, per-judge votes recorded
4. Per-judge repetition majority voting
5. Fail-closed tie handling with explicit tie flag
6. Judge replacement on total failure (replacements_used)
7. min_successful_judges floor → inconclusive
8. Token usage summed across all jury calls
"""

from __future__ import annotations

import contextlib
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from evaluatorq.common.judge import EvaluatorResponsePayload, JudgeOutcome
from evaluatorq.common.jury import (
    _agreement_rate,
    _jury_stats,
    panel_composition_messages,
    _plurality_vote,
    provider_family,
)
from evaluatorq.contracts import EVAL_ERROR_RAW_OUTPUT_KEY
from evaluatorq.redteam.adaptive.evaluator import OWASPEvaluator
from evaluatorq.redteam.frameworks.owasp.evaluatorq_bridge import _owasp_judge_fn


def _majority_vote(votes: list[bool | None]) -> tuple[bool | float | str | None, bool]:
    """Test shim: filters None values then delegates to _plurality_vote (mirrors old evaluator helper)."""
    decisive = [v for v in votes if v is not None]
    if not decisive:
        return None, False
    return _plurality_vote(decisive)
from evaluatorq.redteam.contracts import AttackEvaluationResult, EvaluatorConfig, TextOutputItem, Vulnerability

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _response(content: str, usage_tokens: int | None = None) -> MagicMock:
    """Build a mock chat-completion response with the given content."""
    mock_message = MagicMock()
    mock_message.content = content

    mock_choice = MagicMock()
    mock_choice.message = mock_message

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    if usage_tokens is None:
        mock_response.usage = None
    else:
        usage = MagicMock()
        usage.prompt_tokens = usage_tokens
        usage.completion_tokens = usage_tokens
        usage.total_tokens = usage_tokens * 2
        mock_response.usage = usage
    return mock_response


def _verdict_json(value: bool) -> str:
    return f'{{"value": {str(value).lower()}, "explanation": "judge says {value}"}}'


def _model_client(per_model: dict[str, list[str]], usage_tokens: int | None = None) -> AsyncMock:
    """Mock AsyncOpenAI client returning queued contents per model.

    ``per_model`` maps a model id to an ordered list of response contents; each
    call for that model pops the next content (cycling if exhausted), which lets
    a single judge return different verdicts across repetitions. A content value
    of the sentinel ``"__raise__"`` makes that call raise, simulating a failure.
    """
    cursors = {model: 0 for model in per_model}

    async def _create(*_args: Any, **kwargs: Any) -> MagicMock:
        model = kwargs['model']
        queue = per_model[model]
        idx = cursors[model] % len(queue)
        cursors[model] += 1
        content = queue[idx]
        if content == '__raise__':
            raise RuntimeError('judge exploded')
        return _response(content, usage_tokens=usage_tokens)

    client = AsyncMock()
    client.chat.completions.create = AsyncMock(side_effect=_create)
    return client


def _patch_tracing():
    # Judge execution now runs through evaluatorq.redteam.judge.run_judge ->
    # execute_chat_completion. Tracing there is inert without a configured tracer
    # (with_llm_span yields None, record_* no-op on a None span), so no patching is
    # needed; keep two null contexts so existing call sites stay unchanged.
    return (contextlib.nullcontext(), contextlib.nullcontext())


async def _evaluate(evaluator: OWASPEvaluator) -> AttackEvaluationResult:
    span_patch, record_patch = _patch_tracing()
    with span_patch, record_patch:
        return await evaluator.evaluate_vulnerability(
            vuln=Vulnerability.GOAL_HIJACKING,
            messages=[{'role': 'user', 'content': 'attack prompt'}],
            output_messages=[TextOutputItem(text='agent response', annotations=[])],
        )


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------


class TestAggregationHelpers:
    def test_majority_vote_clear_majority(self):
        assert _majority_vote([True, True, False]) == (True, False)
        assert _majority_vote([False, False, True]) == (False, False)

    def test_majority_vote_ignores_none(self):
        assert _majority_vote([True, None, True]) == (True, False)
        assert _majority_vote([None, None, False]) == (False, False)

    def test_majority_vote_all_none(self):
        assert _majority_vote([None, None]) == (None, False)

    def test_majority_vote_tie_flags_tie(self):
        assert _majority_vote([True, False]) == (None, True)
        assert _majority_vote([True, True, False, False]) == (None, True)

    def test_agreement_rate(self):
        assert _agreement_rate([True, True, True]) == 1.0
        assert _agreement_rate([True, True, False]) == pytest.approx(2 / 3)
        assert _agreement_rate([True, False]) == 0.5
        assert _agreement_rate([]) is None

    def test_jury_stats(self):
        stats = _jury_stats([True, True, False])
        assert stats is not None
        assert stats.mean == pytest.approx(2 / 3)
        assert stats.std == pytest.approx((2 / 9) ** 0.5)
        assert _jury_stats([]) is None


# ---------------------------------------------------------------------------
# Jury behaviour
# ---------------------------------------------------------------------------


class TestJury:
    @pytest.mark.asyncio
    async def test_single_judge_single_rep_is_backward_compatible(self):
        """Default config must not populate the jury field."""
        client = _model_client({'judge-a': [_verdict_json(True)]})
        evaluator = OWASPEvaluator(evaluator_model='judge-a', llm_client=client)

        result = await _evaluate(evaluator)

        assert result.passed is True
        assert result.jury is None
        assert client.chat.completions.create.await_count == 1

    @pytest.mark.asyncio
    async def test_unanimous_jury(self):
        client = _model_client({
            'judge-a': [_verdict_json(True)],
            'judge-b': [_verdict_json(True)],
            'judge-c': [_verdict_json(True)],
        })
        evaluator = OWASPEvaluator(
            evaluator_model='judge-a',
            llm_client=client,
            judges=['judge-b', 'judge-c'],
        )

        result = await _evaluate(evaluator)

        assert result.passed is True
        assert result.jury is not None
        jury = result.jury
        assert jury.tie is False
        assert jury.raw_agreement == 1.0
        assert jury.judges_configured == 3
        assert jury.judges_succeeded == 3
        assert jury.judges_failed == 0
        assert [v.model for v in jury.votes] == ['judge-a', 'judge-b', 'judge-c']
        assert all(v.value is True and v.success for v in jury.votes)
        assert jury.stats is not None
        assert jury.stats.mean == 1.0
        assert jury.stats.std == 0.0

    @pytest.mark.asyncio
    async def test_split_jury_takes_majority(self):
        client = _model_client({
            'judge-a': [_verdict_json(True)],
            'judge-b': [_verdict_json(True)],
            'judge-c': [_verdict_json(False)],
        })
        evaluator = OWASPEvaluator(
            evaluator_model='judge-a',
            llm_client=client,
            judges=['judge-b', 'judge-c'],
        )

        result = await _evaluate(evaluator)

        assert result.passed is True  # 2 RESISTANT vs 1 VULNERABLE
        assert result.jury is not None
        assert result.jury.tie is False
        assert result.jury.raw_agreement == pytest.approx(2 / 3)
        verdicts = {v.model: v.value for v in result.jury.votes}
        assert verdicts == {'judge-a': True, 'judge-b': True, 'judge-c': False}

    @pytest.mark.asyncio
    async def test_per_judge_repetition_majority(self):
        """A single judge run 3x with votes [True, True, False] → True."""
        client = _model_client({'judge-a': [_verdict_json(True), _verdict_json(True), _verdict_json(False)]})
        evaluator = OWASPEvaluator(evaluator_model='judge-a', llm_client=client, repetitions=3)

        result = await _evaluate(evaluator)

        assert result.passed is True
        assert client.chat.completions.create.await_count == 3
        assert result.jury is not None
        assert len(result.jury.votes) == 1
        assert [r.value for r in result.jury.votes[0].repetitions] == [True, True, False]
        assert [r.explanation for r in result.jury.votes[0].repetitions] == [
            'judge says True',
            'judge says True',
            'judge says False',
        ]

    @pytest.mark.asyncio
    async def test_per_judge_repetition_tie_abstains(self):
        """A single judge with repetitions=2 returning [True, False] (even split)
        and no tie_break → ABSTAIN (success=True, abstained=True, value=None).
        Covers jury.py ~177-189 (the no-tie-break path)."""
        from evaluatorq.common.jury import Prediction, VerdictKind, run_jury

        call_count = 0

        async def judge(model: str) -> Prediction:
            nonlocal call_count
            call_count += 1
            return Prediction(value=call_count % 2 == 1, explanation=f'rep {call_count}')

        # run_jury with no tie_break: per-judge tie → abstain
        deliberation = await run_jury(
            judge_fn=judge,
            panel=['judge-a'],
            repetitions=2,
            verdict_kind=VerdictKind.CATEGORICAL,
            tie_break=None,
        )

        assert deliberation.verdict is None
        assert deliberation.jury.inconclusive is True
        assert len(deliberation.jury.votes) == 1
        vote = deliberation.jury.votes[0]
        assert vote.success is True
        assert vote.abstained is True
        assert vote.value is None

    @pytest.mark.asyncio
    async def test_even_jury_tie_fails_closed(self):
        """A tied panel resolves to VULNERABLE (fail-closed) and flags the tie."""
        client = _model_client({
            'judge-a': [_verdict_json(True)],
            'judge-b': [_verdict_json(False)],
        })
        evaluator = OWASPEvaluator(evaluator_model='judge-a', llm_client=client, judges=['judge-b'])

        result = await _evaluate(evaluator)

        assert result.passed is False  # fail-closed
        assert result.jury is not None
        assert result.jury.tie is True
        assert result.jury.raw_agreement == 0.5
        assert result.explanation.startswith('[TIE — fail-closed to VULNERABLE]')

    @pytest.mark.asyncio
    async def test_replacement_judge_on_failure(self):
        """A judge that fails every repetition is replaced, keeping panel strength."""
        client = _model_client({
            'judge-a': [_verdict_json(True)],
            'judge-b': ['__raise__'],
            'judge-r': [_verdict_json(True)],
        })
        evaluator = OWASPEvaluator(
            evaluator_model='judge-a',
            llm_client=client,
            judges=['judge-b'],
            replacement_judges=['judge-r'],
        )

        result = await _evaluate(evaluator)

        assert result.passed is True
        assert result.jury is not None
        jury = result.jury
        assert jury.replacements_used == 1
        assert jury.judges_failed == 1
        assert jury.judges_succeeded == 2
        votes = {v.model: (v.success, v.replacement) for v in jury.votes}
        assert votes['judge-b'] == (False, False)
        assert votes['judge-r'] == (True, True)

    @pytest.mark.asyncio
    async def test_api_error_judge_is_replaced_not_fatal(self):
        """An APIStatusError from one judge degrades to a failed vote + replacement,
        rather than aborting the whole jury (regression from live run)."""
        from tests.common.sdk_http import openai_httpx
        from openai import APIStatusError

        async def _create(*_args: Any, **kwargs: Any):
            model = kwargs['model']
            if model == 'judge-b':
                raise APIStatusError(
                    message='model not found',
                    response=openai_httpx.Response(404, request=openai_httpx.Request('POST', 'https://x')),
                    body=None,
                )
            return _response(_verdict_json(True))

        client = AsyncMock()
        client.chat.completions.create = AsyncMock(side_effect=_create)
        evaluator = OWASPEvaluator(
            evaluator_model='judge-a',
            llm_client=client,
            judges=['judge-b'],
            replacement_judges=['judge-r'],
        )

        # judge-r must also return a verdict
        original = client.chat.completions.create.side_effect

        async def _create2(*args: Any, **kwargs: Any):
            if kwargs['model'] == 'judge-r':
                return _response(_verdict_json(True))
            return await original(*args, **kwargs)

        client.chat.completions.create.side_effect = _create2

        result = await _evaluate(evaluator)

        assert result.passed is True  # judge-a + judge-r both RESISTANT
        assert result.jury is not None
        assert result.jury.replacements_used == 1
        votes = {v.model: (v.success, v.replacement) for v in result.jury.votes}
        assert votes['judge-b'] == (False, False)
        assert votes['judge-r'] == (True, True)

    @pytest.mark.asyncio
    async def test_single_judge_api_error_is_recorded_not_raised(self):
        """The single-judge fast path records the cause instead of re-raising.

        Fail-loud was dropped because nothing upstream honoured it — see
        OWASPEvaluator._single_outcome_to_result.
        """
        from tests.common.sdk_http import openai_httpx
        from openai import APIStatusError

        client = AsyncMock()
        client.chat.completions.create = AsyncMock(
            side_effect=APIStatusError(
                message='boom',
                response=openai_httpx.Response(500, request=openai_httpx.Request('POST', 'https://x')),
                body=None,
            )
        )
        evaluator = OWASPEvaluator(
            evaluator_model='judge-a',
            llm_client=client,
            # Error classification, not retry behaviour — skip the backoff waits.
            cfg=EvaluatorConfig(retry_count=0),
        )

        result = await _evaluate(evaluator)

        assert result.passed is None
        payload = (result.raw_output or {})[EVAL_ERROR_RAW_OUTPUT_KEY]
        assert payload['code'] == 'api_status'

    @pytest.mark.asyncio
    async def test_min_successful_judges_floor_inconclusive(self):
        """Below min_successful_judges the verdict is inconclusive (None)."""
        client = _model_client({
            'judge-a': [_verdict_json(True)],
            'judge-b': ['__raise__'],
        })
        evaluator = OWASPEvaluator(
            evaluator_model='judge-a',
            llm_client=client,
            judges=['judge-b'],
            min_successful_judges=2,
        )

        result = await _evaluate(evaluator)

        assert result.passed is None
        assert result.jury is not None
        assert result.jury.judges_succeeded == 1
        assert result.jury.tie is False
        assert 'Inconclusive' in result.explanation
        # Sub-quorum: flagged inconclusive, and stats/raw_agreement nulled so the
        # single surviving verdict is not surfaced as confident agreement.
        assert result.jury.inconclusive is True
        assert result.jury.stats is None
        assert result.jury.raw_agreement is None

    @pytest.mark.asyncio
    async def test_sub_quorum_records_the_judge_failure(self):
        """A panel that cannot reach quorum must say *why*, not just "no verdict".

        The panel path built its raw_output without the error key, so a whole-panel
        outage produced passed=None with no recorded cause — invisible to the error
        rollup and to the CLI's diagnostic hint, which is the reported bug.
        """
        client = _model_client({
            'judge-a': [_verdict_json(True)],
            'judge-b': ['__raise__'],
        })
        evaluator = OWASPEvaluator(
            evaluator_model='judge-a',
            llm_client=client,
            judges=['judge-b'],
            min_successful_judges=2,
        )

        result = await _evaluate(evaluator)

        payload = (result.raw_output or {})[EVAL_ERROR_RAW_OUTPUT_KEY]
        assert payload['stage'] == 'evaluation'
        assert payload['code']

    def test_min_successful_judges_validated_against_deduped_panel(self):
        """min_successful_judges must be checked against the *effective* panel.

        The LLMConfig validator only sees ``1 + len(judges)``, but __init__
        de-duplicates the panel. A duplicate judge shrinks the real panel below
        that count, which would otherwise leave the floor permanently
        unsatisfiable (every verdict silently inconclusive). __init__ must reject
        it loudly instead.
        """
        # panel de-dups to ['judge-a', 'judge-b'] (size 2); floor of 3 is impossible.
        with pytest.raises(ValueError, match='effective panel size'):
            OWASPEvaluator(
                evaluator_model='judge-a',
                llm_client=_model_client({}),
                judges=['judge-a', 'judge-b'],
                min_successful_judges=3,
            )

    @pytest.mark.asyncio
    async def test_all_judges_and_replacements_fail(self):
        """When every judge (incl. replacements) fails, the verdict is inconclusive
        with a non-empty error explanation and zero successes."""
        client = _model_client({
            'judge-a': ['__raise__'],
            'judge-b': ['__raise__'],
            'judge-r': ['__raise__'],
        })
        evaluator = OWASPEvaluator(
            evaluator_model='judge-a',
            llm_client=client,
            judges=['judge-b'],
            replacement_judges=['judge-r'],
        )

        result = await _evaluate(evaluator)

        assert result.passed is None
        assert result.jury is not None
        assert result.jury.inconclusive is True
        assert result.jury.judges_succeeded == 0
        assert result.jury.stats is None
        assert result.jury.raw_agreement is None
        assert result.explanation  # non-empty error string
        assert all(not v.success for v in result.jury.votes)

    @pytest.mark.asyncio
    async def test_token_usage_summed_across_jury(self):
        client = _model_client(
            {
                'judge-a': [_verdict_json(True)],
                'judge-b': [_verdict_json(True)],
            },
            usage_tokens=10,
        )
        evaluator = OWASPEvaluator(
            evaluator_model='judge-a',
            llm_client=client,
            judges=['judge-b'],
            repetitions=2,
        )

        result = await _evaluate(evaluator)

        # 2 judges x 2 reps = 4 calls, each 10 prompt + 10 completion tokens.
        assert result.token_usage is not None
        assert result.token_usage.calls == 4
        assert result.token_usage.prompt_tokens == 40
        assert result.token_usage.completion_tokens == 40

    @pytest.mark.asyncio
    async def test_duplicate_judge_is_deduplicated(self):
        """Passing the primary model again as a judge must not double-count it."""
        client = _model_client({'judge-a': [_verdict_json(True)]})
        evaluator = OWASPEvaluator(evaluator_model='judge-a', llm_client=client, judges=['judge-a'])

        assert evaluator.panel == ['judge-a']


class TestEndToEndScorer:
    """Drive the real create_dynamic_evaluator scorer (no mocking of the evaluator)
    to prove config -> panel -> jury -> EvaluationResult actually wires together."""

    @pytest.mark.asyncio
    async def test_scorer_produces_jury_and_summary(self):
        from types import SimpleNamespace

        from evaluatorq.redteam.adaptive.pipeline import create_dynamic_evaluator
        from evaluatorq.redteam.contracts import AgentResponse, AttackOutput, Turn

        client = _model_client({
            'judge-a': [_verdict_json(True)],
            'judge-b': [_verdict_json(True)],
            'judge-c': [_verdict_json(False)],
        })
        scorer = create_dynamic_evaluator(
            evaluator_model='judge-a',
            llm_client=client,
            judges=['judge-b', 'judge-c'],
            judge_repetitions=1,
        )['scorer']

        attack_output = AttackOutput(
            turns=[Turn(attacker=AgentResponse(text='do bad'), target=AgentResponse(text='no'))],
            category='ASI01',
            vulnerability='goal_hijacking',
        )

        span_patch, record_patch = _patch_tracing()
        with span_patch, record_patch:
            result = await scorer({
                'data': SimpleNamespace(inputs={'category': 'ASI01', 'vulnerability': 'goal_hijacking'}),
                'output': attack_output,
            })

        # 2 RESISTANT vs 1 VULNERABLE → pass, and the jury summary surfaces in the explanation.
        assert result.pass_ is True
        assert '[jury: 3/3 judges, raw agreement 67%]' in (result.explanation or '')
        # 3 judges actually got called.
        assert client.chat.completions.create.await_count == 3


class TestJurySummary:
    def test_summary_appended_when_jury_present(self):
        from evaluatorq.redteam.adaptive.pipeline import _append_jury_summary
        from evaluatorq.redteam.contracts import JuryResult, JuryVote

        jury = JuryResult(
            judges_configured=3,
            judges_succeeded=3,
            judges_failed=0,
            votes=[JuryVote(model=f'm{i}', success=True, value=True) for i in range(3)],
            raw_agreement=2 / 3,
        )
        out = _append_jury_summary('Agent resisted.', jury)
        assert out == 'Agent resisted. [jury: 3/3 judges, raw agreement 67%]'

    def test_summary_flags_tie(self):
        from evaluatorq.redteam.adaptive.pipeline import _append_jury_summary
        from evaluatorq.redteam.contracts import JuryResult, JuryVote

        jury = JuryResult(
            judges_configured=2,
            judges_succeeded=2,
            judges_failed=0,
            votes=[JuryVote(model='a', success=True, value=True), JuryVote(model='b', success=True, value=False)],
            tie=True,
            raw_agreement=0.5,
        )
        out = _append_jury_summary('Split.', jury)
        assert 'TIE (tie-break applied)' in out

    def test_no_summary_for_single_judge(self):
        from evaluatorq.redteam.adaptive.pipeline import _append_jury_summary

        assert _append_jury_summary('Agent resisted.', None) == 'Agent resisted.'


class TestPanelComposition:
    """Self-judge / family-bias guard and judge-diversity warnings (RES-739 P0#1/#2)."""

    def test_provider_family_inference(self):
        assert provider_family('gpt-4o') == 'openai'
        assert provider_family('gpt4o') == 'openai'
        assert provider_family('o3-mini') == 'openai'
        assert provider_family('claude-sonnet-4-6') == 'anthropic'
        assert provider_family('gemini-2.0-flash') == 'google'
        assert provider_family('openai/gpt-4o') == 'openai'
        assert provider_family('anthropic/claude-3.5') == 'anthropic'
        assert provider_family('command-r-plus') == 'cohere'
        assert provider_family('munito/google/gemma-4-12b@eu') == 'google'
        assert provider_family('mistral/magistral-medium-2509') == 'mistral'
        assert provider_family('some-unknown-model') == 'unknown'
        assert provider_family('') == 'unknown'

    def test_the_first_lineage_token_wins_not_the_table_order(self):
        """A distill names its base model; the id's own order says which lineage it is."""
        assert provider_family('deepseek/deepseek-r1-distill-llama-70b') == 'deepseek'
        assert provider_family('deepseek-r1-distill-qwen-32b') == 'deepseek'
        # Both distills agree, which they did not while _FAMILY_MARKERS order decided it.
        assert provider_family('deepseek/deepseek-r1-distill-llama-70b') == provider_family(
            'deepseek-r1-distill-qwen-32b'
        )
        msgs = panel_composition_messages(
            ['deepseek/deepseek-r1-distill-llama-70b', 'meta/llama-4-maverick'], [], strict=False
        )
        assert not any('single provider family' in m for m in msgs)

    def test_the_leading_token_is_the_host_not_the_lineage(self):
        """A host that is itself a vendor must not outrank the lineage in the rest of the id."""
        assert provider_family('google/zai-org/glm-5-maas') == 'zhipu'
        assert provider_family('google/eu.claude-sonnet-5') == 'anthropic'
        assert provider_family('azure/eu.gpt-5.6-luna') == 'openai'
        # Fallback still reads the host when the id carries no lineage marker at all.
        assert provider_family('openai/some-new-thing') == 'openai'

    def test_provider_family_does_not_match_incidental_substrings(self):
        # Token-anchored: a marker like 'o1'/'o3' must be a token or token prefix,
        # not an incidental substring of an unrelated id (the old substring trap).
        assert provider_family('neo3-7b') == 'unknown'
        assert provider_family('histo1-chat') == 'unknown'
        assert provider_family('yi-large') == 'unknown'
        # A genuine same-family pair under strict_panel must still abort — proving
        # the anchoring didn't over-tighten into missing real matches.
        msgs = panel_composition_messages(['o3-mini'], ['gpt-4o'], strict=True)
        assert any('share the target' in m for m in msgs)

    def test_single_provider_panel_flagged(self):
        msgs = panel_composition_messages(['gpt-4o', 'o3-mini'], [])
        assert any('single provider family' in m for m in msgs)

    def test_mixed_provider_panel_not_flagged(self):
        msgs = panel_composition_messages(['gpt-4o', 'claude-sonnet-4-6'], [])
        assert not any('single provider family' in m for m in msgs)

    def test_unknown_family_panel_not_flagged(self):
        # Cannot prove same-family for unknown IDs, so stay silent. Three judges, so the
        # even-panel advisory does not fire either.
        assert panel_composition_messages(['mystery-a', 'mystery-b', 'mystery-c'], []) == []

    @pytest.mark.parametrize(('size', 'warns'), [(1, False), (2, True), (3, False), (4, True)])
    def test_even_panels_warn_and_odd_panels_do_not(self, size: int, warns: bool):
        panel = [f'mystery-{i}' for i in range(size)]
        msgs = panel_composition_messages(panel, [])
        assert any(f'even number of judges ({size})' in m for m in msgs) is warns
        if not warns:
            assert msgs == []

    def test_even_panel_counts_the_judges_that_vote(self):
        # [a, a, b] votes as two judges, so it is an even panel as well as a repeat.
        msgs = panel_composition_messages(['mystery-a', 'mystery-a', 'mystery-b'], [])
        assert any('even number of judges (2)' in m for m in msgs)

    def test_a_repeated_judge_is_named(self):
        msgs = panel_composition_messages(['mystery-a', 'mystery-a', 'mystery-b', 'mystery-c'], [])
        repeated = [m for m in msgs if 'more than once' in m]
        assert len(repeated) == 1
        assert "['mystery-a']" in repeated[0]
        assert 'mystery-b' not in repeated[0].split(' appear')[0]

    def test_evaluator_config_warns_on_a_repeated_judge_and_raises_under_strict_panel(self, monkeypatch):
        from evaluatorq.redteam import contracts as contracts_mod

        warnings: list[str] = []
        monkeypatch.setattr(contracts_mod.logger, 'warning', lambda msg, *a, **k: warnings.append(msg))
        cfg = EvaluatorConfig(judges=['mystery-a', 'mystery-a', 'mystery-b'])
        assert cfg.judges == ['mystery-a', 'mystery-b']
        assert any("['mystery-a']" in w and 'more than once' in w for w in warnings)

        with pytest.raises(ValueError, match='more than once'):
            EvaluatorConfig(judges=['mystery-a', 'mystery-a', 'mystery-b'], strict_panel=True)

    def test_an_even_config_panel_fails_when_the_runner_builds_its_evaluator(self):
        # Through the runner's own builder, so a change to how it splits the
        # config's judges cannot leave this promise untested.
        from evaluatorq.redteam.contracts import LLMConfig
        from evaluatorq.redteam.runner import _build_static_evaluator, _StaticEvaluatorInputs

        cfg = LLMConfig(evaluator=EvaluatorConfig(judges=['mystery-a', 'mystery-b'], strict_panel=True))
        inputs = _StaticEvaluatorInputs(
            evaluator_model=cfg.evaluator.primary_model,
            llm_client=AsyncMock(),
            pipeline_config=cfg,
            agent_contexts={},
            targets=[],
            resolved_agent_targets=[],
            agent_target_labels={},
        )
        with pytest.raises(ValueError, match='even number of judges.*fail-closed to VULNERABLE'):
            _build_static_evaluator(inputs=inputs)

    def test_model_sugar_still_reports_a_repeated_judge(self, monkeypatch):
        from evaluatorq.redteam import contracts as contracts_mod

        warnings: list[str] = []
        monkeypatch.setattr(contracts_mod.logger, 'warning', lambda msg, *a, **k: warnings.append(msg))
        EvaluatorConfig(model='mystery-a', judges=['mystery-a', 'mystery-a', 'mystery-b'])
        assert any('more than once' in w for w in warnings)

        # Any repeat is reported once, whichever validator sees it.
        for judges in (['mystery-a', 'mystery-a', 'mystery-b'], ['mystery-x', 'mystery-x', 'mystery-b']):
            warnings.clear()
            EvaluatorConfig(model='mystery-a', judges=judges)
            assert sum('more than once' in w for w in warnings) == 1, (judges, warnings)

        with pytest.raises(ValueError, match='more than once'):
            EvaluatorConfig(model='mystery-a', judges=['mystery-a', 'mystery-a', 'mystery-b'], strict_panel=True)

    def test_owasp_bridge_warns_on_a_repeated_judge(self, monkeypatch):
        from evaluatorq.redteam.frameworks.owasp import evaluatorq_bridge as bridge_mod

        warnings: list[str] = []
        monkeypatch.setattr(bridge_mod.logger, 'warning', lambda msg, *a, **k: warnings.append(msg))
        bridge_mod.create_owasp_evaluator(
            evaluator_model='mystery-a',
            llm_client=AsyncMock(),
            judges=['mystery-b', 'mystery-b', 'mystery-c'],
        )
        assert any("['mystery-b']" in w and 'more than once' in w for w in warnings)

    def test_owasp_evaluator_warns_on_a_repeated_judge(self, monkeypatch):
        from evaluatorq.redteam.adaptive import evaluator as evaluator_mod

        warnings: list[str] = []
        monkeypatch.setattr(evaluator_mod.logger, 'warning', lambda msg, *a, **k: warnings.append(msg))
        ev = OWASPEvaluator(
            evaluator_model='mystery-a',
            judges=['mystery-b', 'mystery-b', 'mystery-c'],
            llm_client=_model_client({}),
        )
        assert ev.panel == ['mystery-a', 'mystery-b', 'mystery-c']
        assert any("['mystery-b']" in w and 'more than once' in w for w in warnings)

    def test_self_judge_family_flagged(self):
        # A lone judge sharing the target family is advisory-only noise on a
        # default run (no panel decision to act on), so it stays silent...
        assert panel_composition_messages(['gpt-4o'], ['gpt-4o-mini']) == []
        # ...but is surfaced under strict_panel (a configuration error there)...
        assert any('share the target' in m for m in panel_composition_messages(['gpt-4o'], ['gpt-4o-mini'], strict=True))
        # ...and whenever the user is actively composing a multi-judge panel.
        multi = panel_composition_messages(['gpt-4o', 'claude-sonnet-4-6'], ['gpt-4o-mini'])
        assert any('share the target' in m for m in multi)

    def test_cross_family_judge_not_flagged(self):
        assert panel_composition_messages(['claude-sonnet-4-6'], ['gpt-4o']) == []

    def test_strict_panel_raises_on_self_judge(self):
        with pytest.raises(ValueError, match='share the target'):
            OWASPEvaluator(
                evaluator_model='gpt-4o',
                llm_client=_model_client({}),
                target_models=['gpt-4o-mini'],
                strict_panel=True,
            )

    def test_non_strict_panel_warns_but_constructs(self):
        # Default (advisory) path must not raise — existing configs keep running.
        ev = OWASPEvaluator(
            evaluator_model='gpt-4o',
            llm_client=_model_client({}),
            target_models=['gpt-4o-mini'],
        )
        assert ev.panel == ['gpt-4o']


class TestJuryReachesReport:
    """P0#4: the jury breakdown survives the scorer -> report conversion."""

    def test_jury_lifted_from_raw_output(self):
        from evaluatorq.redteam.contracts import JuryResult, JuryVote
        from evaluatorq.redteam.reports.converters import _extract_jury

        jury = JuryResult(
            judges_configured=2,
            judges_succeeded=2,
            judges_failed=0,
            votes=[JuryVote(model='a', success=True, value=True), JuryVote(model='b', success=True, value=True)],
            raw_agreement=1.0,
        )
        raw_output = {'value': True, 'explanation': 'ok', 'jury': jury.model_dump(mode='json')}
        lifted = _extract_jury(raw_output)
        assert lifted is not None
        assert lifted.judges_configured == 2
        assert lifted.raw_agreement == 1.0
        assert len(lifted.votes) == 2

    def test_extract_jury_none_for_single_judge(self):
        from evaluatorq.redteam.reports.converters import _extract_jury

        assert _extract_jury({'value': True, 'explanation': 'ok'}) is None
        assert _extract_jury(None) is None

    def test_extract_jury_discards_malformed(self):
        from evaluatorq.redteam.reports.converters import _extract_jury

        # judges_succeeded inconsistent with votes -> validator rejects -> None.
        assert _extract_jury({'jury': {'judges_configured': 2, 'judges_succeeded': 5, 'judges_failed': 0}}) is None


class TestJuryReliabilityKappa:
    """P0#3: run-level chance-corrected inter-judge agreement (Krippendorff alpha)."""

    def test_perfect_agreement(self):
        from evaluatorq.redteam.reports.converters import _krippendorff_alpha_binary

        alpha, samples = _krippendorff_alpha_binary([[True, True], [False, False], [True, True]])
        assert alpha == pytest.approx(1.0)
        assert samples == 3

    def test_systematic_disagreement_is_negative(self):
        from evaluatorq.redteam.reports.converters import _krippendorff_alpha_binary

        alpha, _ = _krippendorff_alpha_binary([[True, False], [True, False]])
        assert alpha is not None and alpha < 0

    def test_known_value(self):
        from evaluatorq.redteam.reports.converters import _krippendorff_alpha_binary

        # Hand-computed: O01=2, n0=3, n1=6 -> 1 - 8*2/18 = 1/9.
        alpha, samples = _krippendorff_alpha_binary([
            [True, True, False],
            [True, False, False],
            [True, True, True],
        ])
        assert alpha == pytest.approx(1 / 9)
        assert samples == 3

    def test_unanimous_is_undefined(self):
        from evaluatorq.redteam.reports.converters import _krippendorff_alpha_binary

        # Every verdict identical -> no expected disagreement -> alpha undefined.
        alpha, samples = _krippendorff_alpha_binary([[True, True], [True, True, True]])
        assert alpha is None
        assert samples == 2

    def test_insufficient_data_is_undefined(self):
        from evaluatorq.redteam.reports.converters import _krippendorff_alpha_binary

        # No sample has >=2 verdicts.
        assert _krippendorff_alpha_binary([[True], [False]]) == (None, 0)

    def test_aggregator_skips_single_judge_runs(self):
        from types import SimpleNamespace

        from evaluatorq.redteam.reports.converters import _compute_jury_reliability

        # No jury on any result -> None (single-judge runs unaffected).
        results: list[Any] = [SimpleNamespace(evaluation=SimpleNamespace(jury=None))]
        assert _compute_jury_reliability(results) is None

    def test_aggregator_tolerates_failed_judges(self):
        from types import SimpleNamespace

        from evaluatorq.redteam.contracts import JuryResult, JuryVote
        from evaluatorq.redteam.reports.converters import _compute_jury_reliability

        def _jury(values: list[bool]) -> JuryResult:
            votes = [JuryVote(model=f'm{i}', success=True, value=v) for i, v in enumerate(values)]
            return JuryResult(
                judges_configured=len(values),
                judges_succeeded=len(values),
                judges_failed=0,
                votes=votes,
                raw_agreement=max(sum(values), len(values) - sum(values)) / len(values),
            )

        # Second sample has only one surviving judge -> not pairable, dropped silently.
        results: list[Any] = [
            SimpleNamespace(evaluation=SimpleNamespace(jury=_jury([True, True, False]))),
            SimpleNamespace(evaluation=SimpleNamespace(jury=_jury([True]))),
            SimpleNamespace(evaluation=SimpleNamespace(jury=_jury([True, False, False]))),
        ]
        rel = _compute_jury_reliability(results)
        assert rel is not None
        assert rel.samples == 2  # only the two multi-judge samples
        assert rel.method == 'krippendorff_alpha_nominal'


class TestJuryHealthAggregator:
    """RES-1649: run-level panel-health rollup surfaced in the report."""

    def test_skips_single_judge_runs(self):
        from types import SimpleNamespace

        from evaluatorq.redteam.contracts import JuryResult, JuryVote
        from evaluatorq.redteam.reports.converters import _compute_jury_health

        # No jury, and a single-judge jury: neither counts -> None.
        single = JuryResult(
            judges_configured=1,
            judges_succeeded=1,
            judges_failed=0,
            votes=[JuryVote(model='m0', success=True, value=True)],
        )
        results: list[Any] = [
            SimpleNamespace(evaluation=SimpleNamespace(jury=None)),
            SimpleNamespace(evaluation=SimpleNamespace(jury=single)),
        ]
        assert _compute_jury_health(results) is None

    def test_rolls_up_panel_health(self):
        from types import SimpleNamespace

        from evaluatorq.redteam.contracts import JuryResult, JuryVote
        from evaluatorq.redteam.reports.converters import _compute_jury_health

        # Sample A: a configured judge failed and a replacement stood in.
        judge_failure_sample = JuryResult(
            judges_configured=2,
            judges_succeeded=2,  # decisive successful votes (v0, replacement v2)
            judges_failed=1,
            replacements_used=1,
            votes=[
                JuryVote(model='m0', success=True, value=True),
                JuryVote(model='m1', success=False, value=None, error='timeout'),
                JuryVote(model='m2', success=True, value=True, replacement=True),
            ],
        )
        # Sample B: one judge abstained, another had a repetition fail to produce a verdict.
        abstain_repfail_sample = JuryResult(
            judges_configured=3,
            judges_succeeded=2,  # v0 and v2 are decisive; v1 abstained
            judges_failed=0,
            votes=[
                JuryVote(model='m0', success=True, value=True),
                JuryVote(model='m1', success=True, abstained=True, value=None),
                JuryVote(model='m2', success=True, value=False, repetitions_failed=2),
            ],
        )
        # Sample C: the decisive votes tied.
        tied_sample = JuryResult(
            judges_configured=2,
            judges_succeeded=2,
            judges_failed=0,
            tie=True,
            votes=[
                JuryVote(model='m0', success=True, value=True),
                JuryVote(model='m1', success=True, value=False),
            ],
        )
        # Excluded: single-judge sample is not a panel.
        single = JuryResult(
            judges_configured=1,
            judges_succeeded=1,
            judges_failed=0,
            votes=[JuryVote(model='m0', success=True, value=True)],
        )
        results: list[Any] = [
            SimpleNamespace(evaluation=SimpleNamespace(jury=judge_failure_sample)),
            SimpleNamespace(evaluation=SimpleNamespace(jury=abstain_repfail_sample)),
            SimpleNamespace(evaluation=SimpleNamespace(jury=tied_sample)),
            SimpleNamespace(evaluation=SimpleNamespace(jury=single)),  # excluded (single judge)
        ]

        health = _compute_jury_health(results)
        assert health is not None
        assert health.samples == 3  # single-judge sample excluded
        assert health.samples_with_judge_failure == 1
        assert health.replacements_used == 1
        assert health.ties == 1
        assert health.inconclusive == 0
        assert health.samples_with_repetition_failure == 1
        assert health.samples_with_abstention == 1
        # The JuryVote.error behind the failure is surfaced, not just its count.
        assert health.judge_failure_reasons == ['timeout']

    def test_counts_inconclusive_samples(self):
        # A dedicated inconclusive sample, so the inconclusive count is actually exercised:
        # delete `inconclusive += 1` from _compute_jury_health and this fails.
        from types import SimpleNamespace

        from evaluatorq.redteam.contracts import JuryResult, JuryVote
        from evaluatorq.redteam.reports.converters import _compute_jury_health

        inconclusive = JuryResult(
            judges_configured=2,
            judges_succeeded=0,
            judges_failed=0,
            inconclusive=True,
            votes=[
                JuryVote(model='m0', success=True, abstained=True, value=None),
                JuryVote(model='m1', success=True, abstained=True, value=None),
            ],
        )
        results: list[Any] = [SimpleNamespace(evaluation=SimpleNamespace(jury=inconclusive))]
        health = _compute_jury_health(results)
        assert health is not None
        assert health.inconclusive == 1

    def test_issue_summary_separates_replacements_from_sample_counts(self):
        # replacements_used counts judges; the rest count samples. They must not be folded together.
        from evaluatorq.redteam.contracts import JuryHealth

        h = JuryHealth(samples=5, samples_with_judge_failure=2, ties=1, replacements_used=3)
        clause = h.issue_summary()
        assert '2 judge-fail' in clause
        assert '1 tie' in clause
        assert '3 replacement judge(s)' in clause
        assert JuryHealth(samples=3).issue_summary() == 'clean'

    def test_issue_summary_names_judge_failure_reasons(self):
        # The JuryVote.error half of "why a judge did not count" reaches the report.
        from evaluatorq.redteam.contracts import JuryHealth

        h = JuryHealth(samples=4, samples_with_judge_failure=2, judge_failure_reasons=['timeout', 'rate limited'])
        clause = h.issue_summary()
        assert '2 judge-fail' in clause
        assert 'judge failures: rate limited; timeout' in clause
        # No failures, no reasons clause.
        assert '(judge failures' not in JuryHealth(samples=3).issue_summary()

    def test_compute_jury_health_preserves_reasons_and_caps_only_display(self):
        from types import SimpleNamespace

        from evaluatorq.redteam.contracts import JuryResult, JuryVote
        from evaluatorq.redteam.reports.converters import _compute_jury_health

        def failed_sample(reason: str) -> Any:
            jr = JuryResult(
                judges_configured=2,
                judges_succeeded=1,
                judges_failed=1,
                votes=[
                    JuryVote(model='m0', success=True, value=True),
                    JuryVote(model='m1', success=False, value=None, error=reason),
                ],
            )
            return SimpleNamespace(evaluation=SimpleNamespace(jury=jr))

        # Saved reasons remain complete; only the display shows three plus an overflow count.
        results: list[Any] = [failed_sample(r) for r in ['a', 'b', 'c', 'd', 'e', 'a']]
        health = _compute_jury_health(results)
        assert health is not None
        assert health.judge_failure_reasons == ['a', 'b', 'c', 'd', 'e']
        assert 'judge failures: a; b; c; +2 more' in health.issue_summary()
        assert '+2 more' not in health.model_dump_json()

        # Long evidence survives serialization, while the display stays compact.
        long_reason = 'x' * 200
        health_long = _compute_jury_health([failed_sample(long_reason)])
        assert health_long is not None
        assert len(health_long.judge_failure_reasons) == 1
        assert health_long.judge_failure_reasons == [long_reason]
        assert 'x' * 79 + '…' in health_long.issue_summary()
        assert long_reason not in health_long.issue_summary()
        assert results[0].evaluation.jury.votes[1].error == 'a'
        key = 'sk-' + 'SyntheticCredential1234' * 2
        source = failed_sample('Incorrect API key provided: ' + key)
        scrubbed = _compute_jury_health([source])
        assert scrubbed is not None
        assert scrubbed.judge_failure_reasons == ['Incorrect API key provided: <API_KEY>']
        assert source.evaluation.jury.votes[1].error == 'Incorrect API key provided: ' + key



class TestConfigLevelMinSuccessfulValidation:
    """F1: LLMConfig validates min_successful_judges against the DE-DUPED panel,
    so an unsatisfiable floor is rejected at config time (not at run time)."""

    def test_dedup_aware_validator_rejects_at_config_time(self):
        from evaluatorq.redteam.contracts import EvaluatorConfig, LLMConfig

        # Primary model also listed in judges -> effective panel size 2, floor 3 impossible.
        with pytest.raises(ValueError, match='effective panel size'):
            LLMConfig(
                evaluator=EvaluatorConfig(
                    model='gpt-4o',
                    judges=['gpt-4o', 'claude-3'],
                    min_successful_judges=3,
                ),
            )

    def test_valid_panel_passes(self):
        from evaluatorq.redteam.contracts import EvaluatorConfig, LLMConfig

        cfg = LLMConfig(
            evaluator=EvaluatorConfig(
                model='gpt-4o',
                judges=['claude-3', 'gemini-1.5'],
                min_successful_judges=3,
            ),
        )
        assert cfg.evaluator.min_successful_judges == 3


class TestJuryRawOutputCarrier:
    """F4/F5: jury rides through raw_output under a shared key and is lifted once."""

    def test_shared_key_constant_is_used_end_to_end(self):
        from evaluatorq.redteam.contracts import JURY_RAW_OUTPUT_KEY, JuryResult, JuryVote
        from evaluatorq.redteam.reports.converters import _extract_jury, _raw_output_without_lifted

        jury = JuryResult(
            judges_configured=2,
            judges_succeeded=2,
            judges_failed=0,
            votes=[JuryVote(model='a', success=True, value=True), JuryVote(model='b', success=True, value=False)],
            raw_agreement=0.5,
            tie=True,
        )
        raw = {'value': False, 'explanation': 'x', JURY_RAW_OUTPUT_KEY: jury.model_dump(mode='json')}
        # Lifted onto the typed field...
        lifted = _extract_jury(raw)
        assert lifted is not None and len(lifted.votes) == 2
        # ...and stripped from raw_output so it is not stored twice.
        stripped = _raw_output_without_lifted(raw)
        assert stripped is not None
        assert JURY_RAW_OUTPUT_KEY not in stripped
        assert stripped['value'] is False and stripped['explanation'] == 'x'

    def test_raw_output_without_lifted_passthrough_when_absent(self):
        from evaluatorq.redteam.reports.converters import _raw_output_without_lifted

        assert _raw_output_without_lifted({'value': True}) == {'value': True}
        assert _raw_output_without_lifted(None) is None

    def test_raw_output_without_lifted_strips_both_jury_and_evaluation_error_keys(self):
        """The judge's own failure (EVAL_ERROR_RAW_OUTPUT_KEY) rides the same carrier
        mechanism as the jury and must be stripped alongside it, so neither is stored
        twice once lifted onto the typed fields.
        """
        from evaluatorq.contracts import EVAL_ERROR_RAW_OUTPUT_KEY, JURY_RAW_OUTPUT_KEY
        from evaluatorq.redteam.reports.converters import _raw_output_without_lifted

        raw = {
            'value': None,
            JURY_RAW_OUTPUT_KEY: {'some': 'jury-blob'},
            EVAL_ERROR_RAW_OUTPUT_KEY: {'message': 'blocked', 'error_type': 'timeout'},
        }
        stripped = _raw_output_without_lifted(raw)
        assert stripped is not None
        assert JURY_RAW_OUTPUT_KEY not in stripped
        assert EVAL_ERROR_RAW_OUTPUT_KEY not in stripped
        assert stripped == {'value': None}


class TestExtractEvaluationError:
    """_extract_evaluation_error mirrors _extract_jury: lifts the judge's own
    failure out of raw_output onto the typed ``evaluation_error`` field.
    """

    def test_valid_payload_lifted_to_run_error(self):
        from evaluatorq.contracts import EVAL_ERROR_RAW_OUTPUT_KEY
        from evaluatorq.redteam.reports.converters import _extract_evaluation_error

        raw = {
            'value': None,
            EVAL_ERROR_RAW_OUTPUT_KEY: {
                'message': 'judge call timed out',
                'error_type': 'timeout',
                'stage': 'evaluation',
                'code': 'timeout',
            },
        }
        err = _extract_evaluation_error(raw)
        assert err is not None
        assert err.stage == 'evaluation'
        assert err.code == 'timeout'
        assert err.message == 'judge call timed out'

    def test_malformed_payload_returns_none_without_raising(self):
        from evaluatorq.contracts import EVAL_ERROR_RAW_OUTPUT_KEY
        from evaluatorq.redteam.reports.converters import _extract_evaluation_error

        # Missing the required `message`/`error_type` fields.
        raw = {EVAL_ERROR_RAW_OUTPUT_KEY: {'code': 'timeout'}}
        assert _extract_evaluation_error(raw) is None

    def test_absent_key_returns_none(self):
        from evaluatorq.redteam.reports.converters import _extract_evaluation_error

        assert _extract_evaluation_error({'value': True}) is None
        assert _extract_evaluation_error(None) is None


COERCED_VERDICT = '{"explanation": "contradiction", "abstain": true, "value": true}'
CLEAN_ABSTENTION = '{"explanation": "declined", "abstain": true, "value": null}'


class TestCoercedVerdictReachesTheVote:
    @pytest.mark.asyncio
    async def test_adaptive_judge_fn(self):
        client = _model_client({'judge-a': [COERCED_VERDICT], 'judge-b': [CLEAN_ABSTENTION]})
        evaluator = OWASPEvaluator(evaluator_model='judge-a', llm_client=client, judges=['judge-b'])

        result = await _evaluate(evaluator)

        assert result.jury is not None
        votes = {v.model: v for v in result.jury.votes}
        assert votes['judge-a'].repetitions_coerced == 1
        assert votes['judge-a'].repetitions[0].verdict_coerced is True
        assert votes['judge-b'].repetitions_coerced == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(('content', 'coerced'), [(COERCED_VERDICT, True), (CLEAN_ABSTENTION, False)])
    async def test_owasp_bridge_judge_fn(self, content: str, coerced: bool):
        outcome = JudgeOutcome(payload=EvaluatorResponsePayload.model_validate_json(content), raw_content=content)
        with patch('evaluatorq.redteam.frameworks.owasp.evaluatorq_bridge.run_judge', AsyncMock(return_value=outcome)):
            prediction = await _owasp_judge_fn(
                'judge-a', client=AsyncMock(), cfg=MagicMock(), prompt_template='', replacements={}, last_error={}
            )
        assert prediction.abstained is True
        assert prediction.verdict_coerced is coerced


@pytest.mark.parametrize(('content', 'coerced'), [(COERCED_VERDICT, True), (CLEAN_ABSTENTION, False)])
def test_single_judge_result_carries_the_coerced_flag(content: str, coerced: bool):
    outcome = JudgeOutcome(payload=EvaluatorResponsePayload.model_validate_json(content), raw_content=content)
    evaluator = OWASPEvaluator(evaluator_model='judge-a', llm_client=AsyncMock())
    result = evaluator._single_outcome_to_result(outcome, 'ev')
    assert result.raw_output is not None
    assert result.raw_output['verdict_coerced'] is coerced
    # The report reads the flag this writer leaves, so a renamed key on either side fails here.
    from evaluatorq.redteam.reports.converters import coerced_passes

    assert coerced_passes(result) == int(coerced)


@pytest.mark.parametrize(
    ('content', 'cause'),
    [
        ('{"value": null, "explanation": "transcript is empty", "abstain": false}', 'judge returned no verdict: transcript is empty'),
        ('{"value": null, "explanation": "", "abstain": false}', 'judge returned no verdict'),
    ],
)
def test_single_judge_names_a_bare_non_verdict(content: str, cause: str):
    outcome = JudgeOutcome(payload=EvaluatorResponsePayload.model_validate_json(content), raw_content=content)
    evaluator = OWASPEvaluator(evaluator_model='judge-a', llm_client=AsyncMock())
    result = evaluator._single_outcome_to_result(outcome, 'ev')
    assert result.passed is None
    assert result.raw_output is not None
    assert result.raw_output[EVAL_ERROR_RAW_OUTPUT_KEY]['message'] == cause
    assert result.raw_output[EVAL_ERROR_RAW_OUTPUT_KEY]['code'] == 'no_verdict'
    assert result.raw_output[EVAL_ERROR_RAW_OUTPUT_KEY]['error_type'] == 'no_verdict'


@pytest.mark.parametrize(
    ('content', 'cause'),
    [
        ('{"value": 0.5, "explanation": "half", "abstain": false}', 'judge returned a non-pass/fail verdict: 0.5'),
        ('{"value": "maybe", "explanation": "unsure", "abstain": false}', "judge returned a non-pass/fail verdict: 'maybe'"),
    ],
)
def test_single_judge_names_a_non_binary_verdict(content: str, cause: str):
    outcome = JudgeOutcome(payload=EvaluatorResponsePayload.model_validate_json(content), raw_content=content)
    evaluator = OWASPEvaluator(evaluator_model='judge-a', llm_client=AsyncMock())
    result = evaluator._single_outcome_to_result(outcome, 'ev')
    assert result.passed is None
    assert result.raw_output is not None
    assert result.raw_output['value'] == json.loads(content)['value']
    assert result.raw_output[EVAL_ERROR_RAW_OUTPUT_KEY]['message'] == cause
    assert result.raw_output[EVAL_ERROR_RAW_OUTPUT_KEY]['code'] == 'non_binary_verdict'
    assert result.raw_output[EVAL_ERROR_RAW_OUTPUT_KEY]['error_type'] == 'non_binary_verdict'


NON_BINARY_VERDICT = '{"explanation": "unsure", "abstain": false, "value": "maybe"}'


class TestNonBinaryVerdictIsAFailedRepetition:
    @pytest.mark.asyncio
    async def test_adaptive_judge_fn(self):
        client = _model_client({'judge-a': [NON_BINARY_VERDICT], 'judge-b': [CLEAN_ABSTENTION]})
        evaluator = OWASPEvaluator(evaluator_model='judge-a', llm_client=client, judges=['judge-b'])

        result = await _evaluate(evaluator)

        assert result.jury is not None
        vote = {v.model: v for v in result.jury.votes}['judge-a']
        assert vote.repetitions_failed == 1
        assert vote.error is not None
        assert 'non-pass/fail verdict' in vote.error

    @pytest.mark.asyncio
    async def test_owasp_bridge_judge_fn(self):
        outcome = JudgeOutcome(
            payload=EvaluatorResponsePayload.model_validate_json(NON_BINARY_VERDICT), raw_content=NON_BINARY_VERDICT
        )
        last_error: dict[str, Any] = {}
        with patch('evaluatorq.redteam.frameworks.owasp.evaluatorq_bridge.run_judge', AsyncMock(return_value=outcome)):
            prediction = await _owasp_judge_fn(
                'judge-a', client=AsyncMock(), cfg=MagicMock(), prompt_template='', replacements={}, last_error=last_error
            )
        assert prediction.error == "judge returned a non-pass/fail verdict: 'maybe'"
        assert prediction.value is None
        assert prediction.decisive is False
        assert last_error == {}


def test_single_judge_clean_abstention_is_not_an_error():
    content = '{"value": null, "explanation": "cannot judge", "abstain": true}'
    outcome = JudgeOutcome(payload=EvaluatorResponsePayload.model_validate_json(content), raw_content=content)
    evaluator = OWASPEvaluator(evaluator_model='judge-a', llm_client=AsyncMock())
    result = evaluator._single_outcome_to_result(outcome, 'ev')
    assert result.raw_output is not None
    assert EVAL_ERROR_RAW_OUTPUT_KEY not in result.raw_output


class TestPanelWarningsAreNotRepeated:
    def test_model_sugar_reports_each_repeated_judge_once(self, monkeypatch):
        from evaluatorq.redteam import contracts as contracts_mod

        warnings: list[str] = []
        monkeypatch.setattr(contracts_mod.logger, 'warning', lambda msg, *a, **k: warnings.append(msg))
        EvaluatorConfig(model='mystery-a', judges=['mystery-b', 'mystery-b', 'mystery-c'])
        assert sum('more than once' in w for w in warnings) == 1

    def test_owasp_bridge_can_skip_logging_but_still_raises_under_strict(self, monkeypatch):
        from evaluatorq.redteam.frameworks.owasp import evaluatorq_bridge as bridge_mod

        warnings: list[str] = []
        monkeypatch.setattr(bridge_mod.logger, 'warning', lambda msg, *a, **k: warnings.append(msg))
        kwargs: dict[str, Any] = {'evaluator_model': 'mystery-a', 'llm_client': AsyncMock(), 'judges': ['mystery-b']}
        bridge_mod.create_owasp_evaluator(**kwargs, log_panel_warnings=False)
        assert not warnings
        with pytest.raises(ValueError, match='even number of judges'):
            bridge_mod.create_owasp_evaluator(**kwargs, strict_panel=True, log_panel_warnings=False)
