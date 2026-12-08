"""EvaluatorQ adapter for replaying projected traces through the classifier."""

from __future__ import annotations

import json
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from itertools import starmap
from typing import TYPE_CHECKING, Any

from loguru import logger

from evaluatorq.common.judge import CLASSIFY_TIMEOUT_MS, JudgeOutcome, judge_error_payload, run_classify_judges
from evaluatorq.common.jury import no_verdict_message
from evaluatorq.common.llm_call import classify_request_body
from evaluatorq.common.model_input import effective_trace_input_chars, fit_classifier_input
from evaluatorq.contracts import JuryRepetition, JuryResult, JuryVote, LLMCallConfig, TokenUsage
from evaluatorq.evaluatorq import _AbortEvaluation, evaluatorq
from evaluatorq.types import DataPoint, DataPointResult, EvaluationResult, Evaluator, ScorerParameter

from .debug import enabled as debug_enabled
from .models import CompiledQuery, DimensionAnswer, TraceClassification, TraceProjection, TraceRecord

if TYPE_CHECKING:
    from openai import AsyncOpenAI


def build_datapoint(trace: TraceRecord, projection: TraceProjection) -> DataPoint:
    """Build a no-inference replay row while retaining the projected classifier state."""

    return DataPoint(
        inputs={
            'trace_id': trace.trace_id,
            'span_id': trace.span_id,
            'classifier_state': projection.payload,
            'messages': [{'role': 'assistant', 'content': 'classifier state prepared'}],
        }
    )


def _question_key(index: int) -> str:
    return f'd{index}'


def classifier_questions(dimensions: Sequence[CompiledQuery]) -> dict[str, Any]:
    """Return the keyed question objects used by every trace-classifier request."""
    return {_question_key(index): dimension.task for index, dimension in enumerate(dimensions)}


def build_classifier_evaluator(
    dimensions: Sequence[CompiledQuery],
    *,
    model: str,
    client: AsyncOpenAI,
    global_char_cap: int | None = None,
    question_payloads: Mapping[str, Any] | None = None,
) -> Evaluator:
    """Configure one EvaluatorQ judge that asks every dimension about the exact projected state.

    A classify model answers all dimensions in one call. The score's ``raw_output['dimensions']``
    keeps one single-seat jury result per dimension, in dimension order.
    """

    questions = classifier_questions(dimensions) if question_payloads is None else question_payloads
    input_cap = global_char_cap if global_char_cap is not None else effective_trace_input_chars()
    cfg = LLMCallConfig(model=model, timeout_ms=CLASSIFY_TIMEOUT_MS)

    async def score(params: ScorerParameter) -> EvaluationResult:
        trace_id = str(params['data'].inputs.get('trace_id') or '')
        state = params['data'].inputs['classifier_state']
        state = fit_classifier_input(
            state,
            model=model,
            questions=questions,
            global_char_cap=input_cap,
        )
        if debug_enabled():
            logger.debug(
                'Trace finder trace classifier request trace_id={} model={} input={}',
                trace_id,
                model,
                json.dumps(classify_request_body(model, state, questions), ensure_ascii=False),
            )
        outcomes = await run_classify_judges(
            client=client,
            model=model,
            cfg=cfg,
            state=state,
            questions=questions,
            span_attributes={'orq.llm.purpose': 'judge'},
        )
        if debug_enabled():
            for key, outcome in outcomes.items():
                logger.debug(
                    'Trace finder trace classifier response trace_id={} dimension={} model={} endpoint={} output={} error={}',
                    trace_id,
                    key,
                    model,
                    outcome.endpoint,
                    outcome.raw_content or (json.dumps(outcome.raw_output) if outcome.raw_output is not None else ''),
                    outcome.error_message,
                )
        results = [_outcome_result(outcomes[key], model=model) for key in questions]
        # One /decisions reply answers every dimension and rides on each outcome; count it once.
        usages = {id(outcome.token_usage): outcome.token_usage for outcome in outcomes.values() if outcome.token_usage}
        token_usage: TokenUsage | None = None
        for usage in usages.values():
            token_usage = usage if token_usage is None else token_usage + usage
        return EvaluationResult(
            value={key: result.value for key, result in zip(questions, results, strict=True)},
            token_usage=token_usage,
            raw_output={
                'dimensions': [
                    {'value': result.value, 'explanation': result.explanation, 'raw_output': result.raw_output}
                    for result in results
                ]
            },
        )

    return {'name': 'classifier', 'scorer': score}


def _outcome_result(outcome: JudgeOutcome, *, model: str) -> EvaluationResult:
    """Keep the familiar single-seat jury result shape around a direct classify outcome."""

    payload = outcome.payload
    payload_value = payload.value if payload is not None else None
    payload_explanation = payload.explanation if payload is not None else None
    mechanical_success = outcome.error_kind is None and payload is not None
    abstained = mechanical_success and bool(payload and payload.abstain)
    decisive = mechanical_success and not abstained and payload_value is not None
    success = decisive or abstained
    message = outcome.error_message or (None if success else no_verdict_message(payload_explanation or ''))
    repetition = JuryRepetition(
        value=payload_value if decisive else None,
        explanation=payload_explanation,
        raw_output=outcome.raw_output,
        verdict_coerced=outcome.verdict_coerced,
    )
    vote = JuryVote(
        model=model,
        success=success,
        abstained=abstained,
        value=payload_value if decisive else None,
        explanation=payload_explanation or '',
        error=message if not success else None,
        repetitions=[repetition],
        repetitions_failed=0 if success else 1,
        repetitions_coerced=1 if outcome.verdict_coerced else 0,
    )
    jury = JuryResult(
        judges_configured=1,
        judges_succeeded=1 if decisive else 0,
        judges_failed=0 if success else 1,
        inconclusive=not decisive,
        votes=[vote],
        raw_agreement=1.0 if decisive else None,
    )
    raw_output: dict[str, Any] = {'jury': jury.model_dump(mode='json')}
    if not success:
        raw_output['evaluation_error'] = (
            judge_error_payload(outcome, 'classifier')
            if outcome.error_kind is not None
            else {
                'message': message,
                'error_type': 'no_verdict',
                'stage': 'evaluation',
                'code': 'no_verdict',
                'details': {'evaluator_id': 'classifier'},
            }
        )
    result_value = payload_value if success and payload_value is not None else 'inconclusive'
    return EvaluationResult(
        value=result_value,
        explanation=payload_explanation if payload is not None else message,
        token_usage=outcome.token_usage,
        raw_output=raw_output,
    )


def matches_selection(value: object, compiled: CompiledQuery) -> bool:
    """Return whether a conclusive classifier verdict satisfies the compiled inclusion rule."""

    if value is None:
        return False
    selection = compiled.selection
    if selection.kind == 'values':
        return any(type(value) is type(candidate) and value == candidate for candidate in selection.values)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return value >= selection.value if selection.operator == 'gte' else value <= selection.value


def parse_datapoint_result(result: DataPointResult, dimensions: Sequence[CompiledQuery]) -> TraceClassification:
    """Collapse EvaluatorQ's result tree into one trace result with an answer per dimension.

    A dimension whose verdict cannot be read keeps its own error; the trace then carries every
    dimension error and is not matched.
    """

    raw_result = result.model_dump(mode='json', by_alias=True)
    inputs = result.data_point.inputs
    trace_id = str(inputs.get('trace_id', ''))
    span_id = str(inputs.get('span_id', ''))
    try:
        if result.error:
            raise _TerminalResultError(result.error)
        jobs = result.job_results
        if jobs is None or len(jobs) != 1:
            raise _TerminalResultError('expected exactly one job result')
        job = jobs[0]
        if job.error:
            raise _TerminalResultError(job.error)
        scores = job.evaluator_scores
        if scores is None or len(scores) != 1:
            raise _TerminalResultError('expected exactly one evaluator score')
        evaluator_score = scores[0]
        if evaluator_score.error:
            raise _TerminalResultError(evaluator_score.error)
        raw_output = evaluator_score.score.raw_output or {}
        entries = raw_output.get('dimensions')
        if not isinstance(entries, list) or len(entries) != len(dimensions):
            raise _TerminalResultError(f'expected {len(dimensions)} dimension results')
    except _TerminalResultError as error:
        logger.warning('Classifier result parsing failed for trace_id={} span_id={}: {}', trace_id, span_id, error)
        return TraceClassification(trace_id=trace_id, span_id=span_id, error=str(error), raw_result=raw_result)

    answers = tuple(starmap(_dimension_answer, zip(entries, dimensions, strict=True)))
    errors = [
        f'{dimension.name}: {answer.error}'
        for answer, dimension in zip(answers, dimensions, strict=True)
        if answer.error is not None
    ]
    if errors:
        logger.warning(
            'Classifier dimensions failed for trace_id={} span_id={}: {}', trace_id, span_id, '; '.join(errors)
        )
    return TraceClassification(
        trace_id=trace_id,
        span_id=span_id,
        answers=answers,
        matched=not errors and all(answer.matched for answer in answers),
        error='; '.join(errors) or None,
        raw_result=raw_result,
    )


def _dimension_answer(entry: object, dimension: CompiledQuery) -> DimensionAnswer:
    """Validate one dimension's single-seat jury result into its answer."""

    try:
        if not isinstance(entry, Mapping):
            raise _TerminalResultError('malformed dimension result')
        raw_output = entry.get('raw_output')
        if raw_output is not None and not isinstance(raw_output, dict):
            raise _TerminalResultError('malformed dimension result')
        value = _validate_verdict(entry.get('value'), dimension, raw_output)
        confidence, probabilities = _classification_details(_raw_answer(raw_output))
    except _TerminalResultError as error:
        return DimensionAnswer(error=str(error))
    explanation = entry.get('explanation')
    return DimensionAnswer(
        value=value,
        confidence=confidence,
        probabilities=probabilities,
        matched=matches_selection(value, dimension),
        summary=explanation if isinstance(explanation, str) else None,
    )


def _validate_verdict(value: object, compiled: CompiledQuery, raw_output: dict[str, Any] | None) -> bool | float | str:
    """Reject jury failures and values outside the exact compiled task contract."""
    if raw_output:
        failure = raw_output.get('evaluation_error')
        if failure:
            message = failure.get('message') if isinstance(failure, Mapping) else str(failure)
            raise _TerminalResultError(message or 'Classifier evaluation failed')
        jury = raw_output.get('jury')
        if isinstance(jury, Mapping) and (jury.get('inconclusive') or jury.get('judges_failed')):
            errors: list[str] = []
            votes = jury.get('votes', [])
            if isinstance(votes, list):
                for vote in votes:
                    if isinstance(vote, Mapping):
                        if vote.get('abstained') is True:
                            raise _TerminalResultError('judge abstained')
                        error = vote.get('error')
                        if isinstance(error, str) and error:
                            errors.append(error)
            raise _TerminalResultError('; '.join(errors) or 'classifier jury returned an inconclusive verdict')
    kind = compiled.task.kind
    criteria = compiled.task.criteria
    if kind == 'choice' and isinstance(value, str) and isinstance(criteria, dict) and value in criteria:
        return value
    if kind == 'noul' and isinstance(value, bool):
        return value
    if kind == 'score' and isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= 1:
        return float(value)
    raise _TerminalResultError(f'Invalid {kind} verdict: {value!r}')


def _raw_answer(raw_output: dict[str, Any] | None) -> dict[str, Any] | None:
    """Read the first and only classifier repetition from the documented Jury result tree."""

    if raw_output is None:
        return None
    try:
        jury = raw_output['jury']
        if not isinstance(jury, Mapping):
            raise TypeError
        votes = jury.get('votes')
        if not isinstance(votes, list):
            raise TypeError
        vote = votes[0]
        if not isinstance(vote, Mapping):
            raise TypeError
        repetitions = vote.get('repetitions')
        if not isinstance(repetitions, list):
            raise TypeError
        repetition = repetitions[0]
        if not isinstance(repetition, Mapping):
            raise TypeError
        answer = repetition.get('raw_output')
    except (IndexError, KeyError, TypeError) as error:
        raise _TerminalResultError('malformed classifier result tree') from error
    if answer is None:
        return None
    if not isinstance(answer, Mapping):
        raise _TerminalResultError('malformed classifier result tree')
    return dict(answer)


def _classification_details(raw_answer: dict[str, Any] | None) -> tuple[float | None, dict[str, float] | None]:
    """Keep optional confidence information absent when the classifier did not report it."""

    if raw_answer is None:
        return None, None
    confidence = raw_answer.get('confidence')
    probabilities = raw_answer.get('probabilities')
    if confidence is not None and (
        isinstance(confidence, bool)
        or not isinstance(confidence, int | float)
        or not math.isfinite(confidence)
        or not 0 <= confidence <= 1
    ):
        raise _TerminalResultError('malformed classifier confidence')
    if probabilities is not None:
        if not isinstance(probabilities, dict) or any(
            not isinstance(label, str)
            or isinstance(probability, bool)
            or not isinstance(probability, int | float)
            or not math.isfinite(probability)
            or not 0 <= probability <= 1
            for label, probability in probabilities.items()
        ):
            raise _TerminalResultError('malformed classifier probabilities')
        probabilities = {label: float(probability) for label, probability in probabilities.items()}
    return (None if confidence is None else float(confidence)), probabilities


async def run_classifier(
    traces: tuple[TraceRecord, ...],
    projections: dict[str, TraceProjection],
    dimensions: Sequence[CompiledQuery],
    *,
    model: str,
    client: AsyncOpenAI,
    parallelism: int,
    on_complete: Callable[[TraceClassification], Awaitable[None]],
    trace_input_chars: int | None = None,
    question_payloads: Mapping[str, Any] | None = None,
) -> list[TraceClassification]:
    """Evaluate all selected traces, forwarding each terminal result exactly once.

    With no dimensions the filters already answered the question: every trace is matched and
    no classifier call is made.
    """

    classifications: list[TraceClassification] = []
    if not dimensions:
        for trace in traces:
            classification = TraceClassification(trace_id=trace.trace_id, span_id=trace.span_id, matched=True)
            await on_complete(classification)
            classifications.append(classification)
        return classifications

    evaluator = build_classifier_evaluator(
        dimensions,
        model=model,
        client=client,
        global_char_cap=trace_input_chars,
        question_payloads=question_payloads,
    )

    async def complete(result: DataPointResult) -> None:
        # evaluatorq() logs and skips a failing callback; a lost classification must fail the run instead.
        try:
            classification = parse_datapoint_result(result, dimensions)
            await on_complete(classification)
            classifications.append(classification)
        except Exception as error:
            raise _AbortEvaluation from error

    try:
        await evaluatorq(
            'classifier-trace-finder',
            data=[build_datapoint(trace, projections[trace.trace_id]) for trace in traces],
            evaluators=[evaluator],
            inference=False,
            datapoint_parallelism=parallelism,
            llm_parallelism=parallelism,
            on_datapoint_complete=complete,
            print_results=False,
            _send_results=False,
        )
    except _AbortEvaluation as aborted:
        raise (aborted.__cause__ or aborted) from None
    return classifications


class _TerminalResultError(ValueError):
    """Expected terminal failures that still deserve a trace classification."""
