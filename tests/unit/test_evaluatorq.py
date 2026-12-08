"""Test that evaluatorq runs correctly with various scenarios."""

import asyncio
import importlib
import inspect
import random

import pytest

from evaluatorq import evaluatorq
from evaluatorq.common.parallelism import resolve_datapoint_parallelism
from evaluatorq.evaluatorq import check_pass_failures
from evaluatorq.fetch_data import DataPointBatch
from evaluatorq.send_results import OrqResponse
from evaluatorq.types import (
    DataPoint,
    DatasetIdInput,
    DataPointResult,
    EvaluationResult,
    EvaluatorParams,
    EvaluatorScore,
    JobResult,
    ScorerParameter,
)

# Sample text data
SAMPLE_TEXTS = [
    "The quick brown fox jumps over the lazy dog",
    "Python is a powerful programming language",
    "Machine learning models require large datasets",
]


async def text_analyzer(data: DataPoint, _row: int):
    """Simple text analysis job."""
    text = str(data.inputs["text"])
    await asyncio.sleep(0.001)

    words = text.split()
    return {
        "name": "text-analyzer",
        "output": {
            "length": len(text),
            "word_count": len(words),
        },
    }


async def length_check_scorer(params: ScorerParameter) -> EvaluationResult:
    """Evaluate if output length is sufficient."""
    output = params["output"]

    if not isinstance(output, dict) or "length" not in output:
        return EvaluationResult(value="N/A", explanation="Not applicable")

    passes = bool(output["length"] > 20)
    return EvaluationResult(
        value=1 if passes else 0,
        explanation="Text length is sufficient" if passes else "Text too short",
    )


def generate_test_data(count: int):
    """Generate test data points."""
    return [
        DataPoint(inputs={"text": random.choice(SAMPLE_TEXTS)}) for _ in range(count)
    ]


@pytest.mark.asyncio
async def test_evaluatorq_basic():
    """Test that evaluatorq runs correctly with basic setup."""
    data_points = generate_test_data(10)

    results = await evaluatorq(
        "test-basic",
        data=data_points,
        jobs=[text_analyzer],
        evaluators=[
            {
                "name": "length-check",
                "scorer": length_check_scorer,
            },
        ],
        datapoint_parallelism=5,
        print_results=False,
    )

    # Verify evaluatorq returns results
    assert results is not None
    assert len(results) == 10

    # Verify each result has expected structure (DataPointResult objects)
    for result in results:
        assert hasattr(result, "data_point")
        assert hasattr(result, "job_results")
        assert result.job_results is not None
        assert len(result.job_results) > 0


@pytest.mark.asyncio
async def test_evaluatorq_with_parallelism():
    """Test that evaluatorq handles parallelism correctly."""
    data_points = generate_test_data(100)

    results = await evaluatorq(
        "test-parallelism",
        data=data_points,
        jobs=[text_analyzer],
        evaluators=[
            {
                "name": "length-check",
                "scorer": length_check_scorer,
            },
        ],
        datapoint_parallelism=10,
        print_results=False,
    )

    assert results is not None
    assert len(results) == 100


@pytest.mark.asyncio
async def test_evaluatorq_parallelism_limit():
    """Test that concurrent data points never exceed the parallelism value."""
    parallelism = 3
    data_points = generate_test_data(20)

    concurrent_count = 0
    max_concurrent = 0
    lock = asyncio.Lock()

    async def tracking_job(data: DataPoint, _row: int):
        nonlocal concurrent_count, max_concurrent
        async with lock:
            concurrent_count += 1
            if concurrent_count > max_concurrent:
                max_concurrent = concurrent_count

        await asyncio.sleep(0.05)

        async with lock:
            concurrent_count -= 1

        text = str(data.inputs["text"])
        return {"name": "tracking-job", "output": {"length": len(text)}}

    results = await evaluatorq(
        "test-concurrency-limit",
        data=data_points,
        jobs=[tracking_job],
        evaluators=[],
        datapoint_parallelism=parallelism,
        print_results=False,
    )

    assert results is not None
    assert len(results) == 20
    assert max_concurrent <= parallelism, (
        f"Max concurrent data points ({max_concurrent}) exceeded parallelism ({parallelism})"
    )


@pytest.mark.asyncio
async def test_evaluatorq_defaults_to_concurrent_execution():
    """Omitting `parallelism` must run datapoints concurrently, not serially.

    Every other parallelism test passes the value explicitly, so reverting the
    default from 10 back to 1 used to leave the whole suite green while silently
    serializing every caller who takes the default — which is most of them.
    Asserted behaviourally rather than against the literal: a datapoint that
    starts before an earlier one finishes is the property that matters, and it
    holds for any default above 1.
    """
    data_points = generate_test_data(10)

    concurrent_count = 0
    max_concurrent = 0
    lock = asyncio.Lock()

    async def tracking_job(data: DataPoint, _row: int):
        nonlocal concurrent_count, max_concurrent
        async with lock:
            concurrent_count += 1
            max_concurrent = max(max_concurrent, concurrent_count)
        await asyncio.sleep(0.05)
        async with lock:
            concurrent_count -= 1
        return {"name": "tracking-job", "output": {"ok": True}}

    await evaluatorq(
        "test-default-parallelism",
        data=data_points,
        jobs=[tracking_job],
        evaluators=[],
        print_results=False,
    )

    assert max_concurrent > 1, (
        f"bare evaluatorq() ran datapoints serially (max concurrent {max_concurrent})"
    )
    # `evaluatorq()` resolves the deprecated alias before applying a default, so its
    # signature default is None and the number itself lives on `EvaluatorParams`.
    assert EvaluatorParams.model_fields["datapoint_parallelism"].default == 10
    assert inspect.signature(evaluatorq).parameters["datapoint_parallelism"].default is None
    assert resolve_datapoint_parallelism(None, None, default=10, caller="evaluatorq") == 10


@pytest.mark.asyncio
async def test_evaluatorq_stress():
    """Stress test with larger dataset."""
    data_points = generate_test_data(300)

    results = await evaluatorq(
        "test-stress",
        data=data_points,
        jobs=[text_analyzer],
        evaluators=[
            {
                "name": "length-check",
                "scorer": length_check_scorer,
            },
        ],
        datapoint_parallelism=10,
        print_results=False,
    )

    assert results is not None
    assert len(results) == 300


@pytest.mark.asyncio
async def test_streaming_fetch_failure_cancels_in_flight_datapoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fetch failure must not leave processing tasks running or unobserved."""
    evaluatorq_module = importlib.import_module('evaluatorq.evaluatorq')

    created_tasks: list[asyncio.Task[object]] = []
    unhandled: list[dict[str, object]] = []
    loop = asyncio.get_running_loop()
    previous_exception_handler = loop.get_exception_handler()

    def capture_unhandled(_loop: asyncio.AbstractEventLoop, context: dict[str, object]) -> None:
        unhandled.append(context)

    async def failing_fetch(*_args: object, **_kwargs: object):
        yield DataPointBatch(
            datapoints=[DataPoint(inputs={'row': index}) for index in range(3)],
            has_more=True,
            batch_number=1,
        )
        await asyncio.sleep(0)
        raise RuntimeError('fetch failed after first batch')

    async def slow_job(_data: DataPoint, _row: int):
        await asyncio.Event().wait()
        return {'name': 'slow', 'output': 'unreachable'}

    async def track_processing(*_args: object, **_kwargs: object) -> list[object]:
        task = asyncio.current_task()
        assert task is not None
        created_tasks.append(task)
        await asyncio.Event().wait()
        return []

    monkeypatch.setattr(evaluatorq_module, 'setup_orq_client', lambda _api_key: object())
    monkeypatch.setattr(evaluatorq_module, 'fetch_dataset_batches', failing_fetch)
    monkeypatch.setattr(evaluatorq_module, 'process_data_point', track_processing)
    monkeypatch.setenv('ORQ_API_KEY', 'test-key')
    loop.set_exception_handler(capture_unhandled)

    try:
        with pytest.raises(RuntimeError, match='fetch failed after first batch'):
            await evaluatorq_module.evaluatorq(
                'streaming-fetch-failure',
                data=DatasetIdInput(dataset_id='dataset'),
                jobs=[slow_job],
                print_results=False,
                _send_results=False,
            )

        assert len(created_tasks) == 3
        assert all(task.done() and task.cancelled() for task in created_tasks)
        assert unhandled == []
    finally:
        loop.set_exception_handler(previous_exception_handler)
        for task in created_tasks:
            task.cancel()
        await asyncio.gather(*created_tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_streaming_polling_and_processing_failures_are_both_surfaced(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A polling failure is logged without hiding a processing failure from the caller."""
    evaluatorq_module = importlib.import_module('evaluatorq.evaluatorq')
    progress_updates = 0

    class PollingFailureProgress:
        async def update_progress(self, **_kwargs: object) -> None:
            nonlocal progress_updates
            progress_updates += 1
            if progress_updates == 2:
                raise RuntimeError('polling failed')

    async def fetch_one_batch(*_args: object, **_kwargs: object):
        yield DataPointBatch(
            datapoints=[DataPoint(inputs={'row': 0})],
            has_more=False,
            batch_number=1,
        )
        await asyncio.sleep(0)

    async def failing_processing(*_args: object, **_kwargs: object) -> list[object]:
        raise RuntimeError('processing failed')

    async def job(_data: DataPoint, _row: int):
        return {'name': 'job', 'output': 'output'}

    monkeypatch.setattr(evaluatorq_module, 'ProgressService', PollingFailureProgress)
    monkeypatch.setattr(evaluatorq_module, 'setup_orq_client', lambda _api_key: object())
    monkeypatch.setattr(evaluatorq_module, 'fetch_dataset_batches', fetch_one_batch)
    monkeypatch.setattr(evaluatorq_module, 'process_data_point', failing_processing)
    monkeypatch.setenv('ORQ_API_KEY', 'test-key')

    with caplog.at_level('WARNING'), pytest.raises(RuntimeError) as exc_info:
        await evaluatorq_module.evaluatorq(
            'streaming-multiple-failures',
            data=DatasetIdInput(dataset_id='dataset'),
            jobs=[job],
            print_results=False,
            _send_results=False,
        )

    assert 'processing failed' in str(exc_info.value)
    assert 'polling failed' not in str(exc_info.value)
    assert 'Progress polling stopped after display failure' in caplog.text
    assert 'RuntimeError' in caplog.text


@pytest.mark.asyncio
async def test_streaming_progress_failure_returns_completed_results(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A progress display fault degrades to a warning after processing completes."""
    evaluatorq_module = importlib.import_module('evaluatorq.evaluatorq')
    progress_failed = asyncio.Event()
    progress_updates = 0

    class ProgressFailureService:
        async def update_progress(self, **_kwargs: object) -> None:
            nonlocal progress_updates
            progress_updates += 1
            if progress_updates == 2:
                progress_failed.set()
                raise BrokenPipeError('progress pipe closed')

    async def fetch_one_batch(*_args: object, **_kwargs: object):
        yield DataPointBatch(
            datapoints=[DataPoint(inputs={'row': 0})],
            has_more=False,
            batch_number=1,
        )
        await progress_failed.wait()

    async def job(_data: DataPoint, _row: int):
        return {'name': 'job', 'output': 'output'}

    monkeypatch.setattr(evaluatorq_module, 'ProgressService', ProgressFailureService)
    monkeypatch.setattr(evaluatorq_module, 'setup_orq_client', lambda _api_key: object())
    monkeypatch.setattr(evaluatorq_module, 'fetch_dataset_batches', fetch_one_batch)
    monkeypatch.setenv('ORQ_API_KEY', 'test-key')

    with caplog.at_level('WARNING'):
        results = await evaluatorq_module.evaluatorq(
            'streaming-progress-failure',
            data=DatasetIdInput(dataset_id='dataset'),
            jobs=[job],
            print_results=False,
            _send_results=False,
        )

    assert len(results) == 1
    assert 'Progress polling stopped after display failure' in caplog.text
    assert 'BrokenPipeError' in caplog.text
    assert 'progress pipe closed' in caplog.text


@pytest.mark.asyncio
async def test_streaming_final_progress_failure_returns_completed_results(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A final progress display fault must not hide completed streaming results."""
    evaluatorq_module = importlib.import_module('evaluatorq.evaluatorq')
    poll_seen = asyncio.Event()
    initial_seen = False
    polling_task: asyncio.Task[object] | None = None
    progress_updates: list[dict[str, object]] = []

    class FinalProgressFailureService:
        async def update_progress(self, **kwargs: object) -> None:
            nonlocal initial_seen, polling_task
            progress_updates.append(kwargs)
            current_task = asyncio.current_task()
            if kwargs.get('total_data_points') == 0 and kwargs.get('current_data_point') == 0:
                if initial_seen:
                    polling_task = current_task
                    poll_seen.set()
                else:
                    initial_seen = True
            elif (
                kwargs.get('total_data_points') == 1
                and kwargs.get('current_data_point') == 1
                and current_task is not polling_task
            ):
                raise BrokenPipeError('final progress pipe closed')

    async def fetch_one_batch(*_args: object, **_kwargs: object):
        await poll_seen.wait()
        yield DataPointBatch(
            datapoints=[DataPoint(inputs={'row': 0})],
            has_more=False,
            batch_number=1,
        )

    async def job(_data: DataPoint, _row: int):
        return {'name': 'job', 'output': 'output'}

    monkeypatch.setattr(evaluatorq_module, 'ProgressService', FinalProgressFailureService)
    monkeypatch.setattr(evaluatorq_module, 'setup_orq_client', lambda _api_key: object())
    monkeypatch.setattr(evaluatorq_module, 'fetch_dataset_batches', fetch_one_batch)
    monkeypatch.setenv('ORQ_API_KEY', 'test-key')

    with caplog.at_level('WARNING'):
        results = await evaluatorq_module.evaluatorq(
            'streaming-final-progress-failure',
            data=DatasetIdInput(dataset_id='dataset'),
            jobs=[job],
            print_results=False,
            _send_results=False,
        )

    assert len(results) == 1
    assert len(progress_updates) >= 3
    assert 'final progress pipe closed' in caplog.text
    assert 'BrokenPipeError' in caplog.text


@pytest.mark.asyncio
async def test_streaming_processing_cancellation_is_surfaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A self-cancelled task is surfaced while fetch- and poller-cancelled tasks are filtered."""
    evaluatorq_module = importlib.import_module('evaluatorq.evaluatorq')
    processing_cancelled = asyncio.Event()

    async def fetch_one_batch(*_args: object, **_kwargs: object):
        yield DataPointBatch(
            datapoints=[DataPoint(inputs={'row': 0}), DataPoint(inputs={'row': 1})],
            has_more=False,
            batch_number=1,
        )
        await processing_cancelled.wait()
        await asyncio.sleep(0)
        raise RuntimeError('fetch failed after processing cancellation')

    async def cancelled_processing(_data: DataPoint, row: int, *_args: object) -> list[object]:
        task = asyncio.current_task()
        assert task is not None
        if row == 0:
            task.cancel()
            processing_cancelled.set()
            await asyncio.sleep(0)
        await asyncio.Event().wait()
        return []

    async def job(_data: DataPoint, _row: int):
        return {'name': 'job', 'output': 'output'}

    monkeypatch.setattr(evaluatorq_module, 'setup_orq_client', lambda _api_key: object())
    monkeypatch.setattr(evaluatorq_module, 'fetch_dataset_batches', fetch_one_batch)
    monkeypatch.setattr(evaluatorq_module, 'process_data_point', cancelled_processing)
    monkeypatch.setenv('ORQ_API_KEY', 'test-key')

    with pytest.raises(RuntimeError) as exc_info:
        await evaluatorq_module.evaluatorq(
            'streaming-processing-cancellation',
            data=DatasetIdInput(dataset_id='dataset'),
            jobs=[job],
            print_results=False,
            _send_results=False,
        )

    streaming_error_type = getattr(evaluatorq_module, '_StreamingEvaluationError', None)
    assert streaming_error_type is not None
    assert isinstance(exc_info.value, streaming_error_type)
    streaming_errors = getattr(exc_info.value, 'errors', None)
    assert isinstance(streaming_errors, list)
    assert len(streaming_errors) == 2
    assert any(isinstance(error, RuntimeError) and 'fetch failed' in str(error) for error in streaming_errors)
    assert sum(isinstance(error, asyncio.CancelledError) for error in streaming_errors) == 1


@pytest.mark.asyncio
async def test_streaming_caller_cancellation_wins_over_processing_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Caller cancellation must not be wrapped with a coincident task failure."""
    evaluatorq_module = importlib.import_module('evaluatorq.evaluatorq')
    caller_task = asyncio.current_task()
    assert caller_task is not None
    processing_started = asyncio.Event()
    allow_processing_failure = asyncio.Event()
    processing_failed = asyncio.Event()

    async def fetch_one_batch(*_args: object, **_kwargs: object):
        yield DataPointBatch(
            datapoints=[DataPoint(inputs={'row': 0})],
            has_more=False,
            batch_number=1,
        )
        await asyncio.Event().wait()

    async def failing_processing(*_args: object, **_kwargs: object) -> list[object]:
        processing_started.set()
        await allow_processing_failure.wait()
        processing_failed.set()
        raise RuntimeError('processing failed')

    async def cancel_caller() -> None:
        await processing_started.wait()
        allow_processing_failure.set()
        await processing_failed.wait()
        caller_task.cancel()

    async def job(_data: DataPoint, _row: int):
        return {'name': 'job', 'output': 'output'}

    monkeypatch.setattr(evaluatorq_module, 'setup_orq_client', lambda _api_key: object())
    monkeypatch.setattr(evaluatorq_module, 'fetch_dataset_batches', fetch_one_batch)
    monkeypatch.setattr(evaluatorq_module, 'process_data_point', failing_processing)
    monkeypatch.setenv('ORQ_API_KEY', 'test-key')
    cancellation_task = asyncio.create_task(cancel_caller())

    try:
        with caplog.at_level('WARNING'), pytest.raises(asyncio.CancelledError) as exc_info:
            await evaluatorq_module.evaluatorq(
                'streaming-caller-cancellation',
                data=DatasetIdInput(dataset_id='dataset'),
                jobs=[job],
                print_results=False,
                _send_results=False,
            )
        streaming_error_type = getattr(evaluatorq_module, '_StreamingEvaluationError', ())
        assert not isinstance(exc_info.value, streaming_error_type)
        assert 'RuntimeError' in caplog.text
        assert 'processing failed' in caplog.text
    finally:
        await cancellation_task


@pytest.mark.asyncio
async def test_evaluatorq_returns_failed_results_to_library_callers() -> None:
    """Library callers receive failed results instead of a process exit."""

    async def job(_data: DataPoint, _row: int):
        return {'name': 'job', 'output': 'output'}

    async def failing_scorer(_params: ScorerParameter) -> EvaluationResult:
        return EvaluationResult.model_validate({'value': 0, 'pass': False})

    results = await evaluatorq(
        'library-failure',
        data=[DataPoint(inputs={'text': 'value'})],
        jobs=[job],
        evaluators=[{'name': 'failing', 'scorer': failing_scorer}],
        print_results=False,
        _send_results=False,
    )

    assert len(results) == 1
    job_results = results[0].job_results
    assert job_results is not None
    evaluator_scores = job_results[0].evaluator_scores
    assert evaluator_scores is not None
    assert evaluator_scores[0].score.pass_ is False


@pytest.mark.asyncio
async def test_evaluator_parallelism_is_bounded_per_job() -> None:
    """Evaluator fan-out must respect the per-datapoint parallelism cap."""
    concurrent_count = 0
    max_concurrent = 0
    invocations = 0
    lock = asyncio.Lock()

    async def evaluator_scorer(_params: ScorerParameter) -> EvaluationResult:
        nonlocal concurrent_count, invocations, max_concurrent
        async with lock:
            invocations += 1
            concurrent_count += 1
            max_concurrent = max(max_concurrent, concurrent_count)
        await asyncio.sleep(0.02)
        async with lock:
            concurrent_count -= 1
        return EvaluationResult.model_validate({'value': 1, 'pass': True})

    async def job(_data: DataPoint, _row: int):
        return {'name': 'job', 'output': 'output'}

    results = await evaluatorq(
        'evaluator-parallelism',
        data=[DataPoint(inputs={'text': 'value'})],
        jobs=[job],
        evaluators=[{'name': f'evaluator-{index}', 'scorer': evaluator_scorer} for index in range(8)],
        datapoint_parallelism=2,
        print_results=False,
        _send_results=False,
    )

    assert len(results) == 1
    assert invocations == 8
    assert max_concurrent <= 2


def test_check_pass_failures_counts_evaluator_errors():
    """An evaluator whose judge call raised leaves ``pass_`` unset — the run must not exit 0."""
    results = [
        DataPointResult(
            data_point=DataPoint(inputs={"text": "x"}),
            job_results=[
                JobResult(
                    job_name="job1",
                    output="output",
                    evaluator_scores=[
                        EvaluatorScore(
                            evaluator_name="judge",
                            score=EvaluationResult(value=""),
                            error="judge call failed",
                        ),
                    ],
                ),
            ],
        ),
    ]

    assert check_pass_failures(results) is True
    assert check_pass_failures(results, treat_errors_as_failure=False) is False


def _gate_row(
    *,
    scores: list[EvaluatorScore] | None = None,
    job_error: str | None = None,
    row_error: str | None = None,
) -> DataPointResult:
    job = JobResult(job_name='job1', output='out', evaluator_scores=scores, error=job_error)
    return DataPointResult(data_point=DataPoint(inputs={'text': 'x'}), job_results=[job], error=row_error)


def _verdict(name: str, *, passed: bool) -> EvaluatorScore:
    return EvaluatorScore(evaluator_name=name, score=EvaluationResult(value=1 if passed else 0, pass_=passed))


@pytest.mark.parametrize(
    ('results', 'failed'),
    [
        pytest.param([_gate_row(scores=[_verdict('judge', passed=True)])], False, id='healthy pass'),
        pytest.param([_gate_row(scores=[_verdict('judge', passed=False)])], True, id='failed verdict'),
        pytest.param([_gate_row(job_error='target raised')], True, id='job error'),
        pytest.param([_gate_row(row_error='datapoint failed')], True, id='datapoint error'),
        pytest.param(
            [
                _gate_row(
                    scores=[EvaluatorScore(evaluator_name='judge', score=EvaluationResult(value=''), error='boom')]
                )
            ],
            True,
            id='evaluator error',
        ),
        pytest.param([], True, id='empty results'),
    ],
)
def test_check_pass_failures_default_is_a_strict_ci_gate(results: list[DataPointResult], failed: bool):
    """The README gate, `check_pass_failures(results)`, fails on anything that is not a clean pass."""
    assert check_pass_failures(results) is failed


def test_check_pass_failures_counts_an_error_with_an_empty_message():
    """``str(AssertionError())`` is ``''``, and that is still an error."""
    assert check_pass_failures([_gate_row(job_error='')]) is True
    assert check_pass_failures([_gate_row(row_error='')]) is True
    empty = EvaluatorScore(evaluator_name='judge', score=EvaluationResult(value=''), error='')
    assert check_pass_failures([_gate_row(scores=[empty])]) is True
    assert check_pass_failures([_gate_row(scores=[empty])], required_evaluators=['judge'], treat_errors_as_failure=False) is True


def test_check_pass_failures_lenient_mode_keeps_the_old_behaviour():
    assert check_pass_failures([], treat_errors_as_failure=False) is False
    assert check_pass_failures([_gate_row(job_error='target raised')], treat_errors_as_failure=False) is False
    assert check_pass_failures([_gate_row(scores=[_verdict('judge', passed=False)])], treat_errors_as_failure=False)


def test_check_pass_failures_fails_a_row_missing_a_required_evaluator():
    rows = [_gate_row(scores=[_verdict('judge', passed=True)]), _gate_row(scores=[_verdict('other', passed=True)])]
    assert check_pass_failures(rows) is False
    assert check_pass_failures(rows, required_evaluators=['judge']) is True
    assert check_pass_failures(rows, required_evaluators=['judge'], treat_errors_as_failure=False) is True
    assert check_pass_failures(rows[:1], required_evaluators=['judge']) is False
    assert check_pass_failures([], required_evaluators=['judge'], treat_errors_as_failure=False) is True
    no_jobs = [DataPointResult(data_point=DataPoint(inputs={'text': 'x'}), job_results=None)]
    assert check_pass_failures(no_jobs, required_evaluators=['judge'], treat_errors_as_failure=False) is True
    errored = [_gate_row(scores=[EvaluatorScore(evaluator_name='judge', score=EvaluationResult(value=''), error='boom')])]
    assert check_pass_failures(errored, required_evaluators=['judge'], treat_errors_as_failure=False) is True


@pytest.mark.asyncio
async def test_streaming_run_uploads_with_its_dataset_id_and_feeds_the_sink(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A DatasetIdInput run hands its dataset id and experiment URL to the upload.

    ``dataset_id`` is resolved inside the streaming branch but read after it, at upload
    time, so it is the one value in ``evaluatorq()`` that crosses a branch boundary.
    Every other streaming test runs with ``_send_results=False``, which leaves that
    hand-off unguarded: a refactor that stopped propagating it would upload every
    streaming run as ``dataset_id=None`` with no test failing. So would dropping the
    ``_experiment_url_out`` append, which is only covered on the in-memory path.
    """
    evaluatorq_module = importlib.import_module('evaluatorq.evaluatorq')
    upload_calls: list[tuple[object, ...]] = []

    async def fetch_one_batch(*_args: object, **_kwargs: object):
        yield DataPointBatch(
            datapoints=[DataPoint(inputs={'row': 0})],
            has_more=False,
            batch_number=1,
        )

    async def job(_data: DataPoint, _row: int):
        return {'name': 'job', 'output': 'output'}

    async def fake_upload(*args: object, **kwargs: object):
        upload_calls.append(args)
        return OrqResponse(
            sheet_id='s1',
            manifest_id='m1',
            experiment_name='streaming-upload',
            rows_created=1,
            experiment_url='https://my.orq.ai/e/streamed',
        )

    monkeypatch.setattr(evaluatorq_module, 'setup_orq_client', lambda _api_key: object())
    monkeypatch.setattr(evaluatorq_module, 'fetch_dataset_batches', fetch_one_batch)
    monkeypatch.setattr(evaluatorq_module, 'send_results_to_orq', fake_upload)
    monkeypatch.setenv('ORQ_API_KEY', 'test-key')

    sink: list[str] = []
    results = await evaluatorq_module.evaluatorq(
        'streaming-upload',
        data=DatasetIdInput(dataset_id='ds_42'),
        jobs=[job],
        print_results=False,
        _experiment_url_out=sink,
    )

    assert len(results) == 1
    assert len(upload_calls) == 1
    # send_results_to_orq(api_key, name, description, dataset_id, results, start, end)
    assert upload_calls[0][3] == 'ds_42'
    assert sink == ['https://my.orq.ai/e/streamed']
