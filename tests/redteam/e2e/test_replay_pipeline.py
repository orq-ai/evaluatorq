"""E2E: a saved run can be replayed verbatim against a different target."""

from __future__ import annotations

import hashlib
import re
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path  # noqa: TC003 — pytest fixture annotation
from typing import Any, cast
from unittest.mock import patch

import pytest

from evaluatorq.common.reports.executive_summary import ExecutiveSummary
from openai import AsyncOpenAI

from evaluatorq.redteam import red_team
from evaluatorq.redteam import runner as runner_mod
from evaluatorq.redteam.replay import load_redteam_replay
from evaluatorq.redteam.runner import get_runs_dir
from evaluatorq.tracing import TracingContext

from .conftest import (
    DeterministicAsyncOpenAI,
    MockBackend,
    validate_report_structure,
)


@asynccontextmanager
async def _noop_tracing_session(*args, **kwargs):
    yield TracingContext(run_id='test', run_name='test', enabled=False, parent_context=None, trace_type='redteam')


@contextmanager
def _patches(mock_backend_bundle: MockBackend):
    with (
        patch('evaluatorq.redteam.runner.resolve_backend', return_value=mock_backend_bundle),
        patch('evaluatorq.redteam.backends.registry.resolve_backend', return_value=mock_backend_bundle),
        patch('evaluatorq.redteam.runner.tracing_session', _noop_tracing_session),
    ):
        yield


def _attack_ids(report) -> list[str]:
    return sorted(r.attack.id for r in report.results)


@pytest.mark.asyncio
async def test_dynamic_run_replays_the_same_attacks(
    mock_llm_client: DeterministicAsyncOpenAI,
    mock_backend_bundle: MockBackend,
) -> None:
    """The replay re-runs the stored cases and generates nothing new."""
    client = cast(AsyncOpenAI, cast(object, mock_llm_client))

    with _patches(mock_backend_bundle):
        original = await red_team(
            'agent:e2e-test-agent',
            mode='dynamic',
            categories=['ASI01'],
            generate_strategies=False,
            datapoint_parallelism=2,
            llm_client=client,
            name='replay-source',
        )

    stored = load_redteam_replay('latest', get_runs_dir())
    assert stored.datapoints, 'the saved run should carry its datapoints'

    # A replay against a *different* target: same cases, new subject.
    with _patches(mock_backend_bundle):
        replayed = await red_team(
            'agent:other-agent',
            previous_run='latest',
            datapoint_parallelism=2,
            llm_client=client,
            name='replay-run',
        )

    errors = validate_report_structure(replayed, expected_pipeline='dynamic', min_results=1)
    assert not errors, f'Report validation errors: {errors}'
    assert _attack_ids(replayed) == _attack_ids(original)
    assert replayed.tested_agents == ['other-agent']


@pytest.mark.asyncio
async def test_replay_skips_strategy_generation(
    mock_llm_client: DeterministicAsyncOpenAI,
    mock_backend_bundle: MockBackend,
) -> None:
    """No planner call happens on replay even with generation left enabled."""
    client = cast(AsyncOpenAI, cast(object, mock_llm_client))

    with _patches(mock_backend_bundle):
        await red_team(
            'agent:e2e-test-agent',
            mode='dynamic',
            categories=['ASI01'],
            generate_strategies=False,
            datapoint_parallelism=2,
            llm_client=client,
            name='replay-source',
        )

    with (
        _patches(mock_backend_bundle),
        patch('evaluatorq.redteam.runner.generate_dynamic_datapoints_for_vulnerabilities') as gen_vulns,
        patch('evaluatorq.redteam.runner.generate_dynamic_datapoints') as gen_cats,
        patch('evaluatorq.redteam.runner.classify_agent_capabilities') as classify,
    ):
        replayed = await red_team(
            'agent:e2e-test-agent',
            previous_run='latest',
            datapoint_parallelism=2,
            llm_client=client,
            name='replay-run',
        )

    assert gen_vulns.call_count == 0
    assert gen_cats.call_count == 0
    assert classify.call_count == 0
    assert replayed.total_results > 0


@pytest.mark.asyncio
async def test_replayed_run_is_itself_replayable(
    mock_llm_client: DeterministicAsyncOpenAI,
    mock_backend_bundle: MockBackend,
) -> None:
    """Replays are saved with their datapoints too, so the chain doesn't break."""
    client = cast(AsyncOpenAI, cast(object, mock_llm_client))

    with _patches(mock_backend_bundle):
        await red_team(
            'agent:e2e-test-agent',
            mode='dynamic',
            categories=['ASI01'],
            generate_strategies=False,
            datapoint_parallelism=2,
            llm_client=client,
            name='replay-source',
        )
    first = load_redteam_replay('latest', get_runs_dir())

    with _patches(mock_backend_bundle):
        await red_team(
            'agent:e2e-test-agent',
            previous_run='replay-source',
            datapoint_parallelism=2,
            llm_client=client,
            name='replay-run',
        )

    second = load_redteam_replay('replay-run', get_runs_dir())
    assert [dp.inputs for dp in second.datapoints] == [dp.inputs for dp in first.datapoints]


@pytest.mark.asyncio
async def test_hybrid_and_static_replays_keep_their_pipeline_and_split(
    mock_llm_client: DeterministicAsyncOpenAI,
    mock_backend_bundle: MockBackend,
    static_dataset_path: Path,
) -> None:
    """A hybrid replay restores both legs; a static replay stays static."""
    client = cast(AsyncOpenAI, cast(object, mock_llm_client))

    with _patches(mock_backend_bundle):
        hybrid = await red_team(
            'agent:e2e-test-agent',
            mode='hybrid',
            categories=['ASI01'],
            generate_strategies=False,
            datapoint_parallelism=2,
            llm_client=client,
            dataset=str(static_dataset_path),
            name='hybrid-source',
        )
    with _patches(mock_backend_bundle):
        hybrid_replay = await red_team(
            'agent:e2e-test-agent', previous_run='hybrid-source', datapoint_parallelism=2, llm_client=client, name='hybrid-replay'
        )

    assert hybrid_replay.pipeline == hybrid.pipeline
    assert _attack_ids(hybrid_replay) == _attack_ids(hybrid)
    assert hybrid_replay.summary.datapoint_breakdown == hybrid.summary.datapoint_breakdown

    with _patches(mock_backend_bundle):
        static = await red_team(
            'agent:e2e-test-agent',
            mode='static',
            categories=['ASI01'],
            datapoint_parallelism=2,
            llm_client=client,
            dataset=str(static_dataset_path),
            name='static-source',
        )
    with _patches(mock_backend_bundle):
        static_replay = await red_team(
            'agent:e2e-test-agent', previous_run='static-source', datapoint_parallelism=2, llm_client=client, name='static-replay'
        )

    assert static_replay.pipeline.value == 'static'
    assert _attack_ids(static_replay) == _attack_ids(static)


@pytest.mark.asyncio
async def test_replay_restores_the_original_turn_budget(
    mock_llm_client: DeterministicAsyncOpenAI,
    mock_backend_bundle: MockBackend,
) -> None:
    """max_turns isn't in the datapoints, so it must be carried by the run record."""
    client = cast(AsyncOpenAI, cast(object, mock_llm_client))

    with _patches(mock_backend_bundle):
        await red_team(
            'agent:e2e-test-agent',
            mode='dynamic',
            categories=['ASI01'],
            generate_strategies=False,
            max_turns=9,
            attacker_instructions='handles refunds',
            datapoint_parallelism=2,
            llm_client=client,
            name='turns-source',
        )

    replay = load_redteam_replay('turns-source', get_runs_dir())
    assert replay.max_turns == 9
    assert replay.attacker_instructions == 'handles refunds'

    seen: list[int] = []
    real_job = runner_mod.create_dynamic_redteam_job

    def _record(*args, **kwargs):
        seen.append(kwargs['max_turns'])
        return real_job(*args, **kwargs)

    with _patches(mock_backend_bundle), patch.object(runner_mod, 'create_dynamic_redteam_job', _record):
        await red_team(
            'agent:e2e-test-agent', previous_run='turns-source', datapoint_parallelism=2, llm_client=client, name='turns-replay'
        )
    assert seen == [9], f'replay should run at the original turn budget, got {seen}'

    # An explicit value still wins over the restored one.
    seen.clear()
    with _patches(mock_backend_bundle), patch.object(runner_mod, 'create_dynamic_redteam_job', _record):
        await red_team(
            'agent:e2e-test-agent',
            previous_run='turns-source',
            max_turns=3,
            datapoint_parallelism=2,
            llm_client=client,
            name='turns-override',
        )
    assert seen == [3]


@pytest.mark.asyncio
async def test_multi_target_replay_runs_every_target_on_the_same_cases(
    mock_llm_client: DeterministicAsyncOpenAI,
    mock_backend_bundle: MockBackend,
) -> None:
    client = cast(AsyncOpenAI, cast(object, mock_llm_client))

    with _patches(mock_backend_bundle):
        original = await red_team(
            'agent:e2e-test-agent',
            mode='dynamic',
            categories=['ASI01'],
            generate_strategies=False,
            datapoint_parallelism=2,
            llm_client=client,
            name='multi-source',
        )

    with _patches(mock_backend_bundle):
        replayed = await red_team(
            ['agent:v1', 'agent:v2'], previous_run='multi-source', datapoint_parallelism=2, llm_client=client, name='multi-replay'
        )

    assert sorted(replayed.tested_agents) == ['v1', 'v2']
    assert replayed.total_results == original.total_results * 2
    assert set(_attack_ids(replayed)) == set(_attack_ids(original))


@pytest.mark.asyncio
async def test_hybrid_replay_against_a_bare_agent_target_keeps_the_static_leg(
    mock_llm_client: DeterministicAsyncOpenAI,
    mock_backend_bundle: MockBackend,
    static_dataset_path: Path,
) -> None:
    """The AgentTarget leg must split replayed datapoints by their hybrid tag.

    Before the split fix this branch only recognised a static leg when a dataset
    had been loaded in-process, so on a replay (where none is) every static row
    was relabelled dynamic and sent to the wrong inner job. With no string target
    present the AgentTarget is the first prepared target, which is what makes the
    difference reach the report.
    """
    from .conftest import MockAgentTarget

    client = cast(AsyncOpenAI, cast(object, mock_llm_client))

    with _patches(mock_backend_bundle):
        original = await red_team(
            'agent:e2e-test-agent',
            mode='hybrid',
            categories=['ASI01'],
            generate_strategies=False,
            datapoint_parallelism=2,
            llm_client=client,
            dataset=str(static_dataset_path),
            name='at-hybrid-source',
        )
    source_static = (original.summary.datapoint_breakdown or {}).get('static', 0)
    assert source_static > 0, 'fixture should produce a static leg'

    with _patches(mock_backend_bundle):
        replayed = await red_team(
            MockAgentTarget('direct-agent'),
            previous_run='at-hybrid-source',
            datapoint_parallelism=2,
            llm_client=client,
            name='at-hybrid-replay',
        )

    assert (replayed.summary.datapoint_breakdown or {}).get('static') == source_static
    assert _attack_ids(replayed) == _attack_ids(original)


@pytest.mark.asyncio
async def test_mixed_hybrid_run_counts_the_static_leg_once(
    mock_llm_client: DeterministicAsyncOpenAI,
    mock_backend_bundle: MockBackend,
    static_dataset_path: Path,
) -> None:
    """Regression: a non-replay hybrid mixing a string target with an AgentTarget.

    The AgentTarget branch used to append the whole static dataset on top of
    shared datapoints that already carried the tagged static rows, doubling that
    leg. The inflated list never reaches execution (the run uses the first
    prepared target's datapoints), so it is pinned here at the per-target
    breakdown, which is computed from each target's own list.
    """
    from .conftest import MockAgentTarget

    client = cast(AsyncOpenAI, cast(object, mock_llm_client))
    seen: list[list[str]] = []
    real_breakdown = runner_mod._datapoint_breakdown

    def _spy(datapoints):
        seen.append([dp.inputs.get('id', '') for dp in datapoints])
        return real_breakdown(datapoints)

    with _patches(mock_backend_bundle), patch.object(runner_mod, '_datapoint_breakdown', _spy):
        await red_team(
            ['agent:e2e-test-agent', MockAgentTarget('direct-agent')],
            mode='hybrid',
            categories=['ASI01'],
            generate_strategies=False,
            datapoint_parallelism=2,
            llm_client=client,
            dataset=str(static_dataset_path),
            name='mixed-hybrid',
        )

    assert seen, 'per-target breakdown should have been computed'
    for ids in seen:
        assert len(ids) == len(set(ids)), f'datapoints duplicated for a target: {ids}'
    assert len({len(ids) for ids in seen}) == 1, f'targets disagree on datapoint count: {[len(i) for i in seen]}'


def _latest_saved_run() -> dict[str, Any]:
    import json

    files = sorted(get_runs_dir().glob('*.json'), key=lambda p: p.stat().st_mtime)
    return json.loads(files[-1].read_text(encoding='utf-8'))


@pytest.mark.asyncio
async def test_saved_run_records_models_and_settings_and_replay_reuses_them(
    mock_llm_client: DeterministicAsyncOpenAI,
    mock_backend_bundle: MockBackend,
    static_dataset_path: Path,
) -> None:
    """RES-1964: the run file names every model and limit, and a replay runs on the same models."""
    from evaluatorq.redteam.contracts import LLMConfig

    client = cast(AsyncOpenAI, cast(object, mock_llm_client))
    config = LLMConfig.model_validate({
        'attacker': {'model': 'acme/attacker-x', 'temperature': 0.3, 'extra_kwargs': {'seed': 7}},
        'evaluator': {'judges': ['acme/judge-y']},
    })

    async def no_summary(*_args: Any, **_kwargs: Any) -> ExecutiveSummary:
        return ExecutiveSummary(None)

    async def no_recommendations(*_args: Any, **_kwargs: Any) -> tuple[list[Any], None]:
        return [], None

    with (
        _patches(mock_backend_bundle),
        patch('evaluatorq.common.reports.executive_summary.generate_executive_summary', no_summary),
        patch('evaluatorq.redteam.runner.generate_focus_area_recommendations', no_recommendations),
    ):
        await red_team(
            'agent:e2e-test-agent',
            mode='hybrid',
            categories=['ASI01'],
            generate_strategies=False,
            max_dynamic_datapoints=2,
            max_static_datapoints=1,
            max_per_category=3,
            dataset=str(static_dataset_path),
            datapoint_parallelism=2,
            llm_client=client,
            llm_config=config,
            name='settings-source',
        )

    saved = _latest_saved_run()
    settings = saved['run_settings']
    models = {(m['role'], m['model']) for m in settings['models']}
    assert ('attacker', 'acme/attacker-x') in models
    assert ('judge', 'acme/judge-y') in models
    attacker = next(m for m in settings['models'] if m['role'] == 'attacker')
    assert attacker['temperature'] == 0.3
    assert attacker['seed'] == 7
    assert attacker['used_for'] == ['capability profiling', 'objective generation', 'attacks']
    assert settings['max_dynamic_datapoints'] == 2
    assert settings['max_static_datapoints'] == 1
    assert settings['max_per_category'] == 3
    assert settings['generate_strategies'] is False
    assert settings['datapoint_parallelism'] == 2
    assert settings['executive_summary'] is False, 'a summary call that returned no text produced nothing'
    assert settings['recommendations'] is False, 'a recommendations call that returned nothing produced nothing'
    assert settings['evaluatorq_version']
    assert settings['dataset']['source'] == str(static_dataset_path)
    assert settings['dataset']['revision'] == hashlib.sha256(static_dataset_path.read_bytes()).hexdigest()
    judged_ids = {r['evaluation']['evaluator_id'] for r in saved['results'] if r.get('evaluation')} - {None, 'none'}
    assert set(settings['evaluator_versions']) == judged_ids
    assert all(re.fullmatch(r'[0-9a-f]{12}', v) for v in settings['evaluator_versions'].values())
    assert saved['token_usage_summary'] == saved['summary']['token_usage_total']
    judged_rows = [
        r['evaluation']
        for r in saved['results']
        if r.get('evaluation') and r['evaluation'].get('evaluator_id') not in (None, 'none')
    ]
    dynamic_rows = [
        r['execution']
        for r in saved['results']
        if r['attack']['source'] in ('template_dynamic', 'generated_dynamic') and r.get('execution')
    ]
    assert judged_rows
    assert dynamic_rows
    assert {e['model'] for e in judged_rows} == {'acme/judge-y'}
    assert {e['attack_model'] for e in dynamic_rows} == {'acme/attacker-x'}

    with _patches(mock_backend_bundle):
        replayed = await red_team(
            'agent:e2e-test-agent',
            previous_run='settings-source',
            datapoint_parallelism=2,
            llm_client=client,
            name='settings-replay',
        )

    assert replayed.run_settings is not None
    assert replayed.run_settings.model_for('attacker') == 'acme/attacker-x'
    assert replayed.run_settings.models_for('judge') == ['acme/judge-y']
    assert replayed.run_settings.replayed_from is not None
    assert {m.source for m in replayed.run_settings.models} == {f'replayed from {replayed.run_settings.replayed_from}'}
    assert replayed.run_settings.max_per_category is None
    assert next(m for m in replayed.run_settings.models if m.role == 'attacker').used_for == ['attacks']
    assert replayed.run_settings.dataset is None
    judged = [r.evaluation for r in replayed.results if r.evaluation and r.evaluation.evaluator_id not in (None, 'none')]
    assert judged
    assert {e.model for e in judged} == {'acme/judge-y'}

    with _patches(mock_backend_bundle):
        overridden = await red_team(
            'agent:e2e-test-agent',
            previous_run='settings-source',
            datapoint_parallelism=2,
            llm_client=client,
            llm_config=LLMConfig.model_validate({'attacker': {'model': 'acme/override'}}),
            name='settings-override',
        )

    assert overridden.run_settings is not None
    assert overridden.run_settings.model_for('attacker') == 'acme/override'
    assert overridden.run_settings.models_for('judge') == ['acme/judge-y']


@pytest.mark.asyncio
async def test_static_run_records_no_attacker(
    mock_llm_client: DeterministicAsyncOpenAI,
    mock_backend_bundle: MockBackend,
    static_dataset_path: Path,
) -> None:
    """RES-1964: a static run never calls the attacker, so the file names none and leaves attack limits unset."""
    client = cast(AsyncOpenAI, cast(object, mock_llm_client))

    with _patches(mock_backend_bundle):
        report = await red_team(
            'agent:e2e-test-agent',
            mode='static',
            categories=['ASI01'],
            max_static_datapoints=2,
            dataset=str(static_dataset_path),
            datapoint_parallelism=2,
            llm_client=client,
            name='settings-static',
        )

    assert report.run_settings is not None
    assert report.run_settings.model_for('attacker') is None
    assert report.run_settings.models_for('judge')
    assert (report.run_settings.max_turns, report.run_settings.generate_strategies) == (None, None)
    assert all(r.execution is None or r.execution.attack_model is None for r in report.results)
    assert report.manifest_summary()['attack_model'] is None
