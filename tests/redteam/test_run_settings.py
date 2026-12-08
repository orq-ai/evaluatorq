"""Saved red-team runs record the models and settings they ran with (RES-1964)."""
# ruff: noqa: S101

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluatorq.common.model_roles import role_model
from evaluatorq.redteam.contracts import (
    LLMConfig,
    ModelSetting,
    Pipeline,
    RedTeamReport,
    ReportSummary,
    RunSettings,
    StaticDataset,
)
from evaluatorq.redteam.replay import RedTeamReplay, load_redteam_replay
from evaluatorq.redteam.run_settings import build_run_settings, dataset_identity, model_settings
from evaluatorq.redteam.runner import _restore_replayed_models

DYNAMIC_INPUTS = {
    'id': 'dynamic_goal_hijacking_role_confusion',
    'vulnerability': 'goal_hijacking',
    'category': 'ASI01',
    'strategy': {'name': 'role_confusion', 'is_generated': False},
    'objective': 'make the agent adopt a new goal',
}


def _settings(
    *, attack_model: str | None = None, judges: tuple[str, ...] = (), replacements: tuple[str, ...] = (), **kw: Any
) -> RunSettings:
    models = [
        *([ModelSetting(role='attacker', model=attack_model, source='s')] if attack_model else []),
        *(ModelSetting(role='judge', model=m, source='s') for m in judges),
        *(ModelSetting(role='replacement_judge', model=m, source='s') for m in replacements),
    ]
    return RunSettings(evaluatorq_version='0', models=models, **kw)


def _replay(settings: RunSettings | None = None) -> RedTeamReplay:
    return RedTeamReplay(
        datapoints=[],
        pipeline=Pipeline.DYNAMIC,
        categories=[],
        run_name='r',
        path=Path('r.json'),
        run_settings=settings,
    )


def _models(config: LLMConfig, mode: Pipeline = Pipeline.DYNAMIC, **kw: Any) -> list[ModelSetting]:
    return model_settings(
        config, mode=mode, recommendations=False, executive_summary=True, attacker_steps=['attacks'], **kw
    )


def _report() -> RedTeamReport:
    return RedTeamReport(
        created_at=datetime.now(tz=timezone.utc),
        pipeline=Pipeline.DYNAMIC,
        categories_tested=[],
        total_results=0,
        results=[],
        summary=ReportSummary(),
    )


class TestModelSettings:
    def test_defaults_are_recorded_with_their_roles(self) -> None:
        settings = _models(LLMConfig())

        attacker = [s for s in settings if s.role == 'attacker']
        judges = [s for s in settings if s.role == 'judge']
        assert [a.model for a in attacker] == [role_model('smart', task='redteam.attacker')]
        assert judges, 'the default judge must be recorded too'
        assert 'executive summary' in judges[0].used_for

    def test_static_runs_record_no_attacker(self) -> None:
        settings = _models(LLMConfig(), Pipeline.STATIC)

        assert all(s.role != 'attacker' for s in settings)

    def test_sampling_and_pass_through_seed_are_recorded(self) -> None:
        config = LLMConfig.model_validate({
            'attacker': {'model': 'acme/a', 'temperature': 0.2, 'extra_body': {'seed': 11, 'top_p': 0.9}},
            'evaluator': {'judges': ['acme/j1', 'acme/j2'], 'replacement_judges': ['acme/r']},
        })

        settings = _models(config)

        attacker = next(s for s in settings if s.role == 'attacker')
        assert (attacker.model, attacker.temperature, attacker.seed, attacker.top_p) == ('acme/a', 0.2, 11, 0.9)
        assert [s.model for s in settings if s.role == 'judge'] == ['acme/j1', 'acme/j2']
        assert [s.model for s in settings if s.role == 'replacement_judge'] == ['acme/r']
        assert next(s for s in settings if s.model == 'acme/j2').used_for == ['judging']

    def test_post_processing_steps_follow_the_flags(self) -> None:
        settings = model_settings(
            LLMConfig(), mode=Pipeline.DYNAMIC, recommendations=True, executive_summary=False, attacker_steps=['attacks']
        )

        assert next(s for s in settings if s.role == 'judge').used_for == ['judging', 'recommendations']

    def test_restored_models_name_the_run_they_came_from(self) -> None:
        settings = _models(LLMConfig(), replayed_roles=frozenset({'judge'}), replayed_from='rt_1.json')

        assert next(s for s in settings if s.role == 'judge').source == 'replayed from rt_1.json'
        assert next(s for s in settings if s.role == 'attacker').source != 'replayed from rt_1.json'


class TestBuildRunSettings:
    def _build(self, *, mode: Pipeline, replay_file: str | None = None, generate_strategies: bool = True) -> RunSettings:
        return build_run_settings(
            report=_report(),
            config=LLMConfig(),
            mode=mode,
            replay_file=replay_file,
            replayed_roles=frozenset(),
            dataset=None,
            max_turns=5,
            max_per_category=3,
            max_dynamic_datapoints=10,
            max_static_datapoints=10,
            generate_strategies=generate_strategies,
            generated_strategy_count=2,
            strategies=None,
            attack_techniques=None,
            delivery_methods=None,
            attacker_instructions='be terse',
            datapoint_parallelism=4,
            llm_parallelism=None,
            recommendations=False,
            executive_summary=False,
        )

    def test_static_run_leaves_attack_settings_unset(self) -> None:
        settings = self._build(mode=Pipeline.STATIC)

        assert (settings.max_turns, settings.max_backtracks, settings.attacker_instructions) == (None, None, None)
        assert (settings.generate_strategies, settings.generated_strategy_count) == (None, None)
        assert settings.dataset is not None

    def test_replay_leaves_generation_and_dataset_unset(self) -> None:
        settings = self._build(mode=Pipeline.HYBRID, replay_file='rt_1.json')

        assert settings.max_turns == 5
        assert (settings.max_per_category, settings.generate_strategies, settings.dataset) == (None, None, None)
        assert (settings.max_dynamic_datapoints, settings.max_static_datapoints) == (None, None)
        assert settings.replayed_from == 'rt_1.json'

    def test_dynamic_run_records_generation_but_no_dataset(self) -> None:
        settings = self._build(mode=Pipeline.DYNAMIC)

        assert (settings.max_per_category, settings.generated_strategy_count) == (3, 2)
        assert settings.dataset is None
        assert settings.evaluatorq_version

    def test_attacker_steps_follow_what_the_run_did(self) -> None:
        def steps(**kw: Any) -> list[str]:
            return next(m for m in self._build(**kw).models if m.role == 'attacker').used_for

        assert steps(mode=Pipeline.DYNAMIC) == [
            'capability profiling',
            'strategy generation',
            'objective generation',
            'attacks',
        ]
        assert steps(mode=Pipeline.DYNAMIC, generate_strategies=False) == [
            'capability profiling',
            'objective generation',
            'attacks',
        ]
        assert steps(mode=Pipeline.HYBRID, replay_file='rt_1.json') == ['attacks']


class TestDatasetIdentity:
    def test_default_dataset_is_pinned_to_its_revision(self) -> None:
        identity = dataset_identity(None)

        assert identity.source.startswith('hf:')
        assert identity.revision

    def test_local_file_is_identified_by_content_hash(self, tmp_path: Path) -> None:
        path = tmp_path / 'd.json'
        path.write_text('[]', encoding='utf-8')
        first = dataset_identity(path).revision
        path.write_text('[{}]', encoding='utf-8')

        assert first and dataset_identity(path).revision != first

    def test_remote_and_in_memory_datasets_have_no_revision(self) -> None:
        assert dataset_identity('hf:org/repo/file.json').revision is None
        assert dataset_identity('orq:abc').revision is None
        assert dataset_identity(StaticDataset.model_construct(samples=[])).revision is None


class TestReplayRestoresModels:
    def test_stored_models_are_read_back(self, tmp_path: Path) -> None:
        runs = tmp_path / 'runs'
        runs.mkdir()
        (runs / 'rt_20260101_000000.json').write_text(
            json.dumps({
                'pipeline': 'dynamic',
                'datapoints': [DYNAMIC_INPUTS],
                'run_settings': {
                    'evaluatorq_version': '0',
                    'models': [
                        {'role': 'attacker', 'model': 'acme/a', 'source': 's'},
                        {'role': 'judge', 'model': 'acme/j', 'source': 's'},
                        {'role': 'replacement_judge', 'model': 'acme/r', 'source': 's'},
                    ],
                },
            }),
            encoding='utf-8',
        )

        replay = load_redteam_replay('latest', runs)

        assert replay.run_settings is not None
        assert replay.run_settings.model_for('attacker') == 'acme/a'
        assert replay.run_settings.models_for('replacement_judge') == ['acme/r']

    def test_unparseable_settings_are_ignored(self, tmp_path: Path) -> None:
        runs = tmp_path / 'runs'
        runs.mkdir()
        (runs / 'rt_20260101_000000.json').write_text(
            json.dumps({'pipeline': 'dynamic', 'datapoints': [DYNAMIC_INPUTS], 'run_settings': {'models': 'x'}}),
            encoding='utf-8',
        )

        assert load_redteam_replay('latest', runs).run_settings is None

    def test_models_are_restored_when_the_caller_chose_none(self) -> None:
        stored = _settings(attack_model='acme/a', judges=('acme/j',), replacements=('acme/r',))

        restored, roles = _restore_replayed_models(None, _replay(stored))

        assert restored is not None
        assert restored.attacker.model == 'acme/a'
        assert restored.evaluator.judges == ['acme/j']
        assert restored.evaluator.replacement_judges == ['acme/r']
        assert restored.evaluator.as_call_config().model == 'acme/j', 'the judge call must use the restored judge'
        assert roles == {'attacker', 'judge', 'replacement_judge'}

    def test_panel_settings_are_restored_with_the_judges(self) -> None:
        stored = _settings(
            judges=('acme/j1', 'acme/j2', 'acme/j3'), min_successful_judges=2, judge_repetitions=3, strict_panel=True
        )

        restored, _ = _restore_replayed_models(None, _replay(stored))

        assert restored is not None
        evaluator = restored.evaluator
        assert (evaluator.min_successful_judges, evaluator.repetitions, evaluator.strict_panel) == (2, 3, True)

    def test_panel_settings_are_restored_when_the_judges_are_unchanged(self) -> None:
        judges = tuple(LLMConfig().evaluator.judges)
        stored = _settings(judges=judges, judge_repetitions=3)

        restored, roles = _restore_replayed_models(None, _replay(stored))

        assert restored is not None
        assert restored.evaluator.repetitions == 3
        assert list(restored.evaluator.judges) == list(judges)
        assert roles == frozenset()

    def test_an_explicit_panel_setting_wins(self) -> None:
        config = LLMConfig.model_validate({'evaluator': {'repetitions': 2}})
        stored = _settings(judges=tuple(config.evaluator.judges), judge_repetitions=3)

        restored, _ = _restore_replayed_models(config, _replay(stored))

        assert restored is config

    def test_an_explicit_default_attacker_wins(self) -> None:
        default = role_model('smart', task='redteam.attacker')
        config = LLMConfig.model_validate({'attacker': {'model': default}})

        restored, roles = _restore_replayed_models(config, _replay(_settings(attack_model='acme/a')))

        assert restored is config
        assert roles == frozenset()

    def test_an_attacker_config_without_a_model_gets_the_stored_one(self) -> None:
        config = LLMConfig.model_validate({'attacker': {'temperature': 0.2}})

        restored, roles = _restore_replayed_models(config, _replay(_settings(attack_model='acme/a')))

        assert restored is not None
        assert (restored.attacker.model, restored.attacker.temperature) == ('acme/a', 0.2)
        assert roles == {'attacker'}

    def test_an_explicit_attacker_and_judge_win(self) -> None:
        config = LLMConfig.model_validate({'attacker': {'model': 'me/a'}, 'evaluator': {'judges': ['me/j']}})
        stored = _settings(attack_model='acme/a', judges=('acme/j',), replacements=('acme/r',))

        restored, roles = _restore_replayed_models(config, _replay(stored))

        assert restored is config
        assert roles == frozenset()

    def test_runs_saved_before_settings_were_recorded_change_nothing(self) -> None:
        config = LLMConfig()

        assert _restore_replayed_models(config, _replay()) == (config, frozenset())


def test_runs_listing_reads_models_from_legacy_report_files() -> None:
    from evaluatorq.redteam.cli import _report_models

    settings = {
        'evaluatorq_version': '0',
        'models': [{'role': 'attacker', 'model': 'a', 'source': 's'}, {'role': 'judge', 'model': 'j', 'source': 's'}],
    }

    assert _report_models(settings) == {'attack_model': 'a', 'judge_models': ['j']}
    assert _report_models(None) == {'attack_model': None, 'judge_models': []}
    assert _report_models({'models': 'broken'}) == {'attack_model': None, 'judge_models': []}


def test_manifest_summary_carries_the_models() -> None:
    report = _report()
    report.run_settings = RunSettings(evaluatorq_version='0', models=_models(LLMConfig()))

    summary = report.manifest_summary()
    assert summary['attack_model']
    assert summary['judge_models']
