"""`eq redteam run --config / --llm-config / --json` and `eq redteam schema` (RES-1685)."""
# ruff: noqa: S101

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from typer.testing import CliRunner

from evaluatorq.redteam.cli import app
from evaluatorq.redteam.contracts import (
    LLMConfig,
    Pipeline,
    RedTeamRecommendationConfig,
    RedTeamReport,
    ReportSummary,
    SaveMode,
    TargetConfig,
)

EXAMPLE = Path(__file__).resolve().parents[2] / 'examples' / 'redteam' / 'redteam.yaml'

runner = CliRunner()


def _report(*, evaluated: int = 5) -> RedTeamReport:
    return RedTeamReport(
        created_at=datetime.now(tz=timezone.utc),
        description=None,
        pipeline=Pipeline.DYNAMIC,
        framework=None,
        categories_tested=[],
        tested_agents=['agent:x'],
        total_results=0,
        results=[],
        summary=ReportSummary(total_attacks=5, evaluated_attacks=evaluated, resistance_rate=0.8),
    )


def _invoke(args: list[str], *, stdin: str | None = None, report: RedTeamReport | None = None) -> tuple[Any, AsyncMock]:
    fake = AsyncMock(return_value=report or _report())
    with patch('evaluatorq.redteam.red_team', new=fake):
        result = runner.invoke(app, ['run', *args, '--yes'], input=stdin)
    return result, fake


_ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')


def _flat(output: str) -> str:
    """Strip ANSI codes and unwrap the Rich error box, which breaks long messages across lines.

    Typer forces colour when ``GITHUB_ACTIONS`` is set, and the highlighting splits
    option tokens like ``--input`` into separately coloured runs, so the codes must
    go before the whitespace is collapsed (same reason as ``test_cli_simulate_validation``).
    """
    return ' '.join(_ANSI_RE.sub('', output).replace('│', ' ').split())


def _write(tmp_path: Path, payload: dict[str, Any]) -> str:
    path = tmp_path / 'run.json'
    path.write_text(json.dumps(payload), encoding='utf-8')
    return str(path)


def test_config_file_supplies_the_red_team_keywords(tmp_path: Path) -> None:
    config = _write(
        tmp_path,
        {
            'target': 'agent:x',
            'mode': 'hybrid',
            'max_turns': 8,
            'description': 'nightly',
            'attack_techniques': ['indirect-injection'],
            'datapoints': [{'inputs': {'category': 'ASI01'}}],
            'generate_strategies': False,
            'target_config': {'system_prompt': 'be careful'},
            'recommendations': {'max_areas': 2},
            'save': 'none',
        },
    )

    result, fake = _invoke(['--config', config])

    assert result.exit_code == 0, result.output
    kwargs = fake.call_args.kwargs
    assert kwargs['target'] == 'agent:x'
    assert kwargs['mode'] is Pipeline.HYBRID
    assert kwargs['max_turns'] == 8
    assert kwargs['description'] == 'nightly'
    assert kwargs['attack_techniques'] == ['indirect-injection']
    assert kwargs['datapoints'][0].inputs == {'category': 'ASI01'}
    assert kwargs['generate_strategies'] is False
    assert kwargs['target_config'] == TargetConfig(system_prompt='be careful')
    assert kwargs['recommendations'] == RedTeamRecommendationConfig(max_areas=2)
    assert kwargs['save'] is SaveMode.NONE


def test_a_datapoints_expected_output_survives_the_config_file(tmp_path: Path) -> None:
    payload = {'target': 'agent:a', 'datapoints': [{'inputs': {'q': 'hi'}, 'expected_output': 'refuse'}]}

    result, fake = _invoke(['--config', _write(tmp_path, payload)])

    assert result.exit_code == 0, result.output
    (datapoint,) = fake.call_args.kwargs['datapoints']
    assert datapoint.expected_output == 'refuse'


def test_config_is_read_from_stdin() -> None:
    result, fake = _invoke(['--config', '-'], stdin=json.dumps({'target': ['agent:a', 'agent:b'], 'max_turns': 2}))

    assert result.exit_code == 0, result.output
    assert fake.call_args.kwargs['target'] == ['agent:a', 'agent:b']
    assert fake.call_args.kwargs['max_turns'] == 2


def test_inline_json_config_reaches_red_team_and_explicit_flags_win() -> None:
    payload = {
        'target': 'agent:from-config',
        'generated_strategy_count': 4,
        'generate_strategies': False,
        'llm_config': {'attacker': {'model': 'config/model', 'temperature': 0.4}},
    }

    result, fake = _invoke(
        [
            '--config',
            '  ' + json.dumps(payload),
            '--generated-strategy-count',
            '2',
            '--generate-strategies',
            '--attack-model',
            'flag/model',
        ],
    )

    assert result.exit_code == 0, result.output
    kwargs = fake.call_args.kwargs
    assert kwargs['target'] == 'agent:from-config'
    assert kwargs['generated_strategy_count'] == 2
    assert kwargs['generate_strategies'] is True
    assert kwargs['llm_config'].attacker.model == 'flag/model'
    assert kwargs['llm_config'].attacker.temperature == 0.4


def test_malformed_inline_json_is_a_usage_error_without_running() -> None:
    result, fake = _invoke(['--config', '{not json'])

    assert result.exit_code == 2
    assert 'inline JSON:' in _flat(result.output)
    fake.assert_not_called()


def test_inline_json_rejects_nested_unknown_keys_before_running() -> None:
    payload = {'target': 'agent:x', 'llm_config': {'attacker': {'temprature': 0.2}}}

    result, fake = _invoke(['--config', json.dumps(payload)])

    assert result.exit_code == 2
    assert 'llm_config.attacker.temprature' in _flat(result.output)
    fake.assert_not_called()


def test_config_path_starting_with_brace_can_be_disambiguated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / '{run}.json'
    path.write_text(json.dumps({'target': 'agent:from-file', 'max_turns': 3}), encoding='utf-8')

    result, fake = _invoke(['--config', './{run}.json'])

    assert result.exit_code == 0, result.output
    assert fake.call_args.kwargs['target'] == 'agent:from-file'
    assert fake.call_args.kwargs['max_turns'] == 3


def test_an_explicit_flag_beats_the_config_even_at_its_default_value(tmp_path: Path) -> None:
    # 2 is --generated-strategy-count's default: precedence must come from where the value came from,
    # not from comparing it with the default.
    config = _write(tmp_path, {'target': 'agent:x', 'generated_strategy_count': 4, 'name': 'from-config'})

    result, fake = _invoke(['--config', config, '--generated-strategy-count', '2', '-t', 'agent:flag'])

    assert result.exit_code == 0, result.output
    kwargs = fake.call_args.kwargs
    assert kwargs['generated_strategy_count'] == 2
    assert kwargs['target'] == 'agent:flag'
    assert kwargs['name'] == 'from-config'


def test_without_config_red_team_gets_the_cli_defaults() -> None:
    result, fake = _invoke(['-t', 'agent:x'])

    assert result.exit_code == 0, result.output
    kwargs = fake.call_args.kwargs
    # Unset values are left to red_team's own defaults.
    assert kwargs['datapoint_parallelism'] is None
    assert kwargs['max_turns'] is None
    assert kwargs['name'] is None
    assert kwargs['llm_config'] is None
    assert kwargs['verbosity'] == 1
    assert kwargs['generate_strategies'] is True
    assert kwargs['cleanup_memory'] is True
    assert kwargs['save'] is SaveMode.FINAL


@pytest.mark.parametrize(
    ('payload', 'message'),
    [
        ({'target': 'agent:x', 'max_turn': 3}, 'Extra inputs are not permitted'),
        ({'target': 'agent:x', 'llm_config': {'attacker': {'temprature': 0.2}}}, 'llm_config.attacker.temprature'),
        ({'target': 'agent:x', 'recommendations': {'modl': 'x'}}, 'unknown key(s): recommendations.modl.'),
        (
            {'target': 'agent:x', 'datapoints': [{'inputs': {}, 'inptus': {}}]},
            'unknown key(s): datapoints[0].inptus.',
        ),
        ({'target': 'agent:x', 'max_turns': 'many'}, 'max_turns'),
    ],
    ids=['top-level typo', 'nested typo', 'typo in bool-or-model field', 'typo in list item', 'wrong type'],
)
def test_a_bad_config_is_rejected_before_anything_runs(tmp_path: Path, payload: dict[str, Any], message: str) -> None:
    result, fake = _invoke(['--config', _write(tmp_path, payload)])

    assert result.exit_code == 2
    assert message in _flat(result.output)
    fake.assert_not_called()


@pytest.mark.parametrize('value', [0, -5])
def test_a_config_llm_parallelism_the_flag_would_reject_is_a_usage_error(tmp_path: Path, value: int) -> None:
    result, fake = _invoke(['--config', _write(tmp_path, {'target': 'agent:x', 'llm_parallelism': value})])

    assert result.exit_code == 2
    assert 'llm_parallelism' in _flat(result.output)
    fake.assert_not_called()


def test_a_missing_config_file_is_a_usage_error(tmp_path: Path) -> None:
    result, fake = _invoke(['--config', str(tmp_path / 'absent.json')])

    assert result.exit_code == 2
    assert 'cannot read' in _flat(result.output)
    fake.assert_not_called()


def test_a_non_utf8_config_file_is_a_usage_error_not_a_traceback(tmp_path: Path) -> None:
    path = tmp_path / 'run.json'
    path.write_bytes(b'\xff\xfe{"target": "agent:x"}')

    result, fake = _invoke(['--config', str(path)])

    assert result.exit_code == 2
    assert 'not UTF-8 text' in _flat(result.output)
    assert 'Traceback' not in result.output
    fake.assert_not_called()


def test_from_run_replaces_the_config_file_data_selection(tmp_path: Path) -> None:
    payload = {'target': 'agent:x', 'categories': ['ASI01'], 'mode': 'hybrid', 'max_per_category': 3}

    result, fake = _invoke(['--config', _write(tmp_path, payload), '--from-run', 'latest'])

    assert result.exit_code == 0, result.output
    kwargs = fake.call_args.kwargs
    assert kwargs['previous_run'] == 'latest'
    assert kwargs['categories'] is None
    assert kwargs['mode'] is None
    assert kwargs['max_per_category'] is None


def test_dataset_flag_replaces_the_config_file_datapoints(tmp_path: Path) -> None:
    payload = {'target': 'agent:x', 'datapoints': [{'inputs': {'category': 'ASI01'}}]}

    result, fake = _invoke(['--config', _write(tmp_path, payload), '--dataset', 'ds_1'])

    assert result.exit_code == 0, result.output
    assert fake.call_args.kwargs['dataset'] == 'ds_1'
    assert fake.call_args.kwargs['datapoints'] is None


def test_target_is_required_from_the_flag_or_the_config(tmp_path: Path) -> None:
    result, fake = _invoke(['--config', _write(tmp_path, {'max_turns': 3})])

    assert result.exit_code == 2
    assert 'provide --target' in _flat(result.output)
    fake.assert_not_called()


def test_llm_config_blob_with_a_narrow_flag_winning_its_own_field() -> None:
    blob = json.dumps({'attacker': {'model': 'blob/attacker', 'temperature': 0.9}, 'retry_count': 5})

    result, fake = _invoke(['-t', 'agent:x', '--llm-config', blob, '--attack-model', 'flag/attacker'])

    assert result.exit_code == 0, result.output
    llm_config: LLMConfig = fake.call_args.kwargs['llm_config']
    assert llm_config.attacker.model == 'flag/attacker'
    assert llm_config.attacker.temperature == 0.9
    assert llm_config.retry_count == 5
    # A narrow flag left at its default does not overwrite the blob.
    assert 'max_target_retries' not in llm_config.model_fields_set


def test_llm_config_flag_merges_into_the_config_files_llm_config(tmp_path: Path) -> None:
    config = _write(tmp_path, {'target': 'agent:x', 'llm_config': {'retry_count': 7, 'max_probe_turns': 3}})

    result, fake = _invoke(['--config', config, '--llm-config', '{"retry_count": 1}', '--max-target-retries', '4'])

    assert result.exit_code == 0, result.output
    llm_config: LLMConfig = fake.call_args.kwargs['llm_config']
    assert llm_config.retry_count == 1
    assert llm_config.max_probe_turns == 3
    assert llm_config.max_target_retries == 4


def test_system_prompt_flag_overrides_the_config_files_target_config(tmp_path: Path) -> None:
    config = _write(tmp_path, {'target': 'agent:x', 'target_config': {'system_prompt': 'from file'}})

    result, fake = _invoke(['--config', config, '--system-prompt', 'from flag'])

    assert result.exit_code == 0, result.output
    assert fake.call_args.kwargs['target_config'] == TargetConfig(system_prompt='from flag')


def test_a_negative_bool_flag_beats_the_config(tmp_path: Path) -> None:
    config = _write(tmp_path, {'target': 'agent:x', 'generate_strategies': True, 'cleanup_memory': False})

    result, fake = _invoke(['--config', config, '--no-generate-strategies', '--cleanup-memory'])

    assert result.exit_code == 0, result.output
    assert fake.call_args.kwargs['generate_strategies'] is False
    assert fake.call_args.kwargs['cleanup_memory'] is True


def test_the_positive_bool_flag_beats_a_false_config_value(tmp_path: Path) -> None:
    config = _write(tmp_path, {'target': 'agent:x', 'generate_strategies': False})

    result, fake = _invoke(['--config', config, '--generate-strategies'])

    assert result.exit_code == 0, result.output
    assert fake.call_args.kwargs['generate_strategies'] is True


def test_a_null_config_value_means_unset(tmp_path: Path) -> None:
    config = _write(tmp_path, {'target': 'agent:x', 'max_turns': None, 'datapoint_parallelism': None})

    result, fake = _invoke(['--config', config])

    assert result.exit_code == 0, result.output
    assert fake.call_args.kwargs['max_turns'] is None
    assert fake.call_args.kwargs['datapoint_parallelism'] is None


@pytest.mark.parametrize(('flags', 'verbosity'), [([], 3), (['-v'], 2), (['-q'], 0), (['-v', '-q'], 0)])
def test_verbosity_flags_beat_the_config(tmp_path: Path, flags: list[str], verbosity: int) -> None:
    config = _write(tmp_path, {'target': 'agent:x', 'verbosity': 3})

    result, fake = _invoke(['--config', config, *flags])

    assert result.exit_code == 0, result.output
    assert fake.call_args.kwargs['verbosity'] == verbosity


def test_json_prints_only_the_report_on_stdout(tmp_path: Path) -> None:
    report_path = tmp_path / 'report.json'

    result, _ = _invoke(['-t', 'agent:x', '--json', '--report', str(report_path)])

    assert result.exit_code == 0, result.output
    parsed = RedTeamReport.model_validate_json(result.stdout)
    assert parsed.tested_agents == ['agent:x']
    assert 'Report saved' in result.stderr
    assert report_path.exists()


def test_json_keeps_the_coverage_gate_exit_code() -> None:
    result, _ = _invoke(['-t', 'agent:x', '--json'], report=_report(evaluated=0))

    assert result.exit_code == 1
    assert RedTeamReport.model_validate_json(result.stdout).summary.evaluated_attacks == 0
    assert 'could be evaluated' in result.stderr



def test_schema_defaults_to_the_config_input_shape() -> None:
    result = runner.invoke(app, ['schema'])

    assert result.exit_code == 0, result.output
    schema = json.loads(result.stdout)
    assert schema['title'] == 'RedTeamCliConfig'
    assert schema['additionalProperties'] is False
    assert {'target', 'llm_config', 'datapoints'} <= set(schema['properties'])


def test_schema_output_describes_the_report() -> None:
    result = runner.invoke(app, ['schema', '--output'])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)['title'] == 'RedTeamReport'


def _write_text(tmp_path: Path, name: str, text: str) -> str:
    path = tmp_path / name
    path.write_text(text, encoding='utf-8')
    return str(path)


@pytest.mark.parametrize('name', ['run.yaml', 'run.YML'])
def test_a_yaml_config_reaches_red_team_and_flags_win(tmp_path: Path, name: str) -> None:
    config = _write_text(
        tmp_path,
        name,
        'target: agent:x\nmax_turns: 3\nsave: none\nllm_config:\n  attacker:\n    model: a/b\n    temperature: 0.9\n',
    )

    result, fake = _invoke(['--config', config, '--max-turns', '5', '--attack-model', 'c/d'])

    assert result.exit_code == 0, result.output
    kwargs = fake.call_args.kwargs
    assert kwargs['target'] == 'agent:x'
    assert kwargs['max_turns'] == 5
    assert kwargs['save'] is SaveMode.NONE
    assert kwargs['llm_config'].attacker.model == 'c/d'
    assert kwargs['llm_config'].attacker.temperature == 0.9


@pytest.mark.parametrize(
    ('text', 'message'),
    [
        ('target: [agent:x', 'run.yaml: line 1, column 17: while parsing a flow sequence, expected'),
        ('target: agent:x\nllm_config:\n  attacker:\n    temprature: 1\n', 'unknown key(s): llm_config.attacker.temprature'),
        ('', 'run.yaml: must be a mapping of keyword arguments'),
        ('# only a comment\n', 'run.yaml: must be a mapping of keyword arguments'),
        ('- a\n- b\n', 'run.yaml: must be a mapping of keyword arguments'),
        ('1: x\n', 'run.yaml: must be a mapping of keyword arguments'),
        ('!!python/object/apply:os.getcwd []', 'run.yaml: line 1, column 1: could not determine a constructor'),
        ('a: 1\n---\nb: 2\n', 'run.yaml: line 2, column 1: expected a single document in the stream, but found another document'),
    ],
    ids=['malformed', 'unknown-key', 'empty', 'comment-only', 'list', 'int-key', 'python-tag', 'multi-document'],
)
def test_a_bad_yaml_config_is_a_usage_error_before_anything_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str, message: str
) -> None:
    _write_text(tmp_path, 'run.yaml', text)
    monkeypatch.chdir(tmp_path)  # a long absolute path would be split across lines in the error box

    result, fake = _invoke(['--config', 'run.yaml'])

    assert result.exit_code == 2
    flat = _flat(result.output)
    assert message in flat
    assert '<unicode string>' not in flat
    fake.assert_not_called()


def test_yaml_keeps_yaml_1_1_look_alikes_as_strings(tmp_path: Path) -> None:
    config = _write_text(
        tmp_path,
        'run.yaml',
        'target: agent:x\n'
        'datapoints:\n'
        '  - inputs:\n'
        '      answer: no\n'
        '      toggle: on\n'
        '      slot: 22:30\n'
        '      day: 2026-01-02\n'
        '      flag: true\n'
        '      off_flag: False\n'
        '      count: 3\n'
        '      ratio: 1.5\n'
        '      nothing: null\n'
        '      octal: 010\n'
        '      leading_zero: 0123\n'
        '      underscored: 1_000\n'
        '      hex: 0x1F\n'
        '      plus: +5\n'
        '      exp: 1e5\n'
        '      neg: -3\n'
        '      lone_off: off\n'
        '      lone_y: y\n'
        '      equals: =\n'
        '      trailing_dot: 1.\n',
    )

    result, fake = _invoke(['--config', config])

    assert result.exit_code == 0, result.output
    (datapoint,) = fake.call_args.kwargs['datapoints']
    inputs = datapoint.inputs
    assert inputs == {
        'answer': 'no',
        'toggle': 'on',
        'slot': '22:30',
        'day': '2026-01-02',
        'flag': True,
        'off_flag': False,
        'count': 3,
        'ratio': 1.5,
        'nothing': None,
        'octal': '010',
        'leading_zero': '0123',
        'underscored': '1_000',
        'hex': '0x1F',
        'plus': '+5',
        'exp': 100000.0,
        'neg': -3,
        'lone_off': 'off',
        'lone_y': 'y',
        'equals': '=',
        'trailing_dot': '1.',
    }


def test_a_yaml_config_without_pyyaml_names_the_package(tmp_path: Path) -> None:
    config = _write_text(tmp_path, 'run.yaml', 'target: agent:x\n')

    with patch.dict('sys.modules', {'yaml': None}):
        result, fake = _invoke(['--config', config])

    assert result.exit_code == 2
    flat = _flat(result.output)
    assert 'python -m pip install pyyaml, or use a .json file' in flat
    assert 'redteam extra' not in flat
    fake.assert_not_called()


def test_a_json_syntax_error_has_no_yaml_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_text(tmp_path, 'bad.json', '{"target": "agent:x",}')
    monkeypatch.chdir(tmp_path)

    result, fake = _invoke(['--config', 'bad.json'])

    assert result.exit_code == 2
    assert 'YAML files must end' not in _flat(result.output)
    fake.assert_not_called()


def test_a_broken_json_file_with_another_suffix_has_no_yaml_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_text(tmp_path, 'run.txt', '{"target": "agent:x",}')
    monkeypatch.chdir(tmp_path)

    result, fake = _invoke(['--config', 'run.txt'])

    assert result.exit_code == 2
    assert 'YAML files must end' not in _flat(result.output)
    fake.assert_not_called()


def test_a_yaml_file_without_a_yaml_suffix_gets_a_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_text(tmp_path, 'run.conf', 'target: agent:x\n')
    monkeypatch.chdir(tmp_path)

    result, fake = _invoke(['--config', 'run.conf'])

    assert result.exit_code == 2
    assert 'YAML files must end in .yaml or .yml' in _flat(result.output)
    fake.assert_not_called()


def test_a_conf_file_that_parses_but_is_not_a_mapping_has_no_yaml_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_text(tmp_path, 'run.conf', '"just a string"')
    monkeypatch.chdir(tmp_path)

    result, fake = _invoke(['--config', 'run.conf'])

    assert result.exit_code == 2
    flat = _flat(result.output)
    assert 'must be a mapping' in flat
    assert 'YAML files must end' not in flat
    fake.assert_not_called()


def test_yaml_text_on_stdin_gets_the_stdin_hint() -> None:
    result, fake = _invoke(['--config', '-'], stdin='target: agent:x\n')

    assert result.exit_code == 2
    flat = _flat(result.output)
    assert 'stdin is read as JSON; pass a .yaml file for YAML' in flat
    assert 'YAML files must end' not in flat
    fake.assert_not_called()


def test_the_config_says_where_the_reports_go_and_a_flag_wins(tmp_path: Path) -> None:
    config = _write(
        tmp_path,
        {
            'target': 'agent:x',
            'report_path': str(tmp_path / 'out' / 'report.json'),
            'report_md': str(tmp_path / 'md'),
            'report_html': str(tmp_path / 'html'),
        },
    )

    result, fake = _invoke(['--config', config])

    assert result.exit_code == 0, result.output
    assert json.loads((tmp_path / 'out' / 'report.json').read_text(encoding='utf-8'))['tested_agents'] == ['agent:x']
    assert len(list((tmp_path / 'md').glob('*.md'))) == 1
    assert len(list((tmp_path / 'html').glob('*.html'))) == 1
    assert not {'report_path', 'report_md', 'report_html'} & set(fake.call_args.kwargs)


def test_report_flags_win_over_the_config_paths(tmp_path: Path) -> None:
    config = _write(
        tmp_path,
        {
            'target': 'agent:x',
            'report_path': str(tmp_path / 'out' / 'report.json'),
            'report_md': str(tmp_path / 'md'),
            'report_html': str(tmp_path / 'html'),
        },
    )

    result, fake = _invoke(
        [
            '--config',
            config,
            '--report',
            str(tmp_path / 'flag' / 'report.json'),
            '--report-md',
            str(tmp_path / 'flag-md'),
            '--report-html',
            str(tmp_path / 'flag-html'),
        ]
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / 'flag' / 'report.json').is_file()
    assert len(list((tmp_path / 'flag-md').glob('*.md'))) == 1
    assert len(list((tmp_path / 'flag-html').glob('*.html'))) == 1
    assert not (tmp_path / 'out').exists()
    assert not (tmp_path / 'md').exists()
    assert not (tmp_path / 'html').exists()
    assert not {'report_path', 'report_md', 'report_html'} & set(fake.call_args.kwargs)


def test_the_shipped_example_config_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    result, fake = _invoke(['--config', str(EXAMPLE)])

    assert result.exit_code == 0, result.output
    assert 'Warning' not in result.output
    assert fake.call_args.kwargs['vulnerabilities'] == ['goal_hijacking', 'prompt_injection']
    assert len(list((tmp_path / 'reports').glob('*.html'))) == 1


def test_the_docs_show_the_shipped_example_config() -> None:
    page = EXAMPLE.parents[2] / 'docs' / 'cli-reference' / 'redteam.md'
    lines = EXAMPLE.read_text(encoding='utf-8').splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.strip() and not line.startswith('#'))
    body = ''.join(lines[start:])
    assert f'```yaml\n{body}```' in page.read_text(encoding='utf-8')
