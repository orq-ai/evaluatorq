"""Unit tests for `evaluatorq.insights.models`."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from evaluatorq.insights.models import (
    InsightsConfig,
    InsightsPopulation,
    InsightsRun,
    LabelAnswer,
    LabelResult,
    LabelSpec,
    PriorityPoint,
    TraceInsight,
    TraceSummary,
    real_assistant_errors,
)
from evaluatorq.trace_finder.models import FacetSelection, NumericFilters


def test_label_result_counts_warning_is_limited_to_legacy_failure_taxonomy() -> None:
    from evaluatorq.insights.presets import FAILURE_TAXONOMY

    assert isinstance(FAILURE_TAXONOMY.criteria, dict)
    legacy_criteria = FAILURE_TAXONOMY.criteria.copy()
    legacy_criteria.pop('No failure')
    legacy = FAILURE_TAXONOMY.model_copy(update={'criteria': legacy_criteria})
    unrelated = LabelSpec(name='other_choice', kind='choice', instructions='Choose.', criteria={'yes': None})
    revised = FAILURE_TAXONOMY.model_copy(update={'criteria': legacy_criteria | {'No failure': None}})
    revised_failure_only = LabelResult(
        spec=revised, counts={'Hallucination': 2}, mean_confidence=None, n_low_confidence=0, n_failed=0
    )

    def result(spec: LabelSpec) -> LabelResult:
        return LabelResult(spec=spec, counts={}, mean_confidence=None, n_low_confidence=0, n_failed=0)

    assert 'may include clean traces' in (result(legacy).counts_warning or '')
    assert result(unrelated).counts_warning is None
    assert revised_failure_only.counts_warning is None
    assert result(legacy.model_copy(update={'criteria': None})).counts_warning
    assert result(legacy.model_copy(update={'criteria': ['Hallucination']})).counts_warning
    non_choice = legacy.model_copy(update={'kind': 'noul'})
    assert result(non_choice).counts_warning is None


def test_finder_export_and_query_are_exclusive() -> None:
    with pytest.raises(ValueError, match='query'):
        InsightsPopulation(query='x', finder_export=Path('a.json'))


@pytest.mark.parametrize('field', ['start', 'end'])
def test_population_rejects_naive_window_datetime(field: str) -> None:
    with pytest.raises(ValueError, match=f'{field} must be timezone-aware'):
        InsightsPopulation.model_validate({field: datetime(2026, 9, 1)})


@pytest.mark.parametrize(
    ('start', 'end'),
    [
        (datetime(2026, 9, 2, tzinfo=timezone.utc), datetime(2026, 9, 1, tzinfo=timezone.utc)),
    ],
)
def test_population_rejects_inverted_window(start: datetime, end: datetime) -> None:
    with pytest.raises(ValueError, match='start must not be later than end'):
        InsightsPopulation(start=start, end=end)


def test_population_allows_equal_window_bounds() -> None:
    bound = datetime(2026, 9, 1, tzinfo=timezone.utc)
    assert InsightsPopulation(start=bound, end=bound).start == bound


@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('facets', FacetSelection(model=frozenset({'gpt-5'}))),
        ('numeric', NumericFilters(tokens_min=10)),
        ('start', datetime(2026, 9, 1, tzinfo=timezone.utc)),
        ('end', datetime(2026, 9, 2, tzinfo=timezone.utc)),
        ('window_days', 14),
        ('filter_selection', 'llm'),
        ('limit', 100),
    ],
)
def test_finder_export_rejects_live_population_settings(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match=field):
        InsightsPopulation(finder_export=Path('a.json'), **{field: value})

def test_filter_selection_requires_query() -> None:
    with pytest.raises(ValueError):
        InsightsPopulation(filter_selection='llm')


def test_population_unified_filters_split_into_facets_and_numeric() -> None:
    population = InsightsPopulation(filters={'agent_name': ['support-bot'], 'tokens_min': 100})

    assert population.facets == FacetSelection(agent_name=frozenset({'support-bot'}))
    assert population.numeric == NumericFilters(tokens_min=100)
    assert population.model_dump()['facets']['agent_name'] == frozenset({'support-bot'})
    assert population.model_dump()['numeric']['tokens_min'] == 100
    assert 'filters' not in population.model_dump()
    assert InsightsPopulation.model_validate_json(population.model_dump_json()) == population


@pytest.mark.parametrize('values', [['support-bot'], {'support-bot'}])
def test_population_unified_filters_accept_lists_and_sets(values: list[str] | set[str]) -> None:
    population = InsightsPopulation(filters={'agent_name': values})

    assert population.facets.agent_name == frozenset({'support-bot'})


def test_population_unified_filters_accept_empty_dictionary() -> None:
    assert InsightsPopulation(filters={}) == InsightsPopulation()


@pytest.mark.parametrize('filters', ['agent_name=support-bot', 42])
def test_population_unified_filters_reject_non_dictionaries(filters: Any) -> None:
    with pytest.raises(ValidationError, match='filters must be a dictionary'):
        InsightsPopulation.model_validate({'filters': filters})


def test_population_unified_filters_preserve_file_source_exclusion() -> None:
    with pytest.raises(ValueError, match='facets'):
        InsightsPopulation(snapshot_path=Path('snapshot.json'), filters={'agent_name': ['support-bot']})


def test_population_unified_filters_reuse_numeric_range_validation() -> None:
    with pytest.raises(ValueError, match='tokens_min must be less than or equal to tokens_max'):
        InsightsPopulation(filters={'tokens_min': 200, 'tokens_max': 100})


def test_population_unified_filters_reject_unknown_keys() -> None:
    with pytest.raises(ValueError, match='unknown filter keys: agent'):
        InsightsPopulation(filters={'agent': ['support-bot']})


def test_population_unified_filters_reject_non_string_unknown_keys() -> None:
    with pytest.raises(ValueError, match='unknown filter keys: 1'):
        InsightsPopulation.model_validate({'filters': {1: 'unexpected'}})


@pytest.mark.parametrize('legacy', ['facets', 'numeric'])
def test_population_unified_filters_reject_conflicting_legacy_arguments(legacy: str) -> None:
    with pytest.raises(ValueError, match='filters cannot be combined with legacy facets or numeric arguments'):
        if legacy == 'facets':
            InsightsPopulation(filters={'agent_name': ['support-bot']}, facets=FacetSelection())
        else:
            InsightsPopulation(filters={'agent_name': ['support-bot']}, numeric=NumericFilters())


def test_from_finder_export_sets_path_only() -> None:
    population = InsightsPopulation.from_finder_export(Path('a.json'))
    assert population.finder_export == Path('a.json')
    assert population.query is None
    assert InsightsPopulation.model_validate(population.model_dump()) == population


def test_run_round_trips_json(minimal_run: InsightsRun) -> None:
    assert InsightsRun.model_validate_json(minimal_run.model_dump_json()) == minimal_run


@pytest.mark.parametrize(
    'span_ids',
    [('span-1', 'span-1'), (None, None), ('', None)],
)
def test_run_rejects_duplicate_trace_identity(
    minimal_run: InsightsRun, span_ids: tuple[str | None, str | None]
) -> None:
    payload = minimal_run.model_dump(mode='json')
    for trace, span_id in zip(payload['traces'], span_ids, strict=True):
        trace['trace_id'] = 'trace-1'
        trace['span_id'] = span_id

    with pytest.raises(ValidationError, match=r'unique \(trace_id, span_id\) pairs'):
        InsightsRun.model_validate(payload)


def test_run_identity_allows_same_trace_with_different_spans(minimal_run: InsightsRun) -> None:
    payload = minimal_run.model_dump(mode='json')
    for trace in payload['traces']:
        trace['trace_id'] = 'same-trace'

    loaded = InsightsRun.model_validate(payload)

    assert [trace.span_id for trace in loaded.traces] == ['span-1', 'span-2']


def test_run_identity_allows_distinct_unspanned_trace_ids(minimal_run: InsightsRun) -> None:
    payload = minimal_run.model_dump(mode='json')
    payload['traces'][0].update(trace_id='dataset-row-1', span_id=None)
    payload['traces'][1].update(trace_id='dataset-row-2', span_id=None)

    loaded = InsightsRun.model_validate(payload)

    assert [(trace.trace_id, trace.span_id) for trace in loaded.traces] == [
        ('dataset-row-1', None),
        ('dataset-row-2', None),
    ]


def test_run_rejects_duplicate_unspanned_identity_even_for_different_dataset_rows(minimal_run: InsightsRun) -> None:
    payload = minimal_run.model_dump(mode='json')
    for index, trace in enumerate(payload['traces']):
        trace.update(
            trace_id='reused-id',
            span_id=None,
            dataset={'name': 'org/bench', 'revision': 'rev-1', 'split': 'test', 'row_id': f'row-{index}'},
            outcome={'passed': None, 'source': 'none', 'definition': 'No labelled outcome.'},
        )

    with pytest.raises(ValidationError, match=r'unique \(trace_id, span_id\) pairs'):
        InsightsRun.model_validate(payload)


@pytest.mark.parametrize('instructions', ['', 'x' * 2001])
def test_saved_run_loads_legacy_label_instruction_lengths(minimal_run: InsightsRun, instructions: str) -> None:
    payload = minimal_run.model_dump(mode='json')
    payload['config']['labels'][0]['instructions'] = instructions

    loaded = InsightsRun.model_validate(payload)

    assert loaded.config.labels[0].instructions == instructions


def test_run_rejects_naive_created_at(minimal_run: InsightsRun) -> None:
    payload = minimal_run.model_dump(mode='json')
    payload['created_at'] = '2026-09-01T00:00:00'

    with pytest.raises(ValidationError, match='created_at must be timezone-aware'):
        InsightsRun.model_validate(payload)


@pytest.mark.parametrize(('kind', 'value'), [('noul', 'yes'), ('choice', True), ('score', '0.8')])
def test_saved_run_rejects_label_values_incompatible_with_spec(
    minimal_run: InsightsRun, kind: str, value: str | bool
) -> None:
    payload = minimal_run.model_dump(mode='json')
    payload['config']['labels'][0]['kind'] = kind
    payload['traces'][0]['labels']['sentiment']['value'] = value

    with pytest.raises(ValidationError, match='incompatible'):
        InsightsRun.model_validate(payload)
    with pytest.raises(ValidationError, match='incompatible'):
        InsightsRun.model_validate_json(json.dumps(payload))


@pytest.mark.parametrize('value', [None, 'positive'])
def test_saved_run_rejects_unconfigured_trace_labels(minimal_run: InsightsRun, value: str | None) -> None:
    payload = minimal_run.model_dump(mode='json')
    payload['traces'][0]['labels']['unrequested'] = {
        'value': value,
        'confidence': None,
        'probabilities': None,
        'error': None,
    }

    with pytest.raises(ValidationError, match="unconfigured label 'unrequested'"):
        InsightsRun.model_validate(payload)
    with pytest.raises(ValidationError, match="unconfigured label 'unrequested'"):
        InsightsRun.model_validate_json(json.dumps(payload))


def test_saved_run_accepts_requested_coding_labels(minimal_run: InsightsRun) -> None:
    payload = minimal_run.model_dump(mode='json')
    payload['config']['coding_analysis'] = True
    payload['traces'][0]['labels']['coding_agent'] = {
        'value': True, 'confidence': None, 'probabilities': None, 'error': None
    }
    payload['traces'][0]['labels']['task_type'] = {
        'value': 'bugfix', 'confidence': None, 'probabilities': None, 'error': None
    }

    assert InsightsRun.model_validate_json(json.dumps(payload)).traces[0].labels['task_type'].value == 'bugfix'


def test_saved_run_accepts_selected_coding_labels_and_gate(minimal_run: InsightsRun) -> None:
    payload = minimal_run.model_dump(mode='json')
    payload['config']['coding_labels'] = [
        {'name': 'task_type', 'kind': 'choice', 'instructions': 'Classify the task.', 'criteria': {'bugfix': 'Fix a bug'}}
    ]
    payload['traces'][0]['labels']['coding_agent'] = {
        'value': True, 'confidence': None, 'probabilities': None, 'error': None
    }
    payload['traces'][0]['labels']['task_type'] = {
        'value': 'bugfix', 'confidence': None, 'probabilities': None, 'error': None
    }

    run = InsightsRun.model_validate_json(json.dumps(payload))

    assert run.traces[0].labels['coding_agent'].value is True
    assert run.traces[0].labels['task_type'].value == 'bugfix'


def test_saved_run_rejects_unselected_coding_label(minimal_run: InsightsRun) -> None:
    payload = minimal_run.model_dump(mode='json')
    payload['config']['coding_labels'] = [
        {'name': 'task_type', 'kind': 'choice', 'instructions': 'Classify the task.', 'criteria': {'bugfix': 'Fix a bug'}}
    ]
    payload['traces'][0]['labels']['unfixed_error'] = {
        'value': True, 'confidence': None, 'probabilities': None, 'error': None
    }

    with pytest.raises(ValidationError, match="unconfigured label 'unfixed_error'"):
        InsightsRun.model_validate(payload)


@pytest.mark.parametrize('probability', [0.0, 1.0, 0, 1])
def test_label_answer_accepts_probability_edges(probability: float | int) -> None:
    answer = LabelAnswer(value='positive', confidence=None, probabilities={'positive': probability}, error=None)

    assert answer.probabilities == {'positive': float(probability)}


@pytest.mark.parametrize('probability', [float('nan'), float('inf'), float('-inf'), -0.01, 1.01])
def test_label_answer_rejects_invalid_probabilities(probability: float) -> None:
    with pytest.raises(ValidationError):
        LabelAnswer(value='positive', confidence=None, probabilities={'positive': probability}, error=None)


@pytest.mark.parametrize('confidence', [float('nan'), float('inf'), float('-inf'), -0.01, 1.01])
def test_label_answer_rejects_invalid_confidence(confidence: float) -> None:
    with pytest.raises(ValidationError):
        LabelAnswer(value='positive', confidence=confidence, probabilities=None, error=None)


@pytest.mark.parametrize('score', [float('nan'), float('inf'), -0.01, 1.01])
def test_label_answer_rejects_invalid_normalized_score(score: float) -> None:
    with pytest.raises(ValidationError):
        LabelAnswer(value=score, confidence=None, probabilities=None, error=None)


@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('mean_satisfaction', float('nan')),
        ('mean_satisfaction', -0.01),
        ('mean_satisfaction', 1.01),
        ('error_share', float('inf')),
        ('error_share', -0.01),
        ('error_share', 1.01),
    ],
)
def test_priority_point_rejects_invalid_ratios(field: str, value: float) -> None:
    payload = {
        'cluster_id': 'base-1',
        'name': 'Example',
        'volume': 2,
        'mean_satisfaction': 0.5,
        'error_share': 0.25,
        field: value,
    }
    with pytest.raises(ValidationError):
        PriorityPoint.model_validate(payload)


@pytest.mark.parametrize('coordinate', [float('nan'), float('inf'), float('-inf')])
@pytest.mark.parametrize('field', ['coords', 'coords_2d'])
def test_trace_insight_rejects_non_finite_coordinates(coordinate: float, field: str) -> None:
    with pytest.raises(ValidationError):
        TraceInsight.model_validate({
            'trace_id': 'trace-1',
            'span_id': 'span-1',
            'timestamp': datetime.now(timezone.utc),
            field: {'intent': (coordinate, 0.0, 0.0) if field == 'coords' else (coordinate, 0.0)},
        })


def test_run_loads_config_fields_from_older_saved_file(minimal_run: InsightsRun) -> None:
    import json

    payload = json.loads(minimal_run.model_dump_json())
    payload['config'].update(
        min_cluster_size=5,
        merge_threshold=0.5,
        low_confidence_threshold=0.6,
        umap_random_state=42,
    )
    loaded = InsightsRun.model_validate_json(json.dumps(payload))
    assert loaded.config.classifier_model == minimal_run.config.classifier_model


@pytest.mark.parametrize(
    ('path', 'value'),
    [
        (('traces', 0, 'labels', 'sentiment', 'confidence'), 1.5),
        (('labels', 'sentiment', 'mean_confidence'), float('nan')),
        (('priority', 0, 'error_share'), -0.1),
        (('traces', 0, 'coords', 'intent', 0), float('inf')),
    ],
)
def test_saved_run_rejects_invalid_persisted_floats(
    minimal_run: InsightsRun, path: tuple[str | int, ...], value: float
) -> None:
    import json

    payload = json.loads(minimal_run.model_dump_json())
    if path[0] == 'priority':
        payload['priority'] = [
            {
                'cluster_id': 'base-1',
                'name': 'Example',
                'volume': 2,
                'mean_satisfaction': 0.5,
                'error_share': 0.25,
            }
        ]
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value

    with pytest.raises(ValidationError):
        InsightsRun.model_validate_json(json.dumps(payload))


@pytest.mark.parametrize('sentinel', ['None', 'none.', ' N/A ', 'No errors', 'No errors were made.'])
def test_real_assistant_errors_drops_sentinels(sentinel: str) -> None:
    summary = TraceSummary(
        summary='s',
        request=None,
        task=None,
        topic=None,
        sentiment_explanation=None,
        assistant_errors=[sentinel, 'Quoted the wrong refund window'],
    )
    assert real_assistant_errors(summary) == ['Quoted the wrong refund window']


@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('max_clusters', 0),
        ('max_clusters', -1),
        ('max_subclusters', 0),
        ('max_subclusters', -1),
        ('parallelism', 0),
        ('parallelism', -1),
        ('outlier_zscore', -0.01),
    ],
)
def test_insights_config_rejects_invalid_numeric_limits(field: str, value: int | float) -> None:
    with pytest.raises(ValidationError):
        InsightsConfig.model_validate({'labels': [], 'dimensions': ['intent'], field: value})


def test_insights_config_accepts_minimum_numeric_limits() -> None:
    config = InsightsConfig(
        labels=[],
        dimensions=['intent'],
        max_clusters=1,
        max_subclusters=1,
        parallelism=1,
        outlier_zscore=0,
    )

    assert config.max_clusters == 1
    assert config.max_subclusters == 1
    assert config.parallelism == 1
    assert config.outlier_zscore == 0


def test_insights_config_rejects_duplicate_labels_and_dimensions() -> None:
    from evaluatorq.insights.models import LabelSpec

    spec = LabelSpec(name='sentiment', kind='choice', instructions='Classify sentiment.')
    with pytest.raises(ValidationError, match='labels must have unique names'):
        InsightsConfig(labels=[spec, spec], dimensions=['intent'])
    with pytest.raises(ValidationError, match='dimensions must not contain duplicates'):
        InsightsConfig(labels=[], dimensions=['intent', 'intent'])


def test_insights_config_rejects_regular_and_coding_label_name_collision() -> None:
    from evaluatorq.insights.models import LabelSpec

    regular = LabelSpec(name='task_type', kind='noul', instructions='Is this a task?')
    coding = LabelSpec(name='task_type', kind='choice', instructions='Classify the task.')

    with pytest.raises(ValidationError, match='labels and coding_labels must have unique names'):
        InsightsConfig(labels=[regular], coding_labels=[coding], dimensions=['intent'])


def test_insights_config_rejects_duplicate_coding_label_names() -> None:
    from evaluatorq.insights.models import LabelSpec

    coding = LabelSpec(name='task_type', kind='choice', instructions='Classify the task.')

    with pytest.raises(ValidationError, match='coding_labels must have unique names'):
        InsightsConfig(labels=[], coding_labels=[coding, coding], dimensions=['intent'])


def test_insights_config_json_rejects_duplicate_selections() -> None:
    payload = '{"labels": [], "dimensions": ["intent", "intent"]}'
    with pytest.raises(ValidationError, match='dimensions must not contain duplicates'):
        InsightsConfig.model_validate_json(payload)


@pytest.mark.parametrize('threshold', [-0.1, 1.1, float('nan'), float('inf')])
def test_label_spec_rejects_noul_threshold_outside_unit_interval(threshold: float) -> None:
    with pytest.raises(ValidationError):
        LabelSpec(name='flag', kind='noul', instructions='x', noul_threshold=threshold)


@pytest.mark.parametrize(
    ('criteria', 'order'),
    [
        (['1 calm', '2 mild', '3 angry'], ['1', '2', '3']),
        (['calm', 'mild', 'angry'], ['0', '1', '2']),
        (['0 none', '5 some', '10 lots'], ['0', '5', '10']),
        ([' 1 calm', ' 2 angry'], ['1', '2']),
    ],
    ids=['numbered', 'unnumbered', 'two-digit', 'leading-space'],
)
def test_score_levels_key_and_name_their_own_level(criteria: list[str], order: list[str]) -> None:
    from evaluatorq.insights.models import LabelSpec, label_level_text, label_order, score_level_clash

    spec = LabelSpec(name='level', kind='score', instructions='Rate it.', criteria=criteria)

    assert label_order(spec) == order
    assert [label_level_text(spec, key=key) for key in order] == criteria
    assert label_level_text(spec, key='99') is None
    assert score_level_clash(spec) is None


@pytest.mark.parametrize(
    'criteria',
    [['1 low', 'mid', '3 high'], ['1 low', '1 lower', '3 high']],
    ids=['mixed-numbering', 'repeated-number'],
)
def test_runs_refuse_score_labels_whose_levels_share_a_key(criteria: list[str]) -> None:
    from evaluatorq.insights.models import LabelSpec, score_level_clash
    from evaluatorq.insights.pipeline import _label_specs

    spec = LabelSpec(name='level', kind='score', instructions='Rate it.', criteria=criteria)

    assert score_level_clash(spec) is not None
    with pytest.raises(ValueError, match="score label 'level' counts more than one level under 1"):
        _label_specs([spec], [])
