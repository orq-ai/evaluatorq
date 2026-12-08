"""Dashboard rendering and filtering for persisted Insights runs."""

# Assertions are the test framework's reporting contract.
# ruff: noqa: S101

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote
from typing import Any, cast

import pytest
from starlette.testclient import TestClient

from evaluatorq.common.run_manifest import start_manifest
from evaluatorq.contracts import ManifestStatus, ManifestSurface, RunManifest, StageRecord, Usage
from evaluatorq.dashboard.app import build_app
from evaluatorq.dashboard.insights_views import TABS, cluster_detail, failures, header, labels, progress, trace_detail_page, traces
from evaluatorq.insights.models import (
    InsightsRun,
    InsightsStageHistory,
    LabelAnswer,
    LabelResult,
    LabelSpec,
    StageFailure,
)
from evaluatorq.insights.presets import FAILURE_TAXONOMY, MADE_ERRORS, SENTIMENT
from evaluatorq.insights.usage import UsageLedger


def test_insights_header_renders_partial_cost(minimal_run) -> None:
    run = minimal_run.model_copy(
        update={
            'cost_by_stage': {
                'summary': Usage(input_tokens=10, output_tokens=2, total_tokens=12, total_cost=0.01, calls=2, priced_calls=1)
            }
        }
    )

    assert 'priced for 1 of 2 calls' in header(run)
    assert 'excludes trace selection' in header(run)


def test_insights_review_activity_synthetic_contract() -> None:
    if shutil.which('node') is None:
        pytest.skip('Node.js is unavailable')
    script = Path(__file__).with_name('insights_review_activity.cjs')
    subprocess.run(['node', str(script)], check=True, cwd=Path(__file__).parents[2])


def test_insights_review_dimensionless_run_and_safe_tooltips() -> None:
    if shutil.which('node') is None:
        pytest.skip('Node.js is unavailable')
    script = Path(__file__).with_name('insights_review_dimensionless.cjs')
    subprocess.run(['node', str(script)], check=True, cwd=Path(__file__).parents[2])


def test_insights_review_shows_only_questions_the_run_asked() -> None:
    if shutil.which('node') is None:
        pytest.skip('Node.js is unavailable')
    script = Path(__file__).with_name('insights_review_trace_columns.cjs')
    subprocess.run(['node', str(script)], check=True, cwd=Path(__file__).parents[2])


def test_insights_review_reads_noul_answers_from_the_payload(minimal_run, tmp_path) -> None:
    if shutil.which('node') is None:
        pytest.skip('Node.js is unavailable')
    from evaluatorq.dashboard.insights_review_data import build_review_payload

    answers = [True, False]
    run = minimal_run.model_copy(update={
        'config': minimal_run.config.model_copy(update={'labels': [SENTIMENT, MADE_ERRORS]}),
        'traces': [
            trace.model_copy(update={'labels': {
                **trace.labels,
                'made_errors': LabelAnswer(value=value, confidence=0.9, probabilities=None, error=None),
            }})
            for trace, value in zip(minimal_run.traces, answers, strict=True)
        ],
        'labels': {
            **minimal_run.labels,
            'made_errors': LabelResult(
                spec=MADE_ERRORS, counts={'yes': 1, 'no': 1}, mean_confidence=0.9, n_low_confidence=0, n_failed=0
            ),
        },
    })
    payload_path = tmp_path / 'payload.json'
    payload_path.write_text(json.dumps(build_review_payload(run), default=str), encoding='utf-8')
    script = Path(__file__).with_name('insights_review_noul.cjs')
    subprocess.run(['node', str(script), str(payload_path)], check=True, cwd=Path(__file__).parents[2])


def test_insights_review_renders_legacy_counts_warning(minimal_run, tmp_path) -> None:
    if shutil.which('node') is None:
        pytest.skip('Node.js is unavailable')
    from evaluatorq.dashboard.insights_review_data import build_review_payload

    assert isinstance(FAILURE_TAXONOMY.criteria, dict)
    criteria = FAILURE_TAXONOMY.criteria.copy()
    criteria.pop('No failure')
    legacy = FAILURE_TAXONOMY.model_copy(update={'criteria': criteria})
    warning = 'Counts may include <clean> & ordinary traces.'
    result = LabelResult(
        spec=legacy, counts={'Hallucination': 1}, mean_confidence=None, n_low_confidence=0, n_failed=0
    )
    run = minimal_run.model_copy(update={
        'config': minimal_run.config.model_copy(update={'labels': [legacy]}),
        'labels': {'failure_taxonomy': result},
    })
    payload = build_review_payload(run)
    labels_payload = payload['labels']
    assert isinstance(labels_payload, list)
    labels_payload[0]['counts_warning'] = warning
    payload_path = tmp_path / 'payload.json'
    payload_path.write_text(json.dumps(payload, default=str), encoding='utf-8')
    script = Path(__file__).with_name('insights_review_failure_taxonomy.cjs')
    subprocess.run(['node', str(script), str(payload_path)], check=True, cwd=Path(__file__).parents[2])


def test_failure_taxonomy_clean_answers_remain_filterable(minimal_run) -> None:
    from evaluatorq.dashboard.insights_review_data import build_review_payload

    trace_rows = [
        trace.model_copy(update={'labels': {'failure_taxonomy': LabelAnswer(
            value=value, confidence=0.9, probabilities=None, error=None
        )}})
        for trace, value in zip(minimal_run.traces, ['No failure', 'Hallucination'], strict=True)
    ]
    result = LabelResult(
        spec=FAILURE_TAXONOMY,
        counts={'No failure': 1, 'Hallucination': 1},
        mean_confidence=0.9,
        n_low_confidence=0,
        n_failed=0,
    )
    run = minimal_run.model_copy(update={
        'config': minimal_run.config.model_copy(update={'labels': [FAILURE_TAXONOMY]}),
        'traces': trace_rows,
        'labels': {'failure_taxonomy': result},
    })

    label_payload = build_review_payload(run)['labels']
    assert isinstance(label_payload, list)
    assert label_payload[0]['counts'] == {'No failure': 1, 'Hallucination': 1}
    assert label_payload[0]['counts_warning'] is None
    rows = build_review_payload(run)['traces']
    assert isinstance(rows, list)
    assert rows[0]['l']['failure_taxonomy'] == ['No failure']
    assert 'failure_taxonomy' not in rows[0]['label_errors']
    filtered = traces(run, label='failure_taxonomy', value='No failure')
    assert 'trace-1' in filtered
    assert 'trace-2' not in filtered


def test_python_labels_page_renders_legacy_counts_warning(minimal_run) -> None:
    assert isinstance(FAILURE_TAXONOMY.criteria, dict)
    criteria = FAILURE_TAXONOMY.criteria.copy()
    criteria.pop('No failure')
    legacy = FAILURE_TAXONOMY.model_copy(update={'criteria': criteria})
    result = LabelResult(
        spec=legacy, counts={'Hallucination': 2}, mean_confidence=None, n_low_confidence=0, n_failed=0
    )
    run = minimal_run.model_copy(update={'labels': {'failure_taxonomy': result}})

    html = labels(run)

    assert '<p class="insights-warning" role="status">This failure taxonomy did not offer &quot;No failure&quot;.' in html
    assert html.index('insights-label-instructions') < html.index('insights-warning') < html.index('insights-label-row')


def test_insights_header_marks_priced_and_missing_usage_calls_partial(minimal_run) -> None:
    ledger = UsageLedger()
    ledger.add('label', Usage(input_tokens=10, output_tokens=2, total_tokens=12, total_cost=0.01, calls=1, priced_calls=1))
    ledger.add('label', None)
    run = minimal_run.model_copy(update={'cost_by_stage': ledger.totals()})

    assert 'priced for 1 of 2 calls' in header(run)


def test_insights_header_hides_untracked_cost(minimal_run) -> None:
    assert '$' not in header(minimal_run)


def test_local_snapshot_run_does_not_offer_orq_trace_links(minimal_run: InsightsRun) -> None:
    run = minimal_run.model_copy(update={'population': {'mode': 'snapshot', 'limit': 2}})

    assert 'trace file' in header(run)
    assert 'Open in Orq' not in cluster_detail(run, 'base-1')
    table = traces(run)
    assert '<th>Orq</th>' not in table
    assert '↗ Orq' not in table
    assert 'href="/insights/run-1/trace?trace_id=trace-1&amp;span_id=span-1"' in table
    detail = trace_detail_page(run, run.traces[0])
    assert 'A user asked a question.' in detail
    assert 'General requests' in detail
    assert 'Open full trace in Orq' not in detail


def test_run_page_shows_character_input_coverage_for_loaded_traces(minimal_run: InsightsRun) -> None:
    run = minimal_run.model_copy(update={'population': {
        'mode': 'filter',
        'n_traces': 2,
        'n_projection_truncated': 1,
        'n_source_messages': 10,
        'n_omitted_messages': 3,
        'source_chars': 120_000,
        'classifier_state_chars': 65_000,
        'summary_input_chars': 100_000,
        'classifier_state_format': 'jev',
        'classifier_question_reserve': 'applied',
        'trace_input_chars': 500_000,
    }})

    notice = failures(run)

    assert '1 of 2 traces hit a summary or classifier input cap of 500,000 characters.' in notice
    assert '3 of 10 source messages were omitted from the decision state.' in notice


def test_saved_run_uses_redesign_and_python_owned_actions(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, minimal_run)
    client = TestClient(build_app())

    response = client.get('/insights/run-1')

    assert response.status_code == 200
    assert 'insights-review-root' in response.text
    assert 'href="/insights">Insights</a>' in response.text
    assert 'href="/insights/run-1/export.json">Export</a>' in response.text
    assert 'href="/insights/run-1?rerun=1">Re-run</a>' in response.text
    assert 'id="rerun"' in response.text
    assert 'data-rerun' not in client.get('/insights/run-1?rerun=1').text
    rerun = client.get('/insights/run-1/rerun', follow_redirects=False)
    assert rerun.status_code == 302
    assert rerun.headers['location'] == '/insights/run-1?rerun=1'


@pytest.mark.parametrize(
    ('tab', 'query', 'fragment'),
    [
        ('dimensions', '', '#dim=intent&view=themes'),
        ('labels', '', '#dim=intent&view=themes'),
        ('traces', 'dimension=intent&cluster=base-1', '#dim=intent&view=themes&f=c%3Abase-1'),
        ('priority', 'dimension=bogus&cluster=bad', '#dim=intent&view=themes'),
        ('map', 'dimension=intent', '#dim=intent&view=map'),
        ('crosstab', 'dimension=intent', '#dim=intent&view=compare'),
    ],
)
def test_legacy_tab_navigation_redirects_to_review(tmp_path, minimal_run, monkeypatch, tab, query, fragment):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, minimal_run)
    suffix = f'?{query}' if query else ''

    response = TestClient(build_app()).get(f'/insights/run-1/tab/{tab}{suffix}', follow_redirects=False)

    assert response.status_code == 302
    assert response.headers['location'] == f'/insights/run-1{fragment}'


def test_legacy_tab_redirect_keeps_valid_label_filter_and_discards_invalid_values(
    tmp_path, minimal_run, monkeypatch
):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, minimal_run)
    client = TestClient(build_app())

    valid = client.get(
        '/insights/run-1/tab/labels?dimension=intent&label=sentiment&value=positive', follow_redirects=False
    )
    invalid = client.get(
        '/insights/run-1/tab/labels?dimension=intent&label=sentiment&value=unknown', follow_redirects=False
    )

    assert valid.headers['location'] == '/insights/run-1#dim=intent&view=themes&f=l%3Asentiment%3Apositive'
    assert invalid.headers['location'] == '/insights/run-1#dim=intent&view=themes'


def test_launch_route_passes_selected_coding_and_custom_labels(monkeypatch):
    import re
    from unittest.mock import patch

    from evaluatorq.dashboard.auth import DashboardAuth
    from evaluatorq.insights.presets import CODING_LABELS

    client = TestClient(build_app())
    page = client.get('/insights/new')
    token = re.search(r'name="csrf" value="([^"]+)"', page.text)
    assert token is not None
    custom = {'name': 'custom_question', 'kind': 'noul', 'instructions': 'Did the agent answer?'}
    data = {
        'csrf': token.group(1),
        'source': 'orq',
        'dimensions': 'intent',
        'coding_labels': [CODING_LABELS[1].name],
        'custom_labels_json': json.dumps([custom]),
    }
    with (
        patch(
            'evaluatorq.dashboard.insights_routes.selected_dashboard_auth',
            return_value=DashboardAuth('environment', 'key', 'https://my.orq.ai'),
        ),
        patch('evaluatorq.dashboard.insights_routes.launch_insights', return_value='run-1') as launch,
    ):
        response = client.post('/insights/runs', data=data, follow_redirects=False)
        malformed = client.post('/insights/runs', data={**data, 'custom_labels_json': '{'}, follow_redirects=False)

    assert response.status_code == 303
    spec = launch.call_args.args[0]
    assert spec.coding_labels == [CODING_LABELS[1].name]
    assert [label.name for label in spec.custom_labels] == ['custom_question']
    assert malformed.status_code == 422
    assert 'role="alert"' in malformed.text


def test_projection_warning_is_not_repeated_below_coverage(minimal_run: InsightsRun) -> None:
    run = minimal_run.model_copy(update={
        'population': {
            'n_traces': 1,
            'n_projection_truncated': 1,
            'n_source_messages': 2,
            'n_omitted_messages': 1,
            'source_chars': 60_000,
            'classifier_state_chars': 30_000,
            'summary_input_chars': 30_000,
            'classifier_state_format': 'jev',
            'classifier_question_reserve': 'applied',
            'trace_input_chars': 500_000,
        },
        'warnings': ['Projection budget: 1 of 1 traces exceeded the model projection budget; 1 of 2 whole messages were omitted.'],
    })

    notice = failures(run)

    assert notice.count('Model input coverage') == 1
    assert 'Run warnings' not in notice

    earlier_run = run.model_copy(update={
        'warnings': [
            '1 of 1 traces exceeded the model projection budget; '
            '1 of 2 whole messages were omitted from classification and summaries.'
        ]
    })
    assert 'Run warnings' not in failures(earlier_run)


def test_earlier_run_does_not_invent_missing_character_coverage(minimal_run: InsightsRun) -> None:
    run = minimal_run.model_copy(update={'population': {
        'mode': 'snapshot', 'n_scanned': 2, 'n_projection_truncated': 1
    }})

    notice = failures(run)

    assert 'Input character coverage was not recorded for this earlier run.' in notice
    assert '50,000-byte' not in notice
    assert 'Whole-message counts were not saved' not in notice


def test_single_failed_trace_uses_singular_wording(minimal_run: InsightsRun) -> None:
    run = minimal_run.model_copy(update={'counts': {'n_failed_traces': 1}})

    assert '1 trace had a label' in failures(run)


def test_insights_header_marks_unknown_cost(minimal_run) -> None:
    run = minimal_run.model_copy(update={'cost_by_stage': {'summary': None}})

    assert 'cost unknown' in header(run)


def test_score_labels_use_criterion_names_and_ignore_failed_answers(minimal_run) -> None:
    score = LabelSpec(name='customer_satisfaction', kind='score', instructions='Rate satisfaction.', criteria=['low', 'mid', 'high'])
    run = minimal_run.model_copy(deep=True)
    run.config.labels.append(score)
    run.labels['customer_satisfaction'] = LabelResult(
        spec=score, counts={'2': 1, '1': 1}, mean_confidence=0.9, n_low_confidence=0, n_failed=1
    )
    run.traces[0].labels['customer_satisfaction'] = LabelAnswer(
        value=0.5, confidence=0.9, probabilities=None, error=None
    )
    run.traces[1].labels['customer_satisfaction'] = LabelAnswer(
        value=0.75, confidence=None, probabilities=None, error='invalid score'
    )

    assert '>mid</span>' in labels(run)
    assert labels(run).index('>mid</span>') < labels(run).index('>high</span>')
    assert 'mid 1/2' in cluster_detail(run, 'base-1')
    filtered = traces(run, label='customer_satisfaction', value='1')
    assert 'trace-1' in filtered
    assert 'trace-2' not in filtered
    assert 'No traces match these filters' in traces(run, label='customer_satisfaction', value='2')


def test_insights_progress_renders_stage_completed_and_total() -> None:
    now = datetime.now(timezone.utc)
    manifest = RunManifest(
        run_id='progress-run',
        surface=ManifestSurface.INSIGHTS,
        run_name='Progress run',
        status=ManifestStatus.RUNNING,
        stage='label',
        stages=[
            StageRecord(
                name='label',
                status=ManifestStatus.RUNNING,
                started_at=now,
                completed=40,
                total=100,
            )
        ],
        planned_stages=['label'],
        started_at=now,
        updated_at=now,
    )

    assert '<small>40/100</small>' in progress(manifest)


def _analysed(run: InsightsRun, n_traces: int = 40) -> InsightsRun:
    """*run* with enough analysed traces to clear the run list's default minimum."""
    return run.model_copy(update={'counts': {**run.counts, 'n_traces': n_traces}})


def _write_run(base, run: InsightsRun, name: str = 'insights_fixture.json'):
    directory = base / 'insights-runs'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(run.model_dump_json(), encoding='utf-8')
    return path


def test_review_page_has_mock_shell_and_no_trace_data(minimal_run: InsightsRun) -> None:
    from evaluatorq.dashboard.insights_review_views import review_page

    html = review_page(minimal_run, None)

    for element_id in ('header', 'heads', 'fbar', 'tabs', 'canvas', 'tlist', 'drawer', 'sheet'):
        assert f'id="{element_id}"' in html
    assert 'data-review-url="/insights/run-1/review-data.json"' in html
    assert 'Loading run insights' in html
    assert 'Could not load this run' in html
    assert 'What is the refund policy?' not in html
    assert 'insights-review.css' in html and 'insights-run-form.js' in html and 'insights-review.js' in html


def test_review_data_route_returns_complete_uncached_payload(tmp_path, monkeypatch, minimal_run: InsightsRun) -> None:
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    monkeypatch.setenv('ORQ_WORKSPACE', 'test-workspace')
    many = minimal_run.model_copy(update={
        'traces': [
            minimal_run.traces[index % len(minimal_run.traces)].model_copy(
                update={'trace_id': f'trace-{index}', 'span_id': f'span-{index}'}
            )
            for index in range(5000)
        ]
    })
    _write_run(tmp_path, many)

    response = TestClient(build_app()).get('/insights/run-1/review-data.json')

    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    assert len(response.json()['traces']) == 5000


def test_review_data_route_reports_missing_and_unreadable_runs(tmp_path, monkeypatch, minimal_run: InsightsRun) -> None:
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, minimal_run, 'insights_unreadable.json').write_text('{', encoding='utf-8')
    client = TestClient(build_app())

    missing = client.get('/insights/missing/review-data.json')
    unreadable = client.get('/insights/insights_unreadable/review-data.json')

    assert missing.status_code == 404 and missing.json()['error'] == 'Insights run not found'
    assert unreadable.status_code == 422 and 'unreadable' in unreadable.json()['error'].lower()
    assert missing.headers['cache-control'] == 'no-store'


def test_default_dashboard_page_does_not_enable_review_shell() -> None:
    from evaluatorq.dashboard.shell import page

    html = page('Same title', '<p>Same body</p>')

    assert 'eq-insights-review' not in html
    assert 'insights-review.css' not in html
    assert 'insights-review.js' not in html


def test_review_page_escapes_the_run_id_in_same_origin_data_url(minimal_run: InsightsRun) -> None:
    from evaluatorq.dashboard.insights_review_views import review_page

    html = review_page(minimal_run.model_copy(update={'run_id': 'run & <one>'}), None)

    assert 'data-review-url="/insights/run%20%26%20%3Cone%3E/review-data.json"' in html


def test_review_page_does_not_embed_trace_link_template(monkeypatch, minimal_run: InsightsRun) -> None:
    from evaluatorq.dashboard.insights_review_views import review_page

    monkeypatch.setenv('ORQ_WORKSPACE', 'safe workspace')
    monkeypatch.setenv('ORQ_UI_BASE_URL', 'https://orq.example')
    html = review_page(minimal_run, None)

    assert 'data-orq-template=' not in html
    assert 'EVALQTRACEPLACEHOLDER' not in html
    assert 'EVALQSPANPLACEHOLDER' not in html
    assert 'trace-1' not in html


def test_review_client_escapes_saved_ids_and_labels_partial_cost(minimal_run: InsightsRun) -> None:
    from pathlib import Path

    from evaluatorq.dashboard.insights_review_data import build_review_payload

    script = (Path(__file__).parents[2] / 'src/evaluatorq/dashboard/static/insights-review.js').read_text(encoding='utf-8')
    hostile_id = 'trace" onmouseover="alert(1)'
    saved = minimal_run.model_copy(update={
        'traces': [minimal_run.traces[0].model_copy(update={'trace_id': hostile_id})],
        'cost_by_stage': {
            'summary': Usage(input_tokens=10, output_tokens=2, total_tokens=12, total_cost=0.25, calls=3, priced_calls=1)
        },
    })
    payload = build_review_payload(saved)
    run_data = cast(dict[str, Any], payload['run'])
    trace_data = cast(list[dict[str, Any]], payload['traces'])

    assert trace_data[0]['trace_id'] == hostile_id
    assert run_data['cost'] == 0.25
    assert run_data['cost_is_partial'] is True
    assert run_data['cost_by_stage_details']['summary'] == {
        'cost': 0.25, 'is_partial': True, 'priced_calls': 1, 'calls': 3,
    }
    assert run_data['stages_without_model_calls'] == ['priority', 'write']
    snapshot = build_review_payload(saved.model_copy(update={'population': {'mode': 'snapshot'}}))
    assert cast(dict[str, Any], snapshot['run'])['stages_without_model_calls'] == ['population', 'priority', 'write']
    unlabeled = saved.model_copy(update={
        'population': {'mode': 'snapshot'},
        'config': saved.config.model_copy(update={'labels': [], 'coding_labels': [], 'coding_analysis': False}),
    })
    assert cast(dict[str, Any], build_review_payload(unlabeled)['run'])['stages_without_model_calls'] == [
        'population', 'label', 'priority', 'write'
    ]
    filtered = unlabeled.model_copy(update={'population': {'mode': 'filter'}})
    assert cast(dict[str, Any], build_review_payload(filtered)['run'])['stages_without_model_calls'] == [
        'population', 'label', 'priority', 'write'
    ]
    queried = unlabeled.model_copy(update={'population': {'mode': 'query'}})
    assert cast(dict[str, Any], build_review_payload(queried)['run'])['stages_without_model_calls'] == [
        'priority', 'write'
    ]
    assert "const noModelCalls = r.stages_without_model_calls?.includes(name)" in script
    assert 'data-t="${esc(t.id)}"' in script
    assert 'data-t="${esc(id)}"' in script
    assert 'data-c="${esc(c.id)}"' in script
    assert 'data-go="${esc(k.id)}"' in script
    assert 'data-backto="${esc(S.sel.prev.id)}"' in script
    assert 'data-t="${t.id}"' not in script
    assert 'data-c="${c.id}"' not in script
    assert 'run.cost_is_partial ? `Partial cost: $${run.cost.toFixed(4)}`' in script
    assert "stageCost.is_partial ? '≥ ' : ''" in script
    assert 'Partial cost: some calls had no price, so this is a lower bound' in script
    assert 'Cost unavailable: the provider reported no usage for these calls' in script
    assert 'class="calls nocalls" style="grid-column:3 / 5">No model calls' in script
    assert '<span class="total stage-label">Total</span>' in script
    assert "stageCost?.cost != null" in script
    assert "'Model calls made; cache hits are not counted'" in script
    assert "const statusText = status === 'completed' ? '' : status === 'error' ? ' · <span class=\"err\">error</span>' : ` · ${esc(status)}`" in script
    assert "const notRun = !stageCost && status !== 'completed'" in script
    assert "let costText = noModelCalls || notRun ? '—' : 'n/a'" in script
    assert "'num cost' + (notRun ? ' na' : '')" in script
    assert 'title="Cost unavailable">n/a</span>' in script


def test_review_client_uses_full_trace_keys_and_label_score_keys() -> None:
    from pathlib import Path

    script = (Path(__file__).parents[2] / 'src/evaluatorq/dashboard/static/insights-review.js').read_text(encoding='utf-8')

    assert "function encodeTraceKey(id)" in script
    assert "map(encodeTraceKey).join('.')" in script
    assert "i.slice(0, 8)" not in script
    assert "return lvals(l).includes(key) ? key : null" in script
    assert "const lnum = (_name, v) => +v" in script
    assert "history.pushState(null, '', h)" in script
    assert "addEventListener('popstate', () => { fromUrl(); render(); })" in script
    assert 'const traceUrl = safeTraceUrl(t.trace_url);' in script
    assert 'const orqUrl = safeOrqUrl(t.orq_url);' in script
    assert 'function safeTraceUrl(value)' in script
    assert 'function safeOrqUrl(value)' in script


def test_review_trace_links_reject_unsafe_url_schemes() -> None:
    import subprocess
    from pathlib import Path

    script = Path(__file__).with_name('insights_review_url.cjs')
    subprocess.run(['node', str(script)], check=True)


def test_review_fallback_payloads_keep_the_same_page_structure(minimal_run: InsightsRun) -> None:
    from pathlib import Path

    from evaluatorq.dashboard.insights_review_data import build_review_payload
    from evaluatorq.dashboard.insights_review_views import review_page

    no_labels = minimal_run.model_copy(update={
        'config': minimal_run.config.model_copy(update={'labels': []}),
        'labels': {},
        'traces': [trace.model_copy(update={'labels': {}}) for trace in minimal_run.traces],
    })
    partial = minimal_run.model_copy(update={'status': 'error', 'warnings': ['A stage failed.']})
    no_summaries = minimal_run.model_copy(update={
        'traces': [trace.model_copy(update={'summary': None}) for trace in minimal_run.traces]
    })
    runs = [minimal_run, no_labels, partial, no_summaries]
    script = (Path(__file__).parents[2] / 'src/evaluatorq/dashboard/static/insights-review.js').read_text(encoding='utf-8')

    for run in runs:
        page_html = review_page(run, None)
        for element_id in ('header', 'heads', 'fbar', 'tabs', 'canvas', 'tlist', 'drawer', 'sheet'):
            assert f'id="{element_id}"' in page_html
        assert list(build_review_payload(run)['dims']) == ['intent']
    assert build_review_payload(no_labels)['labels'] == []
    assert cast(dict[str, Any], build_review_payload(partial)['run'])['status'] == 'error'
    assert all(not trace['has_summary'] for trace in build_review_payload(no_summaries)['traces'])
    assert 'No usable label results' in script
    assert 'Summaries unavailable for' in script
    assert 'Partial run' in script


def test_empty_insights_overview_points_to_new_run(tmp_path, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))

    response = TestClient(build_app()).get('/insights')

    assert response.status_code == 200
    assert 'No Insights runs yet' in response.text
    assert 'href="/insights/new"' in response.text


def test_insights_overview_shows_saved_stage_progress(tmp_path, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    writer = start_manifest(
        run_id='stage-run',
        surface='insights',
        run_name='Stage run',
        runs_dir=tmp_path / 'insights-runs',
        planned_stages=['population', 'summary', 'write'],
        stage_labels={'population': 'Load traces', 'summary': 'Summarize traces', 'write': 'Save run'},
    )
    writer.start_stage('population')
    writer.end_stage('population')
    writer.start_stage('summary')
    client = TestClient(build_app())

    running = client.get('/insights')
    assert running.status_code == 200
    assert 'Load traces: completed' in running.text
    assert 'Summarize traces: running' in running.text
    assert 'Save run: pending' in running.text
    # The shared run overview: the Status badge, one dot per stage in the Stages cell; the current stage under the name.
    assert 'class="dash-wrap run-overview insights-overview"' in running.text
    assert '<span>Dimensions</span><span>Status</span><span>Stages</span><span>Top clusters</span><span>Subclusters</span><span>Traces</span>' in running.text
    assert '<li class="completed" title="Load traces: completed"></li><li class="running"' in running.text
    assert '<span class="status-badge warning"><span class="dot"></span>Running</span>' in running.text
    assert 'class="run-status' not in running.text
    assert '<span class="rg-sub">Summarize traces</span>' in running.text

    writer.fail('Summary failed', stage='summary')
    failed = client.get('/insights')
    assert 'Summarize traces: error' in failed.text
    assert 'Save run: skipped' in failed.text
    # Failure is stated in words under the name, not only by the red dot.
    assert '<span class="rg-sub is-failed"' in failed.text and 'Failed at Summarize traces</span>' in failed.text
    assert 'Stage run, Failed at Summarize traces, status failed' in failed.text


def test_overview_rebuilds_stages_for_a_run_without_a_sidecar_manifest(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, _analysed(minimal_run))

    response = TestClient(build_app()).get('/insights')

    assert response.status_code == 200
    assert 'Stage history unavailable' not in response.text
    assert 'Summarize traces: completed' in response.text
    assert 'Cluster and map intent: completed' in response.text
    assert 'Save run: completed' in response.text


def test_sidecar_manifest_wins_over_the_stored_stage_history(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    now = datetime.now(timezone.utc)
    minimal_run.stage_history = InsightsStageHistory(
        planned_stages=['population'],
        stage_labels={'population': 'Stored stage'},
        stages=[StageRecord(name='population', status=ManifestStatus.COMPLETED, started_at=now, ended_at=now)],
    )
    _write_run(tmp_path, _analysed(minimal_run))
    writer = start_manifest(
        run_id=minimal_run.run_id,
        surface='insights',
        run_name=minimal_run.run_name,
        runs_dir=tmp_path / 'insights-runs',
        planned_stages=['population', 'write'],
        stage_labels={'population': 'Sidecar stage', 'write': 'Save run'},
    )
    writer.start_stage('population')
    writer.end_stage('population')

    response = TestClient(build_app()).get('/insights')

    assert 'Sidecar stage: completed' in response.text
    assert 'Stored stage' not in response.text


def test_insights_overview_opens_a_dedicated_run_page(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, _analysed(minimal_run))
    client = TestClient(build_app())

    response = client.get('/insights')

    assert response.status_code == 200
    assert 'minimal run' in response.text
    assert 'Recent runs' in response.text
    assert 'href="/insights/run-1"' in response.text
    assert 'href="/insights/new"' in response.text
    assert 'General requests' not in response.text

    detail = client.get('/insights/run-1')
    assert detail.status_code == 200
    assert 'insights-review-root' in detail.text
    data = client.get('/insights/run-1/review-data.json').json()
    assert data['run']['population']['query'] == 'refund policy'
    assert data['run']['population']['facets']['agent_name'] == ['support-bot']
    assert data['run']['population']['limit'] == 500
    assert data['run']['created'] == '2026-09-01T00:00:00Z'
    assert 'sentiment' in [label['name'] for label in data['labels']]
    assert data['dims']['intent']['clusters'][1]['name'] == 'General requests'


def test_error_run_shows_failure_stage_and_failed_trace_note(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    failed = minimal_run.model_copy(
        update={
            'status': 'error',
            'stage_failures': [StageFailure(stage='dimension:failure', message='embedding service unavailable')],
            'counts': {'n_traces': 2, 'n_failed_traces': 1},
        }
    )
    _write_run(tmp_path, failed)

    client = TestClient(build_app())
    response = client.get('/insights/run-1')
    data = client.get('/insights/run-1/review-data.json').json()

    assert response.status_code == 200
    assert data['run']['status'] == 'error'
    assert data['run']['stage_failures'][0]['stage'] == 'dimension:failure'
    assert data['run']['stage_failures'][0]['message'] == 'embedding service unavailable'
    assert data['run']['counts']['n_failed_traces'] == 1


def test_cluster_panel_has_description_and_example_trace_link(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    monkeypatch.setenv('ORQ_WORKSPACE', 'example-workspace')
    _write_run(tmp_path, minimal_run)

    response = TestClient(build_app()).get('/insights/run-1/cluster/base-1')

    assert response.status_code == 200
    assert 'Traces about general requests.' in response.text
    assert 'trace-1' in response.text
    assert 'example-workspace/traces/(trace:trace-1//span:span-1)' in response.text
    assert 'href="/insights/run-1/trace?trace_id=trace-1&amp;span_id=span-1"' in response.text


def test_trace_id_opens_its_saved_insights_detail(tmp_path, minimal_run, monkeypatch):
    from evaluatorq.dashboard import insights_routes

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError('the Analysis tab must not load the conversation')

    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    monkeypatch.setenv('ORQ_WORKSPACE', 'example-workspace')
    monkeypatch.setattr(insights_routes, 'load_orq_record', forbidden)
    monkeypatch.setattr(insights_routes, 'load_snapshot_record', forbidden)
    monkeypatch.setattr(insights_routes, 'build_orq_client', forbidden)
    _write_run(tmp_path, minimal_run)
    client = TestClient(build_app())

    table = client.get('/insights/run-1/tab/traces', headers={'HX-Request': 'true'})
    detail = client.get('/insights/run-1/trace?trace_id=trace-1&span_id=span-1')
    missing = client.get('/insights/run-1/trace?trace_id=trace-1&span_id=missing')

    assert 'href="/insights/run-1/trace?trace_id=trace-1&amp;span_id=span-1"' in table.text
    assert detail.status_code == 200
    assert 'A user asked a question.' in detail.text
    assert 'What is the refund policy?' in detail.text
    assert 'General requests' in detail.text
    assert 'Open full trace in Orq' in detail.text
    assert 'href="/insights/run-1/tab/traces"' in detail.text
    assert (
        '<a class="insights-tab active" href="/insights/run-1/trace?trace_id=trace-1&amp;span_id=span-1" '
        'aria-current="page">Analysis</a>'
    ) in detail.text
    assert (
        '<a class="insights-tab" href="/insights/run-1/trace?trace_id=trace-1&amp;span_id=span-1&amp;view=trace">'
        'Trace</a>'
    ) in detail.text
    assert 'trace-conversation' not in detail.text
    assert missing.status_code == 404


def test_traces_can_be_filtered_by_cluster(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    only_first = minimal_run.model_copy(
        update={
            'traces': [minimal_run.traces[0]],
            'dimensions': {
                'intent': minimal_run.dimensions['intent'].model_copy(
                    update={
                        'clusters': [
                            cluster.model_copy(update={'trace_ids': ['trace-1'], 'size': 1})
                            for cluster in minimal_run.dimensions['intent'].clusters
                        ]
                    }
                )
            },
        }
    )
    _write_run(tmp_path, only_first)

    response = TestClient(build_app()).get('/insights/run-1/traces?dimension=intent&cluster=base-1')

    assert response.status_code == 200
    assert 'trace-1' in response.text
    assert 'trace-2' not in response.text


def test_traces_filter_on_an_unknown_dimension_shows_the_raw_cluster_id(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, minimal_run)

    response = TestClient(build_app()).get('/insights/run-1/traces?dimension=bogus&cluster=bad')

    assert response.status_code == 200
    assert 'bogus = bad' in response.text


def test_traces_route_forwards_crosstab_filters(tmp_path, minimal_run, monkeypatch):
    from evaluatorq.dashboard import insights_views

    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, minimal_run)
    seen: dict[str, object] = {}

    def fake_traces(run, **kwargs):
        seen.update(kwargs)
        return '<p>ok</p>'

    monkeypatch.setattr(insights_views, 'traces', fake_traces)

    response = TestClient(build_app()).get(
        '/insights/run-1/traces?row=intent&row_value=a&column=sentiment&column_value=positive'
    )

    assert response.status_code == 200
    assert seen['row'] == 'intent'
    assert seen['row_value'] == 'a'
    assert seen['column'] == 'sentiment'
    assert seen['column_value'] == 'positive'


def test_labels_without_any_labels_show_empty_state(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    no_labels = minimal_run.model_copy(
        update={
            'labels': {},
            'config': minimal_run.config.model_copy(update={'labels': []}),
            'traces': [trace.model_copy(update={'labels': {}}) for trace in minimal_run.traces],
        }
    )
    _write_run(tmp_path, no_labels)

    client = TestClient(build_app())
    response = client.get('/insights/run-1/tab/labels', follow_redirects=False)
    run_page = client.get('/insights/run-1')
    data = client.get('/insights/run-1/review-data.json').json()

    assert response.status_code == 302
    assert response.headers['location'] == '/insights/run-1#dim=intent&view=themes'
    assert data['labels'] == []
    assert 'insights-review-root' in run_page.text


def test_traces_show_active_filter_chips_and_clear_filter_navigation(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, minimal_run)

    response = TestClient(build_app()).get(
        '/insights/run-1/tab/traces?dimension=intent&cluster=base-1&label=sentiment&value=positive',
        follow_redirects=False,
    )

    assert response.status_code == 302
    assert response.headers['location'] == (
        '/insights/run-1#dim=intent&view=themes&f=c%3Abase-1%7Cl%3Asentiment%3Apositive'
    )


def test_tab_route_redirects_navigation_and_keeps_fragment_for_htmx(tmp_path, minimal_run, monkeypatch):
    from evaluatorq.dashboard import insights_routes

    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, minimal_run)
    original_entries = insights_routes._entries
    entries_calls = 0

    def counted_entries(directory):
        nonlocal entries_calls
        entries_calls += 1
        return original_entries(directory)

    monkeypatch.setattr(insights_routes, '_entries', counted_entries)
    client = TestClient(build_app())

    page_response = client.get('/insights/run-1/tab/labels', follow_redirects=False)
    assert entries_calls == 1
    fragment_response = client.get('/insights/run-1/tab/labels', headers={'HX-Request': 'true'})
    assert entries_calls == 2

    assert page_response.status_code == 302
    assert page_response.headers['location'] == '/insights/run-1#dim=intent&view=themes'
    assert fragment_response.status_code == 200
    assert not fragment_response.text.startswith('<!DOCTYPE html>')
    assert 'insights-label-grid' in fragment_response.text


@pytest.mark.parametrize('tab', TABS)
def test_htmx_tab_fragment_moves_the_active_indicator(tmp_path, minimal_run, monkeypatch, tab):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, minimal_run)
    client = TestClient(build_app())

    fragment = client.get(f'/insights/run-1/tab/{tab}', headers={'HX-Request': 'true'}).text

    assert '<nav id="insights-tabs" class="insights-tabs" aria-label="Insights views" hx-swap-oob="true">' in fragment
    assert fragment.count('insights-tab active') == 1
    assert f'class="insights-tab active" href="/insights/run-1/tab/{tab}"' in fragment
    assert fragment.count('hx-sync="closest nav:replace"') == len(TABS)


def test_repeated_pages_use_the_validated_model_cache(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, minimal_run)
    original = InsightsRun.model_validate
    validations = 0

    def counted(_cls: type[InsightsRun], data: object, **kwargs: Any) -> InsightsRun:
        nonlocal validations
        validations += 1
        return original(data, **kwargs)

    monkeypatch.setattr(InsightsRun, 'model_validate', classmethod(counted))
    client = TestClient(build_app())

    assert client.get('/insights').status_code == 200
    assert client.get('/insights/run-1').status_code == 200
    assert validations == 1


def test_truncated_run_stays_visible_and_insights_page_renders(tmp_path, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    directory = tmp_path / 'insights-runs'
    directory.mkdir(parents=True)
    (directory / 'insights_broken.json').write_text('{"schema_version":', encoding='utf-8')
    unknown = {
        'schema_version': 2,
        'run_id': 'unknown-version',
        'run_name': 'unknown version',
    }
    (directory / 'insights_unknown.json').write_text(json.dumps(unknown), encoding='utf-8')

    response = TestClient(build_app()).get('/insights')

    assert response.status_code == 200
    assert 'insights_broken' in response.text
    assert 'insights_unknown' in response.text
    assert 'unreadable' in response.text


def test_run_overview_keeps_newest_first_order(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    older = _write_run(tmp_path, _analysed(minimal_run), 'insights_older.json')
    newer_run = minimal_run.model_copy(update={'run_id': 'run-2', 'run_name': 'newer run'})
    newer = _write_run(tmp_path, _analysed(newer_run), 'insights_newer.json')
    os.utime(older, ns=(1_000_000_000, 1_000_000_000))
    os.utime(newer, ns=(2_000_000_000, 2_000_000_000))

    response = TestClient(build_app()).get('/insights')

    assert response.status_code == 200
    assert response.text.index('newer run') < response.text.index('minimal run')


def test_run_overview_pages_with_the_shared_pager(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    for i in range(16):
        run = minimal_run.model_copy(update={'run_id': f'run-{i}', 'run_name': f'run number {i}'})
        _write_run(tmp_path, _analysed(run), f'insights_{i}.json')
    client = TestClient(build_app())

    first = client.get('/insights').text
    assert 'All 16 runs' in first
    assert first.count('class="runs-grid-row"') == 15
    assert 'href="/insights?all=0&page=2&per_page=15"' in first
    assert 'Traces analysed' in first and 'Top clusters' in first
    assert client.get('/insights?page=2').text.count('class="runs-grid-row"') == 1



def test_run_overview_hides_small_runs_until_show_all_and_remembers_the_choice(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, minimal_run, 'insights_small.json')  # two traces: under the default threshold
    big = minimal_run.model_copy(update={'run_id': 'run-big', 'run_name': 'big run', 'counts': {'n_traces': 40}})
    _write_run(tmp_path, big, 'insights_big.json')
    client = TestClient(build_app())

    hidden = client.get('/insights').text
    assert 'big run' in hidden and 'minimal run' not in hidden
    assert '1 of 2 runs' in hidden and 'href="/insights?all=1"' in hidden

    shown = client.get('/insights?all=1&per_page=25')
    assert 'minimal run' in shown.text
    # The choice sticks: a bare visit (the sidebar link) shows all runs, 25 a page, until it is switched back.
    remembered = client.get('/insights').text
    assert 'minimal run' in remembered
    assert unquote(client.cookies.get('eq_run_list') or '') == 'per_page=25&all=1'
    assert 'minimal run' not in client.get('/insights?all=0').text
    assert 'minimal run' not in client.get('/insights').text


def _manifest(tmp_path, run_id: str, name: str):
    return start_manifest(
        run_id=run_id,
        surface='insights',
        run_name=name,
        runs_dir=tmp_path / 'insights-runs',
        planned_stages=['population', 'summary', 'write'],
        stage_labels={'population': 'Load traces', 'summary': 'Summarize traces', 'write': 'Save run'},
    )


def test_run_overview_hides_only_completed_runs_under_the_minimum(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, minimal_run.model_copy(update={'run_id': 'a', 'run_name': 'small done'}), 'insights_a.json')
    failed = minimal_run.model_copy(update={'run_id': 'b', 'run_name': 'small failed', 'status': 'error'})
    _write_run(tmp_path, failed, 'insights_b.json')
    _write_run(tmp_path, _analysed(minimal_run.model_copy(update={'run_id': 'c', 'run_name': 'big done'})), 'insights_c.json')
    _manifest(tmp_path, 'd', 'still running').start_stage('population')
    _manifest(tmp_path, 'e', 'was cancelled').cancel()

    text = TestClient(build_app()).get('/insights').text

    assert 'small done' not in text
    for name in ('small failed', 'big done', 'still running', 'was cancelled'):
        assert name in text
    assert '4 of 5 runs' in text and '1 under 10 traces hidden' in text
    assert '<span class="rg-sub">Cancelled</span>' in text


def test_run_overview_poll_url_always_carries_the_filter_flag(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _manifest(tmp_path, 'live', 'live run').start_stage('population')
    client = TestClient(build_app())
    poll = {'HX-Request': 'true', 'HX-Target': 'insights-live'}

    assert 'hx-get="/insights?page=1&amp;per_page=15&amp;all=0"' in client.get('/insights', headers=poll).text
    assert 'all=1' in client.get('/insights?all=1', headers=poll).text
    # A cookie another tab set does not leak into a request that names the flag.
    client.get('/insights?all=1')
    assert unquote(client.cookies.get('eq_run_list') or '') == 'all=1'
    assert 'hx-get="/insights?page=1&amp;per_page=15&amp;all=0"' in client.get('/insights?all=0', headers=poll).text


def test_run_overview_says_so_when_every_run_is_hidden(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, minimal_run)

    text = TestClient(build_app()).get('/insights').text

    assert 'class="runs-grid-row"' not in text
    assert 'Every run has fewer than 10 traces and is hidden.' in text
    assert '<a href="/insights?all=1">Show all</a>' in text


def test_run_overview_has_no_filter_toggle_when_nothing_is_under_the_minimum(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, _analysed(minimal_run))
    client = TestClient(build_app())

    assert 'run-filter' not in client.get('/insights').text
    assert 'run-filter' not in client.get('/insights?all=1').text


def test_run_list_cookie_ignores_values_the_lists_do_not_accept(tmp_path, minimal_run, monkeypatch):
    from evaluatorq.dashboard.view import run_list_params

    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, _analysed(minimal_run))
    client = TestClient(build_app())

    assert client.get('/insights?per_page=abc&all=yes').status_code == 200
    assert 'eq_run_list' not in client.cookies
    client.get('/insights?per_page=25&all=yes')
    assert unquote(client.cookies.get('eq_run_list') or '') == 'per_page=25'
    # A junk cookie already in the browser is not read back either.
    assert run_list_params({}, cookies={'eq_run_list': 'per_page=999&all=2'}) == {}
    # A bad query value does not override a good remembered one.
    good = {'eq_run_list': 'per_page=25&all=1'}
    assert run_list_params({'per_page': 'abc', 'all': 'yes'}, cookies=good) == {'per_page': '25', 'all': '1'}
    assert run_list_params({'per_page': '8', 'page': '2'}, cookies=good) == {'per_page': '8', 'all': '1', 'page': '2'}


def test_insights_row_orders_dimension_pills_and_shows_a_dash_for_none():
    from evaluatorq.dashboard.insights_views import InsightsRunRow
    from evaluatorq.dashboard.view import _insights_row

    row = InsightsRunRow(
        rid='r', name='r', when=None, stage='', status='completed', stages=(),
        dimensions=('sentiment', 'custom', 'intent', 'failure'), top_clusters=1, subclusters=2, traces=20, cost=None, error=False,
    )
    html = _insights_row(row)
    order = [html.index(f'dim-{key}"') for key in ('intent', 'failure', 'sentiment', 'custom')]
    assert order == sorted(order)

    empty = _insights_row(InsightsRunRow(**{**row.__dict__, 'dimensions': ()}))
    assert '<span class="rg-broke-n is-none">—</span>' in empty
    assert 'None' not in empty


def test_stage_track_reads_left_to_right_for_a_setup_failure(tmp_path):
    from evaluatorq.dashboard.insights_views import _stage_rows

    writer = _manifest(tmp_path, 'early', 'early failure')
    writer.start_stage('setup')
    writer.fail('no credentials', stage='setup')

    rows = _stage_rows(writer.manifest)

    assert [(name, status) for name, _, status in rows] == [
        ('setup', 'error'),
        ('population', 'skipped'),
        ('summary', 'skipped'),
        ('write', 'skipped'),
    ]


def _halted_manifest(tmp_path):
    writer = _manifest(tmp_path, 'halted', 'halted run')
    writer.start_stage('population')
    writer.fail('no traces', stage='population')
    now = datetime.now(timezone.utc)
    # `write` still runs after a failure and records itself as completed.
    writer.manifest.stages.append(StageRecord(name='write', status=ManifestStatus.COMPLETED, started_at=now, ended_at=now))
    return writer


def test_stage_rows_report_the_recorded_statuses_for_the_progress_page(tmp_path):
    from evaluatorq.dashboard.insights_views import _stage_rows

    rows = _stage_rows(_halted_manifest(tmp_path).manifest)

    assert [(name, status) for name, _, status in rows] == [
        ('population', 'error'),
        ('summary', 'skipped'),
        ('write', 'completed'),
    ]


def test_run_list_shows_write_after_a_failure_as_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _halted_manifest(tmp_path)

    text = TestClient(build_app()).get('/insights').text

    assert 'Save run: skipped' in text and 'Save run: completed' not in text
    assert 'Load traces: error' in text


def _dimension_manifest(tmp_path, failing: str):
    writer = start_manifest(
        run_id='run-1',
        surface='insights',
        run_name='minimal run',
        runs_dir=tmp_path / 'insights-runs',
        planned_stages=['population', 'dimension:intent', 'dimension:failure', 'dimension:sentiment', 'write'],
        stage_labels={'population': 'Load traces', 'write': 'Save run'},
    )
    for name in ('population', 'dimension:intent', 'dimension:failure', 'dimension:sentiment'):
        writer.start_stage(name)
        if name == f'dimension:{failing}':
            writer.fail('boom', stage=name)
        else:
            writer.end_stage(name)
    return writer


def test_run_list_keeps_finished_dimensions_green_when_one_dimension_failed(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    run = minimal_run.model_copy(update={'status': 'error'})
    _write_run(tmp_path, run)
    _dimension_manifest(tmp_path, 'failure')

    text = TestClient(build_app()).get('/insights').text

    assert 'Cluster Failure: error' in text
    assert 'Cluster Intent: completed' in text
    # Only intent was saved with the run: it stays done, the dimension that finished unsaved reads skipped.
    assert 'Cluster Sentiment: skipped' in text
    assert 'Save run: skipped' in text


def test_progress_page_shows_the_real_stage_statuses_after_a_failure(tmp_path):
    html = progress(_halted_manifest(tmp_path).manifest)

    assert 'Save run: completed' in html


def test_failed_run_row_shows_requested_dimension_pills_and_dashes(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    failed = minimal_run.model_copy(update={'status': 'error', 'dimensions': {}, 'counts': {'n_traces': 0}, 'traces': []})
    _write_run(tmp_path, failed)

    text = TestClient(build_app()).get('/insights').text

    for key in minimal_run.config.dimensions:
        assert f'dim-{key}"' in text
    assert '<span class="rg-num" title="Top-level clusters across every dimension">—</span>' in text
    assert '<span class="rg-num rg-cases">—</span>' in text


def test_failed_run_row_shows_every_requested_dimension_when_some_were_saved(tmp_path, minimal_run, monkeypatch):
    """A run that failed after saving one dimension still shows a pill for each dimension it asked for."""
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    config = minimal_run.config.model_copy(update={'dimensions': ['intent', 'failure', 'sentiment']})
    _write_run(tmp_path, minimal_run.model_copy(update={'status': 'error', 'config': config}))

    text = TestClient(build_app()).get('/insights?all=1').text

    for key in ('intent', 'failure', 'sentiment'):
        assert f'dim-{key}"' in text


def test_kpis_count_every_run_while_only_the_list_is_filtered(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    _write_run(tmp_path, minimal_run, 'insights_small.json')  # two traces, hidden by default
    big = minimal_run.model_copy(update={'run_id': 'run-big', 'run_name': 'big run', 'counts': {'n_traces': 40}})
    _write_run(tmp_path, big, 'insights_big.json')
    client = TestClient(build_app())

    hidden = client.get('/insights?all=0').text
    shown = client.get('/insights?all=1').text

    def kpi(text: str, label: str) -> str:
        return re.search(rf'<div class="kpi-value">([^<]*)</div><div class="kpi-label">{label}</div>', text).group(1)

    assert '1 of 2 runs' in hidden
    for label in ('Runs', 'Traces analysed', 'Top clusters'):
        assert kpi(hidden, label) == kpi(shown, label)
    assert kpi(hidden, 'Traces analysed') == '42'
    assert 'Total 2 runs' not in hidden and 'Total 1 run' not in hidden


def test_run_list_page_size_cookie_is_shared_across_surfaces(tmp_path, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    client = TestClient(build_app())

    assert client.get('/?surface=redteam&per_page=25').status_code == 200
    assert unquote(client.cookies.get('eq_run_list') or '') == 'per_page=25'
    from evaluatorq.dashboard import app as app_module

    seen = []
    real = app_module.run_paging
    monkeypatch.setattr(app_module, 'run_paging', lambda params: seen.append(dict(params)) or real(params))
    client.get('/?surface=sim')
    assert seen[-1].get('per_page') == '25'


def test_run_lists_default_to_15_a_page_and_read_the_remembered_size():
    from evaluatorq.dashboard.view import run_list_params, run_paging

    assert run_paging({}) == (1, 15)
    assert run_paging(run_list_params({}, cookies={'eq_run_list': 'per_page=25'})) == (1, 25)
    assert run_paging(run_list_params({'per_page': '8'}, cookies={'eq_run_list': 'per_page=25'})) == (1, 8)


def test_run_overview_flags_spend_from_runs_saved_before_priced_calls(tmp_path, minimal_run, monkeypatch):
    # A known cost with priced_calls 0 is a pre-priced_calls run: its coverage is unknown, not complete.
    from evaluatorq.contracts import Usage

    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    legacy = Usage(input_tokens=10, output_tokens=5, total_cost=0.5, calls=3, priced_calls=0)
    _write_run(tmp_path, _analysed(minimal_run.model_copy(update={'cost_by_stage': {'summary': legacy}})))

    html = TestClient(build_app()).get('/insights').text

    assert '$0.50' in html
    assert '3 calls of unknown coverage' in html

def test_completed_run_shows_escaped_run_warnings(tmp_path, minimal_run, monkeypatch):
    monkeypatch.setenv('EVALUATORQ_DIR', str(tmp_path))
    warning = 'Small sentiment group: <script>alert(1)</script>'
    _write_run(tmp_path, minimal_run.model_copy(update={'warnings': [warning]}))

    response = TestClient(build_app()).get('/insights/run-1')

    assert response.status_code == 200
    assert response.status_code == 200
    assert 'insights-review-root' in response.text
    assert TestClient(build_app()).get('/insights/run-1/review-data.json').json()['run']['warnings'] == [warning]


def test_review_page_shows_auth_warning_host(minimal_run: InsightsRun) -> None:
    from evaluatorq.dashboard.insights_review_views import review_page

    html = review_page(minimal_run, None)

    assert 'id="eq-auth-toast"' in html
    assert "fetch('/auth/status'" in html
    assert '<header class="app-topbar">' not in html
    assert 'class="eq-dashboard eq-insights-review"' in html
