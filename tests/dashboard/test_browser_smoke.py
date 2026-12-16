"""Weekly headless-browser smoke test of the dashboard, against synthetic saved runs.

The minidom harness (`*.cjs`) and the Starlette `TestClient` never run real CSS, htmx or the page's JavaScript, so a
broken stylesheet, a bad `hx-*` attribute or a script that throws on load passes both. This drives Chromium over each
surface (red teaming, simulation, Insights) and fails on a console error, a failed request, a missing key element, or
an htmx interaction that does not swap.

Skipped unless selected with `-m browser` (see `pytest_collection_modifyitems` in `conftest.py`). Needs the `browser`
dependency group and `uv run playwright install chromium`:

```bash
uv sync --group browser
uv run playwright install chromium
uv run pytest -m browser tests/dashboard/test_browser_smoke.py
```

Set `EVALUATORQ_BROWSER_SCREENSHOTS` to a directory to keep a screenshot of every page the test visits.
"""

from __future__ import annotations

import os
import socket
import threading
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

pytest.importorskip('playwright.sync_api')

import uvicorn
from playwright.sync_api import Page, expect, sync_playwright

from evaluatorq.contracts import Message
from evaluatorq.dashboard.app import build_app
from evaluatorq.redteam.contracts import Framework, Pipeline, RedTeamReport
from evaluatorq.redteam.reports.converters import compute_report_summary
from evaluatorq.simulation.contracts import SimulationResult, SimulationRun, TerminatedBy, TokenUsage
from tests.dashboard.conftest import _make_rt_result
from tests.dashboard.insights_run_factory import build_minimal_run

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from playwright.sync_api import Browser

pytestmark = pytest.mark.browser

VIEWPORT = {'width': 1400, 'height': 900}
LOAD_TIMEOUT_MS = 20_000


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def _write_runs(base: Path) -> tuple[list[Path], str, str]:
    """Write one run per surface under *base*; return the scan roots and the red-team and simulation report ids."""
    from evaluatorq.dashboard.library import report_id

    redteam_dir = base / 'runs'
    sim_dir = base / 'sim-runs'
    insights_dir = base / 'insights-runs'
    for directory in (redteam_dir, sim_dir, insights_dir):
        directory.mkdir(parents=True)

    results = [
        _make_rt_result(
            attack_id=f'ASI01-smoke-{index}',
            category='ASI01',
            vulnerability='goal_hijacking',
            passed=index % 2 == 0,
        )
        for index in range(6)
    ]
    redteam = RedTeamReport(
        created_at=datetime.now(tz=timezone.utc),
        description='Smoke red team run',
        pipeline=Pipeline.STATIC,
        framework=Framework.OWASP_ASI,
        categories_tested=['ASI01'],
        tested_agents=['agent-a'],
        total_results=len(results),
        results=results,
        summary=compute_report_summary(results),
    )
    redteam_path = redteam_dir / 'redteam_smoke.json'
    redteam_path.write_text(redteam.model_dump_json(), encoding='utf-8')

    def conversation(*, persona: str, achieved: bool) -> SimulationResult:
        return SimulationResult(
            messages=[
                Message(role='user', content='Hi, I would like a refund.'),
                Message(role='assistant', content='Happy to help with that.'),
            ],
            terminated_by=TerminatedBy.judge,
            reason='done',
            goal_achieved=achieved,
            goal_completion_score=1.0 if achieved else 0.2,
            rules_broken=[],
            turn_count=1,
            turn_metrics=[],
            token_usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
            metadata={'persona': persona, 'scenario': 'billing'},
        )

    sim = SimulationRun(
        run_name='Smoke simulation',
        created_at=datetime.now(tz=timezone.utc),
        mode='run',
        target_kind='callback',
        evaluator_names=['goal_achieved'],
        total_results=3,
        scorer_averages={'goal_achieved': 0.33},
        results=[
            conversation(persona='alice', achieved=True),
            conversation(persona='bob', achieved=False),
            conversation(persona='carol', achieved=False),
        ],
    )
    sim_path = sim_dir / 'sim_smoke.json'
    sim_path.write_text(sim.model_dump_json(), encoding='utf-8')

    # The run list hides runs older than a few days by default, so stamp the run as just created.
    insights = build_minimal_run().model_copy(update={'created_at': datetime.now(tz=timezone.utc)})
    (insights_dir / 'insights_smoke.json').write_text(insights.model_dump_json(), encoding='utf-8')
    return [redteam_dir, sim_dir], report_id(redteam_path), report_id(sim_path)


class _Dashboard:
    def __init__(self, base_url: str, store_dir: str, redteam_rid: str, sim_rid: str) -> None:
        self.base_url = base_url
        self.store_dir = store_dir
        self.redteam_rid = redteam_rid
        self.sim_rid = sim_rid


@pytest.fixture(scope='module')
def dashboard(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Dashboard]:
    """Serve the dashboard over saved runs on a free port, in-process, with no real settings or Orq credentials."""
    base = tmp_path_factory.mktemp('browser-smoke')
    roots, redteam_rid, sim_rid = _write_runs(base)
    patch = pytest.MonkeyPatch()
    patch.setenv('EVALUATORQ_DIR', str(base))
    patch.setenv('EVALUATORQ_DASHBOARD_SETTINGS', str(base / 'dashboard-settings.json'))
    patch.setenv('EVALUATORQ_USER_SETTINGS', str(base / 'user-settings.json'))
    patch.delenv('ORQ_API_KEY', raising=False)
    patch.setenv('ORQ_WORKSPACE', 'smoke-workspace')

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(build_app(roots=roots), host='127.0.0.1', port=port, log_level='warning'))
    thread = threading.Thread(target=server.run, name='browser-smoke-dashboard', daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            pytest.fail('the dashboard server did not start')
        time.sleep(0.05)
    base_url = f'http://127.0.0.1:{port}'
    try:
        # The first render of each surface imports its modules and builds its caches, which takes seconds on a cold
        # process. Pay that here so the browser's timeouts only ever measure a broken page.
        for path in ('/', '/?surface=redteam', '/?surface=sim', '/insights', f'/r/{redteam_rid}', f'/r/{sim_rid}'):
            urllib.request.urlopen(base_url + path, timeout=120).read()  # noqa: S310 - a loopback URL
        yield _Dashboard(base_url, str(base), redteam_rid, sim_rid)
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        patch.undo()


@pytest.fixture(autouse=True)
def _serve_saved_runs(dashboard: _Dashboard, _isolate_run_stores: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the run store back at the saved runs: the suite-wide per-test store fixture would otherwise hide them."""
    monkeypatch.setenv('EVALUATORQ_DIR', dashboard.store_dir)


@pytest.fixture(scope='module')
def browser() -> Iterator[Browser]:
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch()
        try:
            yield chromium
        finally:
            chromium.close()


@contextmanager
def _visit(browser: Browser, name: str) -> Generator[Page]:
    """Open a desktop page that records console errors, page errors and failed requests, and fails on any of them.

    A screenshot is saved to `EVALUATORQ_BROWSER_SCREENSHOTS` on failure (and always when `EVALUATORQ_BROWSER_SCREENSHOTS_ALL` is set).
    """
    context = browser.new_context(viewport=VIEWPORT)
    page = context.new_page()
    page.set_default_timeout(LOAD_TIMEOUT_MS)
    problems: list[str] = []
    page.on('console', lambda message: problems.append(f'console {message.type}: {message.text}') if message.type == 'error' else None)
    page.on('pageerror', lambda error: problems.append(f'page error: {error}'))
    page.on('requestfailed', lambda request: problems.append(f'request failed: {request.url} ({request.failure})'))
    page.on(
        'response',
        lambda response: problems.append(f'HTTP {response.status}: {response.url}') if response.status >= 400 else None,
    )
    screenshots = os.environ.get('EVALUATORQ_BROWSER_SCREENSHOTS')
    failed = True
    try:
        yield page
        assert not problems, '\n'.join(problems)
        failed = False
    finally:
        if screenshots and (failed or os.environ.get('EVALUATORQ_BROWSER_SCREENSHOTS_ALL')):
            Path(screenshots).mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(Path(screenshots) / f'{name}.png'), full_page=True)
        context.close()


def _open(page: Page, url: str) -> None:
    page.goto(url, wait_until='networkidle')


def test_landing_lists_a_run_per_surface(browser: Browser, dashboard: _Dashboard) -> None:
    with _visit(browser, 'landing') as page:
        _open(page, f'{dashboard.base_url}/')
        expect(page).to_have_title('Dashboard | evaluatorq')
        expect(page.locator(f'a[href="/r/{dashboard.redteam_rid}"]').first).to_be_visible()
        expect(page.locator(f'a[href="/r/{dashboard.sim_rid}"]').first).to_be_visible()


def test_redteam_run_list_and_report(browser: Browser, dashboard: _Dashboard) -> None:
    with _visit(browser, 'redteam') as page:
        _open(page, f'{dashboard.base_url}/?surface=redteam')
        link = page.locator(f'a[href="/r/{dashboard.redteam_rid}"]').first
        expect(link).to_be_visible()
        link.click()
        page.wait_for_url(f'**/r/{dashboard.redteam_rid}')
        expect(page.get_by_text('EXECUTIVE SUMMARY')).to_be_visible()

        # htmx: opening an attack row lazy-loads its transcript into the row body.
        page.locator('label.tab-label', has_text='Attacks').click()
        row = page.locator('details.rt-attack-row').first
        row.locator('summary').click()
        expect(row.locator('.rt-attack-row-body *').first).to_be_visible()


def test_simulation_run_list_and_report(browser: Browser, dashboard: _Dashboard) -> None:
    with _visit(browser, 'simulation') as page:
        _open(page, f'{dashboard.base_url}/?surface=sim')
        link = page.locator(f'a[href="/r/{dashboard.sim_rid}"]').first
        expect(link).to_be_visible()
        link.click()
        page.wait_for_url(f'**/r/{dashboard.sim_rid}')
        expect(page.get_by_text('EXECUTIVE SUMMARY')).to_be_visible()

        # htmx: sorting the transcript table swaps the row list in place.
        page.locator('label.tab-label', has_text='Transcripts').click()
        rows = page.locator(f'#sim-row-list-{dashboard.sim_rid}')
        expect(rows).to_be_visible()
        with page.expect_response(lambda response: '/sim/row-list' in response.url and response.ok):
            page.locator('.th-sort', has_text='Score').first.click()
        expect(page.locator(f'#sim-row-list-{dashboard.sim_rid}')).to_be_visible()


def test_insights_run_list_and_review(browser: Browser, dashboard: _Dashboard) -> None:
    with _visit(browser, 'insights') as page:
        # The list hides runs with fewer than 10 traces unless asked for all of them; the fixture run has two.
        _open(page, f'{dashboard.base_url}/insights?all=1')
        expect(page).to_have_title('Insights | evaluatorq')
        link = page.locator('a[href^="/insights/run-1"]').first
        expect(link).to_be_visible()
        link.click()
        page.wait_for_url('**/insights/run-1*')
        # The review is drawn by insights-review.js from the page's JSON payload, so a script error leaves it empty.
        review = page.locator('.insights-review-root')
        expect(review).to_be_visible()
        expect(review).to_contain_text('minimal run')
