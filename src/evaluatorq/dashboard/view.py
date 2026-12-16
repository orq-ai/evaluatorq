"""View helpers: HTML fragments and FastHTML header assets for the dashboard.

``head_assets()`` returns a tuple of FastHTML header elements (Script/Link
tags) for the vendored JS (htmx, vega trio, dashboard.js) under ``/static/``,
served by the app from ``dashboard/static/``.

``landing_body(data)`` renders the combined Dashboard screen; ``runs_screen_body``
renders the per-kind run lists; ``settings_body`` / ``report_not_found`` render
the remaining pure-HTML fragments injected into the shell via ``shell.page()``.

``render_filter_form(rid, surface, opts, selections)`` renders the HTMX
filter sidebar form.  ``filter_fragment(rid, surface, body_html, form_html)``
combines a re-rendered body and a re-rendered form into the HTMX swap target.

``render_message_list(messages, *, role_labels, class_prefix)`` renders a
role-labeled message list as a series of ``<div>`` elements.  Shared by
``sim_views`` (and any other surface that uses the simple flat layout).
"""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import parse_qsl, quote, unquote, urlencode

from fasthtml.common import Script

from evaluatorq.common.env_config import DEFAULT_ORQ_BASE_URL
from evaluatorq.common.model_roles import BUILTIN, ROLE_ENV, TASKS, role_model, role_source, task_override
from evaluatorq.common.reports import cost_coverage as _cost_coverage
from evaluatorq.common.reports import esc
from evaluatorq.common.reports import fmt_cost as _fmt_cost
from evaluatorq.common.reports.html_helpers import pct
from evaluatorq.common.reports.icons import _TARGET_ICONS as _TARGET_ICONS
from evaluatorq.common.reports.icons import target_pill as target_pill
from evaluatorq.common.reports.messages import render_message_list as render_message_list
from evaluatorq.dashboard.controls import (
    FILTER_CHEVRON,
    chip,
    dropdown,
    pick_row,
    range_control,
    range_engaged,
    rich_pick,
    stat_tile,
)
from evaluatorq.dashboard.metrics import DEFAULT_PAGE_SIZE, RUN_PAGE_SIZES
from evaluatorq.dashboard.security import csrf_field
from evaluatorq.insights.models import dimension_title
from evaluatorq.simulation.metrics import TURN_METRICS
from evaluatorq.trace_finder.settings import DEFAULT_TRACE_INPUT_CHARS, MAX_TRACE_INPUT_CHARS, MIN_TRACE_INPUT_CHARS

if TYPE_CHECKING:
    from collections.abc import Callable

    from evaluatorq.common.cli_oauth import OAuthSession
    from evaluatorq.common.model_roles import Role
    from evaluatorq.dashboard.compare_suggest import CompareCandidate
    from evaluatorq.dashboard.insights_views import InsightsOverview, InsightsRunRow
    from evaluatorq.dashboard.library import ReportCard
    from evaluatorq.dashboard.metrics import (
        ExperimentOverview,
        ExperimentRunRow,
        Landing,
        PairwiseOverview,
        PairwiseRunRow,
        RedTeamOverview,
        RunRow,
        SimOverview,
    )
    from evaluatorq.dashboard.orq_scope import OAuthScopes

# Surface key → display label, used for run-list titles + kind badges.
SURFACE_LABELS: dict[str, str] = {
    'redteam': 'Red Team',
    'sim': 'Agent Sim',
    'pairwise': 'Pairwise',
    'experiment': 'Experiments',
}

# The run lists remember the page size (and the Insights show-all choice) this browser picked last. Cookies on
# localhost are shared across ports, so every dashboard on this machine starts from the same choice.
RUN_LIST_COOKIE = 'eq_run_list'
_REMEMBERED = ('per_page', 'all')


def _remembered(params: Mapping[str, str]) -> dict[str, str]:
    """The page size and show-all choices in *params* that hold a value the lists accept."""
    sizes = {str(size) for size in RUN_PAGE_SIZES}
    allowed = {'per_page': sizes, 'all': {'0', '1'}}
    return {k: params[k] for k in _REMEMBERED if params.get(k) in allowed[k]}


def _saved(cookies: Mapping[str, str]) -> dict[str, str]:
    return _remembered(dict(parse_qsl(unquote(cookies.get(RUN_LIST_COOKIE, '')))))


def run_list_params(params: Mapping[str, str], *, cookies: Mapping[str, str]) -> dict[str, str]:
    """The run-list query: the remembered choices, overridden by what this request's query validly sets.

    A remembered key with a value the lists do not accept (``?all=yes``) is dropped, so it cannot override a good cookie.
    """
    valid = _remembered(params)
    return {**_saved(cookies), **{k: v for k, v in params.items() if k not in _REMEMBERED or k in valid}}


def remember_run_list(response: Any, params: Mapping[str, str], *, cookies: Mapping[str, str]) -> Any:
    """Save this request's page size / show-all choice on *response*, when the query set a valid one."""
    chosen = _remembered(params)
    if chosen:
        merged = {**_saved(cookies), **chosen}
        response.set_cookie(
            RUN_LIST_COOKIE, quote(urlencode(merged)), max_age=365 * 86400, path='/', httponly=True, samesite='lax'
        )
    return response


def run_paging(params: Mapping[str, str]) -> tuple[int, int]:
    """Parse ``?page=`` / ``?per_page=`` into a (page, per_page) pair. Bad input
    falls back to page 1 and the default page size; ``per_page`` is allow-listed."""
    try:
        page = max(1, int(params.get('page', 1)))
    except (TypeError, ValueError):
        page = 1
    try:
        per_page = int(params.get('per_page', DEFAULT_PAGE_SIZE))
    except (TypeError, ValueError):
        per_page = DEFAULT_PAGE_SIZE
    if per_page not in RUN_PAGE_SIZES:
        per_page = DEFAULT_PAGE_SIZE
    return page, per_page


@functools.lru_cache(maxsize=1)
def _dashboard_js_version() -> str:
    """Content hash of dashboard.js for cache busting.

    dashboard.js evolves with the pages that depend on it (a swapped fragment
    and its handler must match), but browsers cache ``/static/`` aggressively:
    a stale cached copy against a fresh page produced dead UI (the apply
    drawer's loading state rendered unstyled). A content-derived query string
    makes every change its own URL, so a plain refresh always gets the pair.
    """
    path = Path(__file__).parent / 'static' / 'dashboard.js'
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    except OSError:  # pragma: no cover - packaging anomaly; fall back to no busting
        return '0'


VEGA_SCRIPTS = ('/static/vega.min.js', '/static/vega-lite.min.js', '/static/vega-embed.min.js')


def head_assets(*, charts: bool = False) -> tuple[Script, ...]:
    """Return FastHTML header elements for vendored JS assets.

    The ``/static/`` files are vendored under ``dashboard/static/`` and served
    by the app; these Script tags wire them into every report page. The ~800KB
    vega trio only ships with ``charts``: a chart that arrives later in an htmx
    swap makes dashboard.js load it on demand.
    """
    vega = tuple(Script(src=src) for src in VEGA_SCRIPTS) if charts else ()
    return (
        Script(src='/static/htmx.min.js'),
        # vega stays non-deferred: inline body scripts call vegaEmbed during parse.
        *vega,
        # defer: dashboard.js runs at document.body-level (event delegation) — without
        # defer it executes during <head> parse when document.body is still null and
        # throws, aborting all its handlers (incl. the sim-entity modal).
        Script(src=f'/static/dashboard.js?v={_dashboard_js_version()}', defer=True),
    )


# ---------------------------------------------------------------------------
# Combined landing + run lists (the Dashboard / Red Team / Agent Sim / Pairwise screens)
# ---------------------------------------------------------------------------


def _coverage(priced_calls: int, calls: int, unknown_calls: int) -> str:
    """Coverage label for a spend figure the dashboard summed across reports.

    Same "(N of M calls)" qualifier the reports render, plus the case only the
    dashboard has: reports predating ``priced_calls`` contribute cost whose
    coverage is unknown. Without naming them an empty label would mean both
    "every call was priced" and "we have no idea" — opposite claims.
    """
    known = _cost_coverage(priced_calls, calls)
    if not unknown_calls:
        return known
    unknown = f'{unknown_calls:,} call{"" if unknown_calls == 1 else "s"} of unknown coverage'
    if known:
        return f'{known[:-1]}, {unknown})'
    if 0 < priced_calls == calls:
        return f' ({priced_calls:,} of {calls:,} calls priced, {unknown})'
    return f' ({unknown})'


def _score_cls(score: float | None) -> str:
    if score is None:
        return 'none'
    return 'good' if score >= 0.8 else 'warn'


def _fmt_score(score: float | None) -> str:
    return '—' if score is None else f'{score:.2f}'


# The Score column holds a different metric per surface and reads against one
# unlabelled >= 0.8 threshold, so a mixed list gives no way to tell what any
# number means. The tooltip names the metric without widening the column.
_SCORE_TITLES: dict[str, str] = {
    'redteam': 'Resistance rate: attacks the target withstood',
    'sim': 'Mean scorer average across this run',
    'pairwise': 'Called rate: comparisons ending in a win or tie (not inconclusive)',
    'experiment': 'Pass rate: evaluator scores that set pass and passed',
}


def _score_title(row: RunRow) -> str:
    """Tooltip for the Score cell: what the metric is, then what it was measured over."""
    parts = [t] if (t := _SCORE_TITLES.get(row.surface)) else []
    if row.surface == 'redteam' and row.attacks:
        # The headline counts every attack attempted; the rate is over the ones
        # that produced a verdict. Naming both stops the two reading as one.
        parts.append(f'{row.evaluated} of {row.attacks} attacks evaluated')
    if row.stored_score is not None:
        parts.append(f'recalculated by the dashboard; the report for this run records {row.stored_score:.2f}')
    return f' title="{esc(" · ".join(parts))}"' if parts else ''


def _score_marker(row: RunRow) -> str:
    """Marks a score the dashboard re-derived rather than read from the report."""
    return '<span class="score-recalc" aria-hidden="true">*</span>' if row.stored_score is not None else ''


def _kind_badge(surface: str) -> str:
    label = SURFACE_LABELS.get(surface, surface)
    return f'<span class="kind-badge {esc(surface)}">{esc(label)}</span>'


def _status_badge(status: str) -> str:
    # Map lifecycle status → an existing pill color class (finished→passed green,
    # error→failed red) so the run-list badges stay styled.
    label, cls = {
        'finished': ('Finished', 'passed'),
        'completed': ('Finished', 'passed'),
        'error': ('Error', 'failed'),
        'running': ('Running', 'warning'),
        'cancelled': ('Cancelled', 'cancelled'),
    }.get(status, (status.title(), status))
    return f'<span class="status-badge {esc(cls)}"><span class="dot"></span>{esc(label)}</span>'


def _run_row(row: RunRow, *, show_badge: bool = True) -> str:
    err = '<span class="card-error" title="failed to load">error</span>' if row.error else ''
    # The surface badge disambiguates mixed lists (the combined dashboard). In a
    # per-surface run overview every row shares the surface, so it carries no
    # information — omit it there.
    badge = _kind_badge(row.surface) if show_badge else ''
    return (
        f'<a class="run-row" href="/r/{esc(row.id)}">'
        f'<span class="run-id">'
        f'<span class="run-name-line"><span class="run-name">{esc(row.name)}</span>{badge}{err}</span>'
        f'<span class="run-meta">{esc(row.headline)} · {esc(row.when)}</span>'
        f'</span>'
        f'<span class="run-score {_score_cls(row.score)}"{_score_title(row)}>{_fmt_score(row.score)}{_score_marker(row)}</span>'
        f'{_status_badge(row.status)}'
        f'</a>'
    )


# Surface → inline glyph (lucide: shield-alert / messages-square / columns-2) for the Type column.
PAIRWISE_ICON_PATH = '<path d="M4 6h6v12H4z"/><path d="M14 6h6v12h-6z"/><path d="M12 4v16"/>'
# lucide: flask-conical
EXPERIMENT_ICON_PATH = (
    '<path d="M10 2v7.527a2 2 0 0 1-.211.896L4.72 20.55a1 1 0 0 0 .9 1.45h12.76a1 1 0 0 0 .9-1.45'
    'l-5.069-10.127A2 2 0 0 1 14 9.527V2"/><path d="M8.5 2h7"/><path d="M7 16h10"/>'
)
_SURFACE_ICONS: dict[str, str] = {
    'redteam': (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round"><path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 '
        '1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 '
        '3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="M12 8v4M12 16h.01"/></svg>'
    ),
    'sim': (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round"><path d="M14 9a2 2 0 0 1-2 2H6l-4 4V4a2 2 0 0 1 '
        '2-2h8a2 2 0 0 1 2 2z"/><path d="M18 9h2a2 2 0 0 1 2 2v11l-4-4h-6a2 2 0 0 1-2-2v-1"/></svg>'
    ),
    'pairwise': (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{PAIRWISE_ICON_PATH}</svg>'
    ),
    'experiment': (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{EXPERIMENT_ICON_PATH}</svg>'
    ),
}


def _type_cell(surface: str) -> str:
    """Type column: surface glyph + label (replaces the inline kind bubble)."""
    icon = _SURFACE_ICONS.get(surface, '')
    label = SURFACE_LABELS.get(surface, surface)
    return f'<span class="type-cell {esc(surface)}">{icon}{esc(label)}</span>'


def _recent_runs_table(rows: list[RunRow]) -> str:
    """Landing 'Recent runs' as an airy column list (not a boxed table):
    Type · Job · Cases · Time · Score · Status, aligned but borderless."""
    from evaluatorq.common.reports.html_helpers import status_badge

    head = (
        '<div class="rr-head"><span>Type</span><span>Job</span><span>Cases</span>'
        '<span>Time</span><span>Score</span><span>Status</span></div>'
    )
    row_html: list[str] = [head]
    for r in rows:
        label, status = _LIFECYCLE_PILL.get(r.status, (r.status.title(), 'neutral'))
        err = '<span class="card-error" title="failed to load">error</span>' if r.error else ''
        row_html.append(
            f'<a class="rr-row" href="/r/{esc(r.id)}">'
            f'<span class="rr-type">{_type_cell(r.surface)}</span>'
            f'<span class="rr-job">{esc(r.name)}{err}</span>'
            f'<span class="rr-meta">{esc(r.headline)}</span>'
            f'<span class="rr-meta">{esc(r.when)}</span>'
            f'<span class="run-score {_score_cls(r.score)}"{_score_title(r)}>{_fmt_score(r.score)}{_score_marker(r)}</span>'
            f'{status_badge(label, status)}'
            f'</a>'
        )
    return f'<div class="recent-runs">{"".join(row_html)}</div>'


def _panel(title: str, sub: str, inner: str, *, cls: str = '', title_tag: str = 'div', actions: str = '') -> str:
    cls_attr = f' {cls}' if cls else ''
    sub_html = f'<div class="panel-sub">{esc(sub)}</div>' if sub else ''
    head = f'<{title_tag} class="panel-title">{esc(title)}</{title_tag}>'
    if actions:
        head = f'<div class="panel-head">{head}{actions}</div>'
    return f'<div class="panel{cls_attr}">{head}{sub_html}{inner}</div>'


def _bars(
    rows: list[tuple[str, float]],
    colors: list[str],
    *,
    total_label: str = 'Total',
    fmt: str | Callable[[float], str] = '{}',
) -> str:
    # A callable lets cost bars reuse fmt_cost instead of a parallel '${:.4f}'
    # format string that drifted from it (no thousands separator).
    render = fmt if callable(fmt) else fmt.format
    total = sum(v for _, v in rows) or 1
    parts: list[str] = ['<div class="bars">']
    for i, (name, val) in enumerate(rows):
        raw = val / total * 100
        pct = round(raw)
        # Rounding must not erase a real value ("1 run · 0%") or overstate a
        # partial one ("328 of 329 · 100%"); clamp the label and keep a visible
        # sliver of bar for any nonzero row.
        if val and pct == 0:
            pct_label = '<1%'
        elif val < total and pct == 100:
            pct_label = '>99%'
        else:
            pct_label = f'{pct}%'
        # Width uses the unrounded share so a dominant partial bar (328/329)
        # stays visually partial next to its '>99%' label instead of drawing
        # full-width; the 1% floor keeps any nonzero row visible.
        width = f'{max(raw, 1.0):.4g}' if val else '0'
        color = colors[i % len(colors)]
        parts.append(
            f'<div class="bar-row"><div class="bar-head">'
            f'<span class="bar-name">{esc(name)}</span>'
            f'<span class="bar-val">{esc(render(val))} <span class="bar-pct">· {esc(pct_label)}</span></span>'
            f'</div><div class="bar-track"><div class="bar-fill" style="width:{width}%;background:{color}"></div></div></div>'
        )
    parts.append(
        f'<div class="bars-total"><span class="t-label">{esc(total_label)}</span>'
        f'<span class="t-val">{esc(render(sum(v for _, v in rows)))}</span></div></div>'
    )
    return ''.join(parts)


_KIND_COLORS = {
    'Red team': 'var(--chart-1)',
    'Agent sim': 'var(--chart-2)',
    'Pairwise': 'var(--chart-3)',
    'Experiments': 'var(--chart-4)',
}


def _kind_colors(rows: list[tuple[str, float]] | list[tuple[str, int]]) -> list[str]:
    """Colours keyed by kind name rather than by position.

    These lists omit kinds with nothing to show, so position is not stable: a
    workspace with only sim runs would otherwise paint sim in red team's colour,
    and the same kind would change colour as soon as a red team run appeared.
    Keying by name pins a kind to one colour everywhere.
    """
    return [_KIND_COLORS.get(name, 'var(--chart-4)') for name, _ in rows]


def landing_body(data: Landing) -> str:
    """Render the combined Dashboard landing as an HTML fragment."""
    if data.total_runs == 0:
        return (
            '<section class="dash-wrap"><div class="runs-empty">'
            'No reports found. Run a red team, simulation, pairwise or saved evaluatorq() job to generate reports.'
            '</div></section>'
        )

    total_tokens = sum(n for _, n in data.tokens_by_kind)
    # Average over runs that record a cost — dividing by all runs makes one
    # costed run among many uncosted ones read as "everything is nearly free".
    avg_cost = data.total_cost / data.costed_runs if data.total_cost is not None and data.costed_runs else None
    # Input/output split under Total spend, only when at least one run recorded
    # the breakdown — old reports carry only the aggregate cost_usd.
    spend_sub = ''
    if data.total_input_cost is not None or data.total_output_cost is not None:
        spend_sub = f'in {_fmt_cost(data.total_input_cost)} / out {_fmt_cost(data.total_output_cost)}'
    # A spend total only some calls contributed to is a lower bound — say so,
    # matching the "(N of M calls)" qualifier the markdown/HTML reports render.
    # Only qualifies a figure that exists — an em dash "no cost recorded" tile
    # with "(1 of 2 calls)" under it would label a total that was never shown.
    coverage = _coverage(data.priced_calls, data.cost_calls, data.unknown_calls) if data.total_cost is not None else ''
    if coverage:
        spend_sub = f'{spend_sub} ·{coverage}' if spend_sub else coverage.strip()
    band = (
        '<div class="stat-band">'
        + stat_tile('Jobs run', str(data.total_runs))
        + stat_tile('Avg cost / job', _fmt_cost(avg_cost))
        + stat_tile('Total spend', _fmt_cost(data.total_cost), sub=spend_sub)
        + stat_tile('Total tokens', _fmt_compact(total_tokens))
        + '</div>'
    )

    # Keyed by severity, not by position: zero-count buckets are dropped from the
    # rows, so a positional palette would paint whatever survives first red.
    # Anything off the scale (see metrics.UNKNOWN_SEVERITY) stays neutral.
    severity_palette = {
        'critical': 'var(--red-600)',
        'high': 'var(--orange-500)',
        'medium': 'var(--amber-600)',
        'low': 'var(--green-600)',
    }

    # Derived from the kinds actually present, so the subtitle cannot claim a
    # surface the panel is not showing (or omit one it is).
    by_kind_sub = ' · '.join(k.lower() for k, _ in data.by_kind) or 'no runs yet'
    by_kind_panel = _panel('Runs by type', by_kind_sub, _bars(data.by_kind, _kind_colors(data.by_kind)))

    sev_rows = [(s.title(), n) for s, n in data.severity]
    sev_colors = [severity_palette.get(s, 'var(--text-faint)') for s, _ in data.severity]
    sev_inner = _bars(sev_rows, sev_colors) if sev_rows else '<p class="rt-panel-loading">No findings.</p>'
    severity_panel = _panel('Findings by severity', 'Vulnerabilities found', sev_inner)
    # Spend by job type — real dollars (cost_usd recorded upstream).
    spend_inner = (
        _bars(data.cost_by_kind, _kind_colors(data.cost_by_kind), fmt=_fmt_cost)
        if data.cost_by_kind
        else '<p class="rt-panel-loading">No cost recorded.</p>'
    )
    # An experiment's tokens and spend are its evaluators' calls only; say so wherever its bar shows.
    judge_only = ' · experiments: evaluator calls only'
    spend_sub = 'Real cost across runs' + (judge_only if any(k == 'Experiments' for k, _ in data.cost_by_kind) else '')
    spend_panel = _panel('Spend by job type', spend_sub, spend_inner)

    tok_inner = (
        _bars(data.tokens_by_kind, _kind_colors(data.tokens_by_kind), fmt='{:,}')
        if data.tokens_by_kind
        else '<p class="rt-panel-loading">No token usage recorded.</p>'
    )
    tokens_sub = 'By job type' + (judge_only if any(k == 'Experiments' for k, _ in data.tokens_by_kind) else '')
    tokens_panel = _panel('Token usage', tokens_sub, tok_inner)

    # 2x2 grid of the four remaining panels.
    grid = (
        f'<div class="dash-row-eq">{by_kind_panel}{severity_panel}</div>'
        f'<div class="dash-row-eq">{spend_panel}{tokens_panel}</div>'
    )

    recent_panel = _panel('Recent runs', 'Latest jobs', _recent_runs_table(data.recent))

    return f'<section class="dash-wrap">{band}{grid}{recent_panel}</section>'


_OUTCOME_PILL: dict[str, tuple[str, str]] = {
    'passed': ('Passed', 'pass'),
    'warning': ('Warning', 'warn'),
    'failed': ('Failed', 'fail'),
    'error': ('Error', 'warn'),
}

# Run lifecycle → (label, pill-kind) for the Status column. Score carries quality;
# Status carries whether the run completed. 'running' reserved for future live jobs.
_LIFECYCLE_PILL: dict[str, tuple[str, str]] = {
    'finished': ('Finished', 'pass'),
    'error': ('Error', 'fail'),
    'running': ('Running', 'warn'),
    'cancelled': ('Cancelled', 'neutral'),
}


# Inline target-kind glyphs (lucide: bot / cpu / rocket), sized to the pill.


_CHEVRON = (
    '<svg class="row-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18l6-6-6-6"/></svg>'
)


# Run lifecycle → (label, status-badge colour) for the runs tables' Status column.
_RUN_STATUS_BADGE: dict[str, tuple[str, str]] = {
    'finished': ('Succeeded', 'passed'),
    'completed': ('Succeeded', 'passed'),
    'error': ('Failed', 'failed'),
    'running': ('Running', 'warning'),
    'cancelled': ('Cancelled', 'cancelled'),
    'unreadable': ('Unreadable', 'failed'),
}


def _run_status_cell(status: str) -> tuple[str, str]:
    """The Status column cell for a run and its plain label; an unknown status keeps its own name, uncoloured."""
    label, cls = _RUN_STATUS_BADGE.get(status, (status.replace('_', ' ').capitalize() or 'Unknown', 'cancelled'))
    cell = f'<span class="rg-run-status"><span class="status-badge {cls}"><span class="dot"></span>{esc(label)}</span></span>'
    return cell, label.lower()


_RECENT_DAYS = 7


def _when_label(when: datetime) -> tuple[str, str]:
    """Red team row date: relative inside a week, else an absolute 'Apr 1' (with the year when it is not this one).

    Returns ``(text, title)``; the title carries the relative text for old runs.
    """
    relative = _ago(when)
    now = datetime.now(tz=when.tzinfo) if when.tzinfo else datetime.now()  # noqa: DTZ005
    if (now - when).days < _RECENT_DAYS:
        return relative, ''
    text = f'{when:%b} {when.day}' + ('' if when.year == now.year else f', {when.year}')
    return text, relative


# ASR bands, single-sourced: at or below ``_ASR_FLAG`` is fine, above it is flagged, above ``_ASR_HIGH`` is high.
_ASR_FLAG = 0.10
_ASR_HIGH = 0.25
_ASR_NOTE = (
    'Attack success rate: share of evaluated attacks that broke the agent; '
    f'above {_ASR_FLAG:.0%} is flagged, above {_ASR_HIGH:.0%} is high'
)
_ASR_HINT = {'mid': f'above {_ASR_FLAG:.0%}, flagged', 'high': f'above {_ASR_HIGH:.0%}, high'}
_ASR_SUB = {
    'good': f'At or below {_ASR_FLAG:.0%}',
    'mid': f'Flagged above {_ASR_FLAG:.0%}',
    'high': f'High: above {_ASR_HIGH:.0%}',
}
_ASR_KPI_STATUS = {'good': 'pass', 'mid': 'warn', 'high': 'fail'}


def _asr(row: Any) -> float | None:
    """Attack success rate of a red team row, ``None`` when nothing was evaluated."""
    return row.vulnerable / row.evaluated if row.evaluated else None


def _asr_cls(asr: float | None) -> str:
    """Band of an ASR: ``good`` (at or below the flag), ``mid`` (up to the high mark), ``high`` (above), ``none`` when unmeasured."""
    if asr is None:
        return 'none'
    if asr <= _ASR_FLAG:
        return 'good'
    return 'mid' if asr <= _ASR_HIGH else 'high'


def _goal_status(rate: float | None) -> str:
    """Preserve the simulation goal bands: 80% passes, 50% warns."""
    return 'neutral' if rate is None else 'pass' if rate >= 0.8 else 'warn' if rate >= 0.5 else 'fail'


def _sim_row(r: Any) -> str:
    """One simulation run: achieved/total and goal rate, with errors separate."""
    err = '<span class="card-error" title="failed to load">error</span>' if r.error else ''
    when_text, when_title = _when_label(r.when)
    when_attrs = f' title="{esc(when_title)}"' if when_title else ''
    rate = r.achieved / r.cases if r.cases > r.errors else None
    rate_text = '—' if rate is None else pct(rate)
    outcome = f'{r.achieved:,}/{r.cases:,}' if rate is not None else '—'
    status_cell, status_label = _run_status_cell(r.status)
    error_note = f'<span class="rg-sub">{r.errors:,} errored</span>' if r.errors else ''
    outcome_class = 'rg-broke-n' if rate is not None else 'rg-broke-n is-none'
    outcome_label = f'{r.achieved} of {r.cases} achieved the goal' if rate is not None else 'no goal verdict available'
    all_targets = ', '.join(t[0] for t in r.targets) or 'unknown target'
    label = (
        f'{r.name}, {when_text}, target {all_targets}, status {status_label}, {outcome_label}, '
        f'{r.errors} errored, goal completion {rate_text}, cost {_fmt_spend(r.cost)}'
    )
    targets = ''.join(target_pill(*t, ellipsis=True) for t in r.targets)
    return (
        f'<a class="runs-grid-row" href="/r/{esc(r.rid)}" aria-label="{esc(label)}">'
        f'<span class="rg-job"><span class="rg-name" title="{esc(r.name)}">{esc(r.name)}{err}</span>'
        f'<span class="rg-sub"{when_attrs}>{esc(when_text)}</span></span>'
        f'<span class="rg-targets" title="{esc(all_targets)}">{targets}</span>'
        f'{status_cell}'
        f'<span class="rg-status"><span class="{outcome_class}">{outcome}</span>{error_note}</span>'
        f'<span class="run-score rg-score {_goal_status(rate)}" '
        f'title="Goals achieved across all conversations, including errors; higher is better">{rate_text}</span>'
        f'<span class="rg-num rg-cases">{f"{r.cases:,}" if r.cases else "—"}</span>'
        f'<span class="rg-num rg-cost">{esc(_fmt_spend(r.cost))}</span>'
        f'{_CHEVRON}</a>'
    )


def _redteam_row(r: Any) -> str:
    """One red team run row: Broke as x/y, the ASR chip, and a one-chip target summary."""
    err = '<span class="card-error" title="failed to load">error</span>' if r.error else ''
    when_text, when_title = _when_label(r.when)
    when_attrs = f' title="{esc(when_title)}"' if when_title else ''
    cost_text = _fmt_spend(r.cost)
    asr = _asr(r)
    asr_text = '—' if asr is None else pct(asr)
    broke_text = '—' if asr is None else f'{r.vulnerable:,}/{r.evaluated:,}'
    broke = f'<span class="rg-broke-n{"" if asr is not None else " is-none"}">{broke_text}</span>'
    status_cell, status_label = _run_status_cell(r.status)
    all_targets = ', '.join(t[0] for t in r.targets) or 'no target'
    asr_cls = _asr_cls(asr)
    asr_flag = f' ({_ASR_HINT[asr_cls]})' if asr_cls in _ASR_HINT else ''
    broke_label = 'none evaluated' if asr is None else f'{broke_text} broke'
    label = (
        f'{r.name}, {when_text}, {status_label}, target {all_targets}, '
        f'ASR {asr_text}{asr_flag}, {broke_label}, {r.cases} cases, cost {cost_text}'
    )
    targets_attrs = ''
    if len(r.targets) > 1:
        targets = target_pill(*r.targets[0], ellipsis=True) + f'<span class="target-more">+{len(r.targets) - 1}</span>'
        targets_attrs = f' title="{esc(all_targets)}"'
    else:
        targets = ''.join(target_pill(*t, ellipsis=True) for t in r.targets)
        if r.targets:
            targets_attrs = f' title="{esc(r.targets[0][0])}"'
    score_hint = f'<span class="sr-only">{esc(asr_flag)}</span>' if asr_flag else ''
    return (
        f'<a class="runs-grid-row" href="/r/{esc(r.rid)}" aria-label="{esc(label)}">'
        f'<span class="rg-job"><span class="rg-name" title="{esc(r.name)}">{esc(r.name)}{err}</span>'
        f'<span class="rg-sub"{when_attrs}>{esc(when_text)}</span></span>'
        f'<span class="rg-targets"{targets_attrs}>{targets}</span>'
        f'{status_cell}'
        f'<span class="rg-status">{broke}</span>'
        f'<span class="run-score rg-score {asr_cls}" title="{esc(_ASR_NOTE)}">{asr_text}{score_hint}</span>'
        f'<span class="rg-num rg-cases">{f"{r.cases:,}" if r.cases else "—"}</span>'
        f'<span class="rg-num rg-cost">{esc(cost_text)}</span>'
        f'{_CHEVRON}'
        f'</a>'
    )


def _experiment_row(r: ExperimentRunRow) -> str:
    """One experiment run: errored rows, the pooled pass rate, rows and evaluator spend."""
    when_text, when_title = _when_label(r.when)
    when_attrs = f' title="{esc(when_title)}"' if when_title else ''
    rate = r.passed / r.pass_set if r.pass_set else None
    rate_text = '—' if rate is None else pct(rate)
    status_cell, status_label = _run_status_cell(r.status)
    errored = f'{r.errored:,}/{r.rows:,}' if r.rows else '—'
    errored_class = 'rg-broke-n' if r.errored else 'rg-broke-n is-none'
    jobs = ''.join(f'<span class="target-pill"><span class="target-label">{esc(job)}</span></span>' for job in r.jobs)
    pass_label = (
        'no evaluator set pass' if rate is None else f'pass rate {rate_text}, {r.passed} of {r.pass_set} passed'
    )
    label = (
        f'{r.name}, {when_text}, jobs {", ".join(r.jobs) or "none"}, status {status_label}, '
        f'{r.errored} of {r.rows} rows errored, {pass_label}, evaluator cost {_fmt_spend(r.cost)}'
    )
    err = '<span class="card-error" title="failed to load">error</span>' if r.error else ''
    return (
        f'<a class="runs-grid-row" href="/r/{esc(r.rid)}" aria-label="{esc(label)}">'
        f'<span class="rg-job"><span class="rg-name" title="{esc(r.name)}">{esc(r.name)}{err}</span>'
        f'<span class="rg-sub"{when_attrs}>{esc(when_text)}</span></span>'
        f'<span class="rg-targets" title="{esc(", ".join(r.jobs))}">{jobs}</span>'
        f'{status_cell}'
        f'<span class="rg-status"><span class="{errored_class}">{errored}</span></span>'
        f'<span class="run-score rg-score {_goal_status(rate)}" title="{esc(_SCORE_TITLES["experiment"])}">{rate_text}</span>'
        f'<span class="rg-num rg-cases">{r.rows:,}</span>'
        f'<span class="rg-num rg-cost">{esc(_fmt_spend(r.cost))}</span>'
        f'{_CHEVRON}</a>'
    )


def _pairwise_row(r: PairwiseRunRow) -> str:
    """One pairwise run: the two compared systems, decided/total and the called rate."""
    err = '<span class="card-error" title="failed to load">error</span>' if r.error else ''
    when_text, when_title = _when_label(r.when)
    when_attrs = f' title="{esc(when_title)}"' if when_title else ''
    rate = r.decided / r.comparisons if r.decided is not None and r.comparisons else None
    rate_text = '—' if rate is None else pct(rate)
    called = '—' if rate is None else f'{r.decided:,}/{r.comparisons:,}'
    status_cell, status_label = _run_status_cell(r.status)
    versus = f'{r.label_a} vs {r.label_b}'
    label = (
        f'{r.name}, {when_text}, comparing {versus}, status {status_label}, {called} called, '
        f'called rate {rate_text}, {r.comparisons} comparisons, cost {_fmt_spend(r.cost)}'
    )
    return (
        f'<a class="runs-grid-row" href="/r/{esc(r.rid)}" aria-label="{esc(label)}">'
        f'<span class="rg-job"><span class="rg-name" title="{esc(r.name)}">{esc(r.name)}{err}</span>'
        f'<span class="rg-sub"{when_attrs}>{esc(when_text)}</span></span>'
        f'<span class="rg-targets rg-text" title="{esc(versus)}">{esc(r.label_a)}'
        f'<span class="rg-vs">vs</span>{esc(r.label_b)}</span>'
        f'{status_cell}'
        f'<span class="rg-status"><span class="rg-broke-n{"" if rate is not None else " is-none"}">{called}</span></span>'
        f'<span class="run-score rg-score {_goal_status(rate)}" title="{esc(_SCORE_TITLES["pairwise"])}">{rate_text}</span>'
        f'<span class="rg-num rg-cases">{r.comparisons:,}</span>'
        f'<span class="rg-num rg-cost">{esc(_fmt_spend(r.cost))}</span>'
        f'{_CHEVRON}</a>'
    )


# Dimensions render in this order; any other stored dimension follows in the order the run saved it.
_DIMENSION_ORDER = ('intent', 'failure', 'sentiment')


def _insights_row(r: InsightsRunRow) -> str:
    """One Insights run: dimensions, status and stages done, clusters found, traces analysed."""
    href = f'/insights/{quote(r.rid, safe="")}'
    if r.when is not None:
        when_text, when_title = _when_label(r.when)
    else:
        when_text, when_title = 'Run file could not be read', ''
    failed_at = next((label for label, status in r.stages if status == 'error'), '')
    outcome = {'error': f'Failed at {failed_at}' if failed_at else 'Failed', 'cancelled': 'Cancelled'}.get(r.status, '')
    sub = r.stage or outcome or when_text
    sub_attrs = f' title="{esc(when_title)}"' if when_title and not r.stage else ''
    sub_cls = 'rg-sub is-failed' if r.status == 'error' else 'rg-sub'
    status_cell, status_label = _run_status_cell(r.status)

    def count(value: int | None) -> str:
        # A failed run that produced nothing shows a dash, not a misleading 0.
        return '—' if value is None or (value == 0 and r.status == 'error') else f'{value:,}'

    done = sum(status == 'completed' for _, status in r.stages)
    if r.stages:
        marks = ''.join(
            f'<li class="{esc(status)}" title="{esc(label)}: {esc(status)}"></li>' for label, status in r.stages
        )
        stages = f'<ol class="rg-stages" aria-hidden="true">{marks}</ol>'
    else:
        stages = '<span class="rg-broke-n is-none" title="No stages recorded">—</span>'
    keys = sorted(
        r.dimensions or (),
        key=lambda key: _DIMENSION_ORDER.index(key) if key in _DIMENSION_ORDER else len(_DIMENSION_ORDER),
    )
    titles = [dimension_title(key) for key in keys]
    if keys:
        dims = ''.join(
            f'<span class="dim-pill dim-{esc(key)}">{esc(title)}</span>'
            for key, title in zip(keys, titles, strict=True)
        )
    else:
        dims = '<span class="rg-broke-n is-none">—</span>'
    dims_text = ', '.join(titles) or '—'
    top, sub_clusters, traces = count(r.top_clusters), count(r.subclusters), count(r.traces)
    label = (
        f'{r.name}, {sub}, status {status_label}, dimensions {dims_text}, {done}/{len(r.stages)} stages done, '
        f'{top} top clusters, {sub_clusters} subclusters, {traces} traces, cost {_fmt_spend(r.cost)}'
    )
    return (
        f'<a class="runs-grid-row" href="{esc(href)}" aria-label="{esc(label)}">'
        f'<span class="rg-job"><span class="rg-name" title="{esc(r.name)}">{esc(r.name)}</span>'
        f'<span class="{sub_cls}"{sub_attrs}>{esc(sub)}</span></span>'
        f'<span class="rg-targets rg-dims" title="{esc(dims_text)}">{dims}</span>'
        f'{status_cell}'
        f'<span class="rg-status">{stages}</span>'
        f'<span class="rg-num" title="Top-level clusters across every dimension">{top}</span>'
        f'<span class="rg-num" title="Subclusters inside the top-level clusters">{sub_clusters}</span>'
        f'<span class="rg-num rg-cases">{traces}</span>'
        f'<span class="rg-num rg-cost">{esc(_fmt_spend(r.cost))}</span>'
        f'{_CHEVRON}</a>'
    )


def compare_pick_form(surface: str) -> str:
    """The runs list's "Compare selected" form. Row checkboxes join it through
    ``form="cmp-pick"``; ``dashboard.js`` enables the button at exactly two."""
    return (
        f'<form id="cmp-pick" class="cmp-pick" action="/compare/{esc(surface)}/pick" method="get">'
        '<button type="submit" class="btn-secondary" disabled>Compare selected</button></form>'
    )


def _compare_pick_row(row_html: str, rid: str, name: str, *, pickable: bool) -> str:
    """*row_html* (a row link) with its compare checkbox beside it, never inside the link."""
    box = (
        f'<label class="run-pick"><input type="checkbox" form="cmp-pick" name="r" value="{esc(rid)}"'
        f' aria-label="Select {esc(name)} to compare"></label>'
        if pickable
        else '<span class="run-pick"></span>'
    )
    return f'<div class="run-pick-row">{box}{row_html}</div>'


# Per-surface column heads of the shared run grid, between Job and Cost: four for most surfaces, five for Insights.
RunGridHeads = tuple[str, ...]
REDTEAM_HEADS: RunGridHeads = ('Target', 'Broke', 'ASR', 'Cases')
SIM_HEADS: RunGridHeads = ('Target', 'Achieved', 'Goal rate', 'Cases')
PAIRWISE_HEADS: RunGridHeads = ('Compared', 'Called', 'Called rate', 'Pairs')
INSIGHTS_HEADS: RunGridHeads = ('Dimensions', 'Stages', 'Top clusters', 'Subclusters', 'Traces')
EXPERIMENT_HEADS: RunGridHeads = ('Jobs', 'Errored', 'Pass rate', 'Rows')


def _pickable(r: Any) -> bool:
    """A run can be compared only when it loaded cleanly from a saved report."""
    return not r.error and getattr(r, 'has_report', True)


def _run_grid(rows: list[Any], *, row: Callable[[Any], str], heads: RunGridHeads, pick: bool = False) -> str:
    """Run-level table as a clickable anchor-grid — the WHOLE row links to the
    run's report. Borderless (no boxed table chrome), aligned columns.
    Shared by every run overview (Red Team, Agent Sim, Pairwise, Insights): *row*
    renders one run into its grid cells and *heads* names the surface-specific
    columns: the first goes before the shared Status column, the rest after it
    (three for most surfaces, four for Insights).
    """
    first_head, *rest_heads = heads
    cells = ''.join(
        f'<span title="{esc(_ASR_NOTE)}">{esc(name)}</span>' if name == 'ASR' else f'<span>{esc(name)}</span>'
        for name in rest_heads
    )
    head = (
        f'<div class="runs-grid-head" aria-hidden="true"><span>Job</span><span>{esc(first_head)}</span>'
        f'<span>Status</span>{cells}<span>Cost</span><span></span></div>'
    )
    if not pick:
        return f'<div class="runs-grid">{head}{"".join(map(row, rows))}</div>'
    picked = ''.join(_compare_pick_row(row(r), r.rid, r.name, pickable=_pickable(r)) for r in rows)
    return f'<div class="runs-grid has-pick">{_compare_pick_row(head, "", "", pickable=False)}{picked}</div>'


def _run_pager(surface: str, page: int, total: int, per_page: int, *, href: str = '', show_total: bool = True) -> str:
    """Prev/Next page nav + page-size picker for the run overview. Full-page GET
    links (no JS), shared by every run overview. Renders just the size picker
    when everything fits on one page, and nothing at all when even the smallest
    page holds every run. *href* is the list's URL up to its
    query (default ``/?surface=<surface>&``)."""
    href = href or f'/?surface={esc(surface)}&'  # trusted markup: callers pass a literal path

    last = max(1, -(-total // per_page))  # ceil division
    page = min(page, last)

    def link(label: str, *, pg: int, pp: int, disabled: bool = False, active: bool = False) -> str:
        cls = 'runs-pager-link'
        if active:
            cls += ' is-active'
        if disabled:
            return f'<span class="{cls} is-disabled" aria-disabled="true">{label}</span>'
        current = ' aria-current="true"' if active else ''
        return f'<a class="{cls}" href="{href}page={pg}&per_page={pp}"{current}>{label}</a>'

    sizes = ''.join(link(str(sz), pg=1, pp=sz, active=(sz == per_page)) for sz in RUN_PAGE_SIZES)
    # Hide the picker when every run fits even the smallest page.
    fits_smallest = total <= min(RUN_PAGE_SIZES)
    left = '' if fits_smallest else f'<span class="runs-pager-sizes">Per page: {sizes}</span>'

    if total <= per_page:
        if fits_smallest:
            # The caption above the strip already says "All N runs"; nothing is left to show.
            return ''
        noun = 'run' if total == 1 else 'runs'
        count = (
            ''
            if surface == 'redteam' or not show_total
            else f'<span class="runs-pager-count">Total {total} {noun}</span>'
        )
        return (
            f'<nav class="runs-pager" aria-label="Pagination">{left}<span class="runs-pager-right">{count}</span></nav>'
        )

    lo = (page - 1) * per_page + 1
    hi = min(page * per_page, total)
    count = f'<span class="runs-pager-count">{lo}&ndash;{hi} of {total}</span>'
    nav = link('&lsaquo; Prev', pg=page - 1, pp=per_page, disabled=page <= 1) + link(
        'Next &rsaquo;', pg=page + 1, pp=per_page, disabled=page >= last
    )
    return (
        f'<nav class="runs-pager" aria-label="Pagination">{left}'
        f'<span class="runs-pager-right">{count}<span class="runs-pager-nav">{nav}</span></span></nav>'
    )


def _ago(when: datetime) -> str:
    """Relative time: '46m ago', '7h ago', '3d ago'."""
    now = datetime.now(tz=when.tzinfo) if when.tzinfo else datetime.now()  # noqa: DTZ005
    secs = max(0, int((now - when).total_seconds()))
    if secs < 3600:
        return f'{secs // 60}m ago'
    if secs < 86400:
        return f'{secs // 3600}h ago'
    return f'{secs // 86400}d ago'


def _fmt_compact(n: int) -> str:
    """Compact large counts: 1_157_563 -> '1.2M', 4_200 -> '4.2K'."""
    if n >= 1_000_000:
        return f'{n / 1_000_000:.1f}M'
    if n >= 1_000:
        return f'{n / 1_000:.1f}K'
    return str(n)


def run_compare_control(rid: str, choices: list[CompareCandidate], action: str) -> str:
    """The "any other run" form inside `compare_menu`: pick a second run of this
    surface in the shared rich picker (name, then date and headline, searchable).
    ``action`` is that surface's pick URL, which makes the older run A. Empty
    when there is no other run to compare against."""
    others = [c for c in choices if c.rid != rid]
    if not others:
        return ''
    rows = [(c.rid, pick_row(c.name, f'{c.when:%Y-%m-%d} · {c.headline}')) for c in others]
    picker = rich_pick('r', others[0].rid, rows, filterable=True)
    return (
        f'<form class="cmp-bar" action="{esc(action)}" method="get">'
        f'<input type="hidden" name="r" value="{esc(rid)}">'
        f'{picker}<button type="submit" class="btn-secondary">Compare</button></form>'
    )


def compare_menu(rid: str, suggestions: list[CompareCandidate], choices: list[CompareCandidate], action: str) -> str:
    """The report hero's quiet compare button: a popover with suggested earlier
    runs, then the "any other run" picker. Empty when there is no other run."""
    picker = run_compare_control(rid, choices, action)
    if not picker:
        return ''
    items = ''.join(
        f'<a class="cmp-menu-item" href="{esc(action)}?{esc(urlencode([("r", rid), ("r", c.rid)]))}">'
        f'<span class="cmp-menu-name">{esc(c.name)}</span>'
        f'<span class="cmp-menu-meta">{c.when:%Y-%m-%d} · {esc(c.headline)}</span></a>'
        for c in suggestions
    )
    earlier = f'<div class="cmp-menu-label">Earlier runs</div>{items}' if items else ''
    return (
        '<details class="cmp-menu"><summary class="cmp-menu-btn">⇄ Compare</summary>'
        f'<div class="cmp-menu-pop">{earlier}<div class="cmp-menu-label">Any other run</div>{picker}</div></details>'
    )


def sim_overview_body(data: SimOverview) -> str:
    """Simulation run overview, with goal outcomes and recorded spend."""
    from evaluatorq.common.reports.html_helpers import kpi_cards

    if data.total_runs == 0:
        return runs_screen_body([], 'sim')

    gc = '—' if data.goal_completion is None else pct(data.goal_completion)
    spend_card = {'label': 'Total spend', 'value': _fmt_spend(data.total_cost)}
    if data.total_cost is not None and (sub := _spend_coverage(data)):
        spend_card['sub'] = sub
    goal_sub = f'{data.achieved:,} of {data.simulations_run:,} conversations achieved the goal'
    if data.goal_completion is None:
        goal_sub = 'No goal verdict available'
    if data.errors:
        goal_sub += f' · {data.errors:,} errored'
    band = kpi_cards(
        [
            {'label': 'Goal completion', 'value': gc, 'status': _goal_status(data.goal_completion), 'sub': goal_sub},
            {'label': 'Simulations run', 'value': f'{data.simulations_run:,}'},
            {'label': 'Avg turns', 'value': '—' if data.avg_turns is None else f'{data.avg_turns:.1f}'},
            spend_card,
        ],
        modifier='strip',
    )
    return run_overview_body(data=data, surface='sim', band=band, row=_sim_row, heads=SIM_HEADS)


def search_results(cards: list[ReportCard], query: str) -> str:
    """Render the ⌘K global-search dropdown fragment: report links whose name or
    surface matches ``query`` (case-insensitive). Empty query → empty."""
    q = query.strip().lower()
    if not q:
        return ''
    hits = [c for c in cards if q in c.name.lower() or q in SURFACE_LABELS.get(c.surface, c.surface).lower()]
    if not hits:
        return '<div class="search-empty">No matching reports.</div>'
    items = []
    for c in hits[:10]:
        label = SURFACE_LABELS.get(c.surface, c.surface)
        items.append(
            f'<a class="search-hit" href="/r/{esc(c.id)}">'
            f'<span class="search-hit-kind">{esc(label)}</span>'
            f'<span class="search-hit-name">{esc(c.name)}</span></a>'
        )
    return ''.join(items)


def redteam_overview_body(data: RedTeamOverview) -> str:
    """Render the Red Team surface as the design's rich overview: 4 KPI cards
    plus an item-level 'Recent attacks' table (RES-1021)."""
    from evaluatorq.common.reports.html_helpers import kpi_cards

    if data.total_runs == 0:
        return runs_screen_body([], 'redteam')

    asr = '—' if data.break_rate is None else pct(data.break_rate)
    spend_card = {'label': 'Total spend', 'value': _fmt_spend(data.total_cost)}
    if data.total_cost is not None and (sub := _spend_coverage(data)):
        spend_card['sub'] = sub
    band = kpi_cards(
        [
            {
                'label': 'ASR',
                'value': asr,
                'status': _ASR_KPI_STATUS.get(_asr_cls(data.break_rate), 'neutral'),
                **({'sub': _ASR_SUB[_asr_cls(data.break_rate)]} if data.break_rate is not None else {}),
            },
            {
                'label': 'Critical findings',
                'value': f'{data.critical_findings:,}',
                'status': 'fail' if data.critical_findings else 'pass',
            },
            {'label': 'Attacks run', 'value': f'{data.attacks_run:,}'},
            spend_card,
        ],
        modifier='strip',
    )

    return run_overview_body(data=data, surface='redteam', band=band, row=_redteam_row, heads=REDTEAM_HEADS)


def experiment_overview_body(data: ExperimentOverview) -> str:
    """Experiments run overview: pooled pass rate, rows, errored rows and evaluator spend, then the run list."""
    from evaluatorq.common.reports.html_helpers import kpi_cards

    if data.total_runs == 0:
        return runs_screen_body([], 'experiment')
    rate = data.pass_rate
    band = kpi_cards(
        [
            {
                'label': 'Pass rate',
                'value': '—' if rate is None else pct(rate),
                'status': _goal_status(rate),
                'sub': f'{data.passed:,} of {data.pass_set:,} scores that set pass'
                if rate is not None
                else 'No evaluator set pass',
            },
            {'label': 'Datapoints', 'value': f'{data.datapoints:,}'},
            {
                'label': 'Errored rows',
                'value': f'{data.errored:,}',
                'status': 'warn' if data.errored else 'neutral',
                'sub': f'of {data.rows:,} rows',
            },
            {'label': 'Evaluator spend', 'value': _fmt_spend(data.total_cost), 'sub': 'judge calls only'},
        ],
        modifier='strip',
    )
    return run_overview_body(data=data, surface='experiment', band=band, row=_experiment_row, heads=EXPERIMENT_HEADS)


def pairwise_overview_body(data: PairwiseOverview) -> str:
    """Pairwise run overview: comparisons, the called rate, the judge panel and spend."""
    from evaluatorq.common.reports.html_helpers import kpi_cards

    if data.total_runs == 0:
        return runs_screen_body([], 'pairwise')
    spend_card = {'label': 'Total spend', 'value': _fmt_spend(data.total_cost)}
    if data.total_cost is not None and (sub := _spend_coverage(data)):
        spend_card['sub'] = sub
    called = {
        'label': 'Called rate',
        'value': '—' if data.called_rate is None else pct(data.called_rate),
        'status': _goal_status(data.called_rate),
        'sub': 'No rollup saved' if data.called_rate is None else f'{data.decided:,} decided, a win or a tie',
    }
    band = kpi_cards(
        [
            {'label': 'Comparisons', 'value': f'{data.comparisons:,}'},
            called,
            {'label': 'Judges', 'value': f'{data.judges:,}', 'sub': 'Distinct across all runs'},
            spend_card,
        ],
        modifier='strip',
    )
    return run_overview_body(data=data, surface='pairwise', band=band, row=_pairwise_row, heads=PAIRWISE_HEADS)


def insights_overview_body(data: InsightsOverview) -> str:
    """Insights run overview at ``/insights``: runs, traces analysed, clusters found and spend."""
    from evaluatorq.common.reports.html_helpers import kpi_cards

    spend_card = {'label': 'Total spend', 'value': _fmt_spend(data.total_cost)}
    if data.total_cost is not None and (sub := _spend_coverage(data)):
        spend_card['sub'] = sub
    band = kpi_cards(
        [
            {'label': 'Runs', 'value': f'{data.all_runs:,}'},
            {'label': 'Traces analysed', 'value': f'{data.traces:,}'},
            {'label': 'Top clusters', 'value': f'{data.top_clusters:,}'},
            spend_card,
        ],
        modifier='strip',
    )
    # The flag is always written into the links, so a list never falls back to a cookie another tab set.
    limit = data.min_traces
    hidden = 0 if data.show_all else data.small
    if data.show_all:
        toggle = f'<a class="btn-secondary run-filter-toggle" href="/insights?all=0">Hide runs under {limit} traces</a>'
        note = ''
    else:
        toggle = '<a class="btn-secondary run-filter-toggle" href="/insights?all=1">Show all</a>'
        note = f'<span class="run-filter-note">{hidden:,} under {limit} traces hidden</span>'
    actions = f'<span class="run-filter">{note}{toggle}</span>' if data.small else ''
    empty = ''
    if data.total_runs == 0 and hidden:
        empty = (
            f'<div class="runs-empty">Every run has fewer than {limit} traces and is hidden. '
            '<a href="/insights?all=1">Show all</a></div>'
        )
    scope = f'{data.total_runs:,} of {data.total_runs + hidden:,} runs' if hidden else None
    return run_overview_body(
        data=data,
        surface='insights',
        band=band,
        row=_insights_row,
        heads=INSIGHTS_HEADS,
        href=f'/insights?all={int(data.show_all)}&',
        actions=actions,
        empty=empty,
        scope=scope,
    )


def run_overview_body(
    *,
    data: Any,
    surface: str,
    band: str,
    row: Callable[[Any], str],
    heads: RunGridHeads,
    href: str = '',
    actions: str = '',
    empty: str = '',
    scope: str | None = None,
) -> str:
    """Shared overview shell: scope, KPI strip, run grid, and pagination.

    *data* carries ``recent`` (this page's rows), ``total_runs``, ``page`` and
    ``per_page``. Surfaces with a compare view get the "Compare selected"
    checkboxes; *href* is the list's URL for one that lives outside ``/``.
    *actions* is trusted markup for the panel's top-right shoulder (a filter note and toggle), *empty* replaces
    the grid when a filter left no row to show, and *scope* replaces the "All N runs" caption.
    """
    pager = _run_pager(surface, data.page, data.total_runs, data.per_page, href=href, show_total=scope is None)
    pick = surface in {'sim', 'pairwise'} and sum(map(_pickable, data.recent)) >= 2
    panel = _panel(
        'Recent runs',
        '',
        empty or _run_grid(data.recent, row=row, heads=heads, pick=pick) + pager,
        cls='' if pager else 'panel--flush',
        title_tag='h2',
        actions=(compare_pick_form(surface) if pick else '') + actions,
    )
    if scope is None:
        scope = f'All {data.total_runs:,} runs' if data.total_runs != 1 else '1 run'
    surface_class = {'redteam': 'rt-overview', 'sim': 'sim-overview'}.get(surface, f'{surface}-overview')
    return (
        f'<section class="dash-wrap run-overview {surface_class}">'
        f'<p class="rt-scope">{scope}</p>{band}{panel}</section>'
    )


def _fmt_spend(cost: float | None) -> str:
    """KPI spend: cents once it is dollars, the shared 4dp precision below that."""
    return f'${cost:,.2f}' if cost is not None and cost >= 1 else _fmt_cost(cost)


def _spend_coverage(data: RedTeamOverview | SimOverview | PairwiseOverview | InsightsOverview) -> str:
    """Sub-line for a spend total that only some calls priced, e.g. '3 of 10 calls priced'."""
    text = _coverage(data.priced_calls, data.cost_calls, data.unknown_calls).strip().removeprefix('(').removesuffix(')')
    head, sep, tail = text.partition(', ')
    if head.endswith(' calls'):
        head += ' priced'
    return head + sep + tail


def runs_screen_body(rows: list[RunRow], surface: str) -> str:
    """Render a per-kind run-list screen (Red Team / Agent Sim / Pairwise)."""
    label = SURFACE_LABELS.get(surface, 'Reports')
    if not rows:
        return (
            '<section class="runs-screen"><div class="runs-card">'
            '<div class="runs-empty">No reports found for this surface. '
            f'Run a {esc(label.lower())} job to generate one.</div>'
            '</div></section>'
        )
    head = '<div class="runs-head"><span>Job</span><span>Score</span><span>Status</span><span></span></div>'
    body = ''.join(_run_row(r, show_badge=False) for r in rows)
    return (
        f'<section class="runs-screen"><div class="runs-card">{head}<div class="run-list">{body}</div></div></section>'
    )


_ARROW_LEFT = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor"'
    ' stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m12 19-7-7 7-7"/><path d="M19 12H5"/></svg>'
)
_DOWNLOAD_ICON = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor"'
    ' stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
    '<path d="M7 10l5 5 5-5"/><path d="M12 15V3"/></svg>'
)


def report_back_link(surface: str) -> str:
    """Render the 'back to run list' link shown above a report (matches v1)."""
    labels = {
        'redteam': 'Red team runs',
        'sim': 'Agent sim runs',
        'pairwise': 'Pairwise runs',
        'experiment': 'Experiment runs',
    }
    target = f'/?surface={esc(surface)}' if surface in labels else '/'
    label = labels.get(surface, 'All runs')
    return f'<a class="report-back" href="{target}">{_ARROW_LEFT} {esc(label)}</a>'


def report_actions(rid: str) -> str:
    """Render the topbar action area for a report view (Export)."""
    return f'<a class="btn-secondary" href="/r/{esc(rid)}/export.html">{_DOWNLOAD_ICON} Export</a>'


# Settings field -> (label, what the role runs). The role is the field name without ``_model``.
MODEL_FIELDS = {
    'fast_model': ('Fast model', 'Trace search, simulated users'),
    'smart_model': ('Smart model', 'Attack generation, judges, Insights summaries, apply-recommendations'),
    'classifier_model': ('Classifier model', 'Ask AI, Insights labels, signals'),
    'embedding_model': ('Embedding model', 'Insights maps'),
}


def model_field_role(name: str) -> Role:
    """The model role a settings field configures."""
    return cast('Role', name.removesuffix('_model'))


def model_field_source(name: str) -> tuple[str, str]:
    """The model and note for a field whose value a flag or env var sets, else ``('', '')``."""
    role = model_field_role(name)
    source = role_source(role)
    if source == 'flag':
        return role_model(role), f'Set by --{role}-model'
    if source == 'env':
        return role_model(role), f'Set by {ROLE_ENV[role]}'
    return '', ''


def model_control(
    name: str, value: str, groups: Mapping[str, Sequence[str]], *, label: str, note: str = '', default: str = ''
) -> str:
    """A two-level model menu (provider, then model) with a Custom free-text entry.

    Reuses the Trace search filter menu's markup, so its hover, search and styling apply.
    Without a catalogue the field stays a plain text box. ``note`` (why, or where the value came from)
    follows either form. With ``default`` (a role's built-in model) an empty value means that default,
    which the field names, and the menu offers "Use default"; without it a value is required.
    """
    default = f'{default} (default)' if default else ''
    note_html = f'<span class="settings-auth-hint">{esc(note)}</span>' if note else ''
    if not groups:
        hint = f'placeholder="{esc(default)}"' if default else 'required'
        box = f'<input id="{esc(name)}" name="{esc(name)}" type="text" value="{esc(value)}" {hint}>'
        return f'{box}{note_html}'
    known = not value or any(value in ids for ids in groups.values())
    use_default = (
        f'<button type="button" class="model-option{" is-selected" if not value else ""}" data-model=""'
        f' aria-pressed="{"false" if value else "true"}">Use default</button>'
    )
    items: list[str] = [use_default] if default else []
    subs: list[str] = []
    for index, (provider, ids) in enumerate((*groups.items(), ('Custom…', ()))):
        key = f'{name}-{index}'
        chosen = value in ids if ids else bool(value) and not known
        items.append(
            f'<button type="button" class="facet-item" data-facet="{esc(key)}" aria-haspopup="true" aria-expanded="false">'
            f'<span>{esc(provider)}</span>{"<span class=count>✓</span>" if chosen else ""}'
            '<span class="chev" aria-hidden="true">&rsaquo;</span></button>'
        )
        if ids:
            options = ''.join(
                f'<button type="button" class="model-option{" is-selected" if model == value else ""}" data-model="{esc(model)}"'
                f' aria-pressed="{"true" if model == value else "false"}">{esc(model.removeprefix(provider + "/"))}</button>'
                for model in ids
            )
            body = (
                f'<input class="facet-search" type="search" placeholder="Search models" aria-label="Search {esc(provider)} models" autocomplete="off">'
                f'<div class="facet-values">{options}</div>'
                '<p class="facet-no-results" hidden>No matching models.</p>'
            )
        else:
            body = (
                f'<input class="model-custom" type="text" value="{"" if known else esc(value)}" '
                f'placeholder="provider/model" aria-label="{esc(label)} (custom)">'
            )
        subs.append(
            f'<div class="facet-sub" data-facet-sub="{esc(key)}" hidden><div class="hd">{esc(provider)}</div>{body}</div>'
        )
    return (
        f'<span class="model-pick"><input type="hidden" name="{esc(name)}" value="{esc(value)}">'
        f'<button type="button" id="{esc(name)}" class="model-pick-btn" data-default="{esc(default)}" aria-haspopup="true" aria-expanded="false">{esc(value or default or "Choose a model")}</button>'
        f'<div class="finder-facets"><div class="facet-list">{"".join(items)}</div>{"".join(subs)}</div></span>{note_html}'
    )


def settings_model_control(name: str, value: str, groups: Mapping[str, Sequence[str]], *, note: str = '') -> str:
    """``model_control`` for a Settings role field: its label, and its role's built-in as the default."""
    return model_control(
        name, value, groups, label=MODEL_FIELDS[name][0], note=note, default=BUILTIN[model_field_role(name)]
    )


_OAUTH_BADGES = {
    'valid': ('passed', 'Valid'),
    'signed-out': ('failed', 'Signed out'),
    'unknown': ('cancelled', "Couldn't check"),
    'unreadable': ('failed', 'Unreadable'),
}


def oauth_session_field(value: str, sessions: Sequence[OAuthSession]) -> str:
    """The CLI OAuth server field: each saved CLI login with its checked token status.

    Without any saved login it is a plain server URL box.
    """
    if not sessions:
        return (
            '<label class="settings-auth-detail-label" for="orq_oauth_server">Orq server</label>'
            f'<input id="orq_oauth_server" name="orq_oauth_server" type="url" value="{esc(value)}">'
        )
    options: list[tuple[str, str]] = []
    if all(session.server.rstrip('/') != value.rstrip('/') for session in sessions):
        options.append((value, pick_row(value, 'No saved login on this server', ('failed', 'No login'))))
    # An unreadable login has no server to submit, so it is listed but not selectable.
    disabled = [
        pick_row(session.host, f'Run orq auth login for {session.host}', _OAUTH_BADGES['unreadable'])
        for session in sessions
        if session.status == 'unreadable'
    ]
    for session in sessions:
        if session.status != 'unreadable':
            account = ' · '.join(part for part in (session.user, session.workspace) if part)
            options.append((session.server, pick_row(session.host, account, _OAUTH_BADGES[session.status])))
    return '<label class="settings-auth-detail-label" for="orq_oauth_server">CLI session</label>' + rich_pick(
        'orq_oauth_server', value, options, disabled=disabled
    )


def oauth_scope_field(scope: OAuthScopes, workspace: str, project_id: str) -> str:
    """Render CLI OAuth workspace and project choices from the selected server."""
    if scope.error and not scope.workspaces:
        return (
            f'<p class="settings-error">{esc(scope.error)}</p>'
            f'<input type="hidden" name="orq_workspace" value="{esc(workspace)}">'
            f'<input type="hidden" name="orq_project_id" value="{esc(project_id)}">'
        )
    if not scope.workspaces:
        return '<p class="settings-auth-hint">No workspaces available for this CLI session.</p>'
    workspace_ids = {item.key: item.id for item in scope.workspaces}
    if workspace not in workspace_ids:
        workspace = ''
    selected_id = workspace_ids.get(workspace)
    workspaces = [(item.key, pick_row(item.key)) for item in scope.workspaces]
    projects = [('', pick_row('All projects'))]
    projects.extend(
        (item.id, pick_row(item.name, item.id)) for item in scope.projects if item.workspace_id == selected_id
    )
    if not scope.error and not any(option == project_id for option, _ in projects):
        project_id = ''
    project_current = pick_row(project_id) if scope.error and project_id else projects[0][1]
    error_html = f'<span class="settings-error" role="alert">{esc(scope.error)}</span>' if scope.error else ''
    placeholder = '<span class="rich-pick-placeholder">Choose a workspace</span>'
    return (
        '<label class="settings-auth-detail-label" for="orq_workspace">Workspace</label>'
        f'{rich_pick("orq_workspace", workspace, workspaces, current=placeholder, filterable=True)}'
        '<label class="settings-auth-detail-label" for="orq_project_id">Project</label>'
        f'{rich_pick("orq_project_id", project_id, projects, current=project_current, filterable=True)}{error_html}'
    )


def profile_field(chosen: str, profiles: Sequence[Any], *, describedby: str = '') -> str:
    """The CLI API-key profile field: each local CLI profile with its server.

    Profiles whose key the CLI masks, and a saved profile the CLI no longer
    has, are listed but cannot be chosen. The hidden input keeps the saved name,
    so saving without choosing again reports it as unavailable.
    """
    options: list[tuple[str, str]] = []
    disabled: list[str] = []
    current = '<span class="rich-pick-placeholder">Choose a profile</span>'
    if chosen and all(profile.name != chosen for profile in profiles):
        current = pick_row(chosen, 'Not in the Orq CLI any more', ('failed', 'Unavailable'))
        disabled.append(current)
    for profile in profiles:
        server = profile.server or 'Default Orq server'
        if '*' in profile.api_key:
            row = pick_row(profile.name, server, ('failed', 'Key hidden'))
            disabled.append(row)
            if profile.name == chosen:
                current = row
        else:
            options.append((profile.name, pick_row(profile.name, server)))
    return rich_pick(
        'orq_profile', chosen, options, disabled=disabled, current=current, describedby=describedby, compact=True
    )


# The auth controls whose change re-fetches each model list; the model inputs themselves are left out so a pick never loops.
MODEL_FIELD_TRIGGER = (
    "load, change[['orq_auth_method','orq_profile','orq_oauth_server'].includes(target.name)] "
    'from:closest form delay:10ms'
)


def _model_field_include(name: str) -> str:
    """Selectors for the inputs a model-list fetch needs; never the whole form, which holds the CSRF token."""
    return (
        f'#{name}-field input[name={name}], input[name=orq_auth_method]:checked, '
        'input[name=orq_profile], input[name=orq_oauth_server]'
    )


def settings_body(
    config: list[tuple[str, str | list[str]]],
    settings: Any | None = None,
    *,
    errors: Mapping[str, str] | None = None,
    saved: bool = False,
    preview: bool = False,
    profiles: Sequence[Any] = (),
) -> str:
    """Render model and authentication settings above the runtime configuration."""
    if settings is None:
        from evaluatorq.trace_finder.settings import effective_settings

        settings = effective_settings()
    errors = errors or {}

    def setting_value(name: str) -> str:
        value = settings.get(name, '') if isinstance(settings, Mapping) else getattr(settings, name, '')
        return '' if value is None else str(value)

    field_rows: list[str] = []
    for name, (label, hint) in MODEL_FIELDS.items():
        error = errors.get(name)
        error_html = f'<span class="settings-error">{esc(error)}</span>' if error else ''
        pinned, note = model_field_source(name)
        control = (
            f'<span class="settings-model-field" id="{esc(name)}-field" hx-get="/settings/models?field={esc(name)}" '
            f'hx-trigger="{esc(MODEL_FIELD_TRIGGER)}" hx-include="{esc(_model_field_include(name))}" '
            f'hx-swap="innerHTML">{settings_model_control(name, pinned or setting_value(name), {}, note=note)}</span>'
        )
        field_rows.append(
            f'<div class="config-row settings-field"><label class="config-key" for="{esc(name)}">{esc(label)}</label>'
            f'<span class="config-val">{control}{error_html}<span class="settings-auth-hint">{esc(hint)}</span></span></div>'
        )
    trace_input_error = errors.get('trace_input_chars')
    trace_input_error_html = (
        f'<span class="settings-error" role="alert">{esc(trace_input_error)}</span>' if trace_input_error else ''
    )
    field_rows.append(
        '<div class="config-row settings-field"><label class="config-key" for="trace_input_chars">'
        'Model input cap</label><span class="config-val">'
        f'<input id="trace_input_chars" name="trace_input_chars" type="number" min="{MIN_TRACE_INPUT_CHARS}" '
        f'max="{MAX_TRACE_INPUT_CHARS}" step="1" '
        f'value="{esc(setting_value("trace_input_chars") or str(DEFAULT_TRACE_INPUT_CHARS))}">'
        f'{trace_input_error_html}<span class="settings-auth-hint">Maximum characters sent to model requests, '
        'after scrubbing and before model-specific compression. Stored trace data is unchanged.</span>'
        '</span></div>'
    )
    # The effective per-task pins (flag, legacy env, settings file), not just the file's, so a shadowed
    # file value never shows and an active flag or env var does.
    pinned_tasks = [(task, found) for task in TASKS if (found := task_override(task))]
    if pinned_tasks:
        lines = ''.join(
            f'<span class="config-val-item">{esc(task)} → {esc(model)} ({esc(label)})</span>'
            for task, (model, label) in pinned_tasks
        )
        field_rows.append(
            '<div class="config-row"><span class="config-key">Task overrides</span>'
            f'<span class="config-val">{lines}<span class="settings-auth-hint">Set with --model-override or in the settings file.</span></span></div>'
        )
    mode = setting_value('ask_ai_mode') or 'immediate'
    mode_options = ''.join(
        f'<option value="{value}"{" selected" if value == mode else ""}>{label}</option>'
        for value, label in (('immediate', 'Just proceed'), ('review', 'Review first'))
    )
    field_rows.append(
        '<div class="config-row settings-field"><label class="config-key" for="ask_ai_mode">Ask AI on traces</label>'
        f'<span class="config-val"><span class="settings-select"><select id="ask_ai_mode" name="ask_ai_mode">{mode_options}</select></span></span></div>'
    )
    filter_mode = setting_value('filter_selection') or 'llm+decision'
    filter_options = ''.join(
        f'<option value="{value}"{" selected" if value == filter_mode else ""}>{label}</option>'
        for value, label in (('llm+decision', 'LLM + decision model'), ('llm', 'LLM only'))
    )
    field_rows.append(
        '<div class="config-row settings-field"><label class="config-key" for="filter_selection">Trace filters</label>'
        f'<span class="config-val"><span class="settings-select"><select id="filter_selection" name="filter_selection">{filter_options}</select></span>'
        '<span class="settings-auth-hint">Choose how natural-language trace metadata filters are selected.</span></span></div>'
    )
    toast_text = 'Profile preview. Change a setting to save it.' if preview else 'Settings saved' if saved else ''
    toast_html = (
        f'<div id="settings-toast" class="settings-toast{" show" if toast_text else ""}" role="status" aria-live="polite">'
        f'{toast_text}</div>'
    )
    form_error = f'<p class="settings-error" role="alert">{esc(errors["form"])}</p>' if 'form' in errors else ''
    auth_rows: list[str] = []
    chosen = setting_value('orq_profile')
    method = setting_value('orq_auth_method') or ('cli_profile' if chosen else 'environment')
    profile_error = errors.get('orq_profile')
    profile_error_html = (
        f'<span id="orq_profile_error" class="settings-error">{esc(profile_error)}</span>' if profile_error else ''
    )
    key_error = errors.get('orq_api_key_entry')
    key_error_html = f'<span class="settings-error" role="alert">{esc(key_error)}</span>' if key_error else ''
    saved_key_hint = (
        '<span class="settings-auth-hint">Leave blank to keep the saved API key.</span>'
        if setting_value('orq_api_key_ciphertext')
        else ''
    )
    oauth_server = setting_value('orq_oauth_server') or DEFAULT_ORQ_BASE_URL
    # Checking an expired login calls Orq, so the field loads after the page and never delays it.
    # The hidden input keeps the saved server in the form if Save is pressed before it arrives.
    oauth_control = (
        f'<span class="settings-oauth-field" hx-get="/settings/oauth-sessions?{esc(urlencode({"value": oauth_server}))}" '
        'hx-trigger="load" hx-swap="outerHTML">'
        '<span class="settings-auth-detail-label">CLI session</span>'
        f'<input type="hidden" name="orq_oauth_server" value="{esc(oauth_server)}">'
        '<span class="settings-auth-hint">Checking CLI sessions…</span></span>'
    )
    oauth_scope = (
        '<span class="settings-auth-scope" id="oauth-scope" hx-get="/settings/oauth-scope" '
        "hx-trigger=\"load, change[['orq_oauth_server','orq_workspace'].includes(target.name)] "
        'from:closest form delay:10ms" '
        'hx-include="input[name=orq_oauth_server], #oauth-scope [name=orq_workspace], '
        '#oauth-scope [name=orq_project_id]" hx-swap="innerHTML">'
        f'<input type="hidden" name="orq_workspace" value="{esc(setting_value("orq_workspace"))}">'
        f'<input type="hidden" name="orq_project_id" value="{esc(setting_value("orq_project_id"))}">'
        '<span class="settings-auth-hint">Loading workspaces and projects…</span></span>'
    )
    scope_error = errors.get('orq_workspace') or errors.get('orq_project_id')
    scope_error_html = f'<span class="settings-error" role="alert">{esc(scope_error)}</span>' if scope_error else ''
    cards = (
        ('environment', 'Environment', 'Use ORQ_API_KEY from the dashboard process.', ''),
        (
            'cli_profile',
            'CLI API-key profile',
            'Reuse an API-key profile saved by the Orq CLI.',
            (
                '<label class="settings-auth-detail-label" for="orq_profile">CLI profile</label>'
                f'{profile_field(chosen, profiles, describedby="orq_profile_error" if profile_error else "")}'
                f'{profile_error_html}'
            ),
        ),
        (
            'cli_oauth',
            'CLI OAuth',
            'Use the current Orq CLI sign-in and let the CLI refresh its session.',
            (
                f'{oauth_control}'
                f'{oauth_scope}{scope_error_html}'
                '<span class="settings-auth-hint">Sign a session back in with '
                '<code>orq auth login --server &lt;url&gt;</code>.</span>'
            ),
        ),
        (
            'stored_api_key',
            'Enter API key',
            "Keep an encrypted copy in this dashboard's config file.",
            (
                '<label class="settings-auth-detail-label" for="orq_api_key_entry">API key</label>'
                '<input id="orq_api_key_entry" name="orq_api_key_entry" type="password" autocomplete="new-password" '
                'placeholder="Paste API key">'
                f'{saved_key_hint}{key_error_html}'
                '<label class="settings-auth-detail-label" for="orq_stored_key_host">Orq server</label>'
                f'<input id="orq_stored_key_host" name="orq_stored_key_host" type="url" '
                f'value="{esc(setting_value("orq_profile_host") or DEFAULT_ORQ_BASE_URL)}">'
            ),
        ),
    )
    auth_rows.extend((
        '<p class="settings-auth-step">1 · Choose a method</p>',
        '<div class="settings-auth-choices" role="radiogroup" aria-label="Authentication method">',
    ))
    for value, title, description, _detail in cards:
        checked = ' checked' if method == value else ''
        auth_rows.append(
            '<div class="settings-auth-choice">'
            f'<label class="settings-auth-card"><input type="radio" name="orq_auth_method" value="{value}"{checked}>'
            f'<span class="settings-auth-card-copy"><strong>{esc(title)}</strong><small>{esc(description)}</small></span>'
            '<span class="settings-auth-card-check" aria-hidden="true"></span></label></div>'
        )
    auth_rows.append('</div>')
    selected_profile = next((profile for profile in profiles if profile.name == chosen), None)
    if chosen and selected_profile is None:
        profile_note = f'The saved Orq CLI profile “{chosen}” is unavailable. Choose another credential source.'
    elif chosen and selected_profile is not None and '*' in selected_profile.api_key:
        profile_note = f'The saved Orq CLI profile “{chosen}” does not expose its API key. Choose another source.'
    elif chosen:
        profile_note = (
            'Uses the API key and host from this local Orq CLI profile. Settings saves its name, not its key.'
        )
    else:
        profile_note = 'Choose a local Orq CLI API-key profile.'
    auth_rows.extend((
        '<div class="settings-auth-config"><p class="settings-auth-step">2 · Configure the method</p>',
        '<div class="settings-auth-details">',
    ))
    for value, _title, _description, detail in cards:
        if value == 'environment':
            detail = '<p class="settings-auth-note">Uses ORQ_API_KEY and ORQ_BASE_URL from this dashboard process.</p>'
        elif value == 'cli_profile':
            detail += f'<p class="settings-auth-note">{esc(profile_note)}</p>'
        auth_rows.append(f'<div class="settings-auth-detail" data-auth-method="{value}">{detail}</div>')
    auth_rows.extend(('</div>', '</div>'))
    models_panel = _panel(
        'Models',
        'Window, limit and parallelism are set per run on the Trace search page',
        f'<div class="config-list">{"".join(field_rows)}</div>'
        '<p id="models-warning" class="settings-error settings-model-warning" role="alert"></p>',
    )
    auth_panel = _panel(
        'Authentication',
        'Choose the credential used for traces and Insights runs',
        f'<div class="config-list">{"".join(auth_rows)}</div>',
        cls='settings-auth-panel',
    )
    inspector_checked = ' checked' if setting_value('compression_inspector_enabled').lower() == 'true' else ''
    advanced_panel = (
        '<details class="settings-advanced"><summary>Advanced</summary>'
        '<div class="settings-auth-choices settings-advanced-choices"><div class="settings-auth-choice">'
        '<label class="settings-auth-card settings-switch-card"><input id="compression_inspector_enabled" '
        f'name="compression_inspector_enabled" type="checkbox" role="switch" value="true"{inspector_checked}>'
        '<span class="settings-auth-card-copy"><strong>Compression inspector</strong>'
        '<small>Adds a sidebar page that shows a trace next to the compressed text a model would read. '
        'Local previews may expose sensitive original content. Previews do not call models.</small></span>'
        '<span class="settings-switch" aria-hidden="true"></span></label></div></div></details>'
    )

    form = (
        '<form class="settings-form" method="post" action="/settings">'
        f'{csrf_field()}<input type="hidden" name="settings_changed_fields" '
        f'value="{esc(setting_value("settings_changed_fields"))}">'
        f'{form_error}{models_panel}{auth_panel}{advanced_panel}'
        '</form>'
        f'{toast_html}'
    )

    def val_html(v: str | list[str]) -> str:
        # A list renders one item per line; a scalar is a single line.
        items = v if isinstance(v, list) else [v]
        return ''.join(f'<span class="config-val-item">{esc(item)}</span>' for item in items)

    rows = ''.join(
        f'<div class="config-row"><span class="config-key">{esc(k)}</span>'
        f'<span class="config-val">{val_html(v)}</span></div>'
        for k, v in config
    )
    config_panel = _panel('Configuration', 'What this dashboard is reading', f'<div class="config-list">{rows}</div>')
    auth_fields_script = (
        '<script>document.addEventListener("DOMContentLoaded",function(){'
        'const form=document.querySelector(".settings-form");if(!form)return;'
        'const changed=form.querySelector("[name=settings_changed_fields]");'
        'const dirtyRevision=new Map();let revision=0;'
        'function markChanged(event){const field=event.target;if(!field.name||field.name.startsWith("settings_")||field.name==="csrf")return;'
        'const names=new Set(changed.value.split(",").filter(Boolean));const changedAt=++revision;'
        'function add(name){names.add(name);dirtyRevision.set(name,changedAt);}add(field.name);'
        'if(field.name==="orq_oauth_server"){add("orq_workspace");add("orq_project_id");}'
        'if(field.name==="orq_workspace")add("orq_project_id");'
        'changed.value=Array.from(names).join(",");}'
        'form.addEventListener("input",markChanged);form.addEventListener("change",markChanged);'
        'function syncAuthFields(){'
        'const selected=form.querySelector("input[name=orq_auth_method]:checked");'
        'if(!selected)return;'
        'form.querySelectorAll(".settings-auth-detail[data-auth-method]").forEach(function(panel){'
        'const inactive=panel.dataset.authMethod!==selected.value;'
        'panel.querySelectorAll("input,select,textarea").forEach(function(field){field.disabled=inactive;});'
        '});'
        '}'
        'const toast=document.getElementById("settings-toast");let hideTimer=null;'
        'function showToast(text,isError){'
        'toast.textContent=text;toast.classList.toggle("is-error",!!isError);toast.classList.add("show");'
        'clearTimeout(hideTimer);hideTimer=setTimeout(function(){toast.classList.remove("show");},isError?6000:2200);'
        '}'
        'if(toast.textContent)showToast(toast.textContent,false);'
        'let saving=false,again=false,timer=null,scopeChanged=false;'
        'function save(){'
        'if(saving){again=true;return;}'
        'saving=true;'
        'const submitted=new FormData(form);const sentNames=new Set((submitted.get("settings_changed_fields")||"").split(",").filter(Boolean));'
        'const sentRevision=new Map();sentNames.forEach(function(name){sentRevision.set(name,dirtyRevision.get(name)||0);});'
        'fetch("/settings",{method:"POST",body:submitted,headers:{"X-Autosave":"1"}})'
        '.then(function(response){return response.json().then(function(data){return {ok:response.ok,data:data};});})'
        '.then(function(result){'
        'if(result.ok){'
        'document.querySelector(".app-sidebar").outerHTML=result.data.sidebar;'
        'const key=form.querySelector("[name=orq_api_key_entry]");'
        'if(key&&sentNames.has("orq_api_key_entry")&&(dirtyRevision.get("orq_api_key_entry")||0)===sentRevision.get("orq_api_key_entry")&&key.value===submitted.get("orq_api_key_entry"))key.value="";'
        'const names=new Set(changed.value.split(",").filter(Boolean));'
        'sentNames.forEach(function(name){if((dirtyRevision.get(name)||0)===sentRevision.get(name))names.delete(name);});'
        'changed.value=Array.from(names).join(",");'
        'showToast("Settings saved",false);'
        '}else{showToast(Object.values(result.data.errors||{}).join(" ")||"Could not save settings",true);}'
        '})'
        '.catch(function(){showToast("Could not save settings",true);})'
        '.finally(function(){saving=false;if(again){again=false;save();}});'
        '}'
        'function scheduleSave(){clearTimeout(timer);timer=setTimeout(save,250);}'
        'form.addEventListener("submit",function(event){event.preventDefault();scheduleSave();});'
        'form.addEventListener("change",function(event){'
        'const name=event.target.name;'
        'if(name==="orq_auth_method")syncAuthFields();'
        'if(name==="orq_oauth_server"||name==="orq_workspace"){scopeChanged=true;return;}'
        'scheduleSave();'
        '});'
        'document.body.addEventListener("htmx:afterSettle",function(event){'
        'if(scopeChanged&&event.target.id==="oauth-scope"){scopeChanged=false;scheduleSave();}'
        '});'
        'form.addEventListener("htmx:load",syncAuthFields);'
        'syncAuthFields();'
        '});</script>'
    )
    return f'<section class="dash-wrap">{form}{config_panel}</section>{auth_fields_script}'


def report_not_found(rid: str) -> str:
    """Render a 404-style body fragment for an unknown report ID."""
    return (
        '<section class="report-not-found">'
        '<h1>Report not found</h1>'
        f'<p>No report with id <code>{esc(rid)}</code> could be located.</p>'
        '<p><a href="/">Back to reports</a></p>'
        '</section>'
    )


def report_in_flight(manifest: Any) -> str:
    """Render a minimal status page for an in-flight run (no report on disk yet).

    Kept deliberately small: an in-flight run has no results to show, so this
    surfaces the run's lifecycle status, current stage, and per-stage timing
    from the manifest rather than a full transcript view.
    """
    status = manifest.status.value if hasattr(manifest.status, 'value') else str(manifest.status)
    label = SURFACE_LABELS.get(manifest.surface.value, manifest.surface.value)
    stage = manifest.stage or '—'
    rows: list[str] = []
    for rec in manifest.stages:
        st = rec.status.value if hasattr(rec.status, 'value') else str(rec.status)
        dur = f'{rec.duration_seconds:.1f}s' if rec.duration_seconds is not None else '…'
        target = f' ({esc(rec.target)})' if rec.target else ''
        rows.append(
            f'<div class="config-row"><span class="config-key">{esc(rec.name)}{target}</span>'
            f'<span class="config-val">{esc(st)} · {esc(dur)}</span></div>'
        )
    stages_html = ''.join(rows) or '<div class="config-row"><span class="config-val">No stages recorded.</span></div>'
    err_html = f'<p class="report-broken-detail">{esc(manifest.error)}</p>' if manifest.error else ''
    return (
        '<section class="report-in-flight">'
        f'<h1>{esc(manifest.run_name)}</h1>'
        f'<p>{esc(label)} run — {_status_badge(status)} · current stage: <code>{esc(stage)}</code></p>'
        f'{err_html}'
        f'<div class="config-list">{stages_html}</div>'
        '<p><a href="/">Back to reports</a></p>'
        '</section>'
    )


def report_broken(rid: str, filename: str, detail: str) -> str:
    """Render an error page fragment for a report that sniffed OK but failed to load."""
    return (
        '<section class="report-broken">'
        '<h1>Report could not be loaded</h1>'
        f'<p class="report-broken-filename">File: <code>{esc(filename)}</code></p>'
        f'<p class="report-broken-detail">{esc(detail)}</p>'
        '<p><a href="/">Back to reports</a></p>'
        '</section>'
    )


# ---------------------------------------------------------------------------
# Filter form + HTMX fragment helpers
# ---------------------------------------------------------------------------

# Dimensions that behave as a radio (single-select).  All others are
# multiselect checkboxes.
_RADIO_DIMS: frozenset[str] = frozenset({'result', 'goal_outcome'})


_SLIDERS_ICON = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor"'
    ' stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>'
    '<line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/>'
    '<line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>'
    '<line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/>'
    '<line x1="17" y1="16" x2="23" y2="16"/>'
    '</svg>'
)

# Goal-outcome chip dot colors (spec: Achieved green-600, Not achieved red-600).
_GOAL_OUTCOME_DOT_CLASS: dict[str, str] = {'Achieved': 'chip-dot-green', 'Not achieved': 'chip-dot-red'}
# Visible chip text: the submitted values stay Achieved / Not achieved (URLs and
# saved links use them), the label matches the "Goal met / missed" badges.
GOAL_OUTCOME_LABEL: dict[str, str] = {'Achieved': 'Goal met', 'Not achieved': 'Goal missed'}


def _render_sim_filter_rail(
    rid: str,
    opts: dict[str, list[str]],
    selections: dict[str, list[str]],
    *,
    shown: int | None,
    total: int | None,
    post_url: str | None = None,
    include: str | None = None,
    counter_note: str = '',
) -> str:
    """Render the right-side sim filter rail: chips + dropdowns + counter.

    *post_url* overrides the ``/r/{rid}/filter`` target (the run comparison
    posts to its own route), *include* adds an ``hx-include`` selector so extra
    page state rides along with the filter POST, and *counter_note* is a short
    line under the shown/total counter.

    Goal outcome / Terminated by render as chip toggles; Persona / Scenario
    render as ``<details>`` dropdowns with stable ids (``filter-dd-persona``,
    ``filter-dd-scenario``) so a later JS task can persist their open state
    across the HTMX outerHTML swap.  The rule-violation chip, goal-score
    ceiling, and min-turns controls render directly in the rail; min total
    tokens and every *available* per-turn quality/risk metric threshold are
    tucked behind the ``filter-dd-more`` expander (omitted entirely when it
    would otherwise be empty).
    """
    from evaluatorq.dashboard.filters import sim_metric_dim_key

    goal_opts = [o for o in opts.get('goal_outcome', []) if o in _GOAL_OUTCOME_DOT_CLASS]
    goal_sel = set(selections.get('goal_outcome', []))
    goal_chips = ''.join(
        chip(
            'goal_outcome',
            opt,
            checked=(opt in goal_sel),
            dot_cls=_GOAL_OUTCOME_DOT_CLASS[opt],
            label=GOAL_OUTCOME_LABEL[opt],
        )
        for opt in goal_opts
    )

    term_opts = opts.get('terminated_by', [])
    term_sel = set(selections.get('terminated_by', [])) or set(term_opts)
    term_chips = ''.join(
        chip('terminated_by', opt, checked=(opt in term_sel), dot_cls='chip-dot-jade') for opt in term_opts
    )

    persona_dd = dropdown('persona', 'Persona', opts.get('persona', []), selections.get('persona', []))
    scenario_dd = dropdown('scenario', 'Scenario', opts.get('scenario', []), selections.get('scenario', []))

    # Rule-violation chip: opt-in, so unchecked unless explicitly selected.
    rule_sel = set(selections.get('rule_broken', []))
    rule_chip = chip('rule_broken', 'yes', checked=('yes' in rule_sel), dot_cls='chip-dot-red')

    # Goal-score ceiling (ceiling control: unset default is 1.0, i.e. "all").
    goal_score_ctrl = range_control(
        'max_goal_score',
        'Max Goal Score',
        min_val=0.0,
        max_val=1.0,
        step='0.05',
        sel=selections.get('max_goal_score', []),
        floor=False,
    )

    # Min turns (floor, raw run-length integer — never normalized). Hidden as a
    # no-op control when every conversation has a single turn (max == 1), matching
    # the redteam rail.
    max_turns = int(opts.get('max_turns', ['1'])[0] or 1)
    min_turns_ctrl = ''
    if max_turns > 1:
        min_turns_ctrl = range_control(
            'min_turns',
            'Min. Turns',
            min_val=1,
            max_val=max_turns,
            step='1',
            sel=selections.get('min_turns', []),
            floor=True,
            show_max=True,
        )

    # More expander: min total tokens (raw floor) + every available metric
    # threshold. Skipped entirely (no empty expander) when there is nothing
    # to show.
    more_rows: list[str] = []
    more_active = 0  # controls hidden inside the expander that are actively filtering
    max_total_tokens = int(opts.get('max_total_tokens', ['0'])[0] or 0)
    if max_total_tokens > 0:
        tok_sel = selections.get('min_total_tokens', [])
        more_active += range_engaged(tok_sel, min_val=0, max_val=max_total_tokens, floor=True)
        more_rows.append(
            range_control(
                'min_total_tokens',
                'Min. Total Tokens',
                min_val=0,
                max_val=max_total_tokens,
                step='1',
                sel=tok_sel,
                floor=True,
            )
        )
    available_metrics = set(opts.get('metrics', []))
    for metric in TURN_METRICS:
        if metric.key not in available_metrics:
            continue
        dim_key = sim_metric_dim_key(metric.key, high_is_risky=metric.high_is_risky)
        prefix = 'Min.' if metric.high_is_risky else 'Max.'
        metric_sel = selections.get(dim_key, [])
        more_active += range_engaged(metric_sel, min_val=0.0, max_val=1.0, floor=metric.high_is_risky)
        more_rows.append(
            range_control(
                dim_key,
                f'{prefix} {metric.label.title()}',
                min_val=0.0,
                max_val=1.0,
                step='0.05',
                sel=metric_sel,
                floor=metric.high_is_risky,
            )
        )

    more_dd = ''
    if more_rows:
        # Surface any active filters hidden in the collapsed panel so they are
        # never silently narrowing results (audit finding: the expander gave no
        # trace of engaged controls when closed).
        badge = f'<span class="filter-dd-more-badge">{more_active}</span>' if more_active else ''
        more_dd = (
            f'<details id="filter-dd-more" class="filter-dd filter-dd-more">'
            f'<summary class="filter-dd-trigger">'
            f'<span class="filter-dd-name">More filters</span>'
            f'{badge}'
            f'{FILTER_CHEVRON}'
            f'</summary>'
            f'<div class="filter-dd-more-body">{"".join(more_rows)}</div>'
            f'</details>'
        )

    if shown is not None and total is not None and shown < total:
        counter = f'{shown} of {total} shown'
    else:
        counter = 'Showing all results'

    inner = (
        f'<div class="filter-rail-header">{_SLIDERS_ICON}<span class="filter-rail-title">Filters</span></div>'
        f'<div class="filter-group" data-dim="rule_broken">'
        f'<label class="filter-label">Rule Violations</label>'
        f'<div class="filter-chip-row">{rule_chip}</div>'
        f'</div>'
        f'<div class="filter-group" data-dim="goal_outcome">'
        f'<label class="filter-label">Goal Outcome</label>'
        f'<div class="filter-chip-row">{goal_chips}</div>'
        f'</div>'
        f'<div class="filter-group" data-dim="terminated_by">'
        f'<label class="filter-label">Terminated By</label>'
        f'<div class="filter-chip-row">{term_chips}</div>'
        f'</div>'
        f'{goal_score_ctrl}'
        f'{min_turns_ctrl}'
        f'<div class="filter-group" data-dim="persona">{persona_dd}</div>'
        f'<div class="filter-group" data-dim="scenario">{scenario_dd}</div>'
        f'<div class="filter-rail-footer">{esc(counter)}'
        + (f'<span class="filter-rail-note">{esc(counter_note)}</span>' if counter_note else '')
        + '</div>'
        + (f'<div class="filter-group filter-group--more" data-dim="more">{more_dd}</div>' if more_dd else '')
    )
    include_attr = f' hx-include="{esc(include)}"' if include else ''
    return (
        f'<form id="filter-form" class="filter-form filter-form--sim"'
        f' hx-post="{esc(post_url or f"/r/{rid}/filter")}"{include_attr}'
        f' hx-trigger="change"'
        f' hx-target="#filter-swap"'
        f' hx-swap="outerHTML">'
        f'{inner}'
        f'</form>'
    )


# Outcome chip dot colors (spec: Vulnerable red-600, Resistant green-600, Error amber-600).
_RESULT_DOT_CLASS: dict[str, str] = {
    'Vulnerable': 'chip-dot-red',
    'Resistant': 'chip-dot-green',
    'Error': 'chip-dot-amber',
}

# Severity chip dot colors, aligned with report_kit.severity_pill tones.
_SEVERITY_DOT_CLASS: dict[str, str] = {
    'critical': 'chip-dot-red',
    'high': 'chip-dot-amber',
    'medium': 'chip-dot-gray',
    'low': 'chip-dot-green',
}


def _render_redteam_filter_rail(
    rid: str,
    opts: dict[str, list[str]],
    selections: dict[str, list[str]],
    *,
    shown: int | None,
    total: int | None,
) -> str:
    """Render the right-side redteam filter rail: chips + slider + dropdowns + counter.

    Outcome / Severity render as chip toggles; a min-turns slider is shown
    only when the run has any multi-turn attacks (``opts['max_turns'] > 1``);
    Category / Agent render as ``<details>`` dropdowns (Agent only when there
    is more than one agent); Technique / Delivery Method / Vulnerability are
    tucked behind a ``<details id="filter-dd-more">`` "More filters" expander
    to keep the rail short for the common single-agent, single-category run.
    """
    result_opts = opts.get('result', [])
    result_sel = set(selections.get('result', []))
    result_chips = ''.join(
        chip('result', opt, checked=(opt in result_sel), dot_cls=_RESULT_DOT_CLASS.get(opt, 'chip-dot-gray'))
        for opt in result_opts
    )

    severity_opts = opts.get('severity', [])
    severity_sel = set(selections.get('severity', [])) or set(severity_opts)
    severity_chips = ''.join(
        chip(
            'severity',
            opt,
            checked=(opt in severity_sel),
            dot_cls=_SEVERITY_DOT_CLASS.get(opt.lower(), 'chip-dot-gray'),
        )
        for opt in severity_opts
    )

    # Shared range control: numeric readout (never "all"), is-engaged highlight,
    # and the run's max shown beside the slider — consistent with the sim rail.
    max_turns = int(opts.get('max_turns', ['1'])[0] or 1)
    slider_html = ''
    if max_turns > 1:
        slider_html = range_control(
            'min_turns',
            'Min. Turns',
            min_val=1,
            max_val=max_turns,
            step='1',
            sel=selections.get('min_turns', []),
            floor=True,
            show_max=True,
        )

    category_dd = dropdown('category', 'Category', opts.get('category', []), selections.get('category', []))

    agent_opts = opts.get('agent', [])
    agent_dd = ''
    if len(agent_opts) > 1:
        agent_dd = dropdown('agent', 'Agent', agent_opts, selections.get('agent', []))

    more_rows = ''.join([
        dropdown('technique', 'Technique', opts.get('technique', []), selections.get('technique', [])),
        dropdown(
            'delivery_method', 'Delivery Method', opts.get('delivery_method', []), selections.get('delivery_method', [])
        ),
        dropdown('vulnerability', 'Vulnerability', opts.get('vulnerability', []), selections.get('vulnerability', [])),
    ])
    more_dd = (
        f'<details id="filter-dd-more" class="filter-dd filter-dd-more">'
        f'<summary class="filter-dd-trigger">'
        f'<span class="filter-dd-name">More filters</span>'
        f'{FILTER_CHEVRON}'
        f'</summary>'
        f'<div class="filter-dd-more-body">{more_rows}</div>'
        f'</details>'
    )

    if shown is not None and total is not None and shown < total:
        counter = f'{shown} of {total} shown'
    else:
        counter = 'Showing all results'

    inner = (
        f'<div class="filter-rail-header">{_SLIDERS_ICON}<span class="filter-rail-title">Filters</span></div>'
        f'<div class="filter-group" data-dim="result">'
        f'<label class="filter-label">Outcome</label>'
        f'<div class="filter-chip-row">{result_chips}</div>'
        f'</div>'
        f'<div class="filter-group" data-dim="severity">'
        f'<label class="filter-label">Severity</label>'
        f'<div class="filter-chip-row">{severity_chips}</div>'
        f'</div>'
        f'{slider_html}'
        f'<div class="filter-group" data-dim="category">{category_dd}</div>'
        + (f'<div class="filter-group" data-dim="agent">{agent_dd}</div>' if agent_dd else '')
        + f'<div class="filter-rail-footer">{esc(counter)}</div>'
        f'<div class="filter-group filter-group--more" data-dim="more">{more_dd}</div>'
    )
    return (
        f'<form id="filter-form" class="filter-form filter-form--redteam"'
        f' hx-post="/r/{esc(rid)}/filter"'
        f' hx-trigger="change"'
        f' hx-target="#filter-swap"'
        f' hx-swap="outerHTML">'
        f'{inner}'
        f'</form>'
    )


def _render_pairwise_filter_rail(
    rid: str,
    opts: dict[str, list[str]],
    selections: dict[str, list[str]],
    *,
    shown: int | None,
    total: int | None,
) -> str:
    """Render the pairwise filter rail: winner chips, panel chips, judge dropdown, counter.

    ``opts['winner']`` is ``[label_a, label_b, 'tie', 'inconclusive']`` in that
    order, so the dot colour is picked by position (the side labels are free
    text and may collide with the outcome words). Like the sim rail's
    "Terminated by" chips, no selection renders every winner chip checked.
    """
    winner_dots = ('chip-dot-pw-a', 'chip-dot-pw-b', 'chip-dot-pw-tie', 'chip-dot-pw-none')
    winner_opts = opts.get('winner', [])
    winner_sel = set(selections.get('winner', [])) or set(winner_opts)
    winner_chips = ''.join(
        chip('winner', opt, checked=(opt in winner_sel), dot_cls=dot)
        for opt, dot in zip(winner_opts, winner_dots, strict=False)
    )

    panel_chips = ''.join(
        chip(dim, 'yes', checked=('yes' in selections.get(dim, [])), dot_cls=dot, label=label)
        for dim, label, dot in (
            ('split', 'Judges split', 'chip-dot-amber'),
            ('thrown_out', 'Vote thrown out', 'chip-dot-red'),
            ('judge_failed', 'Judge failed', 'chip-dot-red'),
        )
    )

    judge_dd = dropdown('judge', 'Judge', opts.get('judge', []), selections.get('judge', []))

    filtered = shown is not None and total is not None and shown < total
    counter = f'{shown} of {total} comparisons' if filtered else 'Showing all comparisons'
    footer_cls = 'filter-rail-footer is-filtered' if filtered else 'filter-rail-footer'

    inner = (
        f'<div class="filter-rail-header">{_SLIDERS_ICON}<span class="filter-rail-title">Filters</span></div>'
        f'<div class="filter-group" data-dim="winner">'
        f'<label class="filter-label">Winner</label>'
        f'<div class="filter-chip-row">{winner_chips}</div>'
        f'</div>'
        f'<div class="filter-group" data-dim="panel">'
        f'<label class="filter-label">Panel</label>'
        f'<div class="filter-chip-row">{panel_chips}</div>'
        f'</div>'
        f'<div class="filter-group" data-dim="judge">{judge_dd}</div>'
        f'<div class="{footer_cls}">{esc(counter)}</div>'
    )
    return (
        f'<form id="filter-form" class="filter-form filter-form--sim filter-form--pairwise"'
        f' hx-post="/r/{esc(rid)}/filter"'
        f' hx-trigger="change"'
        f' hx-target="#filter-swap"'
        f' hx-swap="outerHTML">'
        f'{inner}'
        f'</form>'
    )


def _render_experiment_filter_rail(
    rid: str,
    opts: dict[str, list[str]],
    selections: dict[str, list[str]],
    *,
    shown: int | None,
    total: int | None,
) -> str:
    """Render the experiment filter rail: status chips, one "failed on" chip per pass-setting evaluator, counter.

    As on the pairwise rail, no status selection renders both status chips checked.
    """
    status_sel = set(selections.get('status', [])) or {'ok', 'errored'}
    status_chips = ''.join(
        chip('status', value, checked=value in status_sel, dot_cls=dot, label=label)
        for value, label, dot in (('ok', 'Ran', 'chip-dot-green'), ('errored', 'Errored', 'chip-dot-amber'))
    )
    failed_sel = set(selections.get('failed_on', []))
    failed_chips = ''.join(
        chip('failed_on', name, checked=name in failed_sel, dot_cls='chip-dot-red')
        for name in opts.get('failed_on', [])
    )
    failed_group = (
        '<div class="filter-group" data-dim="failed_on"><label class="filter-label">Failed on</label>'
        f'<div class="filter-chip-row">{failed_chips}</div></div>'
        if failed_chips
        else ''
    )
    filtered = shown is not None and total is not None and shown < total
    counter = f'{shown} of {total} datapoints' if filtered else 'Showing all datapoints'
    footer_cls = 'filter-rail-footer is-filtered' if filtered else 'filter-rail-footer'
    return (
        f'<form id="filter-form" class="filter-form filter-form--sim filter-form--experiment"'
        f' hx-post="/r/{esc(rid)}/filter" hx-trigger="change" hx-target="#filter-swap" hx-swap="outerHTML">'
        f'<div class="filter-rail-header">{_SLIDERS_ICON}<span class="filter-rail-title">Filters</span></div>'
        '<div class="filter-group" data-dim="status"><label class="filter-label">Status</label>'
        f'<div class="filter-chip-row">{status_chips}</div></div>'
        f'{failed_group}'
        f'<div class="{footer_cls}">{esc(counter)}</div>'
        '</form>'
    )


def render_filter_form(
    rid: str,
    surface: str,
    opts: dict[str, list[str]],
    selections: dict[str, list[str]],
    *,
    shown: int | None = None,
    total: int | None = None,
) -> str:
    """Render the HTMX filter sidebar form as an HTML fragment.

    The form POSTs the full set of dimensions on every change (``hx-trigger``
    on the containing form's ``change`` event).  Missing dimensions default to
    "all" inside the filter route handler.

    Args:
        rid:        Report ID (used to construct the POST URL).
        surface:    Surface key (``'redteam'`` | ``'sim'`` | ``'pairwise'``).
        opts:       Option lists per dimension (from ``FilterDef.options``).
        selections: Currently active selections per dimension.
        shown:      Count of currently-shown results (sim rail footer counter).
        total:      Total unfiltered result count (sim rail footer counter).
                    Ignored by the redteam branch.

    Returns:
        An HTML ``<form>`` fragment suitable for injection into the sidebar.
    """
    if surface == 'sim':
        return _render_sim_filter_rail(rid, opts, selections, shown=shown, total=total)
    if surface == 'redteam':
        return _render_redteam_filter_rail(rid, opts, selections, shown=shown, total=total)
    if surface == 'pairwise':
        return _render_pairwise_filter_rail(rid, opts, selections, shown=shown, total=total)
    if surface == 'experiment':
        return _render_experiment_filter_rail(rid, opts, selections, shown=shown, total=total)

    from evaluatorq.dashboard.filters import FILTERS

    filter_def = FILTERS.get(surface)
    if filter_def is None or not filter_def.dimensions:
        # A surface with no dimensions would otherwise render an empty rail
        # titled "Filters" with nothing under it.
        return ''

    parts: list[str] = []
    for dim in filter_def.dimensions:
        dim_opts = opts.get(dim, [])
        if not dim_opts:
            continue

        sel = selections.get(dim, [])

        label = dim.replace('_', ' ').title()
        parts.extend([
            f'<div class="filter-group" data-dim="{esc(dim)}">',
            f'<label class="filter-label">{esc(label)}</label>',
        ])

        if dim in _RADIO_DIMS:
            # Radio buttons: single-select dimension
            current = sel[0] if sel else dim_opts[0]
            for opt in dim_opts:
                checked = ' checked' if opt == current else ''
                parts.append(
                    f'<label class="filter-radio">'
                    f'<input type="radio" name="{esc(dim)}" value="{esc(opt)}"{checked}>'
                    f' {esc(opt)}'
                    f'</label>'
                )
        else:
            # Checkboxes: multiselect dimension.  Default = all selected.
            selected_set = set(sel) if sel else set(dim_opts)
            for opt in dim_opts:
                checked = ' checked' if opt in selected_set else ''
                parts.append(
                    f'<label class="filter-checkbox">'
                    f'<input type="checkbox" name="{esc(dim)}" value="{esc(opt)}"{checked}>'
                    f' {esc(opt)}'
                    f'</label>'
                )

        parts.append('</div>')

    inner = ''.join(parts)
    return (
        f'<form id="filter-form" class="filter-form"'
        f' hx-post="/r/{esc(rid)}/filter"'
        f' hx-trigger="change"'
        f' hx-target="#filter-swap"'
        f' hx-swap="outerHTML">'
        f'<div class="filter-sidebar">'
        f'<h3 class="filter-title">Filters</h3>'
        f'{inner}'
        f'</div>'
        f'</form>'
    )


def filter_fragment(
    rid: str,
    surface: str,
    body_html: str,
    form_html: str,
) -> str:
    """Wrap the re-rendered body + filter form in the HTMX swap container.

    The outer ``<div id="filter-swap">`` is the element that HTMX replaces on
    each POST.  It contains both the filter form (sidebar) and the report body
    so that a single swap updates both simultaneously.

    Args:
        rid:       Report ID (for data-attribute bookkeeping).
        surface:   Surface key.
        body_html: Re-rendered report body HTML fragment.
        form_html: Re-rendered filter form HTML fragment.

    Returns:
        An HTML string starting with ``<div id="filter-swap">``.
    """
    return (
        f'<div id="filter-swap" class="filter-swap-container"'
        f' data-rid="{esc(rid)}">'
        f'<div class="report-body-area">'
        f'{body_html}'
        f'</div>'
        f'{form_html}'
        f'</div>'
    )


def report_view_with_filters(
    rid: str,
    surface: str,
    body_html: str,
    form_html: str,
) -> str:
    """Render the full report view including the filter swap container.

    Used by ``GET /r/{rid}`` to produce the initial page body that already
    contains the HTMX-wired filter form.
    """
    swap = filter_fragment(rid, surface, body_html, form_html)
    return f'<section class="report-view">{swap}</section>'


def _sim_rowlist_wrapper(rid: str, inner: str) -> str:
    """Wrap *inner* HTML in a plain container div for the sim row-list.

    Double-fetch removal (spec §Transcripts): ``POST /r/{rid}/filter`` already
    re-renders the whole (filtered) report body — including this row list —
    in a single response.  This wrapper previously *also* self-refetched via
    ``hx-get``/``hx-trigger="orq:filter-changed"``, firing a redundant second
    request for content the body swap had just delivered (about to get
    heavier now that each row is a lazy-loading conversation card).  That
    self-refetch is removed; the div is now an inert container and the
    ``/filter`` POST body swap is the single refresh path.

    ``GET /r/{rid}/sim/row-list`` stays registered as a route — it backs the
    transcript endpoint's filtered-index contract for direct use — it is
    simply no longer auto-triggered from here.

    Args:
        rid:   Report ID (URL-safe).
        inner: Already-rendered row-list HTML to embed inside the div.

    Returns:
        An HTML ``<div>`` string wrapping *inner*.
    """
    safe_rid = esc(rid)
    return f'<div id="sim-row-list-{safe_rid}">{inner}</div>'


def sim_interactive_panels(rid: str, entries: list[Any]) -> str:
    """Render the interactive sim panel section (conversation list).

    Embeds the sim row list with lazy drawer-trigger conversation rows.

    The row-list itself is a static container: it is refreshed wholesale by
    the ``POST /r/{rid}/filter`` response body swap (see
    ``_sim_rowlist_wrapper``), not by its own ``hx-trigger``. Entries retain
    their full-run indexes so each conversation drawer URL resolves directly
    to its transcript regardless of the active filter.

    Args:
        rid:     Report ID (URL-safe).
        entries: Individual-result entries with stable full-run indexes.

    Returns:
        An HTML ``<section class="sim-interactive-panels">`` fragment.
    """
    from evaluatorq.dashboard.sim_views import render_sim_row_list

    # ponytail: the initial render (and the /filter body-swap that reuses this)
    # always starts at page 1 / default sort. Sort + page live on the
    # /sim/row-list GET; carrying them through a filter change would mean
    # threading them into the POST too — add that only if losing sort-on-filter
    # actually annoys anyone.
    row_list = render_sim_row_list(rid, entries)
    return (
        f'<section class="sim-interactive-panels">'
        f'<h2 class="sim-panels-title">Conversations</h2>'
        f'{_sim_rowlist_wrapper(rid, row_list)}'
        f'</section>'
    )
