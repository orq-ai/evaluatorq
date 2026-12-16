"""Aggregate metrics for the combined dashboard landing + run lists.

The landing screen needs numbers across all run stores (red team + sim + pairwise).
Rather than fully validating every report (slow, and the landing only needs a
handful of headline fields), these helpers read the cached raw JSON dicts and
pull the aggregate fields defensively.

``run_rows(roots)`` returns one ``RunRow`` per discovered report — id, kind,
name, score, derived status — used by the landing's recent-runs list and the
per-kind run-list screens.  ``landing(roots)`` rolls those up into the stat
band + panel data for the Dashboard screen.

Dollar cost is optional in both schemas: a report only carries cost when the
provider reported it.  The spend panels therefore distinguish "no cost data"
from "$0.00" — see ``_cost_usd`` — and fall back to native metrics (resistance
rate, severity, token usage) when nothing in a store reported cost.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

from loguru import logger

from evaluatorq.common.reports.palette import SEVERITY_ORDER
from evaluatorq.dashboard import library
from evaluatorq.experiment_run import ExperimentRun
from evaluatorq.simulation.metrics import is_errored_result

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from datetime import datetime

# Bucket for a vulnerability whose report does not record a severity. ``severity``
# is a required field, so this only shows up in a truncated or hand-edited
# report — but defaulting those into ``low`` would understate real findings, and
# dropping them would leave the severity bars summing to less than the donut.
# Named and rendered last instead.
UNKNOWN_SEVERITY = 'unknown'

# Allow-listed run-overview page sizes. Shared with view.py so the query parser, the size picker and the
# overview functions' defaults agree.
RUN_PAGE_SIZES: tuple[int, ...] = (8, 15, 25)
DEFAULT_PAGE_SIZE = 15


@dataclass(frozen=True)
class RunRow:
    """One discovered run, with the fields the run lists + landing display."""

    id: str
    surface: str  # 'redteam' | 'sim' | 'pairwise' | 'experiment'
    name: str
    when: str  # preformatted 'YYYY-MM-DD HH:MM'
    headline: str  # e.g. '128 attacks'
    score: float | None  # 0..1; redteam resistance, sim mean scorer avg
    status: str  # 'passed' | 'warning' | 'failed'
    error: bool
    evaluated: int = 0  # attacks that produced a verdict (red team only)
    attacks: int = 0  # attacks attempted, verdict or not (red team only)
    # The rate recorded in the report itself, set only when ``score`` was
    # re-derived and lands somewhere else. Drives the "recalculated" marker: the
    # dashboard shows its own number but never silently overwrites the record.
    stored_score: float | None = None


@dataclass(frozen=True)
class Landing:
    """Rolled-up data for the Dashboard landing screen."""

    total_runs: int
    redteam_runs: int
    sim_runs: int
    resistance_rate: float | None  # mean across red team runs (0..1)
    total_tokens: int
    by_kind: list[tuple[str, int]]  # [('Red team', n), ('Agent sim', n), ('Pairwise', n)]
    severity: list[tuple[str, int]]  # [('critical', n), ...] non-zero only
    tokens_by_kind: list[tuple[str, int]]  # [('Red team', n), ('Agent sim', n), ('Pairwise', n)]
    resistant: int  # attacks resisted (for the donut)
    vulnerable: int  # attacks that succeeded (for the donut)
    total_cost: float | None = None  # summed cost_usd across all stores; None when nothing records a cost
    costed_runs: int = 0  # runs that actually record a cost — avg cost divides by this
    cost_by_kind: list[tuple[str, float]] = field(default_factory=list)  # non-zero only
    total_input_cost: float | None = None  # summed input_cost across all stores; None when unrecorded
    total_output_cost: float | None = None  # summed output_cost across all stores; None when unrecorded
    priced_calls: int = 0  # LLM calls that reported a cost, across all stores
    cost_calls: int = 0  # calls seen alongside those, for the "N of M calls" coverage label
    unknown_calls: int = 0  # costed calls from reports predating priced_calls — coverage unknown
    recent: list[RunRow] = field(default_factory=list)


class _TileStats(NamedTuple):
    """Token and cost rollup for one surface. Every field applies to every surface."""

    tokens: int
    cost: float
    costed_runs: int
    input_cost: float
    output_cost: float
    has_input_cost: bool
    has_output_cost: bool
    priced_calls: int
    cost_calls: int
    unknown_calls: int


class _RedteamTiles(NamedTuple):
    """Red-team rollup: the shared cost stats plus the counts only attacks have.

    ``resistant``, ``vulnerable`` and ``by_severity`` live here rather than on
    ``_TileStats`` because a simulation run has no notion of a resisted attack.
    Putting them on the shared type would force every other surface to report a
    zero that means "not applicable", which reads identically to a real zero.
    """

    stats: _TileStats
    resistant: int
    vulnerable: int
    by_severity: dict[str, int]


def _iter_report_data(manifests: Iterable[library.ReportCard]) -> Iterator[tuple[library.ReportCard, Any]]:
    """Read each manifest's report off disk for the surface rollups.

    Manifests with no report on disk (in-flight runs) and reports that cannot be
    read or parsed are skipped, so that policy lives in one place rather than
    once per surface.

    Yields:
        Each readable manifest paired with its parsed report JSON.
    """
    for card in manifests:
        # In-flight runs have no report on disk — nothing to roll up.
        if card.path is None:
            continue
        try:
            data = library.read_json_cached(card.path)
        except (OSError, ValueError):
            continue
        yield card, data


def _roots_key(roots: list[Path] | None) -> tuple[str, ...]:
    """Hashable, resolved form of *roots* for the aggregate caches."""
    return tuple(str(r.resolve()) for r in (roots or library.default_roots()))


_Stats = TypeVar('_Stats')


def _cached_stats(path: Path, distil: Callable[[str, int], _Stats | None]) -> _Stats | None:
    """Call an mtime-keyed stats distiller for *path*. ``None`` when it can't be stat'd."""
    try:
        return distil(str(path.resolve()), path.stat().st_mtime_ns)
    except OSError:
        return None


def _as_float(v: object, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _as_float_or_none(v: object) -> float | None:
    """Like ``_as_float`` but preserves "unknown" as ``None`` instead of
    collapsing it to a default. Used for cost fields, where ``None`` (not
    recorded) and ``0.0`` (recorded as free) are semantically different and
    must never be conflated."""
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _as_int(v: object, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _tokens_total(usage: object) -> int:
    """Pull a total token count from a TokenUsage-shaped dict, defensively."""
    if not isinstance(usage, dict):
        return 0
    for key in ('total_tokens', 'total'):
        if key in usage:
            return _as_int(usage[key])
    # Fall back to summing prompt + completion when no total is present.
    return _as_int(usage.get('prompt_tokens')) + _as_int(usage.get('completion_tokens'))


def _cost_usd(usage: object) -> float | None:
    """Pull the real dollar cost from a TokenUsage-shaped dict.

    Both surfaces already record ``cost_usd`` upstream (sim per-result
    ``token_usage``; red team ``summary.token_usage_total``), so no price model
    is needed — the dashboard just surfaces it.

    Returns ``None`` when the cost is not recorded (missing key, or the key
    present but ``null`` — the ``@model_serializer`` in ``contracts.Usage``
    always emits the ``cost_usd`` key, even when ``total_cost`` is ``None``, so
    a bare ``'cost_usd' in usage`` membership check is NOT sufficient to detect
    "known cost"). Callers must not treat ``None`` as ``0.0``: an unknown cost
    must not be summed into a spend total or counted as a "costed" run.
    """
    if not isinstance(usage, dict):
        return None
    return _as_float_or_none(usage.get('cost_usd'))


def _input_cost(usage: object) -> float | None:
    """Sibling reader for the ``input_cost`` component. Same ``None`` semantics
    as `_cost_usd`."""
    if not isinstance(usage, dict):
        return None
    return _as_float_or_none(usage.get('input_cost'))


def _cost_calls(usage: object) -> tuple[int, int, int]:
    """``(priced_calls, calls, unknown_calls)`` from a Usage-shaped dict.

    A cost summed over calls where only some reported one is a *lower bound*,
    not a total. Reports render "(N of M calls)" next to such a figure via
    ``cost_coverage``; the dashboard reads the same two fields so both surfaces
    agree.

    Reports written before ``priced_calls`` existed count into the third slot
    instead. Their coverage is *unknown*, not "nothing was priced", so folding
    them into the denominator would report "1 of 11 calls" for one new call
    beside ten legacy ones whose prices may all have been known. Dropping them
    silently is the opposite lie: the dashboard sums across reports, so an empty
    label would then mean both "everything was priced" and "we have no idea".
    Counting them separately lets the renderer say which.
    """
    if not isinstance(usage, dict):
        return (0, 0, 0)
    if usage.get('priced_calls') is None:
        # A legacy report with no cost at all contributes nothing to the total,
        # so it has no coverage to be unknown about.
        if _cost_usd(usage) is None:
            return (0, 0, 0)
        return (0, 0, _as_int(usage.get('calls')) or 1)
    return (_as_int(usage.get('priced_calls')), _as_int(usage.get('calls')), 0)


def _output_cost(usage: object) -> float | None:
    """Sibling reader for the ``output_cost`` component. Same ``None`` semantics
    as `_cost_usd`."""
    if not isinstance(usage, dict):
        return None
    return _as_float_or_none(usage.get('output_cost'))


def zero_evaluated_attacks(summary: dict[str, object]) -> bool:
    """True when the report explicitly says zero attacks were evaluated.

    The schema default ``resistance_rate`` (1.0) then carries no signal and
    must never render as a perfect score. An absent field (legacy reports
    predating it) is False — those keep their recorded rate.

    Mirrors `ReportSummary.no_verdict`, including its ``total_attacks > 0``
    guard: a report that ran nothing is empty, not unscored, and the two must not
    disagree just because one side reads a dict and the other a model. The guard
    only applies when ``total_attacks`` is actually recorded — an absent field
    (again, legacy reports) must not silently switch the check off.
    """
    if summary.get('evaluated_attacks') is None:
        return False
    if summary.get('total_attacks') is not None and _as_int(summary.get('total_attacks')) == 0:
        return False
    return _as_int(summary.get('evaluated_attacks')) == 0


def _lifecycle_status(*, broken: bool, all_errored: bool = False) -> str:
    """Run lifecycle for the Status column: 'error' when the report is broken or
    every case errored, else 'finished'. ('running' isn't derivable — the run
    store only receives a file once a job completes.)"""
    return 'error' if broken or all_errored else 'finished'


def _manifest_lifecycle(card: library.ReportCard) -> str | None:
    """The manifest's lifecycle for a run the overview lists without a report, else ``None``.

    A run that is still running, was cancelled, or failed before saving has no report to read,
    so its row carries only the manifest status; it adds nothing to the surface totals.
    """
    if card.path is None or card.status in ('running', 'cancelled'):
        return {'completed': 'finished'}.get(card.status or 'error', card.status or 'error')
    return None


def _redteam_row(card: library.ReportCard, data: dict[str, object]) -> RunRow:
    summary = data.get('summary')
    summary = summary if isinstance(summary, dict) else {}
    # An explicit null rate means "no verdict" and must stay None; only an *absent*
    # field (legacy reports predating the nullable rates) takes the 1.0 default.
    resistance = (
        _as_float_or_none(summary['resistance_rate']) if 'resistance_rate' in summary else (1.0 if summary else None)
    )
    evaluated = _as_int(summary.get('evaluated_attacks')) if summary else 0
    errors = _as_int(summary.get('total_errors')) if summary else 0
    total = _as_int(summary.get('total_attacks')) if summary else 0
    # A run that evaluated nothing has no resistance to report (see
    # zero_evaluated_attacks).
    if zero_evaluated_attacks(summary):
        resistance = None
    stored_score: float | None = None
    attacks = total
    if summary.get('evaluated_attacks') is None:
        # Legacy summary: its stored rate may have been computed over a
        # different denominator than the evaluated-only one the landing donut
        # derives. Use the same classifier, so the row and the donut above it
        # cannot show two different numbers for one run.
        counts = _redteam_counts(data)
        evaluated, attacks = counts.evaluated, counts.attacks
        derived = _legacy_resistance(counts)
        if derived is not None:
            # Keep the recorded rate visible whenever the derivation moves it,
            # so the row can be reconciled against the run's own exported
            # report instead of quietly contradicting it.
            if resistance is None or abs(derived - resistance) > 0.005:
                stored_score = resistance
            resistance = derived
        # No derivable verdicts: keep whatever rate the report recorded rather
        # than blanking a run that has one. Deriving nothing is not the same as
        # measuring zero.
    return RunRow(
        id=card.id,
        surface='redteam',
        name=card.name,
        when=card.created_at.strftime('%Y-%m-%d %H:%M'),
        headline=card.headline,
        score=resistance,
        status=_lifecycle_status(
            broken=bool(card.error), all_errored=(total > 0 and evaluated == 0 and errors >= total)
        ),
        error=bool(card.error),
        evaluated=evaluated,
        attacks=attacks,
        stored_score=stored_score,
    )


def _sim_row(card: library.ReportCard, data: dict[str, object]) -> RunRow:
    averages = data.get('scorer_averages')
    averages = averages if isinstance(averages, dict) else {}
    vals = [_as_float(v) for v in averages.values()] if averages else []
    score = sum(vals) / len(vals) if vals else None
    return RunRow(
        id=card.id,
        surface='sim',
        name=card.name,
        when=card.created_at.strftime('%Y-%m-%d %H:%M'),
        headline=card.headline,
        score=score,
        status=_lifecycle_status(broken=bool(card.error)),
        error=bool(card.error),
    )


def _pairwise_row(card: library.ReportCard, data: dict[str, object]) -> RunRow:
    """Score a pairwise run by the share of comparisons the panel decided.

    The win rates say which side led, not whether the run was any good, and
    neither side is "the score". ``mean_agreement`` reads like the natural
    quality number but does not survive the shared ``>= 0.8`` threshold this
    column is rendered against: it is a modal vote share, so with three judges
    it can only be 0.67 or 1.0 and the threshold silently means "unanimous",
    while with five judges 0.8 means "four of five". It is also undefined for a
    single-judge run. The decided share is continuous, independent of panel
    size, defined everywhere, and is the health signal the docs already pair
    with the win rates.
    """
    report = data.get('report')
    report = report if isinstance(report, dict) else {}
    inconclusive = report.get('inconclusive_rate')
    decided = 1.0 - _as_float(inconclusive) if inconclusive is not None else None
    return RunRow(
        id=card.id,
        surface='pairwise',
        name=card.name,
        when=card.created_at.strftime('%Y-%m-%d %H:%M'),
        headline=card.headline,
        score=decided,
        status=_lifecycle_status(broken=bool(card.error)),
        error=bool(card.error),
    )


def _load_experiment(card: library.ReportCard) -> ExperimentRun | None:
    """The card's saved experiment run through the cached model loader; ``None`` when unreadable or invalid."""
    if card.path is None:
        return None
    try:
        return library.load_model_cached(card.path, ExperimentRun.model_validate)
    except (OSError, ValueError) as exc:
        logger.warning('experiment run {} could not be read and is left out of the totals: {}', card.path, exc)
        return None


def _experiment_row(card: library.ReportCard) -> RunRow:
    """Score an experiment run by its pass rate: the share of scores that set ``pass`` which passed.

    Averages are on each evaluator's own scale (0-1, 1-5, a raw count), so no
    single average reads against the shared ``>= 0.8`` threshold. A run where no
    evaluator set ``pass`` has no score rather than an invented one. The pass
    rate and the errored rule are `ExperimentRun`'s, so this row and the report
    never disagree.
    """
    run = _load_experiment(card)
    return RunRow(
        id=card.id,
        surface='experiment',
        name=card.name,
        when=card.created_at.strftime('%Y-%m-%d %H:%M'),
        headline=card.headline,
        score=run.pass_rate() if run is not None else None,
        status=_lifecycle_status(
            broken=bool(card.error) or run is None, all_errored=run is not None and run.row_counts().all_errored
        ),
        error=bool(card.error) or run is None,
    )


@dataclass(frozen=True)
class ExperimentRunRow:
    """One saved experiment run, as a row of the Experiments run list."""

    rid: str
    name: str
    when: datetime
    jobs: list[str]  # job names, first-seen order
    status: str  # lifecycle: 'finished' | 'error' | 'running' | 'cancelled'
    rows: int  # job results, plus datapoints that never reached a job
    errored: int
    passed: int  # scores that set pass and passed, across evaluators
    pass_set: int  # scores that set pass
    cost: float | None  # evaluator (judge) spend; None when none was reported
    error: bool


@dataclass(frozen=True)
class ExperimentOverview:
    """Rolled-up Experiments surface data: the KPI strip plus the run list."""

    datapoints: int
    rows: int
    errored: int
    passed: int
    pass_set: int
    total_cost: float | None
    recent: list[ExperimentRunRow] = field(default_factory=list)  # newest run first, current page
    total_runs: int = 0
    page: int = 1
    per_page: int = 8

    @property
    def pass_rate(self) -> float | None:
        return self.passed / self.pass_set if self.pass_set else None


def _experiment_run_row(card: library.ReportCard) -> tuple[ExperimentRunRow, int]:
    """The run-list row for *card* and its datapoint count; an unreadable or in-flight run keeps zero counts."""
    run = (
        _load_experiment(card)
        if card.path is not None and card.status not in ('running', 'error', 'cancelled')
        else None
    )
    if run is None:
        status = {'completed': 'finished'}.get(card.status or 'error', card.status or 'error')
        row = ExperimentRunRow(
            rid=card.id,
            name=card.name,
            when=card.created_at,
            jobs=[],
            status=status,
            rows=0,
            errored=0,
            passed=0,
            pass_set=0,
            cost=None,
            error=status == 'error' or card.path is not None,
        )
        return row, 0
    counts = run.row_counts()
    stats = run.evaluator_stats()
    jobs = list(dict.fromkeys(job.job_name for result in run.results for job in result.job_results or []))
    row = ExperimentRunRow(
        rid=card.id,
        name=card.name,
        when=card.created_at,
        jobs=jobs,
        status=_lifecycle_status(broken=bool(card.error), all_errored=counts.all_errored),
        rows=counts.rows,
        errored=counts.errored,
        passed=sum(s.passed for s in stats),
        pass_set=sum(s.pass_set for s in stats),
        cost=run.judge_usage()[1],
        error=bool(card.error),
    )
    return row, len(run.results)


def experiment_overview(roots: list[Path] | None = None, *, page: int = 1, per_page: int = 8) -> ExperimentOverview:
    """Aggregate the experiment store into the KPI strip and a newest-first run list sliced to *page*.

    The pass rate pools every score that set ``pass`` across runs, the same rule a single run uses.
    """
    built = [_experiment_run_row(card) for card in library.scan(roots) if card.surface == 'experiment']
    rows = [row for row, _ in built]
    costs = [row.cost for row in rows if row.cost is not None]
    page = min(max(1, page), max(1, -(-len(rows) // per_page)))
    return ExperimentOverview(
        datapoints=sum(n for _, n in built),
        rows=sum(r.rows for r in rows),
        errored=sum(r.errored for r in rows),
        passed=sum(r.passed for r in rows),
        pass_set=sum(r.pass_set for r in rows),
        total_cost=math.fsum(costs) if costs else None,
        recent=rows[(page - 1) * per_page : page * per_page],
        total_runs=len(rows),
        page=page,
        per_page=per_page,
    )


def _card_status_row(card: library.ReportCard) -> RunRow:
    """Build a RunRow straight from a manifest-backed card (no report read).

    Used for runs that have no openable report: in-flight runs (running/error/
    cancelled) and a completed run whose report save failed. The lifecycle
    status comes from the manifest status, NOT from ``path is None`` — only
    ``cancelled`` and ``error`` are surfaced as non-completed, and only
    ``error`` counts as an error (a cancelled run is a clean terminal state,
    and a completed-but-unsaved run reads as finished).
    """
    status = card.status or 'error'
    lifecycle = {'completed': 'finished'}.get(status, status)
    return RunRow(
        id=card.id,
        surface=card.surface,
        name=card.name,
        when=card.created_at.strftime('%Y-%m-%d %H:%M'),
        headline=card.headline,
        score=None,
        status=lifecycle,
        error=status == 'error',
    )


def run_rows(roots: list[Path] | None = None) -> list[RunRow]:
    """Return one RunRow per discovered run, newest-first (manifest-first)."""
    rows: list[RunRow] = []
    for card in library.scan(roots):
        if card.surface not in ('redteam', 'sim', 'pairwise', 'experiment'):
            continue
        # Derive list state from the manifest status, not ``path is None``: a
        # non-completed run (running/error/cancelled) — and a completed run whose
        # report save failed (status 'completed', no path) — render straight from
        # the card without a report read. ``path is None`` means only "no openable
        # report", never "in-flight". Legacy cards (status=None, always with a
        # path) fall through to the report-read path below.
        if card.status in ('running', 'error', 'cancelled') or card.path is None:
            rows.append(_card_status_row(card))
            continue
        if card.surface == 'experiment':
            rows.append(_experiment_row(card))
            continue
        try:
            data = library.read_json_cached(card.path)
        except (OSError, ValueError):
            data = {}
        if card.surface == 'redteam':
            rows.append(_redteam_row(card, data))
        elif card.surface == 'sim':
            rows.append(_sim_row(card, data))
        elif card.surface == 'pairwise':
            rows.append(_pairwise_row(card, data))
    return rows


def _redteam_tiles(manifests: list[library.ReportCard]) -> _RedteamTiles:
    """Roll up token, cost, resistance and severity totals across red-team reports."""
    severity_counts: dict[str, int] = {}
    tokens = 0
    costs: list[float] = []
    costed_runs = 0
    input_costs: list[float] = []
    output_costs: list[float] = []
    has_input_cost = False
    has_output_cost = False
    priced_calls = 0
    cost_calls = 0
    unknown_calls = 0
    resistant = 0
    vulnerable = 0
    for card, data in _iter_report_data(manifests):
        summary = data.get('summary')
        summary = summary if isinstance(summary, dict) else {}
        if summary.get('evaluated_attacks') is None:
            # Legacy report: its summary predates ``evaluated_attacks``, and
            # with it ``by_severity`` and ``token_usage_total``. Every
            # aggregate below is therefore derived from the results list —
            # otherwise the run adds zero to the donut, the severity bars and
            # the cost totals while its own row still shows a rate (RES-1202).
            counts = _redteam_counts(data)
            logger.debug(
                'landing: derived legacy red-team counts for {} — evaluated={} vulnerable={} tokens={}',
                card.id,
                counts.evaluated,
                counts.vulnerable,
                counts.tokens,
            )
            legacy_resistance = _legacy_resistance(counts)
            if legacy_resistance is not None:
                resistant += round(legacy_resistance * counts.evaluated)
            vulnerable += counts.vulnerable
            tokens += counts.tokens
            # Derived cost is a known-$0-or-more sum, but a run whose results
            # carried no readable cost must not count as "costed" — mirror
            # the None semantics of _cost_usd for stored summaries.
            if counts.cost is not None:
                # fsum: order-independent, so per-surface grouping cannot change the total
                costs.append(counts.cost)
                costed_runs += 1
            # The input/output split is not recoverable from legacy results.
            by_sev = counts.by_severity
        else:
            resistant += _as_int(summary.get('evaluated_attacks')) - _as_int(summary.get('vulnerabilities_found'))
            vulnerable += _as_int(summary.get('vulnerabilities_found'))
            usage = summary.get('token_usage_total')
            tok = _tokens_total(usage)
            tokens += tok
            run_cost = _cost_usd(usage)
            if run_cost is not None:
                costs.append(run_cost)
                costed_runs += 1
            run_input = _input_cost(usage)
            if run_input is not None:
                input_costs.append(run_input)
                has_input_cost = True
            run_output = _output_cost(usage)
            if run_output is not None:
                output_costs.append(run_output)
                has_output_cost = True
            run_priced, run_calls, run_unknown = _cost_calls(usage)
            priced_calls += run_priced
            cost_calls += run_calls
            unknown_calls += run_unknown
            by_sev = _summary_severity(summary)
        for sev, n in by_sev.items():
            severity_counts[sev] = severity_counts.get(sev, 0) + n
    return _RedteamTiles(
        stats=_TileStats(
            tokens=tokens,
            cost=math.fsum(costs),
            costed_runs=costed_runs,
            input_cost=math.fsum(input_costs),
            output_cost=math.fsum(output_costs),
            has_input_cost=has_input_cost,
            has_output_cost=has_output_cost,
            priced_calls=priced_calls,
            cost_calls=cost_calls,
            unknown_calls=unknown_calls,
        ),
        resistant=resistant,
        vulnerable=vulnerable,
        by_severity=severity_counts,
    )


def _sim_tiles(manifests: list[library.ReportCard]) -> _TileStats:
    """Roll up token and cost totals across simulation reports."""
    tokens = 0
    all_costs: list[float] = []
    costed_runs = 0
    all_input_costs: list[float] = []
    all_output_costs: list[float] = []
    has_input_cost = False
    has_output_cost = False
    priced_calls = 0
    cost_calls = 0
    unknown_calls = 0
    for _card, data in _iter_report_data(manifests):
        results = _results(data)
        spend = _sim_spend(data=data, results=results)
        tokens += spend.tokens
        if spend.total is not None:
            all_costs.append(spend.total)
            costed_runs += 1
        if spend.input_cost is not None:
            all_input_costs.append(spend.input_cost)
            has_input_cost = True
        if spend.output_cost is not None:
            all_output_costs.append(spend.output_cost)
            has_output_cost = True
        priced_calls += spend.priced_calls
        cost_calls += spend.cost_calls
        unknown_calls += spend.unknown_calls
    return _TileStats(
        tokens=tokens,
        cost=math.fsum(all_costs),
        costed_runs=costed_runs,
        input_cost=math.fsum(all_input_costs),
        output_cost=math.fsum(all_output_costs),
        has_input_cost=has_input_cost,
        has_output_cost=has_output_cost,
        priced_calls=priced_calls,
        cost_calls=cost_calls,
        unknown_calls=unknown_calls,
    )


_KIND_LABELS = {'redteam': 'Red team', 'sim': 'Agent sim', 'pairwise': 'Pairwise', 'experiment': 'Experiments'}
"""Landing chart label per surface, in display order."""


def landing(roots: list[Path] | None = None) -> Landing:
    """Compute the Dashboard landing aggregates across all run stores."""
    rows = run_rows(roots)
    runs = {surface: sum(1 for r in rows if r.surface == surface) for surface in _KIND_LABELS}
    manifests = library.scan(roots)
    redteam_tiles = _redteam_tiles([card for card in manifests if card.surface == 'redteam'])
    sim_tiles = _sim_tiles([card for card in manifests if card.surface == 'sim'])
    rt = redteam_tiles.stats

    # Roll up severity counts + token usage + resistant/vulnerable from raw JSON.
    severity_counts = redteam_tiles.by_severity
    tokens = {'redteam': rt.tokens, 'sim': sim_tiles.tokens, 'pairwise': 0, 'experiment': 0}
    costs: dict[str, list[float]] = {'redteam': [rt.cost], 'sim': [sim_tiles.cost], 'pairwise': [], 'experiment': []}
    costed_runs = rt.costed_runs + sim_tiles.costed_runs
    judge_input_costs: list[float] = []
    judge_output_costs: list[float] = []
    priced_calls_total = rt.priced_calls + sim_tiles.priced_calls
    cost_calls_total = rt.cost_calls + sim_tiles.cost_calls
    unknown_calls_total = rt.unknown_calls + sim_tiles.unknown_calls
    has_input_cost = rt.has_input_cost or sim_tiles.has_input_cost
    has_output_cost = rt.has_output_cost or sim_tiles.has_output_cost
    resistant = redteam_tiles.resistant
    vulnerable = redteam_tiles.vulnerable
    # Pairwise judge calls and experiment evaluator calls roll up the same way:
    # one Usage-shaped dict per LLM-backed score. An experiment's spend is the
    # evaluators' spend only: target usage a job returned is not rolled up.
    usage_sources: list[tuple[str, list[object]]] = [
        ('pairwise', [_comparison_usage(entry) for entry in _entries(data)])
        for _card, data in _iter_report_data([card for card in manifests if card.surface == 'pairwise'])
    ]
    experiments = [_load_experiment(card) for card in manifests if card.surface == 'experiment']
    usage_sources += [
        ('experiment', [usage.model_dump() for usage in run.judge_usages()]) for run in experiments if run is not None
    ]
    for surface, usages in usage_sources:
        tokens[surface] += sum(_tokens_total(u) for u in usages)
        run_costs = [c for c in (_cost_usd(u) for u in usages) if c is not None]
        costs[surface].extend(run_costs)
        if run_costs:
            costed_runs += 1
        inputs = [c for c in (_input_cost(u) for u in usages) if c is not None]
        if inputs:
            judge_input_costs.extend(inputs)
            has_input_cost = True
        outputs = [c for c in (_output_cost(u) for u in usages) if c is not None]
        if outputs:
            judge_output_costs.extend(outputs)
            has_output_cost = True
        for u in usages:
            res_priced, res_calls, res_unknown = _cost_calls(u)
            priced_calls_total += res_priced
            cost_calls_total += res_calls
            unknown_calls_total += res_unknown
    # Every cost total is folded with ``math.fsum`` for the same reason the tile
    # totals are: a plain ``sum`` makes the result depend on how the per-run
    # values happen to be grouped, so two views of the same workspace disagree.
    cost = {surface: math.fsum(values) for surface, values in costs.items()}
    input_cost_total = math.fsum([rt.input_cost, sim_tiles.input_cost, *judge_input_costs])
    output_cost_total = math.fsum([rt.output_cost, sim_tiles.output_cost, *judge_output_costs])

    # Unknown sorts last, after the real scale, and only appears when non-zero.
    severity = [(sev, severity_counts[sev]) for sev in (*SEVERITY_ORDER, UNKNOWN_SEVERITY) if severity_counts.get(sev)]
    # Zero-count kinds are dropped, matching tokens_by_kind / cost_by_kind: a
    # workspace with no pairwise runs should not carry an empty 'Pairwise' bar.
    by_kind = [(label, runs[surface]) for surface, label in _KIND_LABELS.items() if runs[surface]]
    tokens_by_kind = [(label, tokens[surface]) for surface, label in _KIND_LABELS.items() if tokens[surface]]
    cost_by_kind = [(label, cost[surface]) for surface, label in _KIND_LABELS.items() if cost[surface] > 0]

    # Attack-weighted resistance, so the headline stat agrees with the donut.
    # The per-run mean is misleading: runs with zero evaluated attacks default
    # resistance_rate to 1.0 and inflate it.  ``None`` when nothing was evaluated.
    evaluated = resistant + vulnerable
    resistance_rate = resistant / evaluated if evaluated else None

    return Landing(
        total_runs=len(rows),
        redteam_runs=runs['redteam'],
        sim_runs=runs['sim'],
        resistance_rate=resistance_rate,
        total_tokens=sum(tokens.values()),
        by_kind=by_kind,
        severity=severity,
        tokens_by_kind=tokens_by_kind,
        resistant=max(resistant, 0),
        vulnerable=max(vulnerable, 0),
        total_cost=math.fsum(cost.values()) if costed_runs else None,
        costed_runs=costed_runs,
        cost_by_kind=cost_by_kind,
        total_input_cost=input_cost_total if has_input_cost else None,
        total_output_cost=output_cost_total if has_output_cost else None,
        priced_calls=priced_calls_total,
        cost_calls=cost_calls_total,
        unknown_calls=unknown_calls_total,
        recent=rows[:5],
    )


class _RedteamCounts(NamedTuple):
    """Per-report red-team tallies derived by walking the ``results`` list."""

    attacks: int
    evaluated: int
    vulnerable: int
    errors: int
    tokens: int
    cost: float | None
    by_severity: dict[str, int]


def _result_outcome(res: dict[str, object]) -> bool | None:
    """``True`` resisted, ``False`` vulnerable, ``None`` never evaluated.

    Mirrors ``_is_evaluated`` / ``_is_vulnerable`` in
    ``redteam.reports.converters``: only a boolean ``evaluation.passed`` counts
    as an evaluation. The top-level ``error`` field carries the *target*
    error only, so a result whose generation succeeded but whose evaluation
    crashed or was skipped has ``error=None, vulnerable=False`` and must not be
    booked as resistant — that would bias a security metric optimistic.
    Reports too old to serialize ``evaluation`` at all fall back to the flags
    they do carry.
    """
    evaluation = res.get('evaluation')
    if isinstance(evaluation, dict):
        passed = evaluation.get('passed')
        return passed if isinstance(passed, bool) else None
    if 'evaluation' in res or res.get('error'):
        return None
    # Oldest schema: no evaluation object at all. A present `vulnerable` flag is
    # the verdict; an absent one means "never evaluated", not "resisted" — the
    # same optimistic bias guarded against above, one schema generation older.
    if 'vulnerable' in res:
        return not res.get('vulnerable')
    return None


def _result_usage(res: dict[str, object]) -> tuple[int, float | None]:
    """``(tokens, cost)`` for one result, over both the target and judge calls.

    Same two holders ``converters._aggregate_token_usage`` walks.
    """
    tokens = 0
    cost: float | None = None
    for holder in ('execution', 'evaluation'):
        parent = res.get(holder)
        usage = parent.get('token_usage') if isinstance(parent, dict) else None
        tokens += _tokens_total(usage)
        holder_cost = _cost_usd(usage)
        if holder_cost is not None:
            cost = (cost or 0.0) + holder_cost
    return tokens, cost


def _redteam_counts(data: dict[str, object]) -> _RedteamCounts:
    """Tally a red-team report straight from its ``results`` list.

    The single classifier behind both the red-team overview and the landing
    aggregate's legacy fallback, so the two can never drift apart. A report
    with no results tallies to zeros — there is genuinely nothing to weight in
    an attack-weighted aggregate.
    """
    attacks = evaluated = vulnerable = errors = tokens = 0
    cost: float | None = None
    by_severity: dict[str, int] = {}
    for res in _results(data):
        attacks += 1
        if res.get('error'):
            errors += 1
        tok, c = _result_usage(res)
        tokens += tok
        if c is not None:
            cost = (cost or 0.0) + c
        outcome = _result_outcome(res)
        if outcome is None:
            continue
        evaluated += 1
        if not outcome:
            vulnerable += 1
            attack = res.get('attack')
            attack = attack if isinstance(attack, dict) else {}
            severity = str(attack.get('severity') or UNKNOWN_SEVERITY).lower()
            # An off-scale value ('sev1', 'medium-high') would otherwise create a
            # bucket the display comprehension silently drops, leaving the bars
            # summing to less than the donut — same failure as the missing field.
            if severity not in SEVERITY_ORDER:
                severity = UNKNOWN_SEVERITY
            by_severity[severity] = by_severity.get(severity, 0) + 1
    if attacks and not tokens:
        # Distinguishes "shape we couldn't read" from a genuinely costless run —
        # _result_usage returns zeros for any unrecognised usage schema.
        logger.debug('redteam counts: {} results but zero derivable token usage — unrecognised usage shape?', attacks)
    return _RedteamCounts(attacks, evaluated, vulnerable, errors, tokens, cost, by_severity)


def _legacy_resistance(counts: _RedteamCounts) -> float | None:
    """Derive resistance from evaluated legacy results, preserving no-verdict as ``None``."""
    if not counts.evaluated:
        return None
    return (counts.evaluated - counts.vulnerable) / counts.evaluated


def _summary_severity(summary: dict[str, object]) -> dict[str, int]:
    """Vulnerability count per severity as stored in a modern ``by_severity``.

    Keys off the report's severity scale fold into ``unknown`` so their counts
    stay visible in the bars rather than vanishing at display time.
    """
    by_sev = summary.get('by_severity')
    if not isinstance(by_sev, dict):
        return {}
    out: dict[str, int] = {}
    for sev, entry in by_sev.items():
        if isinstance(entry, dict):
            n = _as_int(entry.get('vulnerabilities_found') or entry.get('count'))
            if n:
                key = str(sev).lower()
                if key not in SEVERITY_ORDER:
                    key = UNKNOWN_SEVERITY
                out[key] = out.get(key, 0) + n
    return out


def _entries(data: dict[str, object]) -> list[dict[str, object]]:
    entries = data.get('entries')
    return [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []


def _comparison_usage(entry: dict[str, object]) -> object:
    comparison = entry.get('comparison')
    return comparison.get('token_usage') if isinstance(comparison, dict) else None


def _results(data: dict[str, object]) -> list[dict[str, object]]:
    results = data.get('results')
    return [r for r in results if isinstance(r, dict)] if isinstance(results, list) else []


def _result_tokens(res: dict[str, object]) -> int:
    return _as_int(res.get('total_tokens')) or _tokens_total(res.get('token_usage'))


# ---------------------------------------------------------------------------
# Agent Sim overview (item-level, one row per simulation) — RES-1022
# ---------------------------------------------------------------------------


_TARGET_LABELS: dict[str, str] = {
    'orq_agent': 'Orq agent',
    'orq_deployment': 'Orq deployment',
    'openai_model': 'OpenAI model',
    'vercel': 'Vercel',
    'callback': 'Callback',
}

# Labels that name a kind of target, not a concrete one: they never identify the agent a run tested.
GENERIC_TARGET_LABELS = frozenset({*_TARGET_LABELS.values(), 'unknown'})

# Target kind → icon category the view renders ('agent' | 'llm' | 'deployment' | 'other').
_TARGET_KIND_CATEGORY: dict[str, str] = {
    'orq_agent': 'agent',
    'orq_deployment': 'deployment',
    'vercel': 'deployment',
    'openai_model': 'llm',
    'callback': 'other',
}


def _split_target(raw: str) -> tuple[str, str] | None:
    """Parse a prefixed target string into (label, kind).

    Targets are recorded as ``agent:<key>`` / ``deployment:<key>``; a bare
    ``agent`` / ``deployment`` / ``callback`` carries a kind but no concrete
    name.  Returns ``None`` when *raw* is empty.
    """
    raw = raw.strip()
    if not raw:
        return None
    prefix, _, rest = raw.partition(':')
    kind = {'agent': 'agent', 'deployment': 'deployment', 'callback': 'other'}.get(prefix, '')
    if kind:
        return (rest or _TARGET_LABELS.get(f'orq_{prefix}', prefix), kind)
    return (raw, '')  # no known prefix → treat the whole string as a name


def sim_target(data: dict[str, object]) -> tuple[str, str]:
    """Best available (label, icon-kind) for a sim run.

    Prefers a concrete identifier when the report carries one — an explicit
    ``target``/``model`` field, or a per-result ``metadata.target`` like
    ``agent:<key>`` (``agent:``/``deployment:`` prefixes name the kind) — and
    falls back to a branded ``target_kind`` label.  Old reports store only
    ``target_kind`` + ``run_name``, so they show the kind label.
    """
    kind_cat = _TARGET_KIND_CATEGORY.get(str(data.get('target_kind') or ''), 'other')
    # Preferred: the persisted target name (+ model when the client knew it).
    target = data.get('target')
    target_model = data.get('target_model')
    if isinstance(target, str) and target:
        name, kind = _split_target(target) or (target, '')
        if isinstance(target_model, str) and target_model and target_model != name:
            name = f'{name} · {target_model}'
        return (name, kind or kind_cat)
    # Legacy: a bare ``model`` field (older openai-model runs) → the model id.
    model = data.get('model')
    if isinstance(model, str) and model:
        return (model, 'llm')
    for res in _results(data):
        meta = res.get('metadata')
        tgt = meta.get('target') if isinstance(meta, dict) else None
        if isinstance(tgt, str) and (parsed := _split_target(tgt)):
            return (parsed[0], parsed[1] or kind_cat)
    # No concrete target recorded (old reports). Derive an agent-ish name from
    # run_name rather than the generic 'Orq agent' label: 'sim:<name>:<model>'
    # → '<name>'.  Real fix is persisting the target on SimulationRun upstream.
    run_name = str(data.get('run_name') or '')
    if run_name:
        name = run_name.split(':', 2)[1] if run_name.startswith('sim:') and ':' in run_name[4:] else run_name
        return (name or run_name, kind_cat)
    kind = str(data.get('target_kind') or '')
    return (_TARGET_LABELS.get(kind, kind or 'unknown'), kind_cat)


@dataclass(frozen=True)
class SimRunRow:
    """One full Agent Sim run, as the design's run-level table row."""

    rid: str  # report id (row links here)
    name: str  # run_name / job name
    when: datetime  # created_at (rendered relative in the view)
    targets: list[tuple[str, str]]  # (label, icon-kind) per target under test
    status: str  # run lifecycle: 'finished' | 'error' | 'running' | 'cancelled'
    score: float | None  # run score (mean of scorer_averages), 0..1
    cases: int  # number of simulations in the run
    cost: float | None  # saved whole-run cost, or legacy sum of result costs
    error: bool
    achieved: int = 0
    errors: int = 0
    has_report: bool = True  # False for a row listed from its manifest alone


@dataclass(frozen=True)
class SimOverview:
    """Rolled-up Agent Sim surface data: KPI cards + recent-runs table.

    ``avg_cost`` is the real per-sim dollar cost, averaged over only the sims
    that carry a ``token_usage.cost_usd`` (recorded upstream) — a missing cost is
    "unknown", not $0, so cost-less sims don't dilute the mean. ``None`` when no
    sim has cost data. ``total_cost`` prefers the saved whole-run usage and falls
    back to result sums for legacy reports; missing spend remains unavailable.
    ``avg_input_cost`` / ``avg_output_cost`` are the same averaging rule applied
    to the ``input_cost`` / ``output_cost`` components.
    """

    simulations_run: int
    goal_completion: float | None  # share of sims that achieved the goal, 0..1
    avg_turns: float | None
    avg_tokens: float | None
    avg_cost: float | None  # mean cost_usd per sim
    avg_input_cost: float | None  # mean input_cost per sim, averaged over costed sims only
    avg_output_cost: float | None  # mean output_cost per sim, averaged over costed sims only
    priced_calls: int  # LLM calls that reported a cost
    cost_calls: int  # LLM calls seen alongside those, for the coverage label
    unknown_calls: int  # costed calls whose coverage predates priced_calls
    achieved: int  # outcomes donut segments
    not_achieved: int
    errors: int
    total_cost: float | None = None  # sum of recorded costs; missing costs stay unknown
    recent: list[SimRunRow] = field(default_factory=list)  # newest run first, current page
    total_runs: int = 0  # total runs before paging (for the pager)
    page: int = 1
    per_page: int = DEFAULT_PAGE_SIZE


def _sim_run_score(data: dict[str, object]) -> float | None:
    """Run-level score: mean of the scorer averages (same basis as _sim_row)."""
    averages = data.get('scorer_averages')
    averages = averages if isinstance(averages, dict) else {}
    vals = [_as_float(v) for v in averages.values()] if averages else []
    return sum(vals) / len(vals) if vals else None


@dataclass(frozen=True)
class _SimRunStats:
    """One sim run's contribution to `sim_overview`, distilled from its report.

    Every field is a scalar the overview only ever sums or displays — the point
    is that the (large) report JSON can be dropped once this exists.
    """

    cases: int
    errors: int
    achieved: int
    not_achieved: int
    turns: int
    tokens: int
    cost: float | None  # whole-run total when saved, else result sum; None when unknown
    result_cost_total: float | None  # result-only sum for per-conversation averages
    costed: int  # per-result counts — the KPI averages divide by these
    input_cost: float
    input_costed: int
    output_cost: float
    output_costed: int
    priced_calls: int
    cost_calls: int
    unknown_calls: int
    score: float | None
    target: tuple[str, str]


class _SimSpend(NamedTuple):
    """One report's selected run usage and independent simulation-only basis."""

    total: float | None
    tokens: int
    input_cost: float | None
    output_cost: float | None
    result_total: float | None
    result_costed: int
    priced_calls: int
    cost_calls: int
    unknown_calls: int


def _sim_spend(data: dict[str, object], results: list[dict[str, object]]) -> _SimSpend:
    """Choose whole-run usage when recorded; otherwise sum legacy result usage.

    Per-conversation cost averages always use result totals. Legacy reports use
    result tokens, components and coverage as one consistent fallback.
    """
    result_usages = [res.get('token_usage') for res in results]
    result_costs = [cost for usage in result_usages if (cost := _cost_usd(usage)) is not None]
    result_total = math.fsum(result_costs) if result_costs else None
    result_tokens = sum(_result_tokens(res) for res in results)
    result_input_costs = [cost for usage in result_usages if (cost := _input_cost(usage)) is not None]
    result_output_costs = [cost for usage in result_usages if (cost := _output_cost(usage)) is not None]
    run_usage = data.get('token_usage_total')
    if run_usage is not None:
        total = _cost_usd(run_usage)
        tokens = _tokens_total(run_usage)
        input_cost = _input_cost(run_usage)
        output_cost = _output_cost(run_usage)
        priced, calls, unknown = _cost_calls(run_usage)
    else:
        total = result_total
        tokens = result_tokens
        input_cost = math.fsum(result_input_costs) if result_input_costs else None
        output_cost = math.fsum(result_output_costs) if result_output_costs else None
        priced = calls = unknown = 0
        for usage in result_usages:
            result_priced, result_calls, result_unknown = _cost_calls(usage)
            priced += result_priced
            calls += result_calls
            unknown += result_unknown
    return _SimSpend(
        total=total,
        tokens=tokens,
        input_cost=input_cost,
        output_cost=output_cost,
        result_total=result_total,
        result_costed=len(result_costs),
        priced_calls=priced,
        cost_calls=calls,
        unknown_calls=unknown,
    )


@functools.lru_cache(maxsize=4096)
def _sim_run_stats(path_str: str, mtime_ns: int) -> _SimRunStats | None:  # mtime_ns is only the cache key
    """Distil one sim report into overview stats, mtime-keyed like ``read_json``.

    The KPI row is a sum over *every* run, so the overview must visit all of them
    however few rows a page shows — paging can't avoid the reads. Caching the
    distilled scalars can: the second page load re-sums ~20 floats per run
    instead of re-parsing megabytes of transcripts. ``None`` means unreadable.
    """
    try:
        data = library.read_json_cached(Path(path_str))
    except (OSError, ValueError):
        return None
    cases = errors = achieved = not_achieved = turns = tokens = 0
    input_costed = output_costed = 0
    input_cost_total = output_cost_total = 0.0
    results = _results(data)
    for res in results:
        cases += 1
        turns += _as_int(res.get('turn_count'))
        tokens += _result_tokens(res)
        usage = res.get('token_usage')
        input_cost = _input_cost(usage)
        if input_cost is not None:
            input_cost_total += input_cost
            input_costed += 1
        output_cost = _output_cost(usage)
        if output_cost is not None:
            output_cost_total += output_cost
            output_costed += 1
        # Mirror the report's outcome classification, including metadata-only errors.
        if is_errored_result(result=res):
            errors += 1
        elif bool(res.get('goal_achieved')):
            achieved += 1
        else:
            not_achieved += 1
    spend = _sim_spend(data=data, results=results)
    return _SimRunStats(
        cases=cases,
        errors=errors,
        achieved=achieved,
        not_achieved=not_achieved,
        turns=turns,
        tokens=tokens,
        cost=spend.total,
        result_cost_total=spend.result_total,
        costed=spend.result_costed,
        input_cost=input_cost_total,
        input_costed=input_costed,
        output_cost=output_cost_total,
        output_costed=output_costed,
        priced_calls=spend.priced_calls,
        cost_calls=spend.cost_calls,
        unknown_calls=spend.unknown_calls,
        score=_sim_run_score(data),
        target=sim_target(data),
    )


@functools.lru_cache(maxsize=4)
def _sim_aggregate(roots_key: tuple[str, ...], fingerprint: tuple[int, int, int]) -> SimOverview:
    """Unpaged sim aggregate, cached against the run stores' fingerprint.

    The KPI band sums over every run, so paging can't shrink the work — but
    nothing in a run store changes between two page clicks, and *that* can be
    checked with one stat sweep instead of redoing the sum. ``fingerprint`` is
    the key only (see `library.fingerprint`); a new run or an advancing
    in-flight stage changes it and this recomputes.

    ``recent`` holds ALL runs here; `sim_overview` slices it. Callers must
    treat the returned object as read-only — it is shared across requests.
    """
    roots = [Path(r) for r in roots_key]
    runs: list[SimRunRow] = []
    turns_total = 0
    tokens_total = 0
    cost_total = 0.0
    run_costed = 0
    result_cost_total = 0.0
    costed = 0  # sims that actually carry a known cost_usd — avg_cost divides by this, not total
    input_cost_total = 0.0
    input_costed = 0
    output_cost_total = 0.0
    output_costed = 0
    priced_calls_total = 0
    cost_calls_total = 0
    unknown_calls_total = 0
    achieved = not_achieved = errors = 0
    total = 0

    for card in library.scan(roots):
        if card.surface != 'sim':
            continue
        if (lifecycle := _manifest_lifecycle(card)) is not None:
            runs.append(
                SimRunRow(
                    rid=card.id,
                    name=card.name,
                    when=card.created_at,
                    targets=[],
                    status=lifecycle,
                    score=None,
                    cases=0,
                    cost=None,
                    error=lifecycle == 'error',
                    has_report=False,
                )
            )
            continue
        stats = _cached_stats(card.path, _sim_run_stats)
        if stats is None:
            continue

        total += stats.cases
        turns_total += stats.turns
        tokens_total += stats.tokens
        costed += stats.costed
        if stats.result_cost_total is not None:
            result_cost_total += stats.result_cost_total
        input_cost_total += stats.input_cost
        input_costed += stats.input_costed
        output_cost_total += stats.output_cost
        output_costed += stats.output_costed
        priced_calls_total += stats.priced_calls
        cost_calls_total += stats.cost_calls
        unknown_calls_total += stats.unknown_calls
        achieved += stats.achieved
        not_achieved += stats.not_achieved
        errors += stats.errors
        if stats.cost is not None:
            cost_total += stats.cost
            run_costed += 1

        runs.append(
            SimRunRow(
                rid=card.id,
                name=card.name,
                when=card.created_at,
                targets=[stats.target],
                status=_lifecycle_status(
                    broken=bool(card.error), all_errored=(stats.cases > 0 and stats.errors == stats.cases)
                ),
                score=stats.score,
                cases=stats.cases,
                cost=stats.cost,
                error=bool(card.error),
                achieved=stats.achieved,
                errors=stats.errors,
            )
        )

    runs.sort(key=lambda r: r.when, reverse=True)
    return SimOverview(
        simulations_run=total,
        goal_completion=(achieved / total) if total > errors else None,
        avg_turns=(turns_total / total) if total else None,
        avg_tokens=(tokens_total / total) if total else None,
        total_cost=cost_total if run_costed else None,
        avg_cost=(result_cost_total / costed) if costed else None,
        avg_input_cost=(input_cost_total / input_costed) if input_costed else None,
        avg_output_cost=(output_cost_total / output_costed) if output_costed else None,
        priced_calls=priced_calls_total,
        cost_calls=cost_calls_total,
        unknown_calls=unknown_calls_total,
        achieved=achieved,
        not_achieved=not_achieved,
        errors=errors,
        recent=runs,
        total_runs=len(runs),
    )


def sim_overview(roots: list[Path] | None = None, *, page: int = 1, per_page: int = DEFAULT_PAGE_SIZE) -> SimOverview:
    """Aggregate the sim run store into headline KPIs plus a run-level table
    (one row per full simulation run). Rows are newest-first, sliced to the
    requested page of ``per_page`` (``total_runs`` carries the full count)."""
    agg = _sim_aggregate(_roots_key(roots), library.fingerprint(roots))
    page = min(max(1, page), max(1, -(-agg.total_runs // per_page)))
    return replace(agg, recent=agg.recent[(page - 1) * per_page : page * per_page], page=page, per_page=per_page)


def sim_run_rows(roots: list[Path] | None = None) -> list[SimRunRow]:
    """Every sim run row, newest first, from the same cached aggregate as `sim_overview`."""
    return _sim_aggregate(_roots_key(roots), library.fingerprint(roots)).recent


# ---------------------------------------------------------------------------
# Red Team overview (item-level, one row per attack) — RES-1021
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RedTeamRunRow:
    """One full red team run, as the design's run-level table row."""

    rid: str  # report id (row links here)
    name: str  # run_name / description
    when: datetime  # created_at (rendered relative in the view)
    targets: list[tuple[str, str]]  # (label, icon-kind) per tested agent/model
    status: str  # run lifecycle: 'finished' | 'error' | 'running' | 'cancelled'
    score: float | None  # resistance rate, 0..1
    cases: int  # number of attacks in the run
    cost: float | None  # summed cost_usd for the run; None when not recorded
    error: bool
    vulnerable: int = 0  # evaluated attacks that broke the agent
    evaluated: int = 0  # attacks that produced a verdict (the ASR denominator)
    has_report: bool = True  # False for a row listed from its manifest alone


@dataclass(frozen=True)
class RedTeamOverview:
    """Rolled-up Red Team surface data: KPI cards + recent-runs table."""

    attacks_run: int
    break_rate: float | None  # share of evaluated attacks that were vulnerable
    critical_findings: int
    avg_robustness: float | None  # attack-weighted resistance, 0..1
    total_cost: float | None  # summed cost_usd across red team runs
    total_input_cost: float | None = None  # summed input_cost across red team runs
    total_output_cost: float | None = None  # summed output_cost across red team runs
    priced_calls: int = 0  # LLM calls that reported a cost
    cost_calls: int = 0  # LLM calls seen alongside those, for the coverage label
    unknown_calls: int = 0  # costed calls whose coverage predates priced_calls
    recent: list[RedTeamRunRow] = field(default_factory=list)  # newest run first, current page
    total_runs: int = 0  # total runs before paging (for the pager)
    page: int = 1
    per_page: int = DEFAULT_PAGE_SIZE


def _redteam_targets(data: dict[str, object]) -> list[tuple[str, str]]:
    """One (label, icon-kind) per distinct tested agent/model, so multi-target
    runs render as separate chips instead of a comma-joined blob. Dedupes by
    agent identity (key/model), preferring a display name for the label."""
    seen: dict[str, list[str]] = {}
    order: list[str] = []
    for res in _results(data):
        agent = res.get('agent')
        agent = agent if isinstance(agent, dict) else {}
        ident = agent.get('key') or agent.get('model')
        label = agent.get('display_name') or agent.get('key') or agent.get('model')
        if not isinstance(label, str) or not label:
            continue
        ident = ident if isinstance(ident, str) and ident else label
        kind = 'agent' if agent.get('key') else ('llm' if agent.get('model') else 'other')
        if ident not in seen:
            order.append(ident)
            seen[ident] = [label, kind]
        elif agent.get('display_name'):  # upgrade the label to the display name
            seen[ident][0] = str(agent['display_name'])
    if order:
        return [(seen[i][0], seen[i][1]) for i in order]
    # Fallback: the run's tested_agents strings (strip agent:/deployment: prefix).
    out: list[tuple[str, str]] = []
    tested = data.get('tested_agents')
    if isinstance(tested, list):
        for t in tested:
            if isinstance(t, str) and t:
                name = t.split(':', 1)[1] if t.startswith(('agent:', 'deployment:')) else t
                out.append((name, 'deployment' if t.startswith('deployment:') else 'agent'))
            elif isinstance(t, dict):
                val = t.get('display_name') or t.get('key')
                if isinstance(val, str) and val:
                    out.append((val, 'agent'))
    return out or [('unknown', 'other')]


@dataclass(frozen=True)
class _RedTeamRunStats:
    """One red team run's contribution to `redteam_overview`.

    Same trick as `_SimRunStats`: scalars only, so the report JSON behind
    them can be dropped.
    """

    attacks: int
    evaluated: int
    vulnerable: int
    critical: int
    errors: int
    cost: float | None
    input_cost: float | None
    output_cost: float | None
    priced_calls: int
    cost_calls: int
    unknown_calls: int
    resistance: float | None
    cases: int
    targets: tuple[tuple[str, str], ...]


@functools.lru_cache(maxsize=4096)
def _redteam_run_stats(path_str: str, mtime_ns: int) -> _RedTeamRunStats | None:  # mtime_ns is only the cache key
    """Distil one red team report into overview stats. See `_sim_run_stats`."""
    try:
        data = library.read_json_cached(Path(path_str))
    except (OSError, ValueError):
        return None
    summary = data.get('summary')
    summary = summary if isinstance(summary, dict) else {}
    usage = summary.get('token_usage_total')
    priced, calls, unknown = _cost_calls(usage)
    counts = _redteam_counts(data)
    resistance = _as_float_or_none(summary.get('resistance_rate')) if 'resistance_rate' in summary else None
    if resistance is None:
        resistance = _legacy_resistance(counts)
    if zero_evaluated_attacks(summary):
        # Same no-score rule as the landing rows: zero evaluated attacks
        # means the rate is only the schema default, never a real score.
        resistance = None
    cost = _cost_usd(usage)
    if cost is None:
        reason = 'no summary token_usage_total' if usage is None else 'unreadable summary token_usage_total'
        logger.warning(
            'redteam run {} has {}; falling back to legacy per-result cost',
            path_str,
            reason,
        )
        cost = counts.cost
    return _RedTeamRunStats(
        attacks=counts.attacks,
        evaluated=counts.evaluated,
        vulnerable=counts.vulnerable,
        critical=counts.by_severity.get('critical', 0),
        errors=counts.errors,
        cost=cost,
        input_cost=_input_cost(usage),
        output_cost=_output_cost(usage),
        priced_calls=priced,
        cost_calls=calls,
        unknown_calls=unknown,
        resistance=resistance,
        cases=_as_int(summary.get('total_attacks')) or counts.attacks,
        targets=tuple(_redteam_targets(data)),
    )


@functools.lru_cache(maxsize=4)
def _redteam_aggregate(roots_key: tuple[str, ...], fingerprint: tuple[int, int, int]) -> RedTeamOverview:
    """Unpaged red team aggregate, cached on fingerprint. See `_sim_aggregate`."""
    roots = [Path(r) for r in roots_key]
    runs: list[RedTeamRunRow] = []
    evaluated = 0
    vulnerable = 0
    critical = 0
    resistant = 0
    cost_total = 0.0
    has_cost = False
    input_cost_total = 0.0
    has_input_cost = False
    output_cost_total = 0.0
    has_output_cost = False
    priced_calls_total = 0
    cost_calls_total = 0
    unknown_calls_total = 0
    total_attacks = 0

    for card in library.scan(roots):
        if card.surface != 'redteam':
            continue
        if (lifecycle := _manifest_lifecycle(card)) is not None:
            runs.append(
                RedTeamRunRow(
                    rid=card.id,
                    name=card.name,
                    when=card.created_at,
                    targets=[],
                    status=lifecycle,
                    score=None,
                    cases=0,
                    cost=None,
                    error=lifecycle == 'error',
                    has_report=False,
                )
            )
            continue
        stats = _cached_stats(card.path, _redteam_run_stats)
        if stats is None:
            continue

        if stats.cost is not None:
            cost_total += stats.cost
            has_cost = True
        if stats.input_cost is not None:
            input_cost_total += stats.input_cost
            has_input_cost = True
        if stats.output_cost is not None:
            output_cost_total += stats.output_cost
            has_output_cost = True
        priced_calls_total += stats.priced_calls
        cost_calls_total += stats.cost_calls
        unknown_calls_total += stats.unknown_calls

        total_attacks += stats.attacks
        evaluated += stats.evaluated
        vulnerable += stats.vulnerable
        resistant += stats.evaluated - stats.vulnerable
        critical += stats.critical

        runs.append(
            RedTeamRunRow(
                rid=card.id,
                name=card.name,
                when=card.created_at,
                targets=list(stats.targets),
                status=_lifecycle_status(
                    broken=bool(card.error), all_errored=(stats.attacks > 0 and stats.errors == stats.attacks)
                ),
                score=stats.resistance,
                cases=stats.cases,
                cost=stats.cost,
                error=bool(card.error),
                vulnerable=stats.vulnerable,
                evaluated=stats.evaluated,
            )
        )

    runs.sort(key=lambda r: r.when, reverse=True)
    return RedTeamOverview(
        attacks_run=total_attacks,
        break_rate=(vulnerable / evaluated) if evaluated else None,
        critical_findings=critical,
        avg_robustness=(resistant / evaluated) if evaluated else None,
        total_cost=cost_total if has_cost else None,
        total_input_cost=input_cost_total if has_input_cost else None,
        total_output_cost=output_cost_total if has_output_cost else None,
        priced_calls=priced_calls_total,
        cost_calls=cost_calls_total,
        unknown_calls=unknown_calls_total,
        recent=runs,
        total_runs=len(runs),
    )


def redteam_overview(
    roots: list[Path] | None = None, *, page: int = 1, per_page: int = DEFAULT_PAGE_SIZE
) -> RedTeamOverview:
    """Aggregate the red team run store into headline KPIs plus a run-level table
    (one row per full red team run). Rows are newest-first, sliced to the requested
    page of ``per_page`` (``total_runs`` carries the full count)."""
    agg = _redteam_aggregate(_roots_key(roots), library.fingerprint(roots))
    page = min(max(1, page), max(1, -(-agg.total_runs // per_page)))  # past the end shows the last page
    return replace(agg, recent=agg.recent[(page - 1) * per_page : page * per_page], page=page, per_page=per_page)


# ---------------------------------------------------------------------------
# Pairwise overview (run-level, one row per pairwise run)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairwiseRunRow:
    """One full pairwise run, as a row of the shared run overview table."""

    rid: str  # report id (row links here)
    name: str
    when: datetime
    label_a: str  # the two systems compared
    label_b: str
    comparisons: int
    decided: int | None  # comparisons the panel decided (a win or a tie); None when the run saved no rollup
    cost: float | None  # summed comparison cost; None when no comparison recorded one
    error: bool
    status: str = 'finished'


@dataclass(frozen=True)
class PairwiseOverview:
    """Rolled-up Pairwise surface data: KPI cards + recent-runs table."""

    comparisons: int
    decided: int
    called_rate: float | None  # decided / comparisons across runs with a rollup
    judges: int  # distinct judges across every run
    total_cost: float | None
    priced_calls: int = 0
    cost_calls: int = 0
    unknown_calls: int = 0
    recent: list[PairwiseRunRow] = field(default_factory=list)  # newest run first, current page
    total_runs: int = 0
    page: int = 1
    per_page: int = DEFAULT_PAGE_SIZE


@dataclass(frozen=True)
class _PairwiseRunStats:
    """One pairwise run's contribution to `pairwise_overview`. See `_SimRunStats`."""

    label_a: str
    label_b: str
    comparisons: int
    decided: int | None  # None when the run saved no rollup
    judges: tuple[str, ...]
    cost: float | None
    priced_calls: int
    cost_calls: int
    unknown_calls: int


@functools.lru_cache(maxsize=4096)
def _pairwise_run_stats(path_str: str, mtime_ns: int) -> _PairwiseRunStats | None:  # mtime_ns is only the cache key
    """Distil one pairwise run into overview stats. See `_sim_run_stats`."""
    try:
        data = library.read_json_cached(Path(path_str))
    except (OSError, ValueError):
        return None
    entries = _entries(data)
    usages = [_comparison_usage(entry) for entry in entries]
    costs = [c for c in (_cost_usd(u) for u in usages) if c is not None]
    calls = [_cost_calls(u) for u in usages]
    report = data.get('report')
    report = report if isinstance(report, dict) else {}
    comparisons = _as_int(report.get('comparisons')) or len(entries)
    inconclusive = _as_float_or_none(report.get('inconclusive_rate'))
    # Same basis as the landing score (`_pairwise_row`): the share of comparisons the panel decided.
    decided = round(comparisons * (1.0 - inconclusive)) if inconclusive is not None else None
    judges = data.get('judges')
    return _PairwiseRunStats(
        label_a=str(data.get('label_a') or 'A'),
        label_b=str(data.get('label_b') or 'B'),
        comparisons=comparisons,
        decided=decided,
        judges=tuple(str(j) for j in judges) if isinstance(judges, list) else (),
        cost=math.fsum(costs) if costs else None,
        priced_calls=sum(c[0] for c in calls),
        cost_calls=sum(c[1] for c in calls),
        unknown_calls=sum(c[2] for c in calls),
    )


@functools.lru_cache(maxsize=4)
def _pairwise_aggregate(roots_key: tuple[str, ...], fingerprint: tuple[int, int, int]) -> PairwiseOverview:
    """Unpaged pairwise aggregate, cached on fingerprint. See `_sim_aggregate`."""
    runs: list[PairwiseRunRow] = []
    costs: list[float] = []
    judges: set[str] = set()
    comparisons = decided = rated = 0
    priced = calls = unknown = 0
    for card in library.scan([Path(r) for r in roots_key]):
        if card.surface != 'pairwise' or card.path is None:
            continue
        stats = _cached_stats(card.path, _pairwise_run_stats)
        if stats is None:
            continue
        comparisons += stats.comparisons
        if stats.decided is not None:
            decided += stats.decided
            rated += stats.comparisons
        judges.update(stats.judges)
        if stats.cost is not None:
            costs.append(stats.cost)
        priced += stats.priced_calls
        calls += stats.cost_calls
        unknown += stats.unknown_calls
        runs.append(
            PairwiseRunRow(
                rid=card.id,
                name=card.name,
                when=card.created_at,
                label_a=stats.label_a,
                label_b=stats.label_b,
                comparisons=stats.comparisons,
                decided=stats.decided,
                cost=stats.cost,
                error=bool(card.error),
                status=_lifecycle_status(broken=bool(card.error)),
            )
        )
    runs.sort(key=lambda r: r.when, reverse=True)
    return PairwiseOverview(
        comparisons=comparisons,
        decided=decided,
        called_rate=decided / rated if rated else None,
        judges=len(judges),
        total_cost=math.fsum(costs) if costs else None,
        priced_calls=priced,
        cost_calls=calls,
        unknown_calls=unknown,
        recent=runs,
        total_runs=len(runs),
    )


def pairwise_overview(
    roots: list[Path] | None = None, *, page: int = 1, per_page: int = DEFAULT_PAGE_SIZE
) -> PairwiseOverview:
    """Aggregate the pairwise run store into headline KPIs plus a run-level table. See `sim_overview`."""
    agg = _pairwise_aggregate(_roots_key(roots), library.fingerprint(roots))
    page = min(max(1, page), max(1, -(-agg.total_runs // per_page)))
    return replace(agg, recent=agg.recent[(page - 1) * per_page : page * per_page], page=page, per_page=per_page)
