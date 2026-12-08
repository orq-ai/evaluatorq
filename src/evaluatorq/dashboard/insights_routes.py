"""Route handlers for launching and reviewing Insights runs."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import itertools
import json
from collections import OrderedDict
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote, urlencode

from loguru import logger
from pydantic import ValidationError
from starlette.datastructures import UploadFile
from starlette.requests import Request  # noqa: TC002 — FastHTML inspects this annotation at runtime
from starlette.responses import JSONResponse, RedirectResponse, Response
from starlette.routing import Route

from evaluatorq.common.orq_client import close_orq_client
from evaluatorq.common.reports import esc
from evaluatorq.common.run_manifest import list_manifests, read_manifest
from evaluatorq.dashboard import library
from evaluatorq.dashboard.auth import account_identity, auth_identity, build_orq_client, verified_account_identity
from evaluatorq.dashboard.insights_estimate_views import (
    render_compact_estimate,
    render_estimate,
    render_estimate_unavailable,
)
from evaluatorq.dashboard.insights_launch import (
    InsightsLaunchSpec,
    _read_approved_finder_export,
    cancel_insights_run,
    get_finder_exports_dir,
    launch_insights,
    reconcile_stale_worker,
)
from evaluatorq.dashboard.insights_review_data import build_review_payload, build_signal_detail_payload
from evaluatorq.dashboard.insights_review_views import review_page
from evaluatorq.dashboard.insights_run_form import (
    INSIGHTS_MODEL_FIELDS,
    RunFormValues,
    facet_options,
    render_plan,
    render_recent_files,
    render_run_form,
    render_run_page,
)
from evaluatorq.dashboard.insights_sessions_views import render_session_results
from evaluatorq.dashboard.insights_trace_source import load_orq_record, load_snapshot_record, source_not_rereadable
from evaluatorq.dashboard.insights_uploads import (
    MAX_INSIGHTS_UPLOAD_BYTES,
    SNAPSHOT_TOO_LARGE_MESSAGE,
    UploadRequestTooLargeError,
    UploadTooLargeError,
    cleanup_expired_uploads,
    is_uploaded_source,
    limit_request_body,
    read_uploaded_source,
    receive_upload,
    recent_trace_files,
    store_upload,
)
from evaluatorq.dashboard.insights_views import (
    LIVE_TARGET,
    TABS,
    map_payload,
    overview_live,
    overview_page,
    projection_notice,
    run_progress_live,
    running_page,
    tab_content,
    tabs,
    trace_detail_page,
    unreadable_page,
)
from evaluatorq.dashboard.model_choices import catalogue_entry, model_groups
from evaluatorq.dashboard.project_browser import list_project_directories
from evaluatorq.dashboard.security import csrf_token, request_rejected
from evaluatorq.dashboard.trace_finder.routes import browser_offset_zone, selected_dashboard_auth, span_tree_fragment
from evaluatorq.dashboard.trace_finder.views import trace_conversation, unavailable_conversation
from evaluatorq.dashboard.view import model_control, remember_run_list, run_list_params, run_paging
from evaluatorq.insights.estimate import StageModels, estimate_run, stage_seconds, trace_bound
from evaluatorq.insights.models import InsightsRun, LabelSpec, label_key, population_source, reads_orq
from evaluatorq.insights.population import PopulationError, preview_snapshot, projection_coverage, snapshot_documents
from evaluatorq.insights.presets import CODING_CONVERSATION_LABELS, CODING_LABELS, LABEL_PRESETS, SENTIMENT
from evaluatorq.insights.progress import run_manifest_for
from evaluatorq.insights.store import get_insights_runs_dir, list_run_paths
from evaluatorq.local_sessions import (
    MAX_SELECTED_SESSIONS,
    MAX_SESSION_TEXT_CHARS,
    SESSION_FAMILIES,
    SESSION_SOURCES,
    SessionLoadError,
    SessionQuery,
    SessionRef,
    SnapshotTooLarge,
    build_session_snapshot,
    day_window,
    search_sessions,
    session_roots,
)
from evaluatorq.trace_finder.export import RunExport
from evaluatorq.trace_finder.facets import load_facet_catalogue
from evaluatorq.trace_finder.models import FACET_NAMES, FacetCatalogue, FacetSelection
from evaluatorq.trace_finder.orq_source import OrqTraceSource
from evaluatorq.trace_finder.settings import (
    MAX_TRACE_INPUT_CHARS,
    MIN_TRACE_INPUT_CHARS,
    effective_settings,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from evaluatorq.common.model_catalogue import ModelInfo
    from evaluatorq.contracts import RunManifest
    from evaluatorq.dashboard.auth import DashboardAuth
    from evaluatorq.dashboard.insights_launch import FormSource
    from evaluatorq.insights.estimate import RunEstimate
    from evaluatorq.insights.models import TraceInsight
    from evaluatorq.trace_finder.models import TraceRecord


def _snapshot_classifier_questions(form: Any) -> dict[str, dict[str, Any]] | None:
    """Build the selected question mapping whose serialized payload shares the request cap."""
    if not any(name in form for name in ('labels', 'dimensions', 'coding_labels', 'custom_labels_json')):
        return None
    selected = [LABEL_PRESETS[name] for name in form.getlist('labels')]
    if 'sentiment' in form.getlist('dimensions') and not any(spec.name == 'sentiment' for spec in selected):
        selected.append(SENTIMENT)
    custom = json.loads(str(form.get('custom_labels_json') or '[]'))
    if not isinstance(custom, list):
        raise TypeError('custom label questions must be a list')
    selected.extend(LabelSpec.model_validate(item) for item in custom)
    coding_by_name = {spec.name: spec for spec in CODING_LABELS[1:]}
    selected.extend(
        spec for name in form.getlist('coding_labels') if (spec := coding_by_name[name]) in CODING_CONVERSATION_LABELS
    )
    return {spec.name: spec.to_question({}).model_dump(mode='json') for spec in selected}


def _entries(
    directory: Path,
) -> tuple[list[tuple[str, str, str]], dict[str, tuple[Path, InsightsRun | str]], dict[str, RunManifest]]:
    manifests = list_manifests(directory)
    try:
        for manifest in manifests:
            # This route owns only Insights worker leases. Other dashboard
            # surfaces share the manifest directory and must keep their state.
            if manifest.surface.value == 'insights':
                reconcile_stale_worker(directory, manifest.run_id)
    except (OSError, ValueError) as exc:
        logger.warning('Could not reconcile stale Insights workers in {}: {}', directory, exc)
    entries: list[tuple[str, str, str]] = []
    loaded: dict[str, tuple[Path, InsightsRun | str]] = {}
    aliases: list[tuple[str, tuple[Path, InsightsRun | str]]] = []
    seen_run_ids: set[str] = set()
    for path in list_run_paths(directory):
        try:
            run: InsightsRun | str = library.load_model_cached(path, InsightsRun.model_validate)
        except (OSError, ValueError, TypeError) as exc:
            run = f'{type(exc).__name__}: {exc}'
            logger.warning('Unreadable Insights run {}: {}', path, run)
        if isinstance(run, InsightsRun):
            key = run.run_id
            if key not in seen_run_ids:
                entries.append((key, run.run_name, run.status))
                loaded[key] = (path, run)
                seen_run_ids.add(key)
            aliases.append((path.stem, (path, run)))
        else:
            key = path.stem
            entries.append((key, path.stem, 'unreadable'))
            loaded.setdefault(key, (path, run))
    # Path stems are compatibility aliases. Install them only after every
    # persisted run ID is known so an alias can never shadow a canonical ID.
    for alias, target in aliases:
        loaded.setdefault(alias, target)
    manifests = list_manifests(directory)
    manifest_by_id = {manifest.run_id: manifest for manifest in manifests if manifest.surface.value == 'insights'}
    # Runs saved without a sidecar manifest still show their stages: rebuilt from the run file.
    for _, run in loaded.values():
        if isinstance(run, InsightsRun) and run.run_id not in manifest_by_id:
            manifest_by_id[run.run_id] = run_manifest_for(run)
    known = {item[0] for item in entries}
    manifest_entries = []
    for manifest in manifests:
        if manifest.surface.value != 'insights' or manifest.run_id in known:
            continue
        status = manifest.status.value
        manifest_entries.append((manifest.run_id, manifest.run_name, status))
        loaded[manifest.run_id] = (directory / f'{manifest.run_id}.json', status)
    return manifest_entries + entries, loaded, manifest_by_id


def _html(content: str, status_code: int = 200, media_type: str = 'text/html') -> Response:
    return Response(content, status_code=status_code, media_type=media_type)


def _validation_message(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return '; '.join(error['msg'].removeprefix('Value error, ') for error in exc.errors())
    return str(exc)


def _snapshot_trace_count(raw_path: str) -> int:
    """How many traces a local file holds, read once per unchanged file (see `_count_snapshot_traces`)."""
    try:
        found = Path(raw_path).expanduser().stat()
    except OSError as exc:
        raise PopulationError(f'loading local trace snapshot {raw_path} failed: {exc}') from exc
    return _count_snapshot_traces(raw_path, found.st_ino, found.st_size, found.st_mtime_ns)


# ponytail: the estimate refreshes on every form change; an unchanged file is parsed once per process.
@functools.lru_cache(maxsize=16)
def _count_snapshot_traces(raw_path: str, inode: int, size: int, mtime_ns: int) -> int:
    del inode, size, mtime_ns
    return preview_snapshot(raw_path)['n_traces']


async def _estimate(app: Any, spec: InsightsLaunchSpec) -> RunEstimate:
    """The traces, cost and time a run with *spec* would use, from the catalogue, prices and earlier runs."""
    finder_count: int | None = None
    snapshot_count: int | None = None
    catalogue = FacetCatalogue()
    if spec.source == 'finder':
        raw = spec.validated_finder_export_snapshot()
        finder_count = None if raw is None else len(RunExport.model_validate_json(raw).matched_trace_ids)
    elif spec.source == 'snapshot':
        try:
            snapshot_count = await asyncio.to_thread(_snapshot_trace_count, spec.snapshot_path)
        except PopulationError as exc:
            logger.warning('Could not count the traces in the local file for the estimate: {}', exc)
    else:
        loaded, _, _ = await _catalogue(app, spec.window_days)
        catalogue = loaded or FacetCatalogue()
    bound = trace_bound(
        spec.source,
        catalogue=catalogue,
        facets=spec.facets,
        limit=spec.limit,
        finder_count=finder_count,
        snapshot_count=snapshot_count,
    )
    models = StageModels(summary=spec.summary_model, classifier=spec.classifier_model, embedding=spec.embedding_model)
    prices: dict[str, ModelInfo | None] = {}
    try:
        auth = selected_dashboard_auth(app)
    except (RuntimeError, ValueError) as exc:
        logger.warning('No Orq catalogue for the Insights estimate prices: {}', exc)
    else:
        chosen = sorted({models.summary, models.classifier, models.embedding})
        entries = await asyncio.gather(*(catalogue_entry(auth, model) for model in chosen))
        prices = dict(zip(chosen, entries, strict=True))
    seconds = await asyncio.to_thread(stage_seconds, get_insights_runs_dir())
    return estimate_run(
        bound=bound,
        dimensions=spec.dimension_names(),
        question_count=len(spec.labels) + len(spec.custom_labels),
        coding=spec.coding_enabled,
        models=models,
        prices=prices,
        seconds=seconds,
        parallelism=spec.parallelism,
        query=spec.source == 'query',
        sentiment_selected='sentiment' in spec.labels,
        trace_input_chars=spec.trace_input_chars,
    )


async def _model_rejection(auth: DashboardAuth, spec: InsightsLaunchSpec) -> str | None:
    """Why the catalogue says a chosen model cannot do its job, or `None` when it can or cannot be checked."""
    unchecked: list[str] = []
    checks = [
        (field, wrong_for, getattr(spec, field))
        for field, wrong_for in (
            ('classifier_model', lambda info: not info.supports_classify),
            ('embedding_model', lambda info: info.model_type != 'embedding'),
        )
        if getattr(spec, field)
    ]
    infos = await asyncio.gather(*(catalogue_entry(auth, model) for _, _, model in checks))
    for (field, wrong_for, model), info in zip(checks, infos, strict=True):
        if info is None:
            unchecked.append(field)
        elif wrong_for(info):
            what = 'serve /decisions' if field == 'classifier_model' else 'produce embeddings'
            return f'{INSIGHTS_MODEL_FIELDS[field][1]} {model} cannot {what}. Choose another from the list.'
    if unchecked:
        logger.warning(
            'Orq model catalogue has no entry for {}; accepting the typed values unchecked',
            ' and '.join(f'{field} {getattr(spec, field)!r}' for field in unchecked),
        )
    return None


def _run_form_response(values: RunFormValues, error: str | None, status_code: int) -> Response:
    """The run form as a page or a dialog fragment to match `values.mount`."""
    token = csrf_token()
    if values.mount == 'dialog':
        return _html(render_run_form(values, csrf=token, error=error), status_code)
    return _html(render_run_page(values, csrf=token, error=error), status_code)


def _load_run(run_id: str) -> InsightsRun | None:
    _, loaded, _ = _entries(get_insights_runs_dir())
    resolved = _resolve(run_id, loaded)
    return resolved[1] if resolved is not None and isinstance(resolved[1], InsightsRun) else None


def _resolve_trace(run_id: str, trace_id: str | None, span_id: str | None) -> tuple[InsightsRun, TraceInsight] | str:
    """Find a run's analysed trace, or say why not; an empty ``span_id`` means the trace was analysed without one."""
    run = _load_run(run_id)
    if run is None:
        return 'Insights run not found.'
    span_id = span_id or None
    trace = next((item for item in run.traces if item.trace_id == trace_id and item.span_id == span_id), None)
    if trace is None:
        return 'Trace not found in this Insights run.'
    return run, trace


def _recorded_orq_scope(run: InsightsRun) -> dict[str, Any] | None:
    """Return a recorded Orq identity and scope, or None when absent or malformed (logged)."""
    scope = run.population.get('orq_scope')
    if scope is None:
        return None
    if (
        isinstance(scope, dict)
        and isinstance(scope.get('account'), str)
        and isinstance(scope.get('account_label'), str)
        and all(isinstance(scope.get(key), str | None) for key in ('workspace', 'project'))
        and scope.get('account_version') in (None, '2')
    ):
        return scope
    logger.warning('Insights run {} has a malformed orq_scope; using the Settings scope', run.run_id)
    return None


@asynccontextmanager
async def _orq_client(
    app: Any, auth: DashboardAuth, *, scope: dict[str, str | None] | None = None
) -> AsyncGenerator[Any, None]:
    """Build an Orq client for ``auth`` and close it; a CLI login is scoped to ``scope``, else the Settings scope.

    Yields:
        The client; a construction failure raises before the yield.
    """
    if auth.method != 'cli_oauth':
        workspace = project = None
    elif scope is not None:
        workspace, project = scope.get('workspace'), scope.get('project')
    else:
        settings = app.state.finder_settings
        workspace, project = settings.orq_workspace, settings.orq_project_id
    orq = build_orq_client(auth, workspace=workspace, project=project)
    try:
        yield orq
    finally:
        try:
            await close_orq_client(orq)
        except Exception as exc:  # noqa: BLE001 — cleanup must not hide the response
            logger.warning('Could not close the Insights Orq client: {}', exc)


@asynccontextmanager
async def _trace_source(app: Any, run: InsightsRun) -> AsyncGenerator[OrqTraceSource | str, None]:
    """Open an Orq trace source for one request, in the account and scope ``run`` recorded when it has one.

    Yields:
        The source, or the user-facing reason it could not be opened, after logging the cause once.
    """
    try:
        auth = selected_dashboard_auth(app)
    except ValueError as exc:
        logger.warning('Insights trace source unavailable: {}', exc)
        yield 'Connect an Orq account in Settings to load this conversation.'
        return
    scope = _recorded_orq_scope(run)
    if scope is not None and scope.get('account_version') != '2':
        try:
            account = await asyncio.to_thread(account_identity, auth)
        except Exception as exc:  # noqa: BLE001 — an unreadable login renders a visible unavailable state
            logger.warning('Insights trace source could not identify the selected Orq account: {}', exc)
            yield 'Could not connect to Orq with the account selected in Settings.'
            return
        if account != scope['account']:
            logger.warning(
                'Insights run {} read Orq as {}, but Settings selects {}',
                run.run_id,
                scope['account_label'],
                auth.label,
            )
            yield (
                f'This run read Orq as {scope["account_label"]}. Select that account in Settings to load this conversation.'
            )
            return
    async with AsyncExitStack() as stack:
        try:
            orq = await stack.enter_async_context(_orq_client(app, auth, scope=scope))
        except Exception as exc:  # noqa: BLE001 — client construction failures render a visible unavailable state
            logger.warning('Insights trace source could not be created: {}', exc)
            yield 'Could not connect to Orq with the account selected in Settings.'
            return
        if scope is not None and scope.get('account_version') == '2':
            try:
                account = await verified_account_identity(auth, orq)
            except Exception as exc:  # noqa: BLE001 — verification failure must not read trace data
                logger.warning('Insights trace source could not verify the selected Orq account: {}', exc)
                yield 'Could not verify the Orq account selected in Settings to load this conversation.'
                return
            if account != scope['account']:
                logger.warning(
                    'Insights run {} read Orq as {}, but Settings selects {}',
                    run.run_id,
                    scope['account_label'],
                    auth.label,
                )
                yield (
                    f'This run read Orq as {scope["account_label"]}. Select that account in Settings to load this conversation.'
                )
                return
        try:
            source = OrqTraceSource(orq)
        except Exception as exc:  # noqa: BLE001 — source construction failures still close the client
            logger.warning('Insights trace source could not be created: {}', exc)
            source = None
        if source is None:
            yield 'Could not connect to Orq with the account selected in Settings.'
            return
        try:
            yield source
        finally:
            try:
                source.close()
            except Exception as exc:  # noqa: BLE001 — cleanup must not hide the trace response
                logger.warning('Could not close the Insights trace source: {}', exc)


def _resolve(run_id: str, loaded: dict[str, tuple[Path, InsightsRun | str]]) -> tuple[Path, InsightsRun | str] | None:
    return loaded.get(run_id)


def _review_hash(run: InsightsRun, tab: str, query: Any) -> str:
    """Translate a legacy tab and its compatible filters into the review URL state."""
    view = {'map': 'map', 'crosstab': 'compare'}.get(tab, 'themes')
    dimensions = run.dimensions
    dimension = query.get('dimension')
    if dimension not in dimensions:
        dimension = next(iter(dimensions), '')
    state: dict[str, str] = {}
    if dimension:
        state['dim'] = dimension
    state['view'] = view
    filters: list[str] = []
    cluster_id = query.get('cluster')
    if cluster_id:
        cluster = (
            next((item for item in dimensions[dimension].clusters if item.id == cluster_id), None)
            if dimension in dimensions
            else None
        )
        if cluster is not None:
            filters.append(f'c:{quote(cluster.id, safe="-_~")}')
    label_name, label_value = query.get('label'), query.get('value')
    label = next((item for item in run.config.labels if item.name == label_name), None)
    if label is not None and label_value:
        valid_value = any(
            trace.labels[label_name].error is None
            and trace.labels[label_name].value is not None
            and label_key(label, trace.labels[label_name].value) == label_value
            for trace in run.traces
            if label_name in trace.labels
        )
        if valid_value:
            filters.append(f'l:{quote(label_name, safe="-_~")}:{quote(label_value, safe="-_~")}')
    if filters:
        state['f'] = '|'.join(filters)
    return '#' + urlencode(state, quote_via=quote, safe='-_.!~*()')


_CatalogueResult = tuple[FacetCatalogue | None, str | None, bool]
_CatalogueKey = tuple[str | None, str, int]


async def _catalogue(app: Any, window_days: int, *, retry: bool = False) -> _CatalogueResult:
    """Cache Orq facet values for the selected window; failures remain visible in the wizard.

    Returns ``(catalogue, source_name, credential_rejected)``. ``retry`` skips a cached answer
    so a user who fixed their credentials is not held to the one-minute failure cache.
    """
    now = datetime.now(timezone.utc)
    try:
        auth = selected_dashboard_auth(app)
    except ValueError as exc:
        logger.warning('Insights facet values are unavailable: {}', exc)
        return None, None, False
    source_name = auth.profile.name if auth.profile else auth.label
    credential_fingerprint = hashlib.sha256(
        f'{auth.method}\0{auth.base_url}\0{auth.api_key or ""}'.encode()
    ).hexdigest()
    cache_key = (source_name, credential_fingerprint, window_days)
    generation = getattr(app.state, 'finder_generation', 0)
    cache: dict[_CatalogueKey, tuple[datetime, FacetCatalogue | None, bool]] | None = getattr(
        app.state, 'insights_facet_catalogues', None
    )
    if cache is None:
        cache = {}
        app.state.insights_facet_catalogues = cache
    cached = cache.get(cache_key)
    if not retry and cached is not None and cached[0] > now:
        return cached[1], source_name, cached[2]

    in_flight: dict[tuple[int, _CatalogueKey], asyncio.Task[tuple[FacetCatalogue | None, bool]]] = getattr(
        app.state, 'insights_facet_catalogue_tasks', {}
    )
    app.state.insights_facet_catalogue_tasks = in_flight
    task_key = (generation, cache_key)
    task = in_flight.get(task_key)
    if task is None:
        task = asyncio.create_task(_load_catalogue(app, cache, generation, cache_key, window_days, now, auth))
        in_flight[task_key] = task

        def discard_finished(done: asyncio.Task[tuple[FacetCatalogue | None, bool]]) -> None:
            if in_flight.get(task_key) is done:
                del in_flight[task_key]

        task.add_done_callback(discard_finished)
    catalogue, credential_rejected = await asyncio.shield(task)
    if generation != getattr(app.state, 'finder_generation', 0):
        return None, source_name, False
    return catalogue, source_name, credential_rejected


async def _load_catalogue(
    app: Any,
    cache: dict[_CatalogueKey, tuple[datetime, FacetCatalogue | None, bool]],
    generation: int,
    cache_key: _CatalogueKey,
    window_days: int,
    now: datetime,
    auth: DashboardAuth,
) -> tuple[FacetCatalogue | None, bool]:
    """Fetch one window catalogue and cache it only while its settings are current."""
    credential_rejected = False
    try:
        async with _orq_client(app, auth) as orq:
            catalogue = await load_facet_catalogue(orq, start=now - timedelta(days=window_days), end=now, limit=50)
    except Exception as exc:  # noqa: BLE001 — provider errors render a visible unavailable state
        credential_rejected = _is_unauthorized(exc)
        logger.warning('Insights facet values are unavailable for the {}-day window: {}', window_days, exc)
        catalogue = None
    if (
        generation == getattr(app.state, 'finder_generation', 0)
        and getattr(app.state, 'insights_facet_catalogues', None) is cache
    ):
        cache[cache_key] = (
            now + timedelta(minutes=5 if catalogue is not None else 1),
            catalogue,
            credential_rejected,
        )
    return catalogue, credential_rejected


def _is_unauthorized(error: Exception) -> bool:
    """Recognize an Orq 401 without exposing provider error text in the UI."""
    status = getattr(error, 'status_code', None)
    if status is None:
        response = getattr(error, 'response', None)
        status = getattr(response, 'status_code', None)
    return status == 401


# Starlette caps a form at 1000 fields; a full selection is MAX_SELECTED_SESSIONS fields plus the filters and token.
_SESSION_FORM_FIELDS = MAX_SELECTED_SESSIONS + 50


def _file_size(raw_path: str) -> int | None:
    """The size of a local file, or `None` (with a warning) when it cannot be read."""
    try:
        return Path(raw_path).expanduser().stat().st_size
    except OSError as exc:
        logger.warning('Could not read the size of the local file for the plan: {}', type(exc).__name__)
        return None


_MAX_SEARCH_TABS = 64
_TAB_ID_CHARS = 64


def _session_query(form: Any) -> SessionQuery:
    """Read the picker's filters; raises `ValueError` with a user-facing message for a bad source, date or offset."""
    chosen = set(form.getlist('session_source'))
    sources = tuple(source for source in SESSION_SOURCES if source in chosen)
    if not sources or chosen - set(SESSION_SOURCES):
        raise ValueError('Choose at least one valid session source.')
    first, last = (str(form.get(name) or '').strip() for name in ('session_from', 'session_to'))
    start = end = None
    if first or last:
        try:
            zone = browser_offset_zone(str(form.get('tz_offset') or ''))
        except ValueError:
            raise ValueError('The browser timezone offset is not usable.') from None
        try:
            days = (date.fromisoformat(first) if first else None, date.fromisoformat(last) if last else None)
        except ValueError:
            raise ValueError('From and To must be dates like 2026-10-07.') from None
        start, end = day_window(*days, zone)
    project_dir = str(form.get('session_project_dir') or '') or None
    if project_dir is not None:
        expanded = Path(project_dir).expanduser()
        if not expanded.is_absolute():
            raise ValueError('Enter an absolute project directory, such as ~/code/repo.')
        project_dir = str(expanded)
    text = str(form.get('session_text') or '').strip() or None
    if text is not None and len(text) > MAX_SESSION_TEXT_CHARS:
        raise ValueError(f'Search text is limited to {MAX_SESSION_TEXT_CHARS} characters.')
    return SessionQuery(
        sources=sources,
        start=start,
        end=end,
        project_dir=project_dir,
        text=text,
        limit=MAX_SELECTED_SESSIONS,
    )


def _session_refs(values: list[str]) -> list[SessionRef]:
    """Decode `{source}:{path}` values; the path is only trusted after `build_session_snapshot` resolves it."""
    if not values:
        raise ValueError('Select at least one session.')
    if len(values) > MAX_SELECTED_SESSIONS:
        raise ValueError(f'Select at most {MAX_SELECTED_SESSIONS} sessions.')
    refs: list[SessionRef] = []
    for value in values:
        source, _, path = value.partition(':')
        try:
            refs.append(SessionRef.model_validate({'source': source, 'path': path}))
        except ValidationError:
            raise ValueError('A selected session is not valid.') from None
    return refs


def register_insights_routes(app: Any) -> None:  # noqa: C901
    """Attach Insights page, fragment, and export routes to *app*."""

    # A search is cancelled only by a newer search from the same browser tab; the dict is bounded by dropping the
    # least recently searching tabs.
    latest_search: OrderedDict[str, int] = OrderedDict()
    search_generations = itertools.count(1)

    @app.get('/insights')
    def insights_home(req: Request) -> Response:
        directory = get_insights_runs_dir()
        cleanup_expired_uploads(directory)
        entries, loaded, manifests = _entries(directory)
        runs = {run_id: item[1] for run_id, item in loaded.items() if isinstance(item[1], InsightsRun)}
        params = run_list_params(req.query_params, cookies=req.cookies)
        page, per_page = run_paging(params)
        show_all = params.get('all') == '1'
        if req.headers.get('hx-target') == LIVE_TARGET:
            # The run list's own poll: send only the list, not the page around it.
            return _html(overview_live(entries, runs, manifests, run_page=page, per_page=per_page, show_all=show_all))
        response = _html(overview_page(entries, runs, manifests, run_page=page, per_page=per_page, show_all=show_all))
        return remember_run_list(response, req.query_params, cookies=req.cookies)

    @app.get('/insights/new')
    def insights_new(req: Request) -> Response:
        directory = get_insights_runs_dir()
        rerun_id = req.query_params.get('rerun')
        if rerun_id:
            _, loaded, _ = _entries(directory)
            resolved = _resolve(rerun_id, loaded)
            if resolved is None or not isinstance(resolved[1], InsightsRun):
                return _html('<p class="insights-empty">Insights run not found.</p>', 404)
            values = RunFormValues.from_run(resolved[1], directory)
        else:
            values = RunFormValues.defaults()
        mount: Literal['page', 'dialog'] = 'dialog' if req.query_params.get('mount') == 'dialog' else 'page'
        return _run_form_response(replace(values, mount=mount), None, 200)

    @app.get('/insights/new/plan')
    async def insights_new_plan(req: Request) -> Response:
        compact = req.query_params.get('compact') == '1'

        def validated() -> tuple[FormSource, InsightsLaunchSpec, list[tuple[str, str]]]:
            values = RunFormValues.from_form(req.query_params)
            spec = InsightsLaunchSpec.model_validate(values.launch_fields())
            return values.source, spec, [] if compact else spec.stages()

        try:
            source, spec, stages = await asyncio.to_thread(validated)
        except (ValidationError, ValueError, TypeError) as exc:
            if req.query_params.get('source') == 'sessions' and not req.query_params.get('trace_file'):
                message = 'Select local sessions and press Continue.'
            else:
                message = _validation_message(exc)
            if compact:
                return _html(render_estimate_unavailable(message))
            return _html(f'<p class="insights-error" role="alert">{esc(message)}</p>', 422)
        estimate = await _estimate(req.app, spec)
        if compact:
            return _html(render_compact_estimate(estimate))
        n_bytes = await asyncio.to_thread(_file_size, spec.snapshot_path) if spec.source == 'snapshot' else None
        return _html(
            f'<div data-part="estimate">{render_estimate(estimate, stages)}</div>'
            f'<div data-part="compact">{render_compact_estimate(estimate)}</div>'
            f'<div data-part="plan">'
            f'{render_plan(spec, stages, source=source, n_traces=estimate.bound.n, n_bytes=n_bytes)}</div>'
        )

    @app.get('/insights/facets')
    async def insights_facets(req: Request) -> Response:
        try:
            window_days = int(req.query_params.get('window_days', '7'))
        except ValueError:
            return _html('<p class="insights-error">Enter a valid window to load facets.</p>', 422)
        if not 1 <= window_days <= 90:
            return _html('<p class="insights-error">Choose a window from 1 to 90 days.</p>', 422)
        selection = FacetSelection.model_validate({
            name: req.query_params.getlist(f'facet_{name}') for name in FACET_NAMES
        })
        catalogue, profile_name, credential_rejected = await _catalogue(
            req.app, window_days, retry=req.query_params.get('retry') == '1'
        )
        return _html(
            facet_options(
                catalogue,
                selection,
                profile_name=profile_name,
                credential_rejected=credential_rejected,
                window_days=window_days,
            )
        )

    @app.get('/insights/files')
    async def insights_files() -> Response:
        try:
            files = await asyncio.to_thread(
                recent_trace_files, runs_dir=get_insights_runs_dir(), finder_dir=get_finder_exports_dir()
            )
        except (OSError, ValueError) as exc:
            logger.warning('Could not list recent Insights trace files: {}', exc)
            return _html('<p class="insights-error" role="status">Recent trace files could not be loaded.</p>', 422)
        return _html(render_recent_files(files))

    @app.post('/insights/uploads')
    async def insights_upload(req: Request) -> Response:
        cleanup_expired_uploads(get_insights_runs_dir())
        limit_request_body(req)
        try:
            form = await req.form()
        except UploadRequestTooLargeError as exc:
            return Response(json.dumps({'error': str(exc)}), status_code=413, media_type='application/json')
        except Exception as exc:  # noqa: BLE001 — malformed multipart input is a client error
            logger.warning('Could not parse Insights source upload: {}', exc)
            return Response(
                json.dumps({'error': 'Could not read the uploaded file.'}),
                status_code=422,
                media_type='application/json',
            )
        try:
            rejected = request_rejected(req, form)
            if rejected:
                return Response(json.dumps({'error': rejected}), status_code=403, media_type='application/json')
            upload = form.get('file')
            if not isinstance(upload, UploadFile) or not upload.filename:
                return Response(
                    json.dumps({'error': 'Choose a JSON file to upload.'}),
                    status_code=422,
                    media_type='application/json',
                )
            try:
                kind, contents = await receive_upload(upload)
                path = await asyncio.to_thread(
                    store_upload,
                    runs_dir=get_insights_runs_dir(),
                    contents=contents,
                    kind=kind,
                    display_name=upload.filename or '',
                )
            except UploadTooLargeError as exc:
                return Response(json.dumps({'error': str(exc)}), status_code=413, media_type='application/json')
            except (OSError, ValueError) as exc:
                return Response(json.dumps({'error': str(exc)}), status_code=422, media_type='application/json')
            return Response(
                json.dumps({'kind': kind, 'path': str(path)}), status_code=201, media_type='application/json'
            )
        finally:
            await form.close()

    @app.post('/insights/snapshot-preview')
    async def insights_snapshot_preview(req: Request) -> Response:
        form = await req.form()
        rejected = request_rejected(req, form)
        if rejected:
            return _html(f'<p class="insights-error" role="alert">{rejected}</p>', 403)
        raw_path = str(form.get('snapshot_path', '')).strip()
        if not raw_path or len(raw_path) > 4096:
            return _html('<p class="insights-error" role="alert">Enter a trace snapshot JSON path.</p>', 422)
        try:
            trace_input_chars = int(str(form.get('trace_input_chars') or effective_settings().trace_input_chars))
            if not MIN_TRACE_INPUT_CHARS <= trace_input_chars <= MAX_TRACE_INPUT_CHARS:
                raise ValueError
        except ValueError:
            return _html('<p class="insights-error" role="alert">Enter a valid model input character cap.</p>', 422)
        classifier_model = str(form.get('classifier_model') or '') or None
        try:
            classifier_questions = _snapshot_classifier_questions(form)
        except (KeyError, TypeError, ValueError, ValidationError):
            return _html(
                '<p class="insights-error" role="alert">Could not read the selected classifier questions.</p>', 422
            )
        try:

            def preview() -> dict[str, Any]:
                from pathlib import Path

                from evaluatorq.trace_finder.models import Snapshot

                path = Path(raw_path).expanduser()
                if is_uploaded_source(get_insights_runs_dir(), path):
                    contents = read_uploaded_source(runs_dir=get_insights_runs_dir(), path=path, kind='snapshot')
                    return projection_coverage(
                        snapshot_documents(Snapshot.model_validate_json(contents)),
                        trace_input_chars=trace_input_chars,
                        classifier_model=classifier_model,
                        classifier_questions=classifier_questions,
                    )
                return preview_snapshot(
                    raw_path,
                    trace_input_chars=trace_input_chars,
                    classifier_model=classifier_model,
                    classifier_questions=classifier_questions,
                )

            coverage = await asyncio.to_thread(preview)
        except (PopulationError, OSError, ValueError):
            return _html('<p class="insights-error" role="alert">Could not read a valid local trace snapshot.</p>', 422)
        if coverage['n_traces'] == 0:
            return _html('<p class="insights-error" role="alert">This trace snapshot contains no traces.</p>', 422)
        return _html(projection_notice(coverage))

    # Plain Starlette routes, not `@app.post`: FastHTML parses every form with Starlette's 1000-field cap before the
    # handler runs, and a full selection is 1000 `session` fields plus the token.
    async def insights_sessions_search(req: Request) -> Response:
        form = await req.form(max_fields=_SESSION_FORM_FIELDS)
        rejected = request_rejected(req, form)
        if rejected:
            return _html(f'<p class="insights-error" role="alert">{esc(rejected)}</p>', 403)
        try:
            query = _session_query(form)
        except ValueError as exc:
            return _html(f'<p class="insights-error" role="alert">{esc(str(exc))}</p>', 422)
        tab = str(form.get('session_tab') or '')[:_TAB_ID_CHARS]
        mine = next(search_generations)
        latest_search[tab] = mine
        latest_search.move_to_end(tab)
        while len(latest_search) > _MAX_SEARCH_TABS:
            latest_search.popitem(last=False)
        result = await asyncio.to_thread(search_sessions, query, cancelled=lambda: latest_search.get(tab) != mine)
        roots_found = any(session_roots(family) for family in SESSION_FAMILIES)
        return _html(
            render_session_results(result, selected=frozenset(form.getlist('selected')), roots_found=roots_found)
        )

    async def insights_sessions_snapshot(req: Request) -> Response:
        form = await req.form(max_fields=_SESSION_FORM_FIELDS)
        rejected = request_rejected(req, form)
        if rejected:
            return JSONResponse({'error': rejected}, status_code=403)
        try:
            refs = _session_refs([str(value) for value in form.getlist('session')])
        except ValueError as exc:
            return JSONResponse({'error': str(exc)}, status_code=422)
        directory = get_insights_runs_dir()
        cleanup_expired_uploads(directory)
        try:
            frozen = await asyncio.to_thread(build_session_snapshot, refs, max_bytes=MAX_INSIGHTS_UPLOAD_BYTES)
        except SnapshotTooLarge:
            return JSONResponse({'error': f'{SNAPSHOT_TOO_LARGE_MESSAGE} Select fewer sessions.'}, status_code=413)
        except SessionLoadError as exc:
            return JSONResponse({'error': str(exc)}, status_code=422)
        try:
            path = await asyncio.to_thread(
                store_upload, runs_dir=directory, contents=frozen.data, kind='snapshot', source='sessions'
            )
        except (OSError, ValueError) as exc:
            return JSONResponse({'error': str(exc)}, status_code=422)
        failed = [{'path': str(ref.path), 'error': error} for ref, error in frozen.failed]
        return JSONResponse(
            {'path': str(path), 'n_sessions': frozen.n_sessions, 'bytes': len(frozen.data), 'failed': failed},
            status_code=201,
        )

    async def insights_sessions_directories(req: Request) -> Response:
        try:
            form = await req.form(max_fields=10)
        except Exception:  # noqa: BLE001 — malformed request form is a client error
            return JSONResponse({'error': 'Could not read the directory request.'}, status_code=422)
        try:
            rejected = request_rejected(req, form)
            if rejected:
                return JSONResponse({'error': rejected}, status_code=403)
            raw_path = form.get('path', '')
            raw_offset = form.get('offset', '0')
            try:
                if not isinstance(raw_path, str) or len(raw_path) > 4096:
                    raise ValueError('Enter a valid directory path.')
                if not isinstance(raw_offset, str) or not raw_offset.strip():
                    raise ValueError('Directory page offset must be a nonnegative integer.')
                offset = int(raw_offset)
                if offset < 0:
                    raise ValueError('Directory page offset must be a nonnegative integer.')
                result = await asyncio.to_thread(list_project_directories, raw_path, offset=offset)
            except (TypeError, ValueError) as exc:
                return JSONResponse({'error': str(exc)}, status_code=422)
            return JSONResponse(result)
        finally:
            await form.close()

    app.add_route(Route('/insights/sessions/directories', endpoint=insights_sessions_directories, methods=['POST']))

    app.add_route(Route('/insights/sessions/search', endpoint=insights_sessions_search, methods=['POST']))
    app.add_route(Route('/insights/sessions/snapshot', endpoint=insights_sessions_snapshot, methods=['POST']))

    @app.post('/insights/finder-preview')
    async def insights_finder_preview(req: Request) -> Response:
        form = await req.form()
        rejected = request_rejected(req, form)
        if rejected:
            return _html(f'<p class="insights-error" role="alert">{rejected}</p>', 403)
        raw_path = str(form.get('finder_path', '')).strip()
        if not raw_path or len(raw_path) > 4096:
            return _html('<p class="insights-error" role="alert">Choose a Finder export.</p>', 422)
        try:

            def preview() -> int:
                from pathlib import Path

                runs_dir = get_insights_runs_dir()
                root = get_finder_exports_dir().resolve()
                requested = Path(raw_path).expanduser()
                path = (requested if requested.is_absolute() else root / requested).resolve()
                if is_uploaded_source(runs_dir, path):
                    contents = read_uploaded_source(runs_dir=runs_dir, path=path, kind='finder')
                else:
                    if path.parent != root:
                        raise ValueError('Finder exports must be in the approved directory or use a validated upload.')
                    contents = _read_approved_finder_export(root=root, path=path)
                return len(RunExport.model_validate_json(contents).matched_trace_ids)

            matched_count = await asyncio.to_thread(preview)
        except (OSError, ValueError, RuntimeError):
            return _html('<p class="insights-error" role="alert">Could not read a valid Finder export.</p>', 422)
        return _html(
            f'<p class="insights-projection" role="status">Finder export is ready with {matched_count:,} matched traces.</p>'
        )

    @app.get('/insights/models')
    async def insights_models(req: Request) -> Response:
        field = req.query_params.get('field', '')
        if field not in INSIGHTS_MODEL_FIELDS:
            return _html('')
        kind, label = INSIGHTS_MODEL_FIELDS[field]
        try:
            groups = await model_groups(selected_dashboard_auth(req.app), kind)
        except (RuntimeError, ValueError) as exc:
            logger.warning('No model catalogue for the Insights run form ({}): {}', field, exc)
            groups = {}
        return _html(model_control(field, req.query_params.get(field, ''), groups, label=label))

    @app.post('/insights/runs')
    async def insights_start(req: Request) -> Response:
        form = await req.form()
        rejected = request_rejected(req, form)
        directory = get_insights_runs_dir()
        try:
            values = RunFormValues.from_form(form)
            unreadable = None
        except ValueError as exc:
            values = replace(RunFormValues.defaults(), mount='dialog' if form.get('mount') == 'dialog' else 'page')
            unreadable = _validation_message(exc)
        if rejected:
            return _run_form_response(values, rejected, 403)
        if unreadable:
            return _run_form_response(values, unreadable, 422)
        try:
            spec = await asyncio.to_thread(InsightsLaunchSpec.model_validate, values.launch_fields())
        except (ValidationError, ValueError, TypeError) as exc:
            return _run_form_response(values, _validation_message(exc), 422)
        try:
            auth = selected_dashboard_auth(req.app)
            identity = await asyncio.to_thread(auth_identity, auth, req.app.state.finder_settings)
        except (RuntimeError, ValueError) as exc:
            return _run_form_response(values, str(exc), 422)
        model_error = await _model_rejection(auth, spec)
        if model_error:
            return _run_form_response(values, model_error, 422)
        run_id = await asyncio.to_thread(
            launch_insights, spec, directory, auth_method=auth.method, auth_identity=identity
        )
        url = f'/insights/{quote(run_id, safe="")}'
        if 'application/json' in req.headers.get('accept', ''):
            # The run form's script navigates itself; a redirect would make fetch load the run page a second time.
            return JSONResponse({'url': url})
        return RedirectResponse(url, status_code=303)

    @app.get('/insights/{run_id}')
    def insights_run(run_id: str) -> Response:
        directory = get_insights_runs_dir()
        _, loaded, manifests = _entries(directory)
        resolved = _resolve(run_id, loaded)
        if resolved is None:
            return _html('<h1>Insights run not found</h1>', 404)
        _, run = resolved
        if isinstance(run, InsightsRun):
            return _html(review_page(run, manifest=manifests.get(run.run_id)))
        if run in ('running', 'error', 'cancelled', 'completed') and run_id in manifests:
            return _html(running_page(run_id, manifests[run_id].run_name, manifests[run_id]))
        return _html(unreadable_page(str(run)))

    @app.post('/insights/{run_id}/cancel')
    async def insights_cancel(req: Request, run_id: str) -> Response:
        rejected = request_rejected(req, await req.form())
        if rejected:
            return _html(f'<p>{esc(rejected)}</p>', 403)
        try:
            await asyncio.to_thread(cancel_insights_run, get_insights_runs_dir(), run_id)
        except ValueError:
            return _html('<h1>Insights run not found</h1>', 404)
        return RedirectResponse(f'/insights/{quote(run_id, safe="")}', status_code=303)

    @app.get('/insights/{run_id}/progress')
    def insights_run_progress(run_id: str) -> Response:
        # Polled every 3s while a run is running: read only this run's manifest, not every saved run.
        directory = get_insights_runs_dir()
        try:
            reconcile_stale_worker(directory, run_id)
        except (OSError, ValueError) as exc:
            logger.warning('Could not reconcile stale Insights worker {}: {}', run_id, exc)
        manifest = read_manifest(directory, run_id)
        if manifest is None or manifest.surface.value != 'insights' or manifest.status != 'running':
            # Finished, failed or gone: reload once so the full page shows the results or the error.
            return Response('', headers={'HX-Refresh': 'true'})
        return _html(run_progress_live(run_id, manifest.run_name, manifest))

    @app.get('/insights/{run_id}/review-data.json')
    def insights_review_data(run_id: str) -> Response:
        _, loaded, _ = _entries(get_insights_runs_dir())
        resolved = _resolve(run_id, loaded)
        if resolved is None:
            return Response(
                json.dumps({'error': 'Insights run not found'}),
                status_code=404,
                media_type='application/json',
                headers={'Cache-Control': 'no-store'},
            )
        _, run = resolved
        if not isinstance(run, InsightsRun):
            return Response(
                json.dumps({'error': f'Insights run is unreadable: {run}'}),
                status_code=422,
                media_type='application/json',
                headers={'Cache-Control': 'no-store'},
            )
        return Response(
            json.dumps(build_review_payload(run), ensure_ascii=False, separators=(',', ':')),
            media_type='application/json',
            headers={'Cache-Control': 'no-store'},
        )

    @app.get('/insights/{run_id}/trace-signals.json')
    def insights_trace_signals(req: Request, run_id: str) -> Response:
        """Read the saved signal details for one trace; this route never loads source data or calls a model."""
        _, loaded, _ = _entries(get_insights_runs_dir())
        resolved = _resolve(run_id, loaded)
        if resolved is None:
            payload: dict[str, object] = {'error': 'Insights run not found'}
            status_code = 404
        elif not isinstance(resolved[1], InsightsRun):
            payload = {'error': f'Insights run is unreadable: {resolved[1]}'}
            status_code = 422
        else:
            trace_id = req.query_params.get('trace_id')
            span_id = req.query_params.get('span_id') if 'span_id' in req.query_params else None
            if not trace_id or span_id is None:
                payload = {'error': 'trace_id and span_id are required'}
                status_code = 400
            else:
                span_id = span_id or None
                detail = build_signal_detail_payload(resolved[1], trace_id, span_id)
                if detail is None:
                    payload = {'error': 'Trace not found in this Insights run'}
                    status_code = 404
                else:
                    payload = detail
                    status_code = 200
        return Response(
            json.dumps(payload, ensure_ascii=False, separators=(',', ':')),
            status_code=status_code,
            media_type='application/json',
            headers={'Cache-Control': 'no-store'},
        )

    @app.get('/insights/{run_id}/tab/{tab}')
    def insights_tab(req: Request, run_id: str, tab: str) -> Response:
        if tab not in TABS:
            return _html('<p class="insights-empty">Unknown Insights tab.</p>', 404)
        directory = get_insights_runs_dir()
        _, loaded, _ = _entries(directory)
        resolved = _resolve(run_id, loaded)
        if resolved is None or not isinstance(resolved[1], InsightsRun):
            return _html('<p class="insights-empty">Insights run not found.</p>', 404)
        query = {
            key: req.query_params[key]
            for key in ('dimension', 'cluster', 'label', 'value', 'row', 'row_value', 'column', 'column_value')
            if req.query_params.get(key)
        }
        if req.headers.get('HX-Request', '').casefold() == 'true':
            return _html(tab_content(resolved[1], tab, query=query) + tabs(resolved[1], tab, oob=True))
        fragment = _review_hash(resolved[1], tab, req.query_params)
        return RedirectResponse(f'/insights/{quote(resolved[1].run_id, safe="")}{fragment}', status_code=302)

    @app.get('/insights/{run_id}/rerun')
    def insights_rerun(run_id: str) -> Response:
        _, loaded, _ = _entries(get_insights_runs_dir())
        resolved = _resolve(run_id, loaded)
        if resolved is None or not isinstance(resolved[1], InsightsRun):
            return _html('<p class="insights-empty">Insights run not found.</p>', 404)
        return RedirectResponse(f'/insights/{quote(resolved[1].run_id, safe="")}?rerun=1', status_code=302)

    @app.get('/insights/{run_id}/cluster/{cluster_id}')
    def insights_cluster(run_id: str, cluster_id: str) -> Response:
        from evaluatorq.dashboard.insights_views import cluster_detail

        _, loaded, _ = _entries(get_insights_runs_dir())
        resolved = _resolve(run_id, loaded)
        if resolved is None or not isinstance(resolved[1], InsightsRun):
            return _html('<p class="insights-empty">Insights run not found.</p>', 404)
        return _html(cluster_detail(resolved[1], cluster_id))

    @app.get('/insights/{run_id}/trace')
    def insights_trace(req: Request, run_id: str) -> Response:
        resolved = _resolve_trace(
            run_id, trace_id=req.query_params.get('trace_id'), span_id=req.query_params.get('span_id')
        )
        if isinstance(resolved, str):
            return _html(f'<p class="insights-empty">{esc(resolved)}</p>', 404)
        view = 'trace' if req.query_params.get('view') == 'trace' else 'analysis'
        return _html(trace_detail_page(*resolved, view=view))

    @app.get('/insights/{run_id}/trace-conversation')
    async def insights_trace_conversation(req: Request, run_id: str) -> Response:
        trace_id = req.query_params.get('trace_id')
        resolved = await asyncio.to_thread(
            _resolve_trace, run_id, trace_id=trace_id, span_id=req.query_params.get('span_id')
        )
        spans_url: str | None = None
        record: TraceRecord | str
        if isinstance(resolved, str):
            logger.warning('Insights run {} trace {} conversation unavailable: {}', run_id, trace_id, resolved)
            record = resolved
        else:
            run, trace = resolved
            source_kind = population_source(run.population)
            if source_kind == 'snapshot':
                record = await load_snapshot_record(run, trace)
            elif source_kind == 'unknown':
                record = source_not_rereadable(run, trace)
            else:
                spans_url = f'/insights/{quote(run.run_id, safe="")}/trace-spans?{urlencode({"trace_id": trace.trace_id, "span_id": trace.span_id or ""})}'
                record = await load_orq_record(run, trace, open_source=lambda: _trace_source(req.app, run))
        if isinstance(record, str):
            body = unavailable_conversation(reason=record, spans_url=spans_url)
        else:
            body = await asyncio.to_thread(trace_conversation, record, spans_url=spans_url)
        return _html(f'<div class="fd-traces insights-trace-view">{body}</div>')

    @app.get('/insights/{run_id}/trace-spans')
    async def insights_trace_spans(req: Request, run_id: str) -> Response:
        trace_id = req.query_params.get('trace_id', '')
        resolved = await asyncio.to_thread(
            _resolve_trace, run_id, trace_id=trace_id, span_id=req.query_params.get('span_id')
        )
        if isinstance(resolved, str):
            return _html('<p class="finder-empty">Span loading is unavailable.</p>', 404)
        run, _ = resolved
        if not reads_orq(run.population):
            return _html('<p class="finder-empty">Span loading is unavailable.</p>', 404)
        async with _trace_source(req.app, run) as source:
            if isinstance(source, str):
                return _html(f'<p class="finder-empty" role="status">{esc(source)}</p>')
            return _html(
                await span_tree_fragment(
                    trace_id, load_spans=source.list_spans, load_first_error_message=source.first_error_message
                )
            )

    @app.get('/insights/{run_id}/traces')
    def insights_traces(req: Request, run_id: str) -> Response:
        from evaluatorq.dashboard.insights_views import traces

        _, loaded, _ = _entries(get_insights_runs_dir())
        resolved = _resolve(run_id, loaded)
        if resolved is None or not isinstance(resolved[1], InsightsRun):
            return _html('<p class="insights-empty">Insights run not found.</p>', 404)
        query = req.query_params
        return _html(
            traces(
                resolved[1],
                dimension=query.get('dimension'),
                cluster=query.get('cluster'),
                label=query.get('label'),
                value=query.get('value'),
                row=query.get('row'),
                row_value=query.get('row_value'),
                column=query.get('column'),
                column_value=query.get('column_value'),
            )
        )

    @app.get('/insights/{run_id}/map.json')
    def insights_map_json(req: Request, run_id: str) -> Response:
        _, loaded, _ = _entries(get_insights_runs_dir())
        resolved = _resolve(run_id, loaded)
        if resolved is None or not isinstance(resolved[1], InsightsRun):
            return Response(
                '{"points": [], "legend": [], "color_scale": null}', status_code=404, media_type='application/json'
            )
        payload = map_payload(
            resolved[1],
            req.query_params.get('dimension', next(iter(resolved[1].dimensions), '')),
            req.query_params.get('color_by', 'cluster'),
        )
        return Response(json.dumps(payload), media_type='application/json')

    @app.get('/insights/{run_id}/export.json')
    def insights_export(run_id: str) -> Response:
        _, loaded, _ = _entries(get_insights_runs_dir())
        resolved = _resolve(run_id, loaded)
        if resolved is None or not isinstance(resolved[1], InsightsRun):
            return Response('{"error": "Insights run not found"}', status_code=404, media_type='application/json')
        return Response(
            resolved[1].model_dump_json(indent=2),
            media_type='application/json',
            headers={'Content-Disposition': f'attachment; filename="{quote(run_id, safe="")}.json"'},
        )
