"""Typer command for discovering dimensions and labels in recent Orq traces."""

from __future__ import annotations

import asyncio
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import httpx
import typer
from loguru import logger
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from evaluatorq.common import cli_width  # noqa: F401 — import for its non-TTY width side effect
from evaluatorq.common.cli_errors import emit_error
from evaluatorq.common.env_config import DEFAULT_ORQ_BASE_URL
from evaluatorq.common.llm_client import resolve_llm_client
from evaluatorq.common.llm_errors import SDK_ERRORS
from evaluatorq.common.orq_client import OrqProfile, close_orq_client, resolve_orq_client
from evaluatorq.trace_finder.cli import _facets, resolve_cli_profile
from evaluatorq.trace_finder.export import RunExport
from evaluatorq.trace_finder.models import NumericFilters
from evaluatorq.trace_finder.settings import effective_settings

from . import presets
from .models import (
    DimensionName,
    InsightsPopulation,
    InsightsRun,
    LabelSpec,
    default_insights_models,
    dimension_title,
    label_level_text,
)
from .population import PopulationError, describe_local_send, describe_projection_coverage, preview_snapshot

_DIMENSIONS: tuple[DimensionName, ...] = ('intent', 'failure', 'sentiment')


async def insights(*args: Any, **kwargs: Any) -> InsightsRun:
    """Load the optional analysis pipeline only when the command is executed."""
    from .pipeline import insights as run_insights

    return await run_insights(*args, **kwargs)


async def _run_insights_with_profile(
    population: InsightsPopulation, profile: OrqProfile | None, **kwargs: Any
) -> InsightsRun:
    if profile is None:
        return await insights(population, **kwargs)
    host = profile.server or DEFAULT_ORQ_BASE_URL
    orq = resolve_orq_client(profile.api_key, base_url=host)
    resolved = None
    try:
        resolved = resolve_llm_client(extra_api_key=profile.api_key, orq_host=host, require_orq=True, max_retries=0)
        return await insights(population, orq_client=orq, llm_client=resolved.client, **kwargs)
    finally:
        # Cleanup is best-effort: a close failure must not replace the run's own error.
        try:
            await close_orq_client(orq)
        except Exception as exc:  # noqa: BLE001 - cleanup must not mask the insights result or error
            logger.warning('Could not close the Orq client for the Insights run: {}', exc)
        if resolved is not None and resolved.owned:
            try:
                await resolved.client.close()
            except Exception as exc:  # noqa: BLE001 - cleanup must not mask the insights result or error
                logger.warning('Could not close the LLM client for the Insights run: {}', exc)


def _resolve_labels(values: list[str] | None) -> list[LabelSpec]:
    labels: list[LabelSpec] = []
    for value in values or ():
        preset = presets.LABEL_PRESETS.get(value)
        if preset is not None:
            labels.append(preset)
            continue
        path = Path(value)
        if not path.is_file():
            raise ValueError(f'unknown Insights label preset or JSON file: {value!r}')
        try:
            raw: Any = json.loads(path.read_text(encoding='utf-8'))
            payloads = raw if isinstance(raw, list) else [raw]
            if not payloads:
                raise ValueError(f'label file {path} must contain one LabelSpec or a non-empty list')
            labels.extend(LabelSpec.model_validate(payload) for payload in payloads)
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f'could not read label spec(s) from {path}: {exc}') from exc
    return labels


def _validate_finder_export(path: Path) -> RunExport:
    """Reject unreadable or invalid finder exports as CLI input errors before running Insights."""
    try:
        return RunExport.model_validate_json(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'could not read a valid finder export from {path}: {exc}') from exc


def _validated_dimensions(
    requested: list[str] | None, priority_dimension: str | None
) -> tuple[tuple[DimensionName, ...], str]:
    """The dimensions to run and the priority one; exits with code 2 and a message on an invalid choice."""
    raw_dimensions = tuple(requested or _DIMENSIONS)
    invalid_dimensions = sorted(set(raw_dimensions) - set(_DIMENSIONS))
    if invalid_dimensions:
        emit_error(f'unknown dimension(s): {", ".join(invalid_dimensions)}')
        raise typer.Exit(code=2)
    duplicate_dimensions = _duplicate_dimensions(raw_dimensions)
    if duplicate_dimensions:
        emit_error(f'--dimension cannot be repeated: {", ".join(sorted(duplicate_dimensions))}')
        raise typer.Exit(code=2)
    dimensions = cast('tuple[DimensionName, ...]', raw_dimensions)
    if priority_dimension is not None and priority_dimension not in _DIMENSIONS:
        emit_error(f'unknown priority dimension: {priority_dimension!r}')
        raise typer.Exit(code=2)
    if priority_dimension is not None and priority_dimension not in dimensions:
        emit_error(f'--priority-dimension {priority_dimension!r} must also be included with --dimension')
        raise typer.Exit(code=2)
    return dimensions, priority_dimension or ('intent' if 'intent' in dimensions else dimensions[0])


def _duplicate_dimensions(names: tuple[str, ...]) -> list[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for name in names:
        if name in seen:
            duplicates.add(name)
        seen.add(name)
    return sorted(duplicates)


def _validate_population_source(
    from_finder: Path | None,
    from_snapshot: Path | None,
    query: str | None,
    population_options: tuple[tuple[str, bool], ...],
    *,
    preview_input: bool,
) -> None:
    """Reject combinations that cannot describe one trace population."""
    filter_selection = any(name == '--filter-selection' and used for name, used in population_options)
    if filter_selection and query is None:
        emit_error('--filter-selection requires --query')
        raise typer.Exit(code=2)
    if from_finder is not None and from_snapshot is not None:
        emit_error('--from-finder and --from-snapshot cannot be combined')
        raise typer.Exit(code=2)
    file_source = (
        '--from-finder' if from_finder is not None else '--from-snapshot' if from_snapshot is not None else None
    )
    if file_source is not None and query is not None:
        emit_error(f'{file_source} cannot be combined with --query')
        raise typer.Exit(code=2)
    if preview_input and from_snapshot is None:
        emit_error('--preview-input requires --from-snapshot')
        raise typer.Exit(code=2)
    conflicting = [name for name, used in population_options if used]
    if file_source is not None and conflicting:
        emit_error(f'{file_source} cannot be combined with population options: {", ".join(conflicting)}')
        raise typer.Exit(code=2)


def _snapshot_classifier_questions(
    *, labels: list[LabelSpec], dimensions: tuple[DimensionName, ...], coding: bool
) -> dict[str, dict[str, Any]]:
    coverage_specs = list(labels)
    if 'sentiment' in dimensions and not any(spec.name == 'sentiment' for spec in coverage_specs):
        coverage_specs.append(presets.SENTIMENT)
    if coding:
        coverage_specs.extend(presets.CODING_CONVERSATION_LABELS)
    return {spec.name: spec.to_question({}).model_dump(mode='json') for spec in coverage_specs}


def _print_snapshot_preview(
    path: Path,
    *,
    trace_input_chars: int,
    classifier_model: str | None,
    classifier_questions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    try:
        coverage = preview_snapshot(
            str(path),
            trace_input_chars=trace_input_chars,
            classifier_model=classifier_model,
            classifier_questions=classifier_questions,
        )
    except PopulationError as exc:
        emit_error(exc)
        raise typer.Exit(code=2) from None
    if coverage['n_traces'] == 0:
        emit_error('local trace snapshot contains no traces')
        raise typer.Exit(code=2)
    Console(file=sys.stdout).print(f'Model input coverage: {describe_projection_coverage(coverage)}')
    return coverage


def _print_local_send(
    path: Path,
    *,
    n_traces: int,
    summary_model: str | None,
    classifier_model: str | None,
    embedding_model: str | None,
    preview: bool = False,
) -> None:
    """State what a local-snapshot run sends to which models; explicit options win, else the role defaults."""
    try:
        n_bytes = path.expanduser().stat().st_size
    except OSError as exc:
        emit_error(exc)
        raise typer.Exit(code=2) from None
    Console(file=sys.stdout).print(
        describe_local_send(
            n_traces=n_traces,
            n_bytes=n_bytes,
            file_name=path.name,
            models=default_insights_models(summary_model, classifier_model, embedding_model),
            preview=preview,
        ),
        markup=False,
        highlight=False,
    )


def _print_run(run: InsightsRun, run_path: Path | None, *, projection_already_shown: bool = False) -> None:
    console = Console(file=sys.stdout)
    if 'n_source_messages' in run.population and not projection_already_shown:
        console.print(f'Model input coverage: {describe_projection_coverage(run.population)}')
    for name, dimension in run.dimensions.items():
        table = Table(title=f'{dimension_title(name)} clusters (top 5)')
        table.add_column('Cluster')
        table.add_column('Traces', justify='right')
        clusters = sorted(
            (cluster for cluster in dimension.clusters if cluster.level == 'top'),
            key=lambda cluster: cluster.size,
            reverse=True,
        )[:5]
        for cluster in clusters:
            table.add_row(cluster.name, f'{cluster.size:,}')
        if clusters:
            console.print(table)
        else:
            console.print(f'{dimension_title(name)}: no top-level clusters.')

    for name, label in run.labels.items():
        title = f'Label: {name}'
        table = Table(title=title, min_width=len(title) + 4)
        table.add_column('Value')
        table.add_column('Traces', justify='right')
        for value, count in sorted(label.counts.items(), key=lambda item: (-item[1], item[0])):
            display_value = value
            level = label_level_text(label.spec, key=value)
            if level is not None:
                # Same display rule as `ldisp` in dashboard/static/insights-review.js.
                name_part = re.sub(r'^\s*\d+\s*', '', level.split(':', 1)[0]).strip()
                display_value = f'{value} · {name_part}' if name_part else value
            table.add_row(display_value, f'{count:,}')
        if label.n_failed:
            table.add_row('Failed / unclassified', f'{label.n_failed:,}')
        console.print(table)
        if label.counts_warning:
            console.print(label.counts_warning, markup=False)

    failed = run.counts.get('n_failed_traces', 0)
    trace_count = len(run.traces)
    trace_noun = 'trace' if trace_count == 1 else 'traces'
    console.print(f'Summary: {trace_count:,} {trace_noun}; {failed:,} failed traces.')
    if run.stage_failures:
        table = Table(title='Stage failures')
        table.add_column('Stage')
        table.add_column('Message')
        for failure in run.stage_failures:
            table.add_row(failure.stage, failure.message)
        console.print(table)
    console.print(f'Run file: {run_path}' if run_path else 'Run file: unavailable.')


def _validate_sessions_population_source(
    query: str | None,
    from_finder: Path | None,
    from_snapshot: Path | None,
    population_options: tuple[tuple[str, bool], ...],
) -> None:
    if query is not None:
        emit_error('--sessions cannot be combined with --query')
        raise typer.Exit(code=2)
    if from_finder is not None:
        emit_error('--sessions cannot be combined with --from-finder')
        raise typer.Exit(code=2)
    if from_snapshot is not None:
        emit_error('--sessions cannot be combined with --from-snapshot')
        raise typer.Exit(code=2)
    conflicting = [name for name, used in population_options if used]
    if conflicting:
        emit_error(f'--sessions cannot be combined with population options: {", ".join(conflicting)}')
        raise typer.Exit(code=2)


def _run_local_sessions(
    *,
    sources: list[str] | None,
    start: str | None,
    end: str | None,
    project_dir: Path | None,
    text: str | None,
    limit: int | None,
    options: dict[str, Any],
) -> None:
    """Freeze one bounded local search into a private snapshot for the standard pipeline path."""
    from evaluatorq.common.private_files import write_private_atomic
    from evaluatorq.local_sessions.cli import search_session_options
    from evaluatorq.local_sessions.models import MAX_SELECTED_SESSIONS, SessionLoadError
    from evaluatorq.local_sessions.search import build_session_snapshot

    if limit is not None and limit > MAX_SELECTED_SESSIONS:
        emit_error(f'--limit must be at most {MAX_SELECTED_SESSIONS} with --sessions')
        raise typer.Exit(code=2)
    result = search_session_options(
        sources,
        start=start,
        end=end,
        project_dir=project_dir,
        text=text,
        limit=limit if limit is not None else MAX_SELECTED_SESSIONS,
    )
    try:
        frozen = build_session_snapshot([session.ref() for session in result.sessions])
    except SessionLoadError as exc:
        emit_error(exc)
        raise typer.Exit(code=1) from None
    for _ref, reason in frozen.failed:
        typer.echo(f'Skipped {reason}', err=True)

    try:
        temp_directory = tempfile.TemporaryDirectory(prefix='evaluatorq-insights-sessions-')
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        emit_error(f'could not create temporary local-session snapshot directory: {reason}')
        raise typer.Exit(code=1) from None
    with temp_directory as temp_dir:
        snapshot_path = Path(temp_dir) / 'sessions.json'
        try:
            write_private_atomic(path=snapshot_path, contents=frozen.data)
        except OSError as exc:
            emit_error(f'could not write temporary local-session snapshot: {exc.strerror or type(exc).__name__}')
            raise typer.Exit(code=1) from None
        options.update(
            sessions=False,
            source=None,
            start=None,
            end=None,
            project_dir=None,
            session_text=None,
            limit=None,
            from_snapshot=snapshot_path,
        )
        insights_cmd(**options)


def insights_cmd(
    query: Annotated[str | None, typer.Option('--query', help='Optional semantic question to select traces.')] = None,
    sessions: Annotated[  # noqa: FBT002
        bool, typer.Option('--sessions', help='Use local coding-agent sessions as the population.')
    ] = False,
    source: Annotated[
        list[str] | None,
        typer.Option(
            '--source',
            help='Session source: claude-code, claude-desktop, codex or omp; repeatable. Defaults to all.',
        ),
    ] = None,
    start: Annotated[str | None, typer.Option('--from', help='First local day to include, YYYY-MM-DD.')] = None,
    end: Annotated[str | None, typer.Option('--to', help='Last local day to include, YYYY-MM-DD.')] = None,
    project_dir: Annotated[
        Path | None,
        typer.Option('--project-dir', help='Only sessions from this directory, its descendants, or its worktrees.'),
    ] = None,
    session_text: Annotated[
        str | None,
        typer.Option('--text', help='Only sessions whose messages contain this text (case-insensitive).'),
    ] = None,
    profile: Annotated[
        str | None,
        typer.Option('--profile', help='Orq CLI profile for traces and model calls; overrides saved settings.'),
    ] = None,
    from_finder: Annotated[
        Path | None,
        typer.Option('--from-finder', help='Hydrate the population from an eq find JSON export.'),
    ] = None,
    from_snapshot: Annotated[
        Path | None,
        typer.Option(
            '--from-snapshot',
            help='Use traces and messages from a local snapshot JSON file, including `eq agent-sessions --export` files.',
        ),
    ] = None,
    preview_input: Annotated[  # noqa: FBT002
        bool,
        typer.Option(
            '--preview-input',
            help='Preview local-session or snapshot input truncation without starting a run.',
        ),
    ] = False,
    label: Annotated[
        list[str] | None,
        typer.Option('--label', help='Label preset name or path to a JSON LabelSpec (repeatable).'),
    ] = None,
    dimension: Annotated[
        list[str] | None,
        typer.Option('--dimension', help='Discovered dimension to include; repeatable.'),
    ] = None,
    max_clusters: Annotated[int, typer.Option('--max-clusters', min=1, help='Maximum top-level clusters.')] = 15,
    max_subclusters: Annotated[
        int,
        typer.Option('--max-subclusters', min=1, help='Maximum base clusters per top-level cluster.'),
    ] = 15,
    outlier_zscore: Annotated[
        float | None,
        typer.Option('--outlier-zscore', min=0, help='Move far-away traces to noise using this z-score.'),
    ] = None,
    summary_model: Annotated[
        str | None,
        typer.Option('--summary-model', help='Model used to summarize each trace. Defaults to the smart model role.'),
    ] = None,
    classifier_model: Annotated[
        str | None,
        typer.Option(
            '--classifier-model',
            help='Model used to answer label questions. Defaults to the classifier model role.',
        ),
    ] = None,
    embedding_model: Annotated[
        str | None,
        typer.Option(
            '--embedding-model',
            help='Model used to embed discovered-dimension text. Defaults to the embedding model role.',
        ),
    ] = None,
    priority_dimension: Annotated[
        str | None,
        typer.Option(
            '--priority-dimension',
            help='Priority matrix dimension; defaults to intent or the first selected dimension.',
        ),
    ] = None,
    no_cache: Annotated[bool, typer.Option('--no-cache', help='Disable the local Insights cache.')] = False,  # noqa: FBT002
    coding: Annotated[  # noqa: FBT002
        bool,
        typer.Option(
            '--coding',
            help='Check each trace for a coding agent and ask the coding labels (task type, outcome, verification, '
            'scope, corrections, unfixed errors, risky actions) for the ones that are.',
        ),
    ] = False,
    json_path: Annotated[
        Path | None, typer.Option('--json', help='Write a copy of the completed run JSON to PATH.')
    ] = None,
    window_days: Annotated[
        int | None, typer.Option('--window-days', min=1, max=90, help='Recent days to scan.')
    ] = None,
    filter_selection: Annotated[
        Literal['llm', 'llm+decision', 'llm+jev'] | None,
        typer.Option(
            '--filter-selection',
            help='Natural-language metadata filter mode: llm or llm+decision. The old name llm+jev still works.',
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(
            '--limit',
            min=1,
            max=5000,
            help='Maximum traces to scan (up to 5000); with --sessions, maximum 1000 (default 1000).',
        ),
    ] = None,
    parallelism: Annotated[
        int | None,
        typer.Option('--parallelism', min=1, max=200, help='Concurrent model calls.'),
    ] = None,
    project: Annotated[list[str] | None, typer.Option('--project', help='Project facet; repeatable.')] = None,
    model: Annotated[list[str] | None, typer.Option('--model', help='Model facet; repeatable.')] = None,
    provider: Annotated[list[str] | None, typer.Option('--provider', help='Provider facet; repeatable.')] = None,
    status: Annotated[list[str] | None, typer.Option('--status', help='Status facet; repeatable.')] = None,
    product: Annotated[list[str] | None, typer.Option('--product', help='Product facet; repeatable.')] = None,
    trace_type: Annotated[list[str] | None, typer.Option('--trace-type', help='Trace type facet; repeatable.')] = None,
    agent: Annotated[list[str] | None, typer.Option('--agent', help='Agent name facet; repeatable.')] = None,
    tool: Annotated[list[str] | None, typer.Option('--tool', help='Tool name facet; repeatable.')] = None,
    tokens_min: Annotated[int | None, typer.Option('--tokens-min', min=0, help='Minimum total tokens.')] = None,
    tokens_max: Annotated[int | None, typer.Option('--tokens-max', min=0, help='Maximum total tokens.')] = None,
    duration_ms_min: Annotated[
        int | None,
        typer.Option('--duration-ms-min', min=0, help='Minimum trace duration in milliseconds.'),
    ] = None,
    duration_ms_max: Annotated[
        int | None,
        typer.Option('--duration-ms-max', min=0, help='Maximum trace duration in milliseconds.'),
    ] = None,
) -> None:
    options = locals().copy()
    if sessions:
        _validate_sessions_population_source(
            query,
            from_finder,
            from_snapshot,
            (
                ('--window-days', window_days is not None),
                ('--project', bool(project)),
                ('--model', bool(model)),
                ('--provider', bool(provider)),
                ('--status', bool(status)),
                ('--product', bool(product)),
                ('--trace-type', bool(trace_type)),
                ('--agent', bool(agent)),
                ('--tool', bool(tool)),
                ('--tokens-min', tokens_min is not None),
                ('--tokens-max', tokens_max is not None),
                ('--duration-ms-min', duration_ms_min is not None),
                ('--duration-ms-max', duration_ms_max is not None),
                ('--filter-selection', filter_selection is not None),
            ),
        )
        _run_local_sessions(
            sources=source,
            start=start,
            end=end,
            project_dir=project_dir,
            text=session_text,
            limit=limit,
            options=options,
        )
        return
    session_only = (
        ('--source', bool(source)),
        ('--from', start is not None),
        ('--to', end is not None),
        ('--project-dir', project_dir is not None),
        ('--text', session_text is not None),
    )
    for option, used in session_only:
        if used:
            emit_error(f'{option} requires --sessions')
            raise typer.Exit(code=2)
    _validate_population_source(
        from_finder,
        from_snapshot,
        query,
        (
            ('--window-days', window_days is not None),
            ('--limit', limit is not None),
            ('--project', bool(project)),
            ('--model', bool(model)),
            ('--provider', bool(provider)),
            ('--status', bool(status)),
            ('--product', bool(product)),
            ('--trace-type', bool(trace_type)),
            ('--agent', bool(agent)),
            ('--tool', bool(tool)),
            ('--tokens-min', tokens_min is not None),
            ('--tokens-max', tokens_max is not None),
            ('--duration-ms-min', duration_ms_min is not None),
            ('--duration-ms-max', duration_ms_max is not None),
            ('--filter-selection', filter_selection is not None),
        ),
        preview_input=preview_input,
    )
    snapshot_traces = 0
    if query is not None and not query.strip():
        emit_error('--query must not be empty')
        raise typer.Exit(code=2)
    dimensions, selected_priority_dimension = _validated_dimensions(dimension, priority_dimension)
    try:
        labels = _resolve_labels(label)
        numeric = NumericFilters(
            tokens_min=tokens_min,
            tokens_max=tokens_max,
            duration_ms_min=duration_ms_min,
            duration_ms_max=duration_ms_max,
        )
        settings = effective_settings({'window_days': window_days, 'limit': limit, 'parallelism': parallelism})
        if from_snapshot is not None:
            classifier_questions = _snapshot_classifier_questions(labels=labels, dimensions=dimensions, coding=coding)
            snapshot_traces = _print_snapshot_preview(
                from_snapshot,
                trace_input_chars=settings.trace_input_chars,
                classifier_model=classifier_model,
                classifier_questions=classifier_questions,
            )['n_traces']
            if preview_input:
                _print_local_send(
                    from_snapshot,
                    n_traces=snapshot_traces,
                    summary_model=summary_model,
                    classifier_model=classifier_model,
                    embedding_model=embedding_model,
                    preview=True,
                )
                return
        saved_profile = settings.orq_profile if settings.orq_auth_method == 'cli_profile' else None
        selected_profile = (
            resolve_cli_profile(profile if profile is not None else saved_profile)
            if from_snapshot is None or profile is not None
            else None
        )
        finder_export: RunExport | None = None
        if from_finder is not None:
            finder_export = _validate_finder_export(from_finder)
        population = (
            InsightsPopulation.from_finder_export(from_finder, export=finder_export)
            if from_finder is not None
            else InsightsPopulation.from_snapshot(from_snapshot)
            if from_snapshot is not None
            else InsightsPopulation(
                query=query,
                facets=_facets(
                    project=project,
                    model=model,
                    provider=provider,
                    status=status,
                    product=product,
                    trace_type=trace_type,
                    agent=agent,
                    tool=tool,
                ),
                numeric=numeric,
                window_days=settings.window_days,
                time_origin='explicit' if window_days is not None else 'default',
                filter_selection=filter_selection,
                limit=settings.limit,
            )
        )
    except (OSError, ValueError, ValidationError) as exc:
        emit_error(exc)
        raise typer.Exit(code=2) from None

    run_path: Path | None = None

    def remember_run_path(path: Path) -> None:
        nonlocal run_path
        run_path = path

    if from_snapshot is not None:
        _print_local_send(
            from_snapshot,
            n_traces=snapshot_traces,
            summary_model=summary_model,
            classifier_model=classifier_model,
            embedding_model=embedding_model,
        )
    try:
        run = asyncio.run(
            _run_insights_with_profile(
                population,
                selected_profile,
                labels=labels,
                dimensions=dimensions,
                max_clusters=max_clusters,
                max_subclusters=max_subclusters,
                outlier_zscore=outlier_zscore,
                summary_model=summary_model,
                classifier_model=classifier_model,
                embedding_model=embedding_model,
                priority_dimension=selected_priority_dimension,
                parallelism=settings.parallelism,
                trace_input_chars=settings.trace_input_chars,
                cache=not no_cache,
                _finder_export_source=from_finder.resolve() if from_finder is not None else None,
                _on_saved=remember_run_path,
                coding_analysis=coding,
            )
        )
    except (ImportError, OSError, *SDK_ERRORS, RuntimeError, TimeoutError, ValueError, httpx.HTTPError) as exc:
        emit_error(exc)
        raise typer.Exit(code=1) from None
    if json_path is not None:
        try:
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(run.model_dump_json(indent=2) + '\n', encoding='utf-8')
        except OSError as exc:
            emit_error(f'Could not write JSON export to {json_path}: {exc}')
            raise typer.Exit(code=1) from None
    _print_run(run, run_path, projection_already_shown=from_snapshot is not None)
    if run.status == 'error':
        raise typer.Exit(code=1)


__all__ = ['insights_cmd']
