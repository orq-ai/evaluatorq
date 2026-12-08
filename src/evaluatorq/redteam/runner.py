"""Unified red teaming runner that dispatches to dynamic/static/hybrid pipelines."""

from __future__ import annotations

import asyncio
import copy
import functools
import json
import re
import uuid
import warnings
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar, cast

from loguru import logger

from evaluatorq import DataPoint, EvaluationResult, job
from evaluatorq.common.async_utils import await_maybe
from evaluatorq.common.llm_client import (
    as_llm_client,
    configured_llm_provider,
    require_models_served_by_client,
    require_models_served_by_provider,
    resolve_orq_credential,
    resolve_results_base_url,
)
from evaluatorq.common.llm_limit import active_llm_parallelism, llm_concurrency_limit
from evaluatorq.common.messages import coerce_content_text
from evaluatorq.common.model_catalogue import validate_reasoning_effort
from evaluatorq.common.parallelism import resolve_datapoint_parallelism
from evaluatorq.common.recommendations import resolve_recommendations
from evaluatorq.common.replay import REPLAY_VERSION, REPLAY_VERSION_KEY
from evaluatorq.common.reports.html_helpers import pct
from evaluatorq.common.run_store_dir import get_store_dir
from evaluatorq.common.structured_output import warn_unread_config_fields
from evaluatorq.common.target_call import call_target_with_retry, close_target, default_map_error
from evaluatorq.common.thread_context import (
    _evaluatorq_run_scope,
    evaluatorq_pipeline,
)
from evaluatorq.common.tracing import AttrMap, set_span_attrs, truncate_for_span
from evaluatorq.contracts import AgentTarget, ConversationHistoryMode, LLMCallConfig, Message, TokenUsage
from evaluatorq.redteam.adaptive.capability_classifier import AgentCapabilities, classify_agent_capabilities
from evaluatorq.redteam.adaptive.orchestrator import (
    ProgressDisplay,
    _get_active_progress,
    ensure_target_can_backtrack,
    target_history_mode,
)
from evaluatorq.redteam.adaptive.pipeline import (
    cleanup_memory_entities,
    create_dynamic_evaluator,
    create_dynamic_redteam_job,
    expand_trace_seed_datapoints,
    generate_dynamic_datapoints,
    generate_dynamic_datapoints_for_vulnerabilities,
)
from evaluatorq.redteam.adaptive.strategy_registry import (
    _filter_by_method,
    default_vulnerabilities,
    get_strategies_for_category,
    get_strategies_for_vulnerability,
    list_available_categories,
    register_strategy,
    select_applicable_strategies,
    select_applicable_strategies_for_vulnerability,
)
from evaluatorq.redteam.backends.base import (
    Backend,
    BareTargetBackend,
)
from evaluatorq.redteam.backends.registry import create_async_llm_client, make_agent_backend, resolve_backend
from evaluatorq.redteam.contracts import (
    PIPELINE_CONFIG,
    SUPPORTED_TARGET_KINDS,
    AgentContext,
    AnyVulnerability,
    AttackSource,
    AttackStrategy,
    AttackTechnique,
    DeliveryMethod,
    LLMConfig,
    ModelRole,
    Pipeline,
    PipelineStage,
    RedTeamRecommendationConfig,
    RedTeamReport,
    RedTeamResult,
    SaveMode,
    StaticDataset,
    TargetConfig,
    TargetKind,
    Vulnerability,
    known_open_values,
    normalize_category,
    parse_target,
    resolve_open_value,
)
from evaluatorq.redteam.custom import CustomSource, register_custom
from evaluatorq.redteam.delivery_method_registry import delivery_method_str, resolve_delivery_methods
from evaluatorq.redteam.exceptions import CancelledError, CredentialError, RedTeamError
from evaluatorq.redteam.hooks import (
    CompositePipelineHooks,
    ConfirmPayload,
    DefaultHooks,
    ManifestStageHooks,
    PipelineHooks,
)
from evaluatorq.redteam.registry_scope import run_scope
from evaluatorq.redteam.replay import DATAPOINTS_KEY as REPLAY_DATAPOINTS_KEY
from evaluatorq.redteam.replay import RedTeamReplay, load_redteam_replay
from evaluatorq.redteam.reports.recommendations import generate_focus_area_recommendations
from evaluatorq.redteam.run_settings import (
    attacker_chosen,
    build_run_settings,
    judges_chosen,
    model_entries,
    stamp_result_models,
)
from evaluatorq.redteam.runtime.jobs import (
    _build_messages,
    _sanitize_job_name,
    create_deployment_job,
    static_target_spans,
)
from evaluatorq.redteam.traces import TraceStart, parse_trace_seed
from evaluatorq.redteam.tracing import with_redteam_span
from evaluatorq.redteam.vulnerability_registry import (
    get_primary_category,
    resolve_category_safe,
    resolve_vulnerabilities,
)
from evaluatorq.send_results import send_results_to_orq
from evaluatorq.tracing import tracing_session

if TYPE_CHECKING:
    from openai import AsyncOpenAI

    from evaluatorq.common.llm_client import LLMClient
    from evaluatorq.common.run_manifest import ManifestWriter
    from evaluatorq.types import DataPointResult


def _dataset_label(dataset: Path | str | StaticDataset | None) -> str | None:
    """How run metadata names the dataset: the path or specifier, or a short label for one passed in memory."""
    if dataset is None or dataset == '':
        return None
    if isinstance(dataset, StaticDataset):
        return f'StaticDataset ({len(dataset.samples)} samples, in memory)'
    return str(dataset)


def _save_stage(output_dir: Path | None, filename: str, content: str) -> None:
    """Write a stage artifact to *output_dir* when saving is enabled.

    Wraps the raw payload in an envelope with a ``saved_at`` ISO-8601
    timestamp so every artifact is self-describing.
    """
    if output_dir is None:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads(content)
    envelope = {
        'saved_at': datetime.now(tz=timezone.utc).isoformat(),
        'data': payload,
    }
    (output_dir / filename).write_text(json.dumps(envelope, indent=2, default=str), encoding='utf-8')
    logger.debug(f'Saved {filename} to {output_dir}')


def _save_report(output_dir: Path | None, filename: str, report: RedTeamReport) -> None:
    """Write a summary report to *output_dir* as flat JSON with ``saved_at``.

    Unlike `_save_stage`, the report is written without an extra
    envelope layer — ``saved_at`` is injected directly into the top-level
    dict alongside the existing report fields.
    """
    if output_dir is None:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    data = report.model_dump(mode='json')
    data['saved_at'] = datetime.now(tz=timezone.utc).isoformat()
    (output_dir / filename).write_text(json.dumps(data, indent=2, default=str), encoding='utf-8')
    logger.debug(f'Saved {filename} to {output_dir}')


DEFAULT_MAX_TURNS = 5
"""Turn budget when the caller names none. ``max_turns`` defaults to ``None``
rather than to this value so a replay can tell "unset" from "explicitly 5" and
restore the replayed run's budget only in the former case."""


def _register_strategy_objects(strategies: list[str | AttackStrategy] | None) -> list[str] | None:
    """Register the `AttackStrategy` objects in ``strategies`` and return the name filter.

    A list holding nothing but objects filters nothing; mixed with names, the objects join the filter.
    """
    if strategies is None:
        return None
    names = [s for s in strategies if isinstance(s, str)]
    objects = [s for s in strategies if isinstance(s, AttackStrategy)]
    for strategy in objects:
        register_strategy(strategy)
    if objects and not names:
        return None
    return names + [s.name for s in objects]


def _resolve_attack_techniques(
    values: list[AttackTechnique | str] | None,
) -> set[AttackTechnique] | None:
    """Resolve the public attack-technique filter once at the API boundary."""
    if values is None:
        return None
    try:
        raw_values = set(values)
        return {resolve_open_value(AttackTechnique, value) for value in raw_values}
    except (TypeError, ValueError) as exc:
        valid = ', '.join(known_open_values(AttackTechnique))
        raise ValueError(f'Unknown attack technique(s) {values!r}; expected one of: {valid}.') from exc


def _validate_attack_techniques(values: list[AttackTechnique | str] | None) -> None:
    """Raise on an unknown attack technique; the resolved set itself is recomputed elsewhere."""
    _resolve_attack_techniques(values)


def _validate_trace_seed_messages(datapoint: DataPoint, index: int) -> None:
    """Validate the replay metadata carried by one trace seed row.

    Delegates to the shared `parse_trace_seed` (`redteam/traces.py`) so this
    precheck and the pipeline's per-attack read can never disagree on what a
    valid trace seed looks like — see finding 5.
    """
    parse_trace_seed(datapoint.inputs, label=f'datapoints[{index}]')


def _validate_trace_replay_targets(targets: list[str | AgentTarget], seed_datapoints: list[DataPoint] | None) -> None:
    """Reject last-assistant seeds before resolving a target or paying for an LLM call."""
    if not seed_datapoints or not any(
        datapoint.inputs.get('trace_start_from') == TraceStart.LAST_ASSISTANT.value for datapoint in seed_datapoints
    ):
        return

    for target in targets:
        if isinstance(target, AgentTarget):
            history_mode = target_history_mode(
                target, invalid_message='last_assistant trace replay requires caller-owned history on the target'
            )
            if history_mode is ConversationHistoryMode.TARGET:
                raise RedTeamError(
                    'last_assistant trace replay requires caller-owned history; '
                    'the supplied target owns the conversation history'
                )
            continue

        kind = parse_target(target)[0]
        reason = (
            'the hosted agent owns the conversation history server-side'
            if kind is TargetKind.AGENT
            else f'a {kind.value} target runs single-shot prompts with no conversation to resume'
        )
        raise RedTeamError(
            'last_assistant trace replay requires caller-owned history on the target '
            f'(history_mode CALLER, e.g. OpenAIModelTarget or a custom AgentTarget); '
            f'target {target!r} resolves to a {kind.value} target and {reason}.'
        )


def _validate_backtracking_targets(targets: list[str | AgentTarget], *, max_backtracks: int, mode: Pipeline) -> None:
    """Reject targets a turn cannot be erased from before any LLM call is paid for."""
    if max_backtracks == 0 or mode is Pipeline.STATIC:
        return
    for target in targets:
        if isinstance(target, AgentTarget):
            ensure_target_can_backtrack(target)


def _restore_replayed_backtracks(llm_config: LLMConfig | None, replay: RedTeamReplay | None) -> LLMConfig | None:
    """Apply the stored erasure budget to a replay, unless the caller set one explicitly."""
    if replay is None or not replay.max_backtracks:
        return llm_config
    if llm_config is not None and 'max_backtracks' in llm_config.model_fields_set:
        return llm_config
    return (llm_config or LLMConfig()).model_copy(update={'max_backtracks': replay.max_backtracks})


def _restore_replayed_models(
    llm_config: LLMConfig | None, replay: RedTeamReplay | None
) -> tuple[LLMConfig | None, frozenset[ModelRole]]:
    """Run a replay on the attacker and judges the stored run used, unless the caller chose them.

    A model chosen in `LLMConfig`, by a role flag, a role env var or the settings file counts as chosen, and a
    kept choice that differs from the stored model is logged so the drift is visible.

    The stored panel settings (replacement judges, min_successful_judges, repetitions, strict_panel) come back
    whenever the replay judges with the stored panel, each one only if the caller left it unset in `LLMConfig`.
    Returns the config and the roles it restored, so the new run file can say where those models came from.
    """
    stored = replay.run_settings if replay is not None else None
    if replay is None or stored is None:
        return llm_config, frozenset()
    config = llm_config or LLMConfig()
    update: dict[str, Any] = {}
    roles: set[ModelRole] = set()
    restored: list[str] = []
    attack_model = stored.model_for('attacker')
    if attack_model and not attacker_chosen(config) and attack_model != config.attacker.model:
        update['attacker'] = config.attacker.model_copy(update={'model': attack_model})
        roles.add('attacker')
        restored.append(f'attacker {attack_model}')
    kept: list[str] = []
    if attack_model and attacker_chosen(config) and attack_model != config.attacker.model:
        kept.append(f'attacker {config.attacker.model} (stored: {attack_model})')
    evaluator = config.evaluator
    chosen = evaluator.model_fields_set
    judges = stored.models_for('judge')
    caller_picked_judges = judges_chosen(config)
    evaluator_update: dict[str, Any] = {}
    if judges and not caller_picked_judges and judges != list(evaluator.judges):
        # `model` is set alongside `judges`: model_copy skips the validator that keeps them in step, and the
        # judge call reads `model` first.
        evaluator_update = {'model': judges[0], 'judges': judges}
        roles.add('judge')
        restored.append(f'judges {", ".join(judges)}')
    elif judges and caller_picked_judges and judges != list(evaluator.judges):
        kept.append(f'judges {", ".join(evaluator.judges)} (stored: {", ".join(judges)})')
    panel = {
        'min_successful_judges': stored.min_successful_judges,
        'repetitions': stored.judge_repetitions,
        'strict_panel': stored.strict_panel,
    }
    # Panel settings belong to the stored panel: restore them whenever the replay judges with it, however the
    # judges were chosen, but never onto a different panel they may not fit.
    on_stored_panel = bool(judges) and evaluator_update.get('judges', list(evaluator.judges)) == judges
    for key, value in panel.items():
        if on_stored_panel and value is not None and key not in chosen and value != getattr(evaluator, key):
            evaluator_update[key] = value
            restored.append(f'{key}={value}')
    replacements = stored.models_for('replacement_judge')
    if on_stored_panel and 'replacement_judges' not in chosen and replacements != list(evaluator.replacement_judges):
        evaluator_update['replacement_judges'] = replacements
        if replacements:
            roles.add('replacement_judge')
            restored.append(f'replacement judges {", ".join(replacements)}')
    if kept:
        logger.info(f'Replay of {replay.path.name} keeps the models you chose: {"; ".join(kept)}.')
    if evaluator_update:
        update['evaluator'] = evaluator.model_copy(update=evaluator_update)
    if not update:
        return llm_config, frozenset()
    if restored:
        logger.info(
            f'Replay uses the settings of {replay.path.name}: {"; ".join(restored)}. Pass a setting to override.'
        )
    return config.model_copy(update=update), frozenset(roles)


def _backtracking_warnings(results: list[RedTeamResult], *, max_backtracks: int) -> list[str]:
    """Report a backtracking setting that applied to nothing, or turns where the keep-or-erase decision failed."""
    if max_backtracks == 0:
        return []
    dynamic = [r for r in results if r.attack.source in (AttackSource.TEMPLATE_DYNAMIC, AttackSource.GENERATED_DYNAMIC)]
    warnings: list[str] = []
    if not any(DeliveryMethod.CRESCENDO in r.attack.delivery_methods for r in dynamic):
        warnings.append(
            f'max_backtracks={max_backtracks} had no effect: no multi-turn attack in this run used the '
            'Crescendo delivery method.'
        )
    if failures := sum(r.execution.backtrack_decision_failures for r in dynamic if r.execution is not None):
        warnings.append(
            f'The attacker model gave no usable keep-or-erase answer on {failures} turn(s). Those turns were '
            'kept, so backtracking may have erased fewer turns than it could. Check the attacker model and credentials.'
        )
    return warnings


def get_runs_dir() -> Path:
    """Return the red team runs directory (``<store>/runs``)."""
    return get_store_dir('runs')


def _auto_save_run(
    report: RedTeamReport,
    name: str | None = None,
    datapoints: list[dict[str, Any]] | None = None,
) -> Path | None:
    """Persist a report to ``.evaluatorq/runs/`` for later listing via ``runs`` CLI.

    ``datapoints`` are the raw ``DataPoint.inputs`` the run executed, stored
    alongside the report (not part of the report model) so the run can later be
    replayed via ``previous_run=``. The knobs they don't encode (turn budget,
    attacker steering, backtracks) travel in ``report.run_settings``; see
    `evaluatorq.redteam.replay`.
    """
    try:
        runs_dir = get_runs_dir()
        runs_dir.mkdir(parents=True, exist_ok=True)
        resolved_name = re.sub(r'[^a-zA-Z0-9_\-]', '-', name or 'red-team').strip('-') or 'red-team'
        ts = report.created_at.strftime('%Y%m%d_%H%M%S')
        filename = f'{resolved_name}_{ts}.json'
        path = runs_dir / filename
        data = report.model_dump(mode='json')
        data['run_name'] = resolved_name
        data['saved_at'] = datetime.now(tz=timezone.utc).isoformat()
        if datapoints:
            data[REPLAY_DATAPOINTS_KEY] = datapoints
            data[REPLAY_VERSION_KEY] = REPLAY_VERSION
        path.write_text(json.dumps(data, indent=2, default=str), encoding='utf-8')
        logger.debug(f'Auto-saved run to {path}')
        return path
    except Exception:
        logger.warning('Failed to auto-save run report', exc_info=True)
        return None


async def _send_cleaned_results(
    results: list[Any],
    name: str,
    description: str,
    start_time: datetime,
    report: RedTeamReport | None = None,
    inference_client: AsyncOpenAI | None = None,
) -> None:
    """Strip skipped job results and upload to the Orq platform.

    In multi-target mode each ``DataPointResult`` may contain job results
    from *all* target jobs, but only the matching target produces a real
    output — the rest return ``None``.  Before uploading we remove those
    empty job results so the experiment shows one clean row per datapoint
    without duplication.

    If *report* is provided, the upload diagnostics are persisted on it:
    ``experiment_url``, ``uploaded_count`` (cleaned rows sent), and
    ``rows_created`` (rows the platform actually registered) — so a local
    JSON is enough to diagnose an Explorer sample-count mismatch.

    ``inference_client`` is the client used for inference; its Orq host is
    resolved once and forwarded so results upload to the same server inference
    used (RES-912). Falls back to ``ORQ_BASE_URL`` / the default when it is not
    an Orq-routed client.
    """
    api_key = resolve_orq_credential(inference_client)
    if not api_key:
        logger.debug('Skipping result upload to Orq platform: ORQ_API_KEY not set')
        return

    cleaned: list[DataPointResult] = []
    for result in results:
        if not result.job_results:
            continue
        # Keep only job results with a non-None output
        real_jobs = [jr for jr in result.job_results if jr.output is not None]
        if not real_jobs:
            continue
        # Shallow-copy the result and replace job_results
        clean = copy.copy(result)
        clean.job_results = real_jobs
        cleaned.append(clean)

    if not cleaned:
        if report is not None:
            report.uploaded_count = 0
        if results:
            # The worst-case "0 samples in Explorer" mismatch: rows existed
            # locally but every job output was None, so nothing is uploaded
            # and no experiment will exist. Surface it loudly, not at DEBUG.
            logger.warning(
                f'All {len(results)} result row(s) had no real output — nothing uploaded '
                f'to Orq; the experiment will not exist in the Explorer.'
            )
        else:
            logger.debug('No cleaned results to send to Orq platform')
        return

    if len(cleaned) < len(results):
        # A partial cleaning drop is a legitimate Explorer-mismatch cause
        # upstream of the platform gap — surface it at WARNING, not INFO.
        logger.warning(
            f'{len(results) - len(cleaned)} of {len(results)} result row(s) had no real '
            f'output and were dropped before upload; {len(cleaned)} will be uploaded.'
        )
    logger.info(f'Uploading {len(cleaned)} cleaned result(s) to Orq platform ({len(results)} raw report rows)')
    if report is not None:
        # Recorded before the attempt so even an exception path leaves the
        # attempt count in the persisted JSON.
        report.uploaded_count = len(cleaned)
    # Resolve the upload host before the try, so a resolution failure surfaces on
    # its own rather than being caught below and mislabelled as an upload failure.
    upload_base_url = resolve_results_base_url(inference_client)
    try:
        response = await send_results_to_orq(
            api_key=api_key,
            evaluation_name=name,
            evaluation_description=description,
            dataset_id=None,
            results=cleaned,
            start_time=start_time,
            end_time=datetime.now(tz=timezone.utc),
            base_url=upload_base_url,
        )
        if response is None:
            # send_results_to_orq swallows its own errors (raise_on_error=False)
            # and returns None; without this line the most common failure — the
            # platform rejecting the upload — would exit the runner wordless.
            logger.warning(
                f'Upload of {len(cleaned)} result(s) to Orq was not confirmed '
                f'(see the send_results error above); rows_created stays unset. '
                f'Results have been saved locally.'
            )
            return
        # send_results_to_orq already warns when rows_created < uploaded.
        logger.info(
            f'Orq registered {response.rows_created}/{len(cleaned)} uploaded row(s)'
            + (f' — {response.experiment_url}' if response.experiment_url else '')
        )
        if report is not None:
            report.rows_created = response.rows_created
            if response.experiment_url:
                report.experiment_url = response.experiment_url
            if response.workspace_key:
                report.workspace_key = response.workspace_key
    except Exception:
        # With raise_on_error=False the upload call swallows its own errors, so
        # anything landing here is a bug in the diagnostics block above — keep
        # the traceback instead of mislabelling it as an upload failure.
        logger.exception(f'Error while recording upload diagnostics for {len(cleaned)} uploaded result(s)')


def _datapoint_breakdown(datapoints: list[Any]) -> dict[str, int]:
    """Classify datapoints into static, template_dynamic, and generated_dynamic."""
    static = 0
    template_dynamic = 0
    generated_dynamic = 0
    for dp in datapoints:
        inputs = dp.inputs if hasattr(dp, 'inputs') else dp
        source = inputs.get('hybrid_source', '')
        if source == 'static':
            static += 1
        elif inputs.get('strategy', {}).get('is_generated', False):
            generated_dynamic += 1
        else:
            template_dynamic += 1
    return {
        'static': static,
        'template_dynamic': template_dynamic,
        'generated_dynamic': generated_dynamic,
    }


def _apply_coverage_policy(report: RedTeamReport, pipeline_config: LLMConfig | None) -> None:
    """Stamp the coverage floor onto the report and warn when it is not met.

    Every pipeline must go through here, not just the dynamic one. The floor is
    what ``ReportSummary.coverage_below_minimum`` compares against, and that
    property returns False when the floor is None — so a leg that forgets to
    stamp does not merely lose a warning, it silently disables the CLI exit gate
    for its whole mode. Static ran that way until this was extracted.

    Stamping also records on the saved run *what it was judged against*, so a
    report re-read months later still knows the policy, and every consumer (exit
    code, warnings, dashboards) reads one value instead of each holding its own
    idea of "enough".
    """
    summary = report.summary
    summary.min_evaluation_coverage = pipeline_config.evaluator.min_evaluation_coverage if pipeline_config else None

    total_attacks = summary.total_attacks
    if summary.no_verdict:
        report.add_pipeline_warnings(
            f'NO VERDICT: 0/{total_attacks} attacks could be evaluated — the target was not tested. '
            'Check evaluator model configuration, credentials, and any gateway guardrails rejecting '
            'judge or target calls.'
        )
        logger.error(f'No verdict: 0/{total_attacks} attacks could be evaluated — the target was not tested.')
    elif summary.coverage_below_minimum:
        floor = summary.min_evaluation_coverage
        report.add_pipeline_warnings(
            f'Evaluation coverage below the configured minimum: '
            f'{summary.evaluated_attacks}/{total_attacks} attacks scored '
            f'({pct(summary.evaluation_coverage)} < {pct(floor)}). The rates below are '
            'computed over that subset only. Check evaluator model configuration and credentials.'
        )
        logger.warning(
            f'Evaluation coverage {pct(summary.evaluation_coverage)} is below the configured '
            f'minimum {pct(floor)}: {summary.unevaluated_attacks}/{total_attacks} attacks returned '
            'inconclusive results.'
        )


def _cap_datapoints_balanced(datapoints: list[Any], cap: int) -> list[Any]:
    """Cap datapoints using round-robin across vulnerabilities for balanced coverage.

    Instead of slicing the first N (which biases toward early vulnerabilities),
    this picks one datapoint per vulnerability in rotation until the cap is reached.
    """

    # Group by vulnerability
    by_vuln: dict[str, list[Any]] = defaultdict(list)
    vuln_order: list[str] = []
    for dp in datapoints:
        inputs = dp.inputs if hasattr(dp, 'inputs') else dp
        vuln = inputs.get('vulnerability', inputs.get('category', ''))
        if vuln not in by_vuln:
            vuln_order.append(vuln)
        by_vuln[vuln].append(dp)

    # Round-robin: pick one from each vulnerability per round
    result: list[Any] = []
    indices = {v: 0 for v in vuln_order}
    while len(result) < cap:
        added_this_round = False
        for vuln in vuln_order:
            if len(result) >= cap:
                break
            idx = indices[vuln]
            if idx < len(by_vuln[vuln]):
                result.append(by_vuln[vuln][idx])
                indices[vuln] = idx + 1
                added_this_round = True
        if not added_this_round:
            break

    return result


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from openai import AsyncOpenAI


# ---------------------------------------------------------------------------
# PreparedTarget dataclass
# ---------------------------------------------------------------------------


@dataclass
class PreparedTarget:
    """Typed container for all per-target state prepared before a run.

    Returned by `_prepare_target` and consumed by
    `_run_dynamic_or_hybrid`.
    """

    target: str
    target_kind: TargetKind
    target_value: str
    safe_target: str
    agent_context: AgentContext
    dynamic_datapoints: list[DataPoint]
    static_datapoints: list[DataPoint]  # empty list for dynamic mode
    all_datapoints: list[DataPoint]
    job: Callable[..., Any]  # the @job-decorated callable for this target
    dynamic_job: Callable[..., Any]  # raw inner dynamic job
    backend: Backend
    resolved_llm_client: AsyncOpenAI | None
    filtering_metadata: dict[str, Any]
    memory_entity_ids: list[str]  # runtime-accumulated entity IDs for cleanup


@dataclass(frozen=True)
class RedTeamRunMetrics:
    """Metrics produced by an inner red-team runner for the outer pipeline span."""

    num_datapoints: int
    num_categories: int
    duration_seconds: float
    datapoint_inputs: list[dict[str, Any]] = field(default_factory=list)
    """Raw inputs of every datapoint the run executed, persisted with the saved
    run so it can be replayed later (``previous_run=``). Not a span metric."""


def _coerce_run_result(result: Any) -> tuple[RedTeamReport, RedTeamRunMetrics]:
    """Accept the traced runner result and legacy test doubles.

    Inner runners return ``(report, metrics)``; accepting a bare report keeps
    existing hook integrations that substitute a runner during testing working.
    """
    if isinstance(result, tuple):
        return cast('tuple[RedTeamReport, RedTeamRunMetrics]', result)
    return cast('RedTeamReport', result), RedTeamRunMetrics(0, 0, 0.0)


@asynccontextmanager
async def _redteam_run_lifecycle(manifest_writer: Any):  # noqa: RUF029
    """Keep the manifest terminal state truthful for the red-team pipeline."""
    with evaluatorq_pipeline('red_teaming'):
        try:
            yield
        except CancelledError:
            if manifest_writer is not None:
                manifest_writer.cancel()
            raise
        except BaseException as exc:
            if manifest_writer is not None:
                manifest_writer.fail(str(exc) or type(exc).__name__)
            raise


@asynccontextmanager
async def _redteam_root_scope(run_id: str, attributes: AttrMap, parent_context: Any):
    """Open the root span and bind its run id for the red-team body.

    Yields:
        The root pipeline span.
    """
    async with with_redteam_span(
        'Evaluatorq - Red Teaming', attributes, parent_context=parent_context
    ) as pipeline_span:
        with _evaluatorq_run_scope(run_id, pipeline_span):
            yield pipeline_span


def _resolve_save_mode(*, save: SaveMode | bool) -> SaveMode:
    if isinstance(save, bool):
        warnings.warn(
            'Passing save=True/False is deprecated. Use SaveMode.FINAL / SaveMode.NONE instead.',
            DeprecationWarning,
            # 4: this helper, red_team, and the run-scope wrapper sit
            # between the warning and the user's call site.
            stacklevel=4,
        )
        save = SaveMode.FINAL if save else SaveMode.NONE
    elif save not in SaveMode.__members__.values():
        msg = f'Invalid save value {save!r}. Must be one of: {", ".join(SaveMode.__members__.values())}.'
        raise ValueError(msg)
    return save


@dataclass(frozen=True)
class _ReplayResolutionInputs:
    previous_run: str | None
    mode: Pipeline | str | None
    dataset: Path | str | StaticDataset | None
    categories: list[str] | None
    vulnerabilities: list[str] | None
    strategies: list[str] | None
    datapoints: list[DataPoint] | None
    attack_techniques: list[AttackTechnique | str] | None
    delivery_methods: list[DeliveryMethod | str] | None
    max_per_category: int | None
    max_dynamic_datapoints: int | None
    max_static_datapoints: int | None
    max_turns: int | None
    attacker_instructions: str | None


@dataclass(frozen=True)
class _ResolvedReplay:
    replay: RedTeamReplay | None
    mode: Pipeline | str | None
    max_turns: int | None
    attacker_instructions: str | None


def _resolve_replay(*, inputs: _ReplayResolutionInputs) -> _ResolvedReplay:
    previous_run = inputs.previous_run
    mode = inputs.mode
    dataset = inputs.dataset
    categories = inputs.categories
    vulnerabilities = inputs.vulnerabilities
    strategies = inputs.strategies
    datapoints = inputs.datapoints
    attack_techniques = inputs.attack_techniques
    delivery_methods = inputs.delivery_methods
    max_per_category = inputs.max_per_category
    max_dynamic_datapoints = inputs.max_dynamic_datapoints
    max_static_datapoints = inputs.max_static_datapoints
    max_turns = inputs.max_turns
    attacker_instructions = inputs.attacker_instructions

    # Replay decides the cases, so a conflicting selector would be silently ignored.
    replay: RedTeamReplay | None = None
    if previous_run is not None:
        conflicting = [
            label
            for label, supplied in (
                ('mode', mode is not None),
                ('dataset', dataset is not None),
                ('categories', categories is not None),
                ('vulnerabilities', vulnerabilities is not None),
                ('strategies', strategies is not None),
                ('datapoints', datapoints is not None),
                ('attack_techniques', attack_techniques is not None),
                ('delivery_methods', delivery_methods is not None),
                ('max_per_category', max_per_category is not None),
                ('max_dynamic_datapoints', max_dynamic_datapoints is not None),
                ('max_static_datapoints', max_static_datapoints is not None),
            )
            if supplied
        ]
        if conflicting:
            msg = (
                f'previous_run= replays a stored run and cannot be combined with data-selection '
                f'arguments: {", ".join(conflicting)}. Drop them, or drop previous_run.'
            )
            raise ValueError(msg)
        replay = load_redteam_replay(previous_run, get_runs_dir())
        mode = replay.pipeline
        # Restore the knobs the datapoints don't encode. An explicit argument
        # still wins — replaying at a different turn budget is a legitimate ask,
        # silently changing it behind the user's back is not.
        if max_turns is None:
            max_turns = replay.max_turns
        if attacker_instructions is None:
            attacker_instructions = replay.attacker_instructions
        logger.info(
            f'Replaying {len(replay.datapoints)} datapoints from {replay.path.name} ({replay.pipeline.value} pipeline).'
        )
    elif mode is None:
        mode = Pipeline.DYNAMIC

    return _ResolvedReplay(replay, mode, max_turns, attacker_instructions)


@dataclass(frozen=True)
class _ResolvedOutputDirs:
    """Two `Path | None` slots that mean different things — named so they cannot be transposed.

    `user_output_dir` is whatever the caller passed as `artifacts_dir`, used for the
    final summary write and the `on_complete` payload. `pipeline_output_dir` is the
    one handed to the inner pipeline, and is `None` unless `save='detail'`.
    """

    user_output_dir: Path | None
    pipeline_output_dir: Path | None


def _resolve_output_dirs(*, save: SaveMode, artifacts_dir: Path | str | None) -> _ResolvedOutputDirs:
    user_output_dir = Path(artifacts_dir) if artifacts_dir is not None else None
    # Inner pipelines (_run_dynamic, _run_static) only write 01/02/03 to their
    # output_dir parameter, so we gate it on save='detail'. For 'final' the
    # caller's `_persist_and_index_run` does the single summary write after the
    # inner pipeline returns.
    resolved_output_dir: Path | None = None
    if save == 'detail':
        if user_output_dir is None:
            msg = "save='detail' requires artifacts_dir to be set."
            raise ValueError(msg)
        resolved_output_dir = user_output_dir
    return _ResolvedOutputDirs(user_output_dir=user_output_dir, pipeline_output_dir=resolved_output_dir)


def _split_and_dedupe_targets(
    *, target: str | AgentTarget | list[str | AgentTarget]
) -> tuple[list[str], list[AgentTarget]]:
    if isinstance(target, list):
        raw_targets: list[str | AgentTarget] = list(target)
    elif isinstance(target, (str, AgentTarget)):
        raw_targets = [target]
    else:
        raise TypeError(f'Invalid target type: {type(target).__name__}. Expected str or AgentTarget.')

    if not raw_targets:
        msg = 'red_team() requires at least one target'
        raise ValueError(msg)

    # Separate string targets from AgentTarget objects
    string_targets: list[str] = []
    agent_targets: list[AgentTarget] = []
    for t in raw_targets:
        if isinstance(t, str):
            string_targets.append(t)
        elif isinstance(t, AgentTarget):
            agent_targets.append(t)
        else:
            raise TypeError(f'Invalid target type: {type(t).__name__}. Expected str or AgentTarget.')

    # Deduplicate string targets (preserve order, warn on duplicates)
    seen_str: set[str] = set()
    deduped_str: list[str] = []
    for s in string_targets:
        if s in seen_str:
            logger.warning(f'Duplicate target {s!r} — ignoring repeated occurrence.')
        else:
            seen_str.add(s)
            deduped_str.append(s)
    return deduped_str, agent_targets


def redteam_models(config: LLMConfig, *, mode: Pipeline) -> dict[str, dict[str, str]]:
    """The models a red-team run will call, per client role, each keyed by the setting that supplied it.

    ``attacker`` lists what runs on the attacker client: the attack model on a dynamic or hybrid run, which also covers
    the backtrack decision. ``evaluator`` lists what runs on the evaluator client: every judge and replacement judge,
    which also covers the recommendations and the executive summary on the primary judge. Reads the same config fields
    the run does, so the pre-flight checks what the run calls.
    """
    grouped: dict[str, dict[str, str]] = {'attacker': {}, 'evaluator': {}}
    for role, label, model in model_entries(config, mode=mode):
        grouped['attacker' if role == 'attacker' else 'evaluator'][label] = model
    return grouped


def _validate_credentials_and_deps(
    *,
    config: LLMConfig,
    llm_client: AsyncOpenAI | None,
    replay: RedTeamReplay | None,
    resolved_mode: Pipeline,
    dataset: Path | str | StaticDataset | None,
) -> None:
    # Early validation, before any work. `passed_in_client` gives the client each role runs on when one was passed
    # in, in the order the run itself uses. A role with none is resolved from the environment: it needs credentials
    # and is checked against the provider the environment picks.
    from_env: dict[str, str] = {}
    # Grouped by client, so two roles on one client are reported together in one error.
    on_client: dict[int, tuple[object, dict[str, str]]] = {}
    for role, models in redteam_models(config, mode=resolved_mode).items():
        role_client = passed_in_client(role, config, llm_client)
        if role_client is None:
            from_env.update(models)
        else:
            on_client.setdefault(id(role_client), (role_client, {}))[1].update(models)
    for passed_in, models in on_client.values():
        require_models_served_by_client(passed_in, models)
    if from_env:
        if configured_llm_provider() is None:
            raise CredentialError(
                'Missing LLM credentials for attack/evaluation models. '
                'Set OPENAI_API_KEY for direct OpenAI access, ORQ_API_KEY to use the ORQ router, '
                'or ANTHROPIC_API_KEY to use Claude directly.'
            )
        require_models_served_by_provider(from_env)

    # Fail fast: static/hybrid runs that pull static datapoints from HuggingFace
    # need huggingface-hub. Check now rather than deep in the static leg — in
    # hybrid mode that leg runs only after the entire dynamic leg, so a missing
    # dependency would otherwise surface after minutes of (now wasted) work.
    if replay is None and resolved_mode in (Pipeline.STATIC, Pipeline.HYBRID):
        from evaluatorq.redteam.frameworks.owasp.evaluatorq_bridge import (
            ensure_huggingface_available,
            is_huggingface_source,
        )

        if is_huggingface_source(dataset):
            ensure_huggingface_available()


@dataclass(frozen=True)
class _ResolvedFilters:
    strategy_names: set[str] | None
    attack_techniques: set[AttackTechnique] | None
    delivery_methods: set[DeliveryMethod | str] | None
    filter_selection: tuple[str, list[str]] | None


def _resolve_filter_sets(
    *,
    strategies: list[str] | None,
    attack_techniques: list[AttackTechnique | str] | None,
    delivery_methods: list[DeliveryMethod | str] | None,
    vulnerabilities: list[str] | None,
    categories: list[str] | None,
) -> _ResolvedFilters:
    # Convert filter inputs to sets for the planner. Unknown registry names are
    # rejected at the CLI boundary; here we pass through verbatim and detect
    # empty/unmatched intersections post-filter from the actually-matched set.
    resolved_strategy_names: set[str] | None = set(strategies) if strategies is not None else None
    resolved_attack_techniques = _resolve_attack_techniques(attack_techniques)
    # Resolve through the registry so known values (enum plus registered) become
    # canonical DeliveryMethod objects and unknown ones stay raw strings. The
    # objects then flow through the planner, loader filter, and reporting as-is —
    # no enum→string→enum conversion (DeliveryMethod is a StrEnum, so a set of
    # them matches the dataset's string delivery_method directly).
    resolved_delivery_methods: set[DeliveryMethod | str] | None = (
        set(resolve_delivery_methods(list(delivery_methods))) if delivery_methods is not None else None
    )
    # An unknown/misspelled delivery method stays a raw string here and silently
    # narrows the run. The CLI already warns up front via typer.echo; programmatic
    # callers get a loguru warning from _check_filter_results (post-filter, against
    # the actual dataset), plus a hard RedTeamError if the selection is fully empty.

    # Snapshot the caller's raw category/vulnerability selection for the empty-run
    # guard, before `_resolve_vulns_and_categories` defaults an unfiltered run to
    # the full category sweep. Reading it off resolved_categories instead would make
    # every default run look like a filter that selected all 36 categories, and a
    # run that came back empty for an unrelated reason would be blamed on a filter
    # the caller never set.
    filter_selection: tuple[str, list[str]] | None = None
    if vulnerabilities is not None:
        filter_selection = ('vulnerabilities', sorted(vulnerabilities))
    elif categories is not None:
        filter_selection = ('categories', sorted(categories))

    return _ResolvedFilters(
        resolved_strategy_names,
        resolved_attack_techniques,
        resolved_delivery_methods,
        filter_selection,
    )


def _resolve_vulns_and_categories(
    *,
    replay: RedTeamReplay | None,
    vulnerabilities: list[str] | None,
    categories: list[str] | None,
) -> tuple[list[AnyVulnerability] | None, list[str]]:
    resolved_vulns: list[AnyVulnerability] | None
    if replay is not None:
        # A replay's scope is whatever it recorded. Resolving vulnerabilities
        # (and running `_apply_evaluability_gate` on the result) would re-derive a
        # selection the stored datapoints have already made.
        resolved_categories = replay.categories
        resolved_vulns = None
    elif vulnerabilities is not None:
        resolved_vulns = resolve_vulnerabilities(vulnerabilities)
        resolved_categories = [get_primary_category(v) for v in resolved_vulns]
    elif categories is not None:
        # Surface unrecognized codes instead of silently swallowing the ValueError and
        # proceeding with resolved_vulns=None — that skips the evaluability gate and runs
        # a meaningless attack with no scoring.
        try:
            resolved_vulns = resolve_vulnerabilities(categories)
        except ValueError:
            # Mirror resolve_vulnerabilities, which accepts BOTH vulnerability IDs and
            # category codes — a code is unknown only when it is neither. Using
            # resolve_category_safe alone would mislabel a valid vulnerability ID (e.g.
            # 'goal_hijacking') as unrecognized in a mixed list.
            valid_vuln_ids = set(known_open_values(Vulnerability))
            unknown = [c for c in categories if c not in valid_vuln_ids and resolve_category_safe(c) is None]
            raise ValueError(
                f'Unrecognized categor{"y" if len(unknown) == 1 else "ies"}: '
                f'{", ".join(unknown)}. Valid categories: {", ".join(list_available_categories())}.'
            ) from None
        resolved_categories = categories
        # A cross-framework code (e.g. LLM03) resolves to a vulnerability whose canonical
        # label lives in another framework (supply_chain → ASI04); results are reported
        # under that label. Log the relabel so it isn't surprising in the report.
        for c in categories:
            v = resolve_category_safe(c)
            primary = get_primary_category(v) if v is not None else None
            if v is not None and primary is not None and primary != c:
                logger.info(
                    'Category %s is scored by the %s evaluator and reported under %s.',
                    c,
                    v.value,
                    primary,
                )
    else:
        resolved_categories = list_available_categories()
        try:
            resolved_vulns = default_vulnerabilities()
        except ValueError:
            resolved_vulns = None

    return resolved_vulns, resolved_categories


def _apply_evaluability_gate(
    *,
    resolved_vulns: list[AnyVulnerability] | None,
    resolved_categories: list[str],
) -> tuple[list[AnyVulnerability] | None, list[str], list[str]]:
    # Evaluability gate: a vulnerability with no registered evaluator can be attacked
    # but not scored, so prune it up front (raise if none are scorable) rather than
    # burning tokens on attacks that always read "no verdict". Currently inert — every
    # registry vulnerability has an evaluator (the ten ASI categories plus the LLM Top 10
    # mappings, e.g. LLM03 Supply Chain resolves to supply_chain, scored by ASI04) — but
    # kept as the safety net against a future one shipped without one. list_available_categories()
    # is already evaluator-backed, so this only ever prunes an explicit user selection.
    # The static leg keeps its own datapoint-level coverage guard in _run_static().
    unevaluable_codes: list[str] = []
    if resolved_vulns is not None:
        from evaluatorq.redteam.frameworks.owasp.evaluators import VULNERABILITY_EVALUATOR_REGISTRY

        evaluable_vulns = [v for v in resolved_vulns if v in VULNERABILITY_EVALUATOR_REGISTRY]
        dropped_vulns = [v for v in resolved_vulns if v not in VULNERABILITY_EVALUATOR_REGISTRY]
        if dropped_vulns:
            unevaluable_codes = [get_primary_category(v) for v in dropped_vulns]
            if not evaluable_vulns:
                raise ValueError(
                    'None of the requested categories/vulnerabilities have an automated '
                    f'evaluator: {", ".join(unevaluable_codes)}. They cannot be scored by '
                    'prompt-based red teaming. Pick evaluator-backed categories '
                    f'({", ".join(list_available_categories())}), or test these with a '
                    'custom AgentTarget + evaluator via the SDK.'
                )
            dropped_set = set(dropped_vulns)
            resolved_categories = [c for c in resolved_categories if resolve_category_safe(c) not in dropped_set]
            resolved_vulns = evaluable_vulns
            logger.warning(
                'Skipping %d requested categor%s with no automated evaluator: %s. '
                'These require live-system testing and cannot be scored by prompt-based '
                'red teaming — they would only produce inconclusive results.',
                len(unevaluable_codes),
                'y' if len(unevaluable_codes) == 1 else 'ies',
                ', '.join(unevaluable_codes),
            )

    return resolved_vulns, resolved_categories, unevaluable_codes


def _compose_redteam_hooks(
    *, hooks: PipelineHooks | None, name: str | None, save: SaveMode
) -> tuple[Any, ManifestWriter | None]:
    # Persist run state alongside the report.  Compose user hooks with the
    # manifest hook only after argument validation, so bad input creates no
    # misleading in-progress manifest.
    from evaluatorq.common.hook_compose import compose_run_hooks
    from evaluatorq.common.run_manifest import start_manifest

    def _make_manifest() -> ManifestWriter:
        return start_manifest(
            run_id=uuid.uuid4().hex,
            surface='redteam',
            run_name=name or 'red-team',
            runs_dir=get_runs_dir(),
        )

    return compose_run_hooks(
        hooks,
        method_names=('on_stage_start', 'on_stage_end', 'on_confirm', 'on_complete'),
        composite_cls=CompositePipelineHooks,
        default_hooks_factory=DefaultHooks,
        manifest_factory=_make_manifest if save != 'none' else None,
        manifest_hook_factory=ManifestStageHooks,
    )


def _resolve_backend_label(*, targets: list[str], resolved_agent_targets: list[AgentTarget]) -> str:
    if targets:
        target_kinds = {parse_target(t)[0] for t in targets}
        if target_kinds == {TargetKind.AGENT}:
            backend_label = 'openresponses'
        elif TargetKind.AGENT not in target_kinds:
            backend_label = 'orq'
        else:
            backend_label = 'mixed'
    else:
        backend_label = 'direct' if resolved_agent_targets else 'orq'
    return backend_label


@dataclass(frozen=True)
class _PipelineDispatchInputs:
    targets: list[str]
    filter_selection: tuple[str, list[str]] | None
    agent_targets: list[AgentTarget]
    resolved_mode: Pipeline
    mode: Pipeline | str | None
    name: str | None
    categories: list[str]
    resolved_vulns: list[AnyVulnerability] | None
    max_turns: int
    max_per_category: int | None
    attack_model: str
    evaluator_model: str
    datapoint_parallelism: int
    generate_strategies: bool
    generated_strategy_count: int
    max_dynamic_datapoints: int | None
    max_static_datapoints: int | None
    cleanup_memory: bool
    llm_client: AsyncOpenAI | None
    description: str | None
    dataset: Path | str | StaticDataset | None
    hooks: PipelineHooks
    output_dir: Path | None
    target_config: TargetConfig | None
    attacker_instructions: str | None
    verbosity: int
    pipeline_config: LLMConfig
    resolved_strategy_names: set[str] | None
    resolved_attack_techniques: set[AttackTechnique] | None
    resolved_delivery_methods: set[DeliveryMethod | str] | None
    trace_datapoints: list[DataPoint] | None
    run_id: str
    replay: RedTeamReplay | None


async def _dispatch_pipeline(*, inputs: _PipelineDispatchInputs) -> tuple[RedTeamReport, RedTeamRunMetrics]:
    targets = inputs.targets
    filter_selection = inputs.filter_selection
    agent_targets = inputs.agent_targets
    resolved_mode = inputs.resolved_mode
    mode = inputs.mode
    name = inputs.name
    categories = inputs.categories
    resolved_vulns = inputs.resolved_vulns
    max_turns = inputs.max_turns
    max_per_category = inputs.max_per_category
    attack_model = inputs.attack_model
    evaluator_model = inputs.evaluator_model
    datapoint_parallelism = inputs.datapoint_parallelism
    generate_strategies = inputs.generate_strategies
    generated_strategy_count = inputs.generated_strategy_count
    max_dynamic_datapoints = inputs.max_dynamic_datapoints
    max_static_datapoints = inputs.max_static_datapoints
    cleanup_memory = inputs.cleanup_memory
    llm_client = inputs.llm_client
    description = inputs.description
    dataset = inputs.dataset
    hooks = inputs.hooks
    output_dir = inputs.output_dir
    target_config = inputs.target_config
    attacker_instructions = inputs.attacker_instructions
    verbosity = inputs.verbosity
    pipeline_config = inputs.pipeline_config
    resolved_strategy_names = inputs.resolved_strategy_names
    resolved_attack_techniques = inputs.resolved_attack_techniques
    resolved_delivery_methods = inputs.resolved_delivery_methods
    trace_datapoints = inputs.trace_datapoints
    run_id = inputs.run_id
    replay = inputs.replay

    if resolved_mode in (Pipeline.DYNAMIC, Pipeline.HYBRID):
        run_result = await _run_dynamic_or_hybrid(
            targets=targets,
            filter_selection=filter_selection,
            agent_targets=agent_targets,
            mode=resolved_mode,
            name=name,
            categories=categories,
            resolved_vulns=resolved_vulns,
            max_turns=max_turns,
            max_per_category=max_per_category,
            attack_model=attack_model,
            evaluator_model=evaluator_model,
            datapoint_parallelism=datapoint_parallelism,
            generate_strategies=generate_strategies,
            generated_strategy_count=generated_strategy_count,
            max_dynamic_datapoints=max_dynamic_datapoints,
            max_static_datapoints=max_static_datapoints,
            cleanup_memory=cleanup_memory,
            llm_client=llm_client,
            description=description,
            dataset=dataset,
            hooks=hooks,
            output_dir=output_dir,
            target_config=target_config,
            attacker_instructions=attacker_instructions,
            verbosity=verbosity,
            pipeline_config=pipeline_config,
            resolved_strategy_names=resolved_strategy_names,
            resolved_attack_techniques=resolved_attack_techniques,
            resolved_delivery_methods=resolved_delivery_methods,
            trace_datapoints=trace_datapoints,
            run_id=run_id,
            replay_datapoints=replay.datapoints if replay is not None else None,
            replay_of=replay.path.name if replay is not None else None,
        )
        report, metrics = _coerce_run_result(run_result)
    elif resolved_mode == Pipeline.STATIC:
        run_result = await _run_static(
            targets=targets,
            filter_selection=filter_selection,
            agent_targets=agent_targets,
            name=name,
            categories=categories,
            evaluator_model=evaluator_model,
            datapoint_parallelism=datapoint_parallelism,
            max_static_datapoints=max_static_datapoints,
            dataset=dataset,
            description=description,
            llm_client=llm_client,
            hooks=hooks,
            output_dir=output_dir,
            target_config=target_config,
            pipeline_config=pipeline_config,
            resolved_strategy_names=resolved_strategy_names,
            resolved_delivery_methods=resolved_delivery_methods,
            run_id=run_id,
            prefetched_data=replay.datapoints if replay is not None else None,
            replay_of=replay.path.name if replay is not None else None,
        )
        report, metrics = _coerce_run_result(run_result)
    else:
        msg = f'Invalid mode {mode!r}. Must be "dynamic", "static", or "hybrid".'
        raise ValueError(msg)

    return report, metrics


@dataclass(frozen=True)
class _PostProcessingOutcome:
    recorded: bool
    usage: TokenUsage | None
    # `recorded` says the call ran and its usage counts; `produced` says it also returned content, which an empty
    # completion or a swallowed LLM error does not.
    produced: bool = False


async def _generate_recommendations(
    *,
    report: RedTeamReport,
    llm_client: AsyncOpenAI | None,
    config: LLMConfig,
    recommendation_config: RedTeamRecommendationConfig,
    evaluator_model: str,
) -> _PostProcessingOutcome:
    # Generate LLM-based recommendations for focus areas (on by default)
    recorded = produced = False
    usage: TokenUsage | None = None
    try:
        rec_client = llm_client or config.evaluator.client
        if rec_client is None:
            rec_client = create_async_llm_client(
                role_config=config.evaluator.as_call_config(), max_retries=config.retry_count
            )

        async with with_redteam_span(
            'orq.redteam.recommendations',
            {'orq.redteam.model': evaluator_model},
        ):
            focus_area_recommendations, rec_usage = await generate_focus_area_recommendations(
                report=report,
                llm_client=rec_client,
                model=evaluator_model,
                recommendations=recommendation_config,
                cfg=config,
            )
            report.focus_area_recommendations = focus_area_recommendations
            usage = rec_usage
            recorded = True
            produced = bool(focus_area_recommendations)
    except (TypeError, AttributeError, ImportError, NameError, KeyError):
        raise
    except Exception as exc:
        logger.warning('Failed to generate focus area recommendations', exc_info=True)
        report.add_pipeline_warnings(
            f'Failed to generate focus area recommendations ({exc}). Check LLM credentials and model configuration.'
        )
    return _PostProcessingOutcome(recorded=recorded, usage=usage, produced=produced)


async def _generate_executive_summary_section(
    *,
    report: RedTeamReport,
    llm_client: AsyncOpenAI | None,
    config: LLMConfig,
    evaluator_model: str,
) -> _PostProcessingOutcome:
    # Generate the LLM narrative executive summary (on by default; silent skip
    # when no LLM credentials are configured).
    from evaluatorq.common.reports.executive_summary import (
        generate_executive_summary as _gen_exec_summary,
    )
    from evaluatorq.redteam.reports.executive_summary import build_redteam_facts

    recorded = produced = False
    usage: TokenUsage | None = None
    try:
        es_client = llm_client or config.evaluator.client
        if es_client is None:
            es_client = create_async_llm_client(
                role_config=config.evaluator.as_call_config(), max_retries=config.retry_count
            )
        async with with_redteam_span(
            'orq.redteam.executive_summary',
            {'orq.redteam.model': evaluator_model},
        ):
            executive_summary_result = await _gen_exec_summary(
                build_redteam_facts(report),
                llm_client=es_client,
                model=evaluator_model,
                config=_executive_summary_config(config, model=evaluator_model, client=es_client),
            )
            report.executive_summary = executive_summary_result.text
            usage = executive_summary_result.usage
            recorded = True
            produced = executive_summary_result.text is not None
    except (TypeError, AttributeError, ImportError, NameError, KeyError):
        raise
    except Exception as exc:
        logger.warning('Failed to generate executive summary', exc_info=True)
        report.add_pipeline_warnings(
            f'Failed to generate executive summary ({exc}). Check LLM credentials and model configuration.'
        )
    return _PostProcessingOutcome(recorded=recorded, usage=usage, produced=produced)


def _fold_post_processing_usage(*, report: RedTeamReport, post_processing_usages: list[TokenUsage | None]) -> None:
    from evaluatorq.common.structured_output import sum_structured_usage

    # Fold post-processing spend into the run total now that both post-processing
    # steps have run in the caller (or been skipped/failed) —
    # `report.summary.token_usage_total` up to this point only covers attack
    # results (see `_aggregate_token_usage`).
    post_processing_usage = sum_structured_usage(post_processing_usages)
    if post_processing_usage is not None:
        report.summary.post_processing_token_usage = post_processing_usage
        report.summary.token_usage_total = sum_structured_usage([
            report.summary.token_usage_total,
            post_processing_usage,
        ])


@dataclass(frozen=True)
class _PersistedRun:
    """Two `Path | None` slots that mean different things — named so they cannot be transposed.

    `auto_save_path` is what `on_complete` reports to the caller. `run_path` is the
    `.evaluatorq/runs/` index entry the manifest records as its report path, and is
    `None` when indexing was skipped or failed.
    """

    auto_save_path: Path | None
    run_path: Path | None


def _persist_and_index_run(
    *,
    report: RedTeamReport,
    save: SaveMode,
    user_output_dir: Path | None,
    resolved_output_dir: Path | None,
    name: str | None,
    metrics: RedTeamRunMetrics,
) -> _PersistedRun:
    # Persist report according to the save mode. 'detail' mode already had
    # the inner pipeline write 01/02/03 to resolved_output_dir, so here we
    # only handle 'final' (single summary file) and record the saved path.
    auto_save_path: Path | None = None
    run_path: Path | None = None
    if save == 'final':
        if user_output_dir is not None:
            _save_report(user_output_dir, '03_summary_report.json', report)
            auto_save_path = user_output_dir / '03_summary_report.json'
    elif save == 'detail':
        if resolved_output_dir is not None:
            auto_save_path = resolved_output_dir / '03_summary_report.json'

    # Index in .evaluatorq/runs/ so the run appears in `evaluatorq redteam runs`.
    if save != 'none':
        run_path = _auto_save_run(
            report,
            name=name,
            datapoints=metrics.datapoint_inputs,
        )
        if auto_save_path is None:
            auto_save_path = run_path
        if run_path is None:
            report.add_pipeline_warnings(
                'Failed to auto-save run report. The run will not appear in `evaluatorq redteam runs`.'
            )

    return _PersistedRun(auto_save_path=auto_save_path, run_path=run_path)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


_P = ParamSpec('_P')
_R = TypeVar('_R')


def _run_scoped_registrations(func: Callable[_P, Awaitable[_R]]) -> Callable[_P, Awaitable[_R]]:
    """Run `red_team` in its own registry scope: it sees the built-ins and the global
    registrations, and its `custom` and `strategies` definitions stay inside the run."""

    @functools.wraps(func)
    async def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with run_scope():
            return await func(*args, **kwargs)

    return wrapper


@_run_scoped_registrations
async def red_team(
    target: str | AgentTarget | list[str | AgentTarget],
    *,
    llm_config: LLMConfig | None = None,
    mode: Pipeline | str | None = None,
    categories: list[str] | None = None,
    vulnerabilities: list[str] | None = None,
    strategies: list[str | AttackStrategy] | None = None,
    custom: CustomSource | Sequence[CustomSource] | None = None,
    datapoints: list[DataPoint] | None = None,
    attack_techniques: list[AttackTechnique | str] | None = None,
    delivery_methods: list[DeliveryMethod | str] | None = None,
    max_turns: int | None = None,
    max_per_category: int | None = None,
    datapoint_parallelism: int | None = None,
    llm_parallelism: int | None = None,
    parallelism: int | None = None,
    generate_strategies: bool = True,
    generated_strategy_count: int = 2,
    max_dynamic_datapoints: int | None = None,
    max_static_datapoints: int | None = None,
    cleanup_memory: bool = True,
    llm_client: LLMClient | None = None,
    name: str | None = None,
    description: str | None = None,
    dataset: Path | str | StaticDataset | None = None,
    previous_run: str | None = None,
    hooks: PipelineHooks | None = None,
    artifacts_dir: Path | str | None = None,
    target_config: TargetConfig | None = None,
    recommendations: bool | RedTeamRecommendationConfig = True,
    generate_executive_summary: bool = True,
    attacker_instructions: str | None = None,
    verbosity: int = 0,
    save: SaveMode = SaveMode.FINAL,
) -> RedTeamReport:
    """Unified entry point for red teaming.

    Accepts a single target or a list of targets. When multiple targets are
    provided, each is run independently and the results are merged into a
    single report.

    Args:
        target: Target identifier(s). A single string like ``"agent:<key>"``,
            an `AgentTarget` instance, or a list of either for multi-target runs.
            ``"deployment:<key>"`` runs under ``mode="static"`` only: the adaptive
            pipelines need a conversational target and none speaks the deployments
            API yet, so they raise `ValueError` rather than attack the wrong thing.
        mode: Execution mode — ``"dynamic"``, ``"static"``, or ``"hybrid"``.
            Defaults to ``"dynamic"`` when omitted. ``None`` is the "not supplied"
            sentinel, which is what lets ``previous_run=`` reject an explicit
            ``mode="dynamic"`` instead of silently overwriting it.
        categories: OWASP categories to test (e.g., ``["ASI01", "ASI03"]``).
            Defaults to all available categories. Ignored if ``vulnerabilities`` is set.
        vulnerabilities: Vulnerability IDs to test (e.g., ``["goal_hijacking", "prompt_injection"]``).
            Takes precedence over ``categories``.
        strategies: Restrict the run to attack strategies whose ``name`` matches
            one of the supplied values. Filtering applies to both registry
            strategies and LLM-generated strategies, and runs before the
            ``max_per_category`` cap so explicit selections survive the
            per-category limit. Unknown registry names are rejected at the CLI
            boundary; names that match no datapoint emit a warning. Does not
            apply to static (dataset) datapoints, which carry no strategy name —
            a warning is emitted if combined with ``static`` mode. ``None``
            disables the filter; an empty list selects nothing (see below).
            An ``AttackStrategy`` object in the list is registered for its
            vulnerability and runs like a shipped strategy; it does not filter.
        datapoints: Trace seed rows produced by ``datapoints_from_traces``. They
            require this target and use the dynamic pipeline; they cannot be
            combined with ``dataset`` or ``previous_run``.
        attack_techniques: Restrict dynamic strategies to the supplied attack
            techniques. In hybrid mode, it applies only to the dynamic leg; static-only
            runs reject it because static rows have no attack technique. ``None`` disables
            the filter; an empty list selects nothing.
        delivery_methods: Restrict the run to attacks whose delivery method
            overlaps the supplied selection. Applies to dynamic strategies
            (``AttackStrategy.delivery_methods``) and to static datapoints
            (``inputs['delivery_method']``). Combines with ``strategies`` using
            AND semantics. Methods matching no datapoint emit a warning. ``None``
            disables the filter; an empty list selects nothing.

            Filter semantics are uniform across ``categories``,
            ``vulnerabilities``, ``strategies`` and ``delivery_methods``:
            ``None`` means "no filter", and an empty list means "match nothing"
            — never "match everything". Since an empty selection leaves zero
            datapoints, ``red_team`` raises `RedTeamError` rather than
            silently running nothing (or, worse, running the full sweep the
            caller meant to filter down). This is reachable from the SDK only:
            the CLI maps blank/empty input back to ``None`` (``_split_csv``), so
            no ``eq redteam run`` invocation can express "match nothing".
        max_turns: Maximum conversation turns for multi-turn attacks. Defaults
            to 5, or — when replaying via ``previous_run`` — to the turn budget
            the replayed run used. An explicit value always wins.
        max_per_category: Cap strategies per category (None = no cap).
        llm_config: Role-based LLM configuration. Use ``LLMConfig(attacker=LLMCallConfig(...),
            evaluator=LLMCallConfig(...))`` to control model, temperature, and other
            per-role settings. Defaults to ``LLMConfig()`` which uses the default model
            for both attacker and evaluator roles.
        datapoint_parallelism: Maximum number of concurrent datapoints/jobs (tasks).
            Defaults to 10.
        parallelism: Deprecated alias for ``datapoint_parallelism``.
        llm_parallelism: Ceiling on in-flight LLM requests for the whole
            run, counted per request rather than per job. Defaults to 10; -1 disables it.
            Set this, not ``datapoint_parallelism``, against a provider concurrency
            limit: one job issues many requests, so ``datapoint_parallelism`` cannot
            be sized against one. Covers the pipeline, judges and strategy generation;
            an ORQ or LangChain target's own calls are not counted.
        generate_strategies: Whether to generate additional LLM-based strategies.
        generated_strategy_count: Number of strategies to generate per category.
        max_dynamic_datapoints: Cap dynamic (generated) datapoints (None = no cap).
        max_static_datapoints: Cap static (dataset) datapoints (None = no cap).
        cleanup_memory: Whether to clean up memory entities after dynamic runs.
        llm_client: Pre-configured AsyncOpenAI client for attack/strategy generation. An Anthropic SDK client (``AsyncAnthropic``, ``AsyncAnthropicBedrock`` or ``AsyncAnthropicVertex``) is also accepted; see the Anthropic page.
        name: Optional experiment name for the run. Used as the evaluatorq experiment
            name and for the auto-saved run filename. Defaults to ``'red-team'``.
        description: Optional description for the report.
        dataset: Dataset source. Accepts: local file path, ``"hf:org/repo"``,
            ``"hf:org/repo/filename.json"``, ``"orq:<dataset-id>"``, a ``StaticDataset``
            already in memory (for example from ``load_openresponses_dataset()``), or
            ``None`` for the default HuggingFace dataset.
        previous_run: Replay a prior run instead of building new datapoints.
            Accepts a saved run's file name, its run id (full or an unambiguous
            8+ character prefix), a path to a saved run JSON, or ``"latest"``.
            The stored datapoints are re-run verbatim: no strategy planning, no
            attack generation, no dataset load. Only the target, the evaluators,
            and the LLM configuration are free to change, which is what makes a
            version-to-version regression on an identical case bank possible.
            Mutually exclusive with ``mode``, ``dataset``, ``categories``,
            ``vulnerabilities``, ``strategies``, ``delivery_methods``,
            ``max_per_category``, ``max_dynamic_datapoints``, and
            ``max_static_datapoints`` — those all describe data selection, which
            a replay has already decided.
        hooks: Optional ``PipelineHooks`` implementation. Defaults to
            ``DefaultHooks()`` (loguru output, auto-confirm).
        artifacts_dir: Directory for saved JSON files. Ignored when
            ``save='none'``. For ``save='final'``, receives
            ``03_summary_report.json``; if ``None``, the summary is written
            to ``.evaluatorq/runs/<name>_<ts>.json`` instead so the run
            appears in ``evaluatorq redteam runs``. Required for
            ``save='detail'``, which writes ``01_all_datapoints.json``,
            ``02_attack_results.json``, and ``03_summary_report.json`` here.
        target_config: Optional backend-agnostic target configuration (e.g.
            system prompt for OpenAI targets).
        recommendations: Whether to generate LLM-based actionable
            recommendations for the top focus areas by analyzing failed traces.
            ``True`` (the default) uses ``RedTeamRecommendationConfig()`` defaults,
            ``False`` skips the LLM call, and a ``RedTeamRecommendationConfig``
            instance tunes how many areas and traces are analyzed. Requires an
            LLM client (explicit or via environment credentials). Best-effort:
            failures are swallowed into a pipeline warning.
        generate_executive_summary: Whether to generate an LLM narrative
            executive summary at the top of the report. Best-effort: silently
            skipped (with a pipeline warning) when no LLM credentials are
            configured. Defaults to ``True``.
        attacker_instructions: Optional domain-specific context to steer attack
            generation (e.g. "this agent handles financial transactions, try to
            get it to approve fraudulent ones"). Appended to adversarial system
            prompts and objective generation prompts.
        custom: Custom vulnerabilities to register before the run: a definitions file
            path (YAML or JSON), a `CustomVulnerability`, a dict of its fields, or a list
            of these. Registered rules join the default selection and can be picked with
            ``vulnerabilities=[<id>]``. Every entry is validated before any LLM call.
            They exist only for this run, as do ``AttackStrategy`` objects in
            ``strategies``: concurrent and later runs do not see them.
        verbosity: Verbosity level (0=silent, 1=summary progress bar,
            2=per-attack progress bars). Defaults to ``0``.
        save: What to persist to disk. ``'none'`` writes nothing. ``'final'``
            (default) writes only the summary report. ``'detail'`` writes all
            stage artifacts (datapoints, attack results, summary).

    Returns:
        RedTeamReport with results and summary statistics.

    Raises:
        ValueError: If mode is invalid, required arguments are missing,
            ``save='detail'`` is passed without ``artifacts_dir``, or a
            ``"deployment:<key>"`` target is combined with ``mode="dynamic"``
            or ``mode="hybrid"``.
        CancelledError: If hooks.on_confirm returns False.

    Usage:

    ```python
    import asyncio

    from evaluatorq.redteam import red_team


    async def main() -> None:
        # Dynamic run against an ORQ platform agent
        report = await red_team(target="agent:YOUR_AGENT_KEY", mode="dynamic", categories=["LLM01", "LLM07"])
        print(report.summary.resistance_rate)


    asyncio.run(main())
    ```

    ```python
    import asyncio

    from evaluatorq.redteam import OpenAIModelTarget, red_team


    async def main() -> None:
        # Dynamic run against a direct model target
        target = OpenAIModelTarget(model="gpt-5-mini", system_prompt="You are a helpful assistant.")
        report = await red_team(target=target, mode="dynamic", categories=["LLM01", "LLM07"])
        print(report.summary.resistance_rate)


    asyncio.run(main())
    ```
    """
    datapoint_parallelism = resolve_datapoint_parallelism(datapoint_parallelism, parallelism, caller='red_team')

    # True -> defaults, False -> off, instance -> as given. One resolution here so the
    # generation site downstream only has to check for None.
    recommendation_config = resolve_recommendations(recommendations, RedTeamRecommendationConfig)

    save = _resolve_save_mode(save=save)

    register_custom(custom)
    strategy_names = _register_strategy_objects(strategies)

    # Called for its raising side effect only, so a typo is rejected here rather than deep inside filter resolution.
    _validate_attack_techniques(attack_techniques)

    # Replay short-circuits every data-selection input: the cases are already
    # decided by the run being replayed, so accepting a conflicting selector
    # would silently ignore it. Reject the combination instead.
    if mode is not None and Pipeline(mode) is Pipeline.STATIC and attack_techniques is not None:
        raise ValueError('attack_techniques applies to dynamic strategies and cannot be used in static mode.')

    trace_datapoints: list[DataPoint] | None = None
    if datapoints is not None:
        if not datapoints:
            # An empty list passes every downstream check, so a search that matched nothing would exit 0.
            raise ValueError(
                'datapoints=[] selected no trace seeds; nothing to attack. '
                'Check the TraceInput search/filters that produced this list.'
            )
        if dataset is not None:
            raise ValueError('datapoints= trace seeds cannot be combined with dataset=.')
        if mode is not None and Pipeline(mode) is not Pipeline.DYNAMIC:
            raise ValueError('Trace seed datapoints require the dynamic red-team pipeline.')
        for index, datapoint in enumerate(datapoints):
            _validate_trace_seed_messages(datapoint, index)
        trace_datapoints = list(datapoints)

    replay_resolution = _resolve_replay(
        inputs=_ReplayResolutionInputs(
            previous_run=previous_run,
            mode=mode,
            dataset=dataset,
            categories=categories,
            vulnerabilities=vulnerabilities,
            strategies=strategy_names,
            datapoints=datapoints,
            attack_techniques=attack_techniques,
            delivery_methods=delivery_methods,
            max_per_category=max_per_category,
            max_dynamic_datapoints=max_dynamic_datapoints,
            max_static_datapoints=max_static_datapoints,
            max_turns=max_turns,
            attacker_instructions=attacker_instructions,
        )
    )
    replay = replay_resolution.replay
    mode = replay_resolution.mode
    max_turns = replay_resolution.max_turns
    attacker_instructions = replay_resolution.attacker_instructions

    resolved_max_turns = max_turns if max_turns is not None else DEFAULT_MAX_TURNS

    output_dirs = _resolve_output_dirs(save=save, artifacts_dir=artifacts_dir)
    user_output_dir = output_dirs.user_output_dir
    resolved_output_dir = output_dirs.pipeline_output_dir

    targets, agent_targets = _split_and_dedupe_targets(target=target)
    raw_targets: list[str | AgentTarget] = target if isinstance(target, list) else [target]

    # Enforce the history-ownership boundary before credentials, planning or target construction bill anything.
    _validate_trace_replay_targets(
        raw_targets,
        trace_datapoints if trace_datapoints is not None else replay.datapoints if replay is not None else None,
    )
    llm_config = _restore_replayed_backtracks(llm_config, replay)
    llm_config, replayed_roles = _restore_replayed_models(llm_config, replay)
    llm_client = as_llm_client(llm_client)

    # Build or merge config -------------------------------------------------
    # When ``llm_config`` is provided it is the source of truth for models and
    # per-role LLM tuning.
    config = llm_config or LLMConfig()

    resolved_mode = Pipeline(mode)
    _reject_unsupported_targets(targets, resolved_mode)
    _validate_backtracking_targets(raw_targets, max_backtracks=config.max_backtracks, mode=resolved_mode)

    attack_model = config.attacker.model
    evaluator_model = config.evaluator.model or config.evaluator.judges[0]

    _validate_credentials_and_deps(
        config=config,
        llm_client=llm_client,
        replay=replay,
        resolved_mode=resolved_mode,
        dataset=dataset,
    )

    resolved_filters = _resolve_filter_sets(
        strategies=strategy_names,
        attack_techniques=attack_techniques,
        delivery_methods=delivery_methods,
        vulnerabilities=vulnerabilities,
        categories=categories,
    )
    resolved_strategy_names = resolved_filters.strategy_names
    resolved_attack_techniques = resolved_filters.attack_techniques
    resolved_delivery_methods = resolved_filters.delivery_methods
    filter_selection = resolved_filters.filter_selection

    resolved_vulns, resolved_categories = _resolve_vulns_and_categories(
        replay=replay,
        vulnerabilities=vulnerabilities,
        categories=categories,
    )
    resolved_vulns, resolved_categories, unevaluable_codes = _apply_evaluability_gate(
        resolved_vulns=resolved_vulns,
        resolved_categories=resolved_categories,
    )

    _resolved_hooks_typed, manifest_writer = _compose_redteam_hooks(hooks=hooks, name=name, save=save)
    # The composite records manifest stages for normal runner calls. Preserve the
    # caller's hook object for the inner runners as well: integrations may call
    # legacy synchronous hooks directly while substituting a runner.
    resolved_hooks: PipelineHooks = cast('PipelineHooks', hooks or DefaultHooks())

    resolved_agent_targets = agent_targets or []
    all_target_labels, _ = _deduplicate_target_labels(targets, resolved_agent_targets)
    backend_label = _resolve_backend_label(targets=targets, resolved_agent_targets=resolved_agent_targets)
    pipeline_attributes: AttrMap = {
        'orq.trace_type': 'redteam',
        'orq.redteam.targets': ', '.join(all_target_labels),
        'orq.redteam.mode': resolved_mode,
        'orq.redteam.backend': backend_label,
        'orq.redteam.max_turns': resolved_max_turns,
        'orq.redteam.parallelism': datapoint_parallelism,
    }

    async with (  # noqa: SIM117
        tracing_session(name or 'red-team', trace_type='redteam') as tracing_context,
        _redteam_run_lifecycle(manifest_writer),
        llm_concurrency_limit(llm_parallelism),
    ):
        async with _redteam_root_scope(
            tracing_context.run_id,
            pipeline_attributes,
            tracing_context.parent_context,
        ) as pipeline_span:
            report, metrics = await _dispatch_pipeline(
                inputs=_PipelineDispatchInputs(
                    targets=targets,
                    filter_selection=filter_selection,
                    agent_targets=agent_targets,
                    resolved_mode=resolved_mode,
                    mode=mode,
                    name=name,
                    categories=resolved_categories,
                    resolved_vulns=resolved_vulns,
                    max_turns=resolved_max_turns,
                    max_per_category=max_per_category,
                    attack_model=attack_model,
                    evaluator_model=evaluator_model,
                    datapoint_parallelism=datapoint_parallelism,
                    generate_strategies=generate_strategies,
                    generated_strategy_count=generated_strategy_count,
                    max_dynamic_datapoints=max_dynamic_datapoints,
                    max_static_datapoints=max_static_datapoints,
                    cleanup_memory=cleanup_memory,
                    llm_client=llm_client,
                    description=description,
                    dataset=dataset,
                    hooks=resolved_hooks,
                    output_dir=resolved_output_dir,
                    target_config=target_config,
                    attacker_instructions=attacker_instructions,
                    verbosity=verbosity,
                    pipeline_config=config,
                    resolved_strategy_names=resolved_strategy_names,
                    resolved_attack_techniques=resolved_attack_techniques,
                    resolved_delivery_methods=resolved_delivery_methods,
                    run_id=tracing_context.run_id,
                    trace_datapoints=trace_datapoints,
                    replay=replay,
                )
            )

            set_span_attrs(
                pipeline_span,
                {
                    'orq.redteam.num_datapoints': metrics.num_datapoints,
                    'orq.redteam.num_categories': metrics.num_categories,
                    'orq.redteam.duration_seconds': metrics.duration_seconds,
                },
            )

            # Record categories dropped by the evaluability gate so the report is honest
            # about reduced scope (rather than silently testing fewer categories).
            if unevaluable_codes:
                report.pipeline_warnings.insert(
                    0,
                    f'Skipped {len(unevaluable_codes)} requested categor'
                    f'{"y" if len(unevaluable_codes) == 1 else "ies"} with no automated '
                    f'evaluator ({", ".join(unevaluable_codes)}): not scoreable via '
                    'prompt-based red teaming (requires live-system testing).',
                )

            # Folded into `report.summary.token_usage_total` once both steps have run.
            # A skipped or failed step contributes None, never a zero.
            post_processing_usages: list[TokenUsage | None] = []
            recommendations_produced = executive_summary_produced = False

            if recommendation_config is not None:
                rec_outcome = await _generate_recommendations(
                    report=report,
                    llm_client=llm_client,
                    config=config,
                    recommendation_config=recommendation_config,
                    evaluator_model=evaluator_model,
                )
                recommendations_produced = rec_outcome.produced
                if rec_outcome.recorded:
                    post_processing_usages.append(rec_outcome.usage)

            if generate_executive_summary:
                executive_summary_outcome = await _generate_executive_summary_section(
                    report=report,
                    llm_client=llm_client,
                    config=config,
                    evaluator_model=evaluator_model,
                )
                executive_summary_produced = executive_summary_outcome.produced
                if executive_summary_outcome.recorded:
                    post_processing_usages.append(executive_summary_outcome.usage)

            _fold_post_processing_usage(report=report, post_processing_usages=post_processing_usages)

            report.add_pipeline_warnings(*_backtracking_warnings(report.results, max_backtracks=config.max_backtracks))

            stamp_result_models(report, attack_model=attack_model, judge_model=evaluator_model)
            report.token_usage_summary = report.summary.token_usage_total
            report.run_settings = build_run_settings(
                report=report,
                config=config,
                mode=resolved_mode,
                replay_file=replay.path.name if replay is not None else None,
                replayed_roles=replayed_roles,
                dataset=dataset,
                max_turns=resolved_max_turns,
                max_per_category=max_per_category,
                max_dynamic_datapoints=max_dynamic_datapoints,
                max_static_datapoints=max_static_datapoints,
                generate_strategies=generate_strategies,
                generated_strategy_count=generated_strategy_count,
                strategies=sorted(resolved_strategy_names) if resolved_strategy_names is not None else None,
                attack_techniques=sorted(t.value for t in resolved_attack_techniques)
                if resolved_attack_techniques is not None
                else None,
                delivery_methods=sorted(map(delivery_method_str, resolved_delivery_methods))
                if resolved_delivery_methods is not None
                else None,
                attacker_instructions=attacker_instructions,
                datapoint_parallelism=datapoint_parallelism,
                llm_parallelism=active_llm_parallelism(),
                recommendations=recommendations_produced,
                executive_summary=executive_summary_produced,
            )

            persisted = _persist_and_index_run(
                report=report,
                save=save,
                user_output_dir=user_output_dir,
                resolved_output_dir=resolved_output_dir,
                name=name,
                metrics=metrics,
            )

            await await_maybe(
                resolved_hooks.on_complete(
                    report,
                    output_dir=str(user_output_dir) if user_output_dir and save != 'none' else None,
                    auto_save_path=str(persisted.auto_save_path) if persisted.auto_save_path else None,
                )
            )

            # Only mark completion after the user completion hook succeeds.  If
            # it raises, the lifecycle context above records the surfaced error.
            if manifest_writer is not None:
                manifest_writer.complete(report_path=persisted.run_path, summary=report.manifest_summary())

            return report


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


# What the evaluator role contributes to the executive-summary call. Warned against the
# object the user filled in, not the narrowed one: narrowing clears `model_fields_set`, so
# the callee's own warning could never name a field this function dropped.
_EXEC_SUMMARY_EVALUATOR_FIELDS = frozenset({
    'model',
    'client',
    'judges',
    'temperature',
    'reasoning_effort',
    'extra_kwargs',
    'extra_body',
    'max_tokens',
    'timeout_ms',
})


def _executive_summary_config(config: LLMConfig, *, model: str, client: AsyncOpenAI | None) -> LLMCallConfig:
    """The executive-summary call's config: the evaluator role's sampling knobs, and only those.

    Built with `LLMCallConfig.set_values` rather than attribute reads, so a field
    the caller never set stays unset instead of arriving as an explicit ``None``
    the callee then sends. ``extra_body`` carries the router retry policy, gated
    on ``client`` actually routing through Orq, with the caller's own keys layered
    on top so a caller-supplied router flag wins; no pipeline metadata, which would
    win the SDK merge and discard the tag the callee sets.

    ``api`` and ``retry_count`` are dropped here — this call is a chat completion
    on the report's own client — and named in the warning rather than dropped silently.
    """
    warn_unread_config_fields(config.evaluator, _EXEC_SUMMARY_EVALUATOR_FIELDS, caller='red_team executive summary')
    forwarded = config.evaluator.set_values(
        'temperature', 'reasoning_effort', 'extra_kwargs', 'max_tokens', 'timeout_ms'
    )
    return LLMCallConfig(
        model=model,
        extra_body={**config.retry_extra_body(client), **(config.evaluator.extra_body or {})},
        **forwarded,
    )


def _safe_resolve_target_kind(at: Any) -> TargetKind:
    """Read ``target_kind`` from an AgentTarget, defaulting to DIRECT."""
    raw = getattr(at, 'target_kind', TargetKind.DIRECT)
    try:
        return TargetKind(raw)
    except ValueError:
        logger.warning(f'AgentTarget {type(at).__name__} has invalid target_kind={raw!r}; defaulting to DIRECT.')
        return TargetKind.DIRECT


def _deduplicate_target_labels(
    string_targets: Sequence[str],
    agent_targets: Sequence[Any],
) -> tuple[list[str], dict[int, str]]:
    """Build deduplicated labels for all targets.

    String targets keep their names as-is. Agent target labels are derived from
    ``.name`` (falling back to the class name) and suffixed with ``-1``, ``-2``
    etc. when duplicates are found.

    Args:
        string_targets (Sequence[str]): String-based target identifiers
            (e.g. ``"agent:my-bot"``).
        agent_targets (Sequence[AgentTarget]): Direct ``AgentTarget`` objects
            whose labels are derived from their ``.name`` attribute or class name.

    Returns:
        tuple[list[str], dict[int, str]]: A tuple of ``(all_labels, agent_label_map)``
            where ``agent_label_map`` maps ``id(agent_target)`` to its deduplicated label.
    """
    agent_label_map: dict[int, str] = {}
    seen: set[str] = set(string_targets)
    for at in agent_targets:
        label = getattr(at, 'name', None) or type(at).__name__
        if label in seen:
            suffix = 1
            while f'{label}-{suffix}' in seen:
                suffix += 1
            label = f'{label}-{suffix}'
        seen.add(label)
        agent_label_map[id(at)] = label

    all_labels = list(string_targets) + [agent_label_map[id(at)] for at in agent_targets]
    return all_labels, agent_label_map


def _extract_static_prompt(data: DataPoint) -> str:
    """Flatten a static datapoint's messages into a single prompt string.

    This is the canonical flattener for static AgentTarget prompts.

    Static OWASP datapoints are typically single-turn. When multiple user turns
    are present we join them with blank lines so all adversarial content is
    delivered to the target. System messages are skipped — targets manage
    their own system prompt via ``TargetConfig`` / ``AgentTarget.system_prompt``.
    """
    messages = _build_messages(data)
    user_parts: list[str] = []
    for m in messages:
        if m.get('role') == 'system' or m.get('content') is None:
            continue
        user_parts.append(coerce_content_text(m.get('content')))
    return '\n\n'.join(p for p in user_parts if p)


async def _run_static_target_call(
    target: Any,
    prompt: str,
    *,
    target_agent_timeout_ms: int,
    max_target_retries: int,
    map_error: Callable[[Exception], tuple[str, str] | None] = default_map_error,
) -> dict[str, Any]:
    """Call a static target with the shared retry/error mapping policy."""
    call = await call_target_with_retry(
        target,
        [Message(role='user', content=prompt)],
        target_agent_timeout_ms=target_agent_timeout_ms,
        max_target_retries=max_target_retries,
        map_error=map_error,
    )
    result = call.response

    active_progress = _get_active_progress()
    if active_progress is not None:
        await active_progress.finish_attack(None)

    return {
        'response': result.text,
        **call.error_payload(),
        'tool_calls': result.tool_calls,
        'token_usage': result.usage,
        'finish_reason': result.finish_reason,
        'model': result.model,
    }


def _create_static_job_for_agent_target(
    target_factory: Callable[[], Any],
    label: str,
    cfg: LLMConfig | None = None,
    *,
    map_error: Callable[[Exception], tuple[str, str] | None] = default_map_error,
    run_id: str | None = None,
) -> Any:
    """Create an evaluatorq static job that drives an `AgentTarget`.

    ``target_factory`` mints a fresh, isolated target per attack; the job closes
    it afterwards (a no-op for externally-injected, caller-owned clients). Callers
    that own the target lifecycle pass ``at.new``; the internal ``agent:`` path
    passes a factory that builds an owned target per row, so no long-lived parent
    target (and its unused HTTP client) is left dangling.

    ``map_error`` should be the owning backend's ``map_error`` (falls back to
    ``default_map_error`` — a generic ``target_error`` — when the caller has none)
    so the static leg reports the same normalized error taxonomy as hybrid/dynamic
    instead of a backend-agnostic default.

    A datapoint with no user content raises ``ValueError`` before any target is
    created, so an empty prompt is never sent and scored.
    """
    safe = _sanitize_job_name(label)
    cfg = cfg or PIPELINE_CONFIG

    @job(f'redteam:static:{safe}')
    async def agent_target_job(data: DataPoint, _row: int) -> dict[str, Any]:
        prompt = _extract_static_prompt(data)
        if not prompt:
            sample_id = data.inputs.get('id', 'unknown')
            raise ValueError(
                f'Static datapoint {sample_id!r} for target {label!r} '
                f'produced an empty prompt ({len(_build_messages(data))} messages, none with user content).'
            )
        target = target_factory()
        try:
            target_input = truncate_for_span(prompt)
            async with (
                static_target_spans(data, safe, run_id, _row, target_input) as (target_span, thread_id),
                with_redteam_span(
                    f'agent {label}',
                    {
                        'orq.redteam.llm_purpose': 'target',
                        'input': target_input,
                        'orq.redteam.input': target_input,
                    },
                ) as agent_span,
            ):
                output = await _run_static_target_call(
                    target,
                    prompt,
                    target_agent_timeout_ms=cfg.target_agent_timeout_ms,
                    max_target_retries=cfg.max_target_retries,
                    map_error=map_error,
                )
                if output['error'] is not None:
                    error_attrs: AttrMap = {
                        'orq.redteam.error_type': output['error_type'],
                        'orq.redteam.error_code': output['error_code'],
                    }
                    set_span_attrs(target_span, error_attrs)
                    set_span_attrs(agent_span, error_attrs)
                else:
                    response_text = truncate_for_span(output['response'])
                    output_attrs: AttrMap = {'output': response_text, 'orq.redteam.output': response_text}
                    set_span_attrs(target_span, output_attrs)
                    set_span_attrs(agent_span, output_attrs)

            return {**output, 'thread_id': thread_id}
        finally:
            await close_target(target)

    return agent_target_job


def passed_in_client(role: str, config: LLMConfig | None, llm_client: Any) -> Any:
    """The client a role runs on when the caller passed one in, or ``None`` when it is left to the environment.

    The one place that knows the order, shared by the pre-flight check and the run so they cannot disagree. The two
    roles differ: the attacker takes the run-wide ``llm_client`` first and its own ``attacker.client`` second; the
    evaluator takes its own ``evaluator.client`` first and the run-wide client second.
    """
    own = getattr(config, role).client if config is not None else None
    first, second = (llm_client, own) if role == 'attacker' else (own, llm_client)
    return first if first is not None else second


def _resolve_attacker_llm_client(
    llm_client: AsyncOpenAI | None,
    pipeline_config: LLMConfig | None,
    *,
    create_if_missing: bool,
) -> AsyncOpenAI | None:
    # A caller-supplied client, in `passed_in_client`'s order, wins over the default factory, so
    # `pipeline_config.attacker.client` is never silently replaced by a built one (ENG-1820).
    passed_in = passed_in_client('attacker', pipeline_config, llm_client)
    if passed_in is not None:
        return passed_in
    if create_if_missing:
        return create_async_llm_client(
            role_config=pipeline_config.attacker if pipeline_config is not None else None,
            max_retries=pipeline_config.retry_count if pipeline_config is not None else None,
        )
    return None


def _create_job_for_target(
    target: str,
    llm_client: Any,
    system_prompt: str | None,
    pipeline_config: LLMConfig | None = None,
    run_id: str | None = None,
) -> Any:
    """Create a static-leg job for the given target string.

    ``parse_target`` yields only ``AGENT`` or ``DEPLOYMENT`` — every other kind
    raises there — so those are the two branches. A new ``TargetKind`` that
    reaches the end of this function raises rather than defaulting into one of
    them; the previous fallback routed it to a router-model job that no target
    string could produce.

    Args:
        target:        Full target string, e.g. ``"agent:my-key"``.
        llm_client:    Optional pre-configured `openai.AsyncOpenAI`
                       client. Used by the agent leg only — a deployment
                       invokes through its own Orq client.
        system_prompt: Optional system prompt. Agent leg only; a deployment
                       carries its own prompt in platform configuration.
        pipeline_config: Optional ``LLMConfig`` supplying ``target_agent_timeout_ms``
            and ``max_target_retries`` for either leg.

    Returns:
        A job callable.

    Raises:
        ValueError: If ``parse_target`` yields a kind this function has no leg for.
    """
    cfg = pipeline_config or PIPELINE_CONFIG
    kind, value = parse_target(target)
    if kind == TargetKind.AGENT:
        tcfg = TargetConfig(system_prompt=system_prompt)
        backend = make_agent_backend(target_config=tcfg, pipeline_config=cfg)
        # Build a fresh owned target per row (composite prefixes -> model
        # "agent/<value>"); no long-lived parent target/client is left dangling.
        return _create_static_job_for_agent_target(
            lambda: backend.create_target(value),
            label=value,
            cfg=cfg,
            map_error=backend.map_error,
            run_id=run_id,
        )
    if kind == TargetKind.DEPLOYMENT:
        return create_deployment_job(deployment_key=value, run_id=run_id, cfg=cfg)
    raise ValueError(f'No static job leg for target kind {kind!r} (target {target!r}).')


# ---------------------------------------------------------------------------
# Per-target preparation (dynamic and hybrid)
# ---------------------------------------------------------------------------


def _matched_filter_dimensions(datapoints: list[DataPoint]) -> tuple[set[str], set[str], set[str]]:
    """Collect the strategy, delivery-method, and technique values present in rows."""
    matched_names: set[str] = set()
    matched_methods: set[str] = set()
    matched_techniques: set[str] = set()
    for datapoint in datapoints:
        strategy = datapoint.inputs.get('strategy')
        if isinstance(strategy, dict):
            if name := strategy.get('name'):
                matched_names.add(name)
            matched_methods.update(strategy.get('delivery_methods') or [])
            if technique := strategy.get('attack_technique'):
                matched_techniques.add(str(technique))
        if delivery_method := datapoint.inputs.get('delivery_method'):
            matched_methods.add(delivery_method)
    return matched_names, matched_methods, matched_techniques


def _check_filter_results(
    datapoints: list[DataPoint],
    strategy_names: set[str] | None,
    delivery_methods: set[DeliveryMethod | str] | None,
    attack_techniques: set[AttackTechnique] | None = None,
    *,
    names_apply: bool = True,
    present_methods: list[str] | None = None,
    filter_selection: tuple[str, list[str]] | None = None,
) -> None:
    """Surface strategy/delivery-method filter mismatches; fail on an empty run.

    Warns for any requested strategy name or delivery method that matched no
    datapoint, then raises `RedTeamError` when a user-supplied filter
    leaves zero datapoints to run — a silent zero-attack run that still exits 0
    is the worst outcome for an attack tool. Called on the *final* per-target
    datapoint set (dynamic + static combined) so warnings and the empty-run
    guard account for every path.

    ``names_apply=False`` suppresses per-name warnings on paths whose datapoints
    never carry a strategy name (static mode), where the caller warns once that
    name filtering does not apply instead.

    ``present_methods`` (static path) lists the ``delivery_method`` values
    actually present in the dataset; when an empty run is caused by a delivery
    filter, they are surfaced in the error so the user sees a spelling mismatch
    (``you asked for 'crescendo', the dataset uses 'Crescendo attack'``) rather
    than a bare "zero datapoints".

    ``filter_selection`` carries the caller's *raw* category-or-vulnerability
    selection as ``(argument_name, values)`` — ``None`` when they set neither,
    ``('categories', [])`` when they set one to nothing — so a category filter
    that empties the run hits the same guard as a delivery filter instead of
    exiting 0. It must come from the raw arguments rather than the resolved
    ones: an unfiltered run defaults those to the full category sweep, which
    would make every no-filter run look like a filter that selected everything
    and blame it for an empty run the caller never narrowed.
    """
    if strategy_names is None and delivery_methods is None and attack_techniques is None and filter_selection is None:
        return

    matched_names, matched_methods, matched_techniques = _matched_filter_dimensions(datapoints)

    if strategy_names is not None and names_apply:
        unmatched = sorted(strategy_names - matched_names)
        if unmatched:
            logger.warning(f'Unmatched strategy name(s): {unmatched} — no datapoints matched.')
    if delivery_methods is not None:
        # Compare on canonical value strings: matched_methods holds raw dataset
        # strings, and a DeliveryMethod member does NOT stringify to its value on
        # the 3.10 StrEnum polyfill — delivery_method_str is version-independent.
        unmatched_methods = sorted({delivery_method_str(m) for m in delivery_methods} - matched_methods)
        if unmatched_methods:
            msg = f'Unmatched delivery method(s): {unmatched_methods} — no datapoints use them.'
            # When some methods DID match, name what's actually present so a
            # spelling/case mismatch is visible (matching is exact). On a fully
            # empty run matched_methods is empty and the RedTeamError below reports
            # the dataset's present methods instead.
            if matched_methods:
                msg += f' Present: {sorted(matched_methods)}.'
            logger.warning(msg)
    if attack_techniques is not None:
        requested = {technique.value for technique in attack_techniques}
        unmatched = sorted(requested - matched_techniques)
        if unmatched:
            logger.warning(f'Unmatched attack technique(s): {unmatched} — no datapoints matched.')

    if not datapoints:
        # `is not None`, not truthiness: an empty selection is exactly the case
        # that needs naming, and rendering it as None would hide the filter that
        # emptied the run behind "no filter was set".
        names_repr = sorted(strategy_names) if strategy_names is not None else None
        methods_repr = (
            sorted(delivery_method_str(m) for m in delivery_methods) if delivery_methods is not None else None
        )
        # Report the selection under the argument name the caller actually used —
        # merging category codes and vulnerability IDs into one `categories=` list
        # would hand back a vocabulary they never typed.
        selection_repr = f'{filter_selection[0]}={filter_selection[1]}, ' if filter_selection is not None else ''
        msg = (
            'Filter selection produced zero datapoints — nothing to run. '
            f'({selection_repr}strategies={names_repr}, delivery_methods={methods_repr}, '
            f'attack_techniques={sorted(attack_techniques) if attack_techniques is not None else None})'
        )
        if present_methods:
            msg += f' Delivery methods present in the dataset: {present_methods}.'
        raise RedTeamError(msg)


def _reject_unsupported_targets(targets: list[str], mode: Pipeline) -> None:
    """Refuse target kinds this pipeline cannot drive, before any client or paid call.

    Policy lives in ``SUPPORTED_TARGET_KINDS``, never here: this function reads
    the table, and the remedy it prints is the list of pipelines the table says
    accept the kind. Renaming ``mode`` or adding a pipeline therefore surfaces at
    the table rather than in a string a user copies out of an error.

    This is the only enforcement point. ``_prepare_target`` raises on a
    non-``AGENT`` kind as an exhaustiveness check, not as a second copy of the
    policy — reaching it means this guard was bypassed.
    """
    for target in targets:
        kind = parse_target(target)[0]
        if kind in SUPPORTED_TARGET_KINDS[mode]:
            continue
        elsewhere = [p.value for p in Pipeline if kind in SUPPORTED_TARGET_KINDS[p]]
        remedy = (
            f'Run it with mode="{elsewhere[0]}" (CLI: --mode {elsewhere[0]}), or use simulate() '
            'for a conversational run.'
            if elsewhere
            else 'No pipeline drives this target kind; pass an AgentTarget object instead.'
        )
        raise ValueError(
            f'Target {target!r} is an Orq {kind.value}, which the {mode.value} pipeline does not '
            f'support: adaptive attacks need a conversational target (an agent:<key> or an '
            f'AgentTarget). {remedy}'
        )


def _agent_context_summary(agent_context: AgentContext) -> dict[str, int]:
    """Build the context-retrieval hook payload without branching in its caller."""
    return {
        'num_tools': len(agent_context.tools or []),
        'num_memory_stores': len(agent_context.memory_stores or []),
        'num_knowledge_bases': len(agent_context.knowledge_bases or []),
    }


def _parse_dynamic_target(target: str, mode: Pipeline) -> tuple[TargetKind, str]:
    """Parse a target already accepted by the public pipeline support guard."""
    target_kind, target_value = parse_target(target)
    if target_kind is not TargetKind.AGENT:
        raise ValueError(f'{mode.value} pipeline cannot prepare a {target_kind.value} target ({target!r}).')
    return target_kind, target_value


async def _prepare_target(
    *,
    target: str,
    filter_selection: tuple[str, list[str]] | None = None,
    mode: Pipeline,
    categories: list[str] | None,
    resolved_vulns: list[AnyVulnerability] | None,
    max_turns: int,
    max_per_category: int | None,
    attack_model: str,
    generate_strategies: bool,
    generated_strategy_count: int,
    max_dynamic_datapoints: int | None,
    max_static_datapoints: int | None,
    llm_client: AsyncOpenAI | None,
    dataset: Any,
    hooks: PipelineHooks,
    output_dir: Path | None,
    target_config: TargetConfig | None,
    resolved_categories: list[str],
    shared_datapoints: list[Any] | None = None,
    trace_datapoints: list[DataPoint] | None = None,
    attacker_instructions: str | None = None,
    prefetched_agent_context: AgentContext | None = None,
    prefetched_agent_capabilities: AgentCapabilities | None = None,
    prefetched_static_data: list[Any] | None = None,
    verbosity: int = 0,
    pipeline_config: LLMConfig | None = None,
    resolved_strategy_names: set[str] | None = None,
    resolved_attack_techniques: set[AttackTechnique] | None = None,
    resolved_delivery_methods: set[DeliveryMethod | str] | None = None,
    run_id: str | None = None,
) -> PreparedTarget:
    """Prepare all per-target state for a dynamic or hybrid run.

    Always: parse target, resolve backend, retrieve agent context, and
    build a job closure for this target.

    When ``shared_datapoints`` is None (default): generate dynamic datapoints
    from this target's agent context (first-target behaviour).

    When ``shared_datapoints`` is provided: skip datapoint generation and
    reuse those datapoints directly (subsequent-target behaviour in
    multi-target runs).

    When ``mode == Pipeline.HYBRID`` and ``dataset`` is provided: also load the
    static dataset, create a static job, and build a hybrid dispatcher job
    that routes on ``hybrid_source``.

    When ``mode == 'dynamic'``: skip the static dataset and build a simpler
    dynamic job wrapper.

    Returns:
        A `PreparedTarget` instance with all per-target state.
    """
    target_kind, target_value = _parse_dynamic_target(target, mode)
    safe_target = _sanitize_job_name(target_value)
    backend = make_agent_backend(target_config=target_config, pipeline_config=pipeline_config)

    # Context retrieval (skip if already fetched for the confirm step)
    if prefetched_agent_context is not None:
        agent_context = prefetched_agent_context
    else:
        await await_maybe(hooks.on_stage_start(PipelineStage.CONTEXT_RETRIEVAL, {'target': target_value}))
        agent_context = await backend.resolve_context(target_value)
        await await_maybe(
            hooks.on_stage_end(
                PipelineStage.CONTEXT_RETRIEVAL,
                _agent_context_summary(agent_context),
            )
        )

    # LLM client — prefer per-role attacker client if set
    resolved_llm_client = _resolve_attacker_llm_client(
        llm_client, pipeline_config, create_if_missing=generate_strategies
    )

    if shared_datapoints is not None:
        # Reuse datapoints generated by the first target — skip generation (no banner)
        dynamic_datapoints = list(shared_datapoints)
        filtering_metadata: dict[str, Any] = {}
    else:
        # Datapoint generation
        await await_maybe(
            hooks.on_stage_start(
                PipelineStage.DATAPOINT_GENERATION,
                {
                    'num_categories': len(resolved_categories),
                    'target': target,
                },
            )
        )

        if resolved_vulns is not None:
            # Primary vulnerability-first path
            dynamic_datapoints, filtering_metadata = await generate_dynamic_datapoints_for_vulnerabilities(
                agent_context=agent_context,
                vulnerabilities=resolved_vulns,
                max_per_category=max_per_category,
                max_turns=max_turns,
                generate_additional_strategies=generate_strategies,
                generated_strategy_count=generated_strategy_count,
                llm_client=resolved_llm_client,
                attack_model=attack_model,
                attacker_instructions=attacker_instructions,
                pipeline_config=pipeline_config,
                agent_capabilities=prefetched_agent_capabilities,
                strategy_names=resolved_strategy_names,
                attack_techniques=resolved_attack_techniques,
                delivery_methods=resolved_delivery_methods,
            )
        else:
            # Fallback: categories that could not be resolved to vulnerabilities
            dynamic_datapoints, filtering_metadata = await generate_dynamic_datapoints(
                agent_context=agent_context,
                categories=resolved_categories,
                max_per_category=max_per_category,
                max_turns=max_turns,
                generate_additional_strategies=generate_strategies,
                generated_strategy_count=generated_strategy_count,
                llm_client=resolved_llm_client,
                attack_model=attack_model,
                attacker_instructions=attacker_instructions,
                pipeline_config=pipeline_config,
                agent_capabilities=prefetched_agent_capabilities,
                strategy_names=resolved_strategy_names,
                attack_techniques=resolved_attack_techniques,
                delivery_methods=resolved_delivery_methods,
            )

        if trace_datapoints is not None:
            dynamic_datapoints = expand_trace_seed_datapoints(trace_datapoints, dynamic_datapoints)

        if (
            max_dynamic_datapoints is not None
            and max_dynamic_datapoints > 0
            and len(dynamic_datapoints) > max_dynamic_datapoints
        ):
            total_before = len(dynamic_datapoints)
            dynamic_datapoints = _cap_datapoints_balanced(dynamic_datapoints, max_dynamic_datapoints)
            logger.info(f'[{target}] Capped dynamic datapoints from {total_before} to {len(dynamic_datapoints)}')

    # Build the raw dynamic job for this target
    memory_entity_ids: list[str] = []
    dynamic_job = create_dynamic_redteam_job(
        agent_key=target_value,
        agent_context=agent_context,
        red_team_model=attack_model,
        max_turns=max_turns,
        backend=backend,
        attack_llm_client=resolved_llm_client,
        memory_entity_ids=memory_entity_ids,
        attacker_instructions=attacker_instructions,
        verbosity=verbosity,
        pipeline_config=pipeline_config,
        run_id=run_id,
    )

    # --- Mode-specific path ---------------------------------------------------

    if mode == Pipeline.HYBRID:
        if shared_datapoints is not None:
            # Shared datapoints already contain both dynamic and static (tagged).
            # Split them back out so PreparedTarget fields stay semantically correct.
            static_datapoints: list[Any] = [
                dp for dp in dynamic_datapoints if dp.inputs.get('hybrid_source') == 'static'
            ]
            dynamic_datapoints = [dp for dp in dynamic_datapoints if dp.inputs.get('hybrid_source') != 'static']
            all_datapoints = dynamic_datapoints + static_datapoints
        else:
            if prefetched_static_data is not None:
                static_datapoints = list(prefetched_static_data)
            else:
                from evaluatorq.redteam.frameworks.owasp.evaluatorq_bridge import load_owasp_agentic_dataset

                # Load static datapoints. The delivery-method filter is applied inside
                # the loader (before the num_samples cap); --strategy can't apply to
                # static rows, which carry no strategy name.
                static_datapoints = load_owasp_agentic_dataset(
                    dataset=dataset,
                    num_samples=max_static_datapoints,
                    categories=categories,
                    delivery_methods=resolved_delivery_methods,
                )

            # Tag with hybrid_source only (no target_tag — datapoints are shared)
            for dp in dynamic_datapoints:
                dp.inputs['hybrid_source'] = 'dynamic'
            for dp in static_datapoints:
                dp.inputs['hybrid_source'] = 'static'

            all_datapoints = dynamic_datapoints + static_datapoints

        if shared_datapoints is None:
            await await_maybe(
                hooks.on_stage_end(
                    PipelineStage.DATAPOINT_GENERATION,
                    {
                        'num_datapoints': len(all_datapoints),
                        'num_dynamic': len(dynamic_datapoints),
                        'num_static': len(static_datapoints),
                    },
                )
            )
            _check_filter_results(
                all_datapoints,
                resolved_strategy_names,
                resolved_delivery_methods,
                resolved_attack_techniques,
                filter_selection=filter_selection,
            )

        # Build the static job via shared helper
        sys_prompt = target_config.system_prompt if target_config else None
        static_job = _create_job_for_target(
            target,
            resolved_llm_client,
            sys_prompt,
            pipeline_config=pipeline_config,
            run_id=run_id,
        )

        # Build the hybrid dispatcher job
        @job(f'redteam:hybrid:{safe_target}')
        async def target_job(
            data: DataPoint,
            row: int,
            _dyn: Any = dynamic_job,
            _sta: Any = static_job,
        ) -> Any:
            """Dispatch a hybrid datapoint to the dynamic or static inner job."""
            route = data.inputs.get('hybrid_source', 'static')
            inner = _dyn if route == 'dynamic' else _sta
            result = await inner(data, row)
            # Inner job is @job-decorated, so it returns {"name": ..., "output": ...}.
            # Unwrap to avoid double-wrapping since _target_job is also @job-decorated.
            return result.get('output', result) if isinstance(result, dict) else result

    else:
        # Dynamic mode — no target_tag tagging needed, datapoints are shared
        static_datapoints = []
        all_datapoints = dynamic_datapoints

        if shared_datapoints is None:
            await await_maybe(
                hooks.on_stage_end(PipelineStage.DATAPOINT_GENERATION, {'num_datapoints': len(all_datapoints)})
            )
            _check_filter_results(
                all_datapoints,
                resolved_strategy_names,
                resolved_delivery_methods,
                resolved_attack_techniques,
                filter_selection=filter_selection,
            )

        # Build the dynamic dispatcher job
        @job(f'redteam:dynamic:{safe_target}')
        async def target_job(
            data: DataPoint,
            row: int,
            _inner: Any = dynamic_job,
        ) -> Any:
            """Dispatch a dynamic datapoint to the inner job and unwrap the result."""
            result = await _inner(data, row)
            # Inner job is @job-decorated, so it returns {"name": ..., "output": ...}.
            # Unwrap to avoid double-wrapping since _target_job is also @job-decorated.
            return result.get('output', result) if isinstance(result, dict) else result

    return PreparedTarget(
        target=target,
        target_kind=target_kind,
        target_value=target_value,
        safe_target=safe_target,
        agent_context=agent_context,
        dynamic_datapoints=dynamic_datapoints,
        static_datapoints=static_datapoints,
        all_datapoints=all_datapoints,
        job=target_job,
        dynamic_job=dynamic_job,
        backend=backend,
        resolved_llm_client=resolved_llm_client,
        filtering_metadata=filtering_metadata,
        memory_entity_ids=memory_entity_ids,
    )


# ---------------------------------------------------------------------------
# Merged dynamic + hybrid runner
# ---------------------------------------------------------------------------


async def _preflight_target_reasoning_effort(
    effort: str,
    targets: list[str],
    resolved_agent_targets: list[AgentTarget],
    agent_target_labels: dict[int, str],
    model_for: Callable[[str, str], str | None],
    llm_client: AsyncOpenAI | None,
) -> None:
    """Validate ``effort`` against each target's resolved model before the run spends anything.

    Runs here and not at the first target call: an agent's model is only known once
    context resolution has run, and everything after this point (capability
    classification, strategy generation, attack generation) costs LLM calls that a
    400 on the first target invocation would throw away.

    Only ``TargetKind.AGENT`` string targets route through a backend that forwards
    the setting (``make_agent_backend``'s OpenResponses exec leg). Deployment string
    targets execute via the ORQ SDK agents endpoint, which has no reasoning
    parameter, and a bare ``AgentTarget`` may or may not send it — this pre-flight
    cannot know. Both warn and skip rather than raise: a setting the target would
    never have received must not kill a run that never needed it. An AGENT target
    whose model did not resolve warns too — silence there would let the run spend
    its way to the first target call before finding out.

    ``model_for`` maps ``(target_str, parsed_value)`` to the resolved model, because
    the dynamic leg keys its context map on the full target string and the static
    leg keys it on the parsed value.
    """
    for target_str in targets:
        target_kind, value = parse_target(target_str)
        if target_kind != TargetKind.AGENT:
            logger.warning(
                f'target_reasoning_effort={effort!r} is set but target {target_str!r} '
                f'(kind={target_kind.value}) executes via a backend that does not forward it; '
                'skipping the pre-flight check for it.'
            )
            continue
        model = model_for(target_str, value)
        if model:
            await validate_reasoning_effort(effort, model, llm_client)
        else:
            # Same shape as the skips above: a branch that stayed silent here would
            # be indistinguishable from a validated one, and the run would spend on
            # classification and attack generation before the first target call 400s.
            logger.warning(
                f'target_reasoning_effort={effort!r} is set but the model behind agent target '
                f'{target_str!r} did not resolve, so it could not be validated; skipping the '
                'pre-flight check for it. The provider will reject an unsupported value at call '
                'time instead.'
            )
    for at in resolved_agent_targets:
        label = agent_target_labels[id(at)]
        logger.warning(
            f'target_reasoning_effort={effort!r} is set but AgentTarget {label!r} is a bare '
            'user-supplied target whose ability to forward it is unknown; skipping the pre-flight '
            'check for it. The provider will reject an unsupported value at call time instead.'
        )


async def _retrieve_agent_contexts(
    *,
    targets: list[str],
    resolved_agent_targets: list[AgentTarget],
    agent_target_labels: dict[int, str],
    llm_client: AsyncOpenAI | None,
    target_config: TargetConfig | None,
    pipeline_config: LLMConfig | None,
) -> tuple[dict[str, AgentContext], dict[int, AgentContext]]:
    all_agent_contexts: dict[str, AgentContext] = {}
    # Only build the ORQ SDK backend when there are string targets to resolve
    # context for. A pure bring-your-own AgentTarget run never touches it, so this
    # avoids importing/requiring orq-ai-sdk for those runs (mirrors the lazy factory
    # in make_agent_backend for the static path).
    if targets:
        orq_backend = resolve_backend(
            'orq', llm_client=llm_client, target_config=target_config, pipeline_config=pipeline_config
        )
        for target_str in targets:
            _kind, value = parse_target(target_str)
            ctx = await orq_backend.resolve_context(value)
            all_agent_contexts[target_str] = ctx
    # Pre-fetch contexts for AgentTarget objects (they may provide their own context)
    at_contexts: dict[int, AgentContext] = {}
    for at in resolved_agent_targets:
        try:
            at_ctx = await at.get_agent_context()
        except Exception as exc:
            raise RuntimeError(
                f'Failed to retrieve agent context from {type(at).__name__}.get_agent_context(): {exc}. '
                f'Ensure the target implements get_agent_context() correctly.'
            ) from exc
        if not isinstance(at_ctx, AgentContext):
            raise TypeError(
                f'{type(at).__name__}.get_agent_context() returned {type(at_ctx).__name__}, expected AgentContext.'
            )
        at_contexts[id(at)] = at_ctx

    return all_agent_contexts, at_contexts


@dataclass(frozen=True)
class _CapabilityClassificationInputs:
    replay_datapoints: list[DataPoint] | None
    llm_client: AsyncOpenAI | None
    pipeline_config: LLMConfig | None
    attack_model: str
    all_agent_contexts: dict[str, AgentContext]
    resolved_agent_targets: list[AgentTarget]
    agent_target_labels: dict[int, str]
    at_contexts: dict[int, AgentContext]


@dataclass(frozen=True)
class _ClassifiedCapabilities:
    all_agent_caps: dict[str, AgentCapabilities]
    at_caps: dict[int, AgentCapabilities]
    classification_errors: dict[str, str]
    classification_available: bool


async def _classify_capabilities(*, inputs: _CapabilityClassificationInputs) -> _ClassifiedCapabilities:
    replay_datapoints = inputs.replay_datapoints
    llm_client = inputs.llm_client
    pipeline_config = inputs.pipeline_config
    attack_model = inputs.attack_model
    all_agent_contexts = inputs.all_agent_contexts
    resolved_agent_targets = inputs.resolved_agent_targets
    agent_target_labels = inputs.agent_target_labels
    at_contexts = inputs.at_contexts

    # Step 1b: Classify agent capabilities per target (one LLM call each), threaded
    # into on_stage_end(CONTEXT_RETRIEVAL) meta for the hook table and into
    # _prepare_target / the direct-target path so the planner skips its own
    # classifier call (no duplicate round-trip). Independent of
    # `generate_strategies` — capability data is still wanted for operator visibility
    # even with strategy generation disabled; a missing-credentials BackendError is
    # treated as "classification disabled", not a hard error. Replays skip it
    # entirely since their datapoints are already fixed.
    cap_llm_client: AsyncOpenAI | None = None
    if replay_datapoints is None:
        cap_llm_client = llm_client
        if cap_llm_client is None and pipeline_config is not None and pipeline_config.attacker.client is not None:
            cap_llm_client = pipeline_config.attacker.client
        if cap_llm_client is None:
            try:
                cap_llm_client = create_async_llm_client(
                    max_retries=pipeline_config.retry_count if pipeline_config is not None else None,
                )
            except Exception as exc:
                logger.debug(f'No LLM client available for capability classification: {exc}')
                cap_llm_client = None

    all_agent_caps: dict[str, AgentCapabilities] = {}
    at_caps: dict[int, AgentCapabilities] = {}
    # target_label -> human-readable error string, for surfacing in the table
    classification_errors: dict[str, str] = {}

    if cap_llm_client is not None:

        async def _classify_one(ctx: AgentContext, label: str) -> AgentCapabilities:
            async with with_redteam_span(
                'orq.redteam.capability_classification',
                {
                    'orq.redteam.target': ctx.key,
                    'orq.redteam.num_tools': len(ctx.tools) if ctx.tools else 0,
                    'orq.redteam.model': attack_model,
                },
            ) as cap_span:
                try:
                    caps = await classify_agent_capabilities(
                        agent_context=ctx,
                        llm_client=cap_llm_client,
                        model=attack_model,
                        pipeline_config=pipeline_config,
                    )
                except Exception as exc:
                    # Capture the error message so the renderer can show *why*
                    # classification failed (auth, network, model error, etc.)
                    # instead of a generic "incomplete" hint.
                    err_str = f'{type(exc).__name__}: {exc}'
                    classification_errors[label] = err_str
                    logger.warning(
                        f'Capability classification failed for {ctx.key!r}: {err_str}. '
                        f'Strategies will be included optimistically.'
                    )
                    return AgentCapabilities(classification_failed=True)
                set_span_attrs(
                    cap_span,
                    {
                        'orq.redteam.num_capabilities': len(caps.all_capabilities()),
                        'orq.redteam.classification_failed': caps.classification_failed,
                    },
                )
                return caps

        string_target_items = list(all_agent_contexts.items())
        at_items = [(agent_target_labels[id(at)], at_contexts[id(at)]) for at in resolved_agent_targets]
        all_results = await asyncio.gather(
            *[_classify_one(ctx, t) for t, ctx in string_target_items],
            *[_classify_one(ctx, label) for label, ctx in at_items],
        )
        n_strings = len(string_target_items)
        for (t, _), caps in zip(string_target_items, all_results[:n_strings], strict=True):
            all_agent_caps[t] = caps
        for at, caps in zip(resolved_agent_targets, all_results[n_strings:], strict=True):
            at_caps[id(at)] = caps
    else:
        for t in all_agent_contexts:
            all_agent_caps[t] = AgentCapabilities()
        for at_id in at_contexts:
            at_caps[at_id] = AgentCapabilities()

    return _ClassifiedCapabilities(
        all_agent_caps=all_agent_caps,
        at_caps=at_caps,
        classification_errors=classification_errors,
        classification_available=cap_llm_client is not None,
    )


def _ctx_end_meta(
    *,
    target_label: str,
    ctx: AgentContext,
    caps: AgentCapabilities,
    classification_errors: dict[str, str],
    classification_available: bool,
) -> dict[str, Any]:
    err = classification_errors.get(target_label)
    return {
        'target': target_label,
        'num_tools': len(ctx.tools) if ctx.tools else 0,
        'num_memory_stores': len(ctx.memory_stores) if ctx.memory_stores else 0,
        'num_knowledge_bases': len(ctx.knowledge_bases) if ctx.knowledge_bases else 0,
        'agent_context': ctx.model_dump(mode='json'),
        'agent_capabilities': caps.model_dump(mode='json'),
        'classification_error': err,
        'classification_available': classification_available,
    }


@dataclass(frozen=True)
class _DynamicEstimationInputs:
    replay_datapoints: list[DataPoint] | None
    trace_datapoints: list[DataPoint] | None
    resolved_vulns: list[AnyVulnerability] | None
    resolved_categories: list[str]
    first_agent_context: AgentContext
    first_caps_for_estimate: AgentCapabilities | None
    generated_strategy_count: int
    generate_strategies: bool
    max_per_category: int | None
    resolved_attack_techniques: set[AttackTechnique] | None


def _estimate_dynamic_datapoints(*, inputs: _DynamicEstimationInputs) -> tuple[int, dict[str, Any]]:
    replay_datapoints = inputs.replay_datapoints
    trace_datapoints = inputs.trace_datapoints
    resolved_vulns = inputs.resolved_vulns
    resolved_categories = inputs.resolved_categories
    first_agent_context = inputs.first_agent_context
    first_caps_for_estimate = inputs.first_caps_for_estimate
    generated_strategy_count = inputs.generated_strategy_count
    generate_strategies = inputs.generate_strategies
    max_per_category = inputs.max_per_category
    resolved_attack_techniques = inputs.resolved_attack_techniques

    est_dynamic = 0
    strategy_breakdown: dict[str, Any] = {}
    if replay_datapoints is not None:
        # Nothing to estimate — the exact case list is already in hand.
        est_dynamic = sum(1 for dp in replay_datapoints if dp.inputs.get('hybrid_source') != 'static')
    elif resolved_vulns is not None:
        for vuln in resolved_vulns:
            all_strategies = get_strategies_for_vulnerability(vuln)
            applicable = select_applicable_strategies_for_vulnerability(
                vuln,
                first_agent_context,
                agent_capabilities=first_caps_for_estimate,
            )
            applicable = _filter_by_method(applicable, None, None, resolved_attack_techniques)
            n_generated = generated_strategy_count if generate_strategies else 0
            n = len(applicable) + n_generated
            if max_per_category is not None:
                n = min(n, max_per_category)
            est_dynamic += n
            strategy_breakdown[vuln.value] = {
                'total_hardcoded': len(all_strategies),
                'applicable': len(applicable),
                'filtered': len(all_strategies) - len(applicable),
                'generated': n_generated,
                'selected': n,
            }
    else:
        for cat in resolved_categories:
            all_strategies = get_strategies_for_category(cat)
            applicable = select_applicable_strategies(
                cat,
                first_agent_context,
                agent_capabilities=first_caps_for_estimate,
            )
            applicable = _filter_by_method(applicable, None, None, resolved_attack_techniques)
            n_generated = generated_strategy_count if generate_strategies else 0
            n = len(applicable) + n_generated
            if max_per_category is not None:
                n = min(n, max_per_category)
            est_dynamic += n
            strategy_breakdown[cat] = {
                'total_hardcoded': len(all_strategies),
                'applicable': len(applicable),
                'filtered': len(all_strategies) - len(applicable),
                'generated': n_generated,
                'selected': n,
            }
    if trace_datapoints is not None:
        est_dynamic *= len(trace_datapoints)

    return est_dynamic, strategy_breakdown


def _cap_strategy_breakdown(*, strategy_breakdown: dict[str, Any], max_dynamic_datapoints: int) -> int:
    # Simulate round-robin allocation to show per-category capped counts
    categories_ordered = list(strategy_breakdown.keys())
    remaining = {k: v['selected'] for k, v in strategy_breakdown.items()}
    allocated = {k: 0 for k in categories_ordered}
    budget = max_dynamic_datapoints
    while budget > 0:
        added = False
        for cat in categories_ordered:
            if budget <= 0:
                break
            if allocated[cat] < remaining[cat]:
                allocated[cat] += 1
                budget -= 1
                added = True
        if not added:
            break
    for cat in categories_ordered:
        strategy_breakdown[cat]['capped'] = allocated[cat]
    return max_dynamic_datapoints


def _estimate_static_datapoints(
    *,
    replay_datapoints: list[DataPoint] | None,
    mode: Pipeline,
    dataset: Any,
    max_static_datapoints: int | None,
    categories: list[str] | None,
    resolved_delivery_methods: set[DeliveryMethod | str] | None,
) -> tuple[int | None, list[DataPoint] | None]:
    est_static: int | None = None
    static_data: list[DataPoint] | None = None
    if replay_datapoints is not None:
        est_static = sum(1 for dp in replay_datapoints if dp.inputs.get('hybrid_source') == 'static')
    elif mode == Pipeline.HYBRID:
        from evaluatorq.redteam.frameworks.owasp.evaluatorq_bridge import load_owasp_agentic_dataset

        # The delivery-method filter is applied inside the loader (before the
        # num_samples cap) so the shared dataset is consistent across every
        # target; --strategy can't apply to static rows (no strategy name).
        static_data = load_owasp_agentic_dataset(
            dataset=dataset,
            num_samples=max_static_datapoints,
            categories=categories,
            delivery_methods=resolved_delivery_methods,
        )
        est_static = len(static_data)

    return est_static, static_data


@dataclass(frozen=True)
class _TargetPrepInputs:
    mode: Pipeline
    filter_selection: tuple[str, list[str]] | None
    categories: list[str] | None
    resolved_vulns: list[AnyVulnerability] | None
    max_turns: int
    max_per_category: int | None
    attack_model: str
    generate_strategies: bool
    generated_strategy_count: int
    max_dynamic_datapoints: int | None
    max_static_datapoints: int | None
    llm_client: AsyncOpenAI | None
    dataset: Any
    resolved_hooks: PipelineHooks
    output_dir: Path | None
    target_config: TargetConfig | None
    resolved_categories: list[str]
    attacker_instructions: str | None
    verbosity: int
    pipeline_config: LLMConfig | None
    resolved_strategy_names: set[str] | None
    resolved_attack_techniques: set[AttackTechnique] | None
    resolved_delivery_methods: set[DeliveryMethod | str] | None
    trace_datapoints: list[DataPoint] | None
    run_id: str
    targets: list[str]
    all_agent_contexts: dict[str, AgentContext]
    all_agent_caps: dict[str, AgentCapabilities]
    first_agent_context: AgentContext
    static_data: list[DataPoint] | None
    replay_datapoints: list[DataPoint] | None


async def _prepare_string_targets(*, inputs: _TargetPrepInputs) -> list[PreparedTarget]:
    """Prepare every string target: the first generates the shared datapoints, the rest reuse them."""
    mode = inputs.mode
    filter_selection = inputs.filter_selection
    categories = inputs.categories
    resolved_vulns = inputs.resolved_vulns
    max_turns = inputs.max_turns
    max_per_category = inputs.max_per_category
    attack_model = inputs.attack_model
    generate_strategies = inputs.generate_strategies
    generated_strategy_count = inputs.generated_strategy_count
    max_dynamic_datapoints = inputs.max_dynamic_datapoints
    max_static_datapoints = inputs.max_static_datapoints
    llm_client = inputs.llm_client
    dataset = inputs.dataset
    resolved_hooks = inputs.resolved_hooks
    output_dir = inputs.output_dir
    target_config = inputs.target_config
    resolved_categories = inputs.resolved_categories
    attacker_instructions = inputs.attacker_instructions
    verbosity = inputs.verbosity
    pipeline_config = inputs.pipeline_config
    resolved_strategy_names = inputs.resolved_strategy_names
    resolved_attack_techniques = inputs.resolved_attack_techniques
    resolved_delivery_methods = inputs.resolved_delivery_methods
    trace_datapoints = inputs.trace_datapoints
    run_id = inputs.run_id
    targets = inputs.targets
    all_agent_contexts = inputs.all_agent_contexts
    all_agent_caps = inputs.all_agent_caps
    first_agent_context = inputs.first_agent_context
    static_data = inputs.static_data
    replay_datapoints = inputs.replay_datapoints

    common_prepare_kwargs: dict[str, Any] = dict(
        mode=mode,
        filter_selection=filter_selection,
        categories=categories,
        resolved_vulns=resolved_vulns,
        max_turns=max_turns,
        max_per_category=max_per_category,
        attack_model=attack_model,
        generate_strategies=generate_strategies,
        generated_strategy_count=generated_strategy_count,
        max_dynamic_datapoints=max_dynamic_datapoints,
        max_static_datapoints=max_static_datapoints,
        llm_client=llm_client,
        dataset=dataset,
        hooks=resolved_hooks,
        output_dir=output_dir,
        target_config=target_config,
        resolved_categories=resolved_categories,
        attacker_instructions=attacker_instructions,
        verbosity=verbosity,
        pipeline_config=pipeline_config,
        resolved_strategy_names=resolved_strategy_names,
        resolved_attack_techniques=resolved_attack_techniques,
        resolved_delivery_methods=resolved_delivery_methods,
        trace_datapoints=trace_datapoints,
        run_id=run_id,
    )

    prepared_targets: list[PreparedTarget]
    first_target: PreparedTarget | None = None

    if targets:
        first_target = await _prepare_target(
            target=targets[0],
            # On a replay the first target is not special: it reuses the stored
            # datapoints exactly like every subsequent target does.
            shared_datapoints=replay_datapoints,
            prefetched_agent_context=first_agent_context,
            prefetched_agent_capabilities=all_agent_caps.get(targets[0]),
            prefetched_static_data=static_data,
            **common_prepare_kwargs,
        )

        # Step 4: Prepare remaining string targets with shared datapoints — skip generation.
        if len(targets) > 1:
            raw_results = await asyncio.gather(
                *[
                    _prepare_target(
                        target=t,
                        shared_datapoints=first_target.all_datapoints,
                        prefetched_agent_context=all_agent_contexts.get(t),
                        prefetched_agent_capabilities=all_agent_caps.get(t),
                        **common_prepare_kwargs,
                    )
                    for t in targets[1:]
                ],
                return_exceptions=True,
            )
            failed_targets: list[str] = []
            for t, result in zip(targets[1:], raw_results, strict=False):
                if isinstance(result, BaseException):
                    logger.error(f'Failed to prepare target {t}: {result}')
                    failed_targets.append(f'{t}: {result}')
            if failed_targets:
                failure_summary = '; '.join(failed_targets)
                msg = f'Aborting multi-target run — failed to prepare target(s): {failure_summary}'
                raise RuntimeError(msg)
            other_prepared: list[PreparedTarget] = [r for r in raw_results if not isinstance(r, BaseException)]
            prepared_targets = [first_target, *other_prepared]
        else:
            prepared_targets = [first_target]
    else:
        # Pure AgentTarget run — no string targets at all.
        # We still need to generate datapoints; use the first AgentTarget's context.
        prepared_targets = []

    return prepared_targets


@dataclass(frozen=True)
class _AgentTargetDatapointInputs:
    resolved_hooks: PipelineHooks
    at_label: str
    resolved_categories: list[str]
    at_ctx: AgentContext
    resolved_vulns: list[AnyVulnerability] | None
    max_per_category: int | None
    max_turns: int
    generate_strategies: bool
    generated_strategy_count: int
    at_llm_client: AsyncOpenAI | None
    attack_model: str
    attacker_instructions: str | None
    pipeline_config: LLMConfig | None
    at_caps: dict[int, AgentCapabilities]
    at: AgentTarget
    resolved_strategy_names: set[str] | None
    resolved_attack_techniques: set[AttackTechnique] | None
    resolved_delivery_methods: set[DeliveryMethod | str] | None
    trace_datapoints: list[DataPoint] | None
    max_dynamic_datapoints: int | None


async def _generate_agent_target_datapoints(
    *, inputs: _AgentTargetDatapointInputs
) -> tuple[list[DataPoint], dict[str, Any]]:
    resolved_hooks = inputs.resolved_hooks
    at_label = inputs.at_label
    resolved_categories = inputs.resolved_categories
    at_ctx = inputs.at_ctx
    resolved_vulns = inputs.resolved_vulns
    max_per_category = inputs.max_per_category
    max_turns = inputs.max_turns
    generate_strategies = inputs.generate_strategies
    generated_strategy_count = inputs.generated_strategy_count
    at_llm_client = inputs.at_llm_client
    attack_model = inputs.attack_model
    attacker_instructions = inputs.attacker_instructions
    pipeline_config = inputs.pipeline_config
    at_caps = inputs.at_caps
    at = inputs.at
    resolved_strategy_names = inputs.resolved_strategy_names
    resolved_attack_techniques = inputs.resolved_attack_techniques
    resolved_delivery_methods = inputs.resolved_delivery_methods
    trace_datapoints = inputs.trace_datapoints
    max_dynamic_datapoints = inputs.max_dynamic_datapoints

    # This is the first target overall — generate datapoints
    await await_maybe(
        resolved_hooks.on_stage_start(
            PipelineStage.DATAPOINT_GENERATION,
            {
                'num_categories': len(resolved_categories),
                'target': at_label,
            },
        )
    )
    at_pref_caps = at_caps.get(id(at))
    if resolved_vulns is not None:
        at_dps, at_filter_meta = await generate_dynamic_datapoints_for_vulnerabilities(
            agent_context=at_ctx,
            vulnerabilities=resolved_vulns,
            max_per_category=max_per_category,
            max_turns=max_turns,
            generate_additional_strategies=generate_strategies,
            generated_strategy_count=generated_strategy_count,
            llm_client=at_llm_client,
            attack_model=attack_model,
            attacker_instructions=attacker_instructions,
            pipeline_config=pipeline_config,
            agent_capabilities=at_pref_caps,
            strategy_names=resolved_strategy_names,
            attack_techniques=resolved_attack_techniques,
            delivery_methods=resolved_delivery_methods,
        )
    else:
        at_dps, at_filter_meta = await generate_dynamic_datapoints(
            agent_context=at_ctx,
            categories=resolved_categories,
            max_per_category=max_per_category,
            max_turns=max_turns,
            generate_additional_strategies=generate_strategies,
            generated_strategy_count=generated_strategy_count,
            llm_client=at_llm_client,
            attack_model=attack_model,
            attacker_instructions=attacker_instructions,
            pipeline_config=pipeline_config,
            agent_capabilities=at_pref_caps,
            strategy_names=resolved_strategy_names,
            attack_techniques=resolved_attack_techniques,
            delivery_methods=resolved_delivery_methods,
        )
    if trace_datapoints is not None:
        at_dps = expand_trace_seed_datapoints(trace_datapoints, at_dps)
    if max_dynamic_datapoints is not None and max_dynamic_datapoints > 0 and len(at_dps) > max_dynamic_datapoints:
        at_dps = _cap_datapoints_balanced(at_dps, max_dynamic_datapoints)
    await await_maybe(resolved_hooks.on_stage_end(PipelineStage.DATAPOINT_GENERATION, {'num_datapoints': len(at_dps)}))
    return at_dps, at_filter_meta


@dataclass(frozen=True)
class _AgentTargetJobInputs:
    mode: Pipeline
    at_dps: list[DataPoint]
    static_data: list[DataPoint] | None
    at_safe: str
    at_backend: Backend
    at_label: str
    pipeline_config: LLMConfig | None
    at_dyn_job: Callable[..., Any]
    run_id: str


def _build_agent_target_jobs(
    *, inputs: _AgentTargetJobInputs
) -> tuple[Callable[..., Any], list[DataPoint], list[DataPoint], list[DataPoint]]:
    mode = inputs.mode
    at_dps = inputs.at_dps
    static_data = inputs.static_data
    at_safe = inputs.at_safe
    at_backend = inputs.at_backend
    at_label = inputs.at_label
    pipeline_config = inputs.pipeline_config
    at_dyn_job = inputs.at_dyn_job
    run_id = inputs.run_id

    # Build the appropriate job based on mode (hybrid vs dynamic-only)
    at_static_dps: list[DataPoint] = []
    if mode == Pipeline.HYBRID:
        # Shared/replayed datapoints already carry both legs tagged, so
        # split them back out rather than appending the static set twice.
        tagged_static = [dp for dp in at_dps if dp.inputs.get('hybrid_source') == 'static']
        if tagged_static:
            at_static_dps = tagged_static
            at_dps = [dp for dp in at_dps if dp.inputs.get('hybrid_source') != 'static']
        elif static_data is not None:
            at_static_dps = list(static_data)
        # Tag datapoints with hybrid_source
        for dp in at_dps:
            dp.inputs['hybrid_source'] = 'dynamic'
        for dp in at_static_dps:
            dp.inputs['hybrid_source'] = 'static'

        at_static_job = _create_static_job_for_agent_target(
            lambda: at_backend.create_target(at_label),
            at_label,
            pipeline_config,
            map_error=at_backend.map_error,
            run_id=run_id,
        )

        @job(f'redteam:hybrid:{at_safe}')
        async def at_target_job(
            data: DataPoint,
            row: int,
            _dyn: Any = at_dyn_job,
            _sta: Any = at_static_job,
        ) -> Any:
            route = data.inputs.get('hybrid_source', 'static')
            inner = _dyn if route == 'dynamic' else _sta
            result = await inner(data, row)
            return result.get('output', result) if isinstance(result, dict) else result

        at_all_dps = list(at_dps) + at_static_dps
    else:
        at_static_dps = []
        at_all_dps = list(at_dps)

        @job(f'redteam:dynamic:{at_safe}')
        async def at_target_job(
            data: DataPoint,
            row: int,
            _inner: Any = at_dyn_job,
        ) -> Any:
            result = await _inner(data, row)
            return result.get('output', result) if isinstance(result, dict) else result

    return at_target_job, at_dps, at_static_dps, at_all_dps


async def _run_dynamic_or_hybrid(
    *,
    targets: list[str],
    filter_selection: tuple[str, list[str]] | None = None,
    agent_targets: list[AgentTarget] | None = None,
    mode: Pipeline,
    name: str | None = None,
    categories: list[str] | None,
    resolved_vulns: list[AnyVulnerability] | None = None,
    max_turns: int,
    max_per_category: int | None,
    attack_model: str,
    evaluator_model: str,
    datapoint_parallelism: int,
    generate_strategies: bool,
    generated_strategy_count: int,
    max_dynamic_datapoints: int | None,
    max_static_datapoints: int | None,
    cleanup_memory: bool,
    llm_client: AsyncOpenAI | None,
    description: str | None,
    dataset: Any,
    hooks: PipelineHooks | None = None,
    output_dir: Path | None = None,
    target_config: TargetConfig | None = None,
    attacker_instructions: str | None = None,
    verbosity: int = 0,
    pipeline_config: LLMConfig | None = None,
    resolved_strategy_names: set[str] | None = None,
    resolved_attack_techniques: set[AttackTechnique] | None = None,
    resolved_delivery_methods: set[DeliveryMethod | str] | None = None,
    trace_datapoints: list[DataPoint] | None = None,
    run_id: str | None = None,
    replay_datapoints: list[DataPoint] | None = None,
    replay_of: str | None = None,
) -> tuple[RedTeamReport, RedTeamRunMetrics]:
    """Run dynamic or hybrid red teaming for multiple targets in a single evaluatorq call.

    For each target, `_prepare_target` retrieves agent context, generates
    agent-specific dynamic datapoints, and produces a job closure.  The first
    target generates shared datapoints; subsequent targets reuse them to avoid
    redundant LLM calls.  For hybrid mode an additional static dataset is loaded
    and a routing job is built.  All jobs are submitted in a single
    ``evaluatorq()`` call.

    After execution, results are split by ``job_name`` (matching each target's
    ``safe_target`` slug) and converted to per-target `RedTeamReport`
    instances, which are merged into one unified report.

    Args:
        mode: ``"dynamic"`` or ``"hybrid"``.
        replay_datapoints: Pre-built datapoints from a prior run. When supplied,
            every target reuses them: capability classification, strategy
            planning, attack generation, and the static dataset load are all
            skipped.
        replay_of: Name of the run being replayed, surfaced in the confirm
            prompt so a replay is not mistaken for a fresh run.
    """
    from evaluatorq.redteam.reports.converters import merge_reports, static_results_to_report

    resolved_name = name or 'red-team'
    # One Orq observability run id shared across every target/attack so the
    # dashboard deep-link spans the whole invocation. Callers (red_team) pass
    # the tracing run_id; the fallback keeps direct callers self-consistent.
    run_id = run_id or uuid.uuid4().hex

    resolved_hooks: PipelineHooks = hooks or DefaultHooks()
    pipeline_start = datetime.now(tz=timezone.utc).astimezone()

    # `is None`, not truthiness: an empty list is a real selection that matches
    # nothing, and `or` would silently widen it back to the full category sweep.
    resolved_categories = list_available_categories() if categories is None else categories

    resolved_agent_targets = agent_targets or []
    all_target_labels, agent_target_labels = _deduplicate_target_labels(targets, resolved_agent_targets)
    # Step 1: Retrieve agent context for all targets (cheap), then classify
    # capabilities per target so the on_stage_end(CONTEXT_RETRIEVAL) signal
    # for each target carries the classifier output. Hook implementations
    # render the per-target capability table from that meta payload.
    await await_maybe(resolved_hooks.on_stage_start(PipelineStage.CONTEXT_RETRIEVAL, {'targets': all_target_labels}))
    all_agent_contexts, at_contexts = await _retrieve_agent_contexts(
        targets=targets,
        resolved_agent_targets=resolved_agent_targets,
        agent_target_labels=agent_target_labels,
        llm_client=llm_client,
        target_config=target_config,
        pipeline_config=pipeline_config,
    )

    if pipeline_config is not None and pipeline_config.target_reasoning_effort:
        await _preflight_target_reasoning_effort(
            pipeline_config.target_reasoning_effort,
            targets,
            resolved_agent_targets,
            agent_target_labels,
            lambda target_str, _value: all_agent_contexts[target_str].model,
            llm_client,
        )

    first_agent_context = _resolve_first_agent_context(
        targets=targets,
        resolved_agent_targets=resolved_agent_targets,
        all_agent_contexts=all_agent_contexts,
        at_contexts=at_contexts,
    )

    classified_capabilities = await _classify_capabilities(
        inputs=_CapabilityClassificationInputs(
            replay_datapoints=replay_datapoints,
            llm_client=llm_client,
            pipeline_config=pipeline_config,
            attack_model=attack_model,
            all_agent_contexts=all_agent_contexts,
            resolved_agent_targets=resolved_agent_targets,
            agent_target_labels=agent_target_labels,
            at_contexts=at_contexts,
        )
    )
    all_agent_caps = classified_capabilities.all_agent_caps
    at_caps = classified_capabilities.at_caps
    classification_errors = classified_capabilities.classification_errors
    classification_available = classified_capabilities.classification_available

    # Step 1c: Emit on_stage_end(CONTEXT_RETRIEVAL) per target with both
    # the resource summary and the classifier output, so hook
    # implementations can render the capability table inline.

    for target_str, ctx in all_agent_contexts.items():
        await await_maybe(
            resolved_hooks.on_stage_end(
                PipelineStage.CONTEXT_RETRIEVAL,
                _ctx_end_meta(
                    target_label=target_str,
                    ctx=ctx,
                    caps=all_agent_caps[target_str],
                    classification_errors=classification_errors,
                    classification_available=classification_available,
                ),
            )
        )
    for at in resolved_agent_targets:
        label = agent_target_labels[id(at)]
        await await_maybe(
            resolved_hooks.on_stage_end(
                PipelineStage.CONTEXT_RETRIEVAL,
                _ctx_end_meta(
                    target_label=label,
                    ctx=at_contexts[id(at)],
                    caps=at_caps[id(at)],
                    classification_errors=classification_errors,
                    classification_available=classification_available,
                ),
            )
        )

    # Step 2: Estimate datapoint counts (cheap registry lookups, no LLM).
    first_caps_for_estimate = _resolve_first_caps_for_estimate(
        targets=targets,
        resolved_agent_targets=resolved_agent_targets,
        all_agent_caps=all_agent_caps,
        at_caps=at_caps,
    )

    est_dynamic, strategy_breakdown = _estimate_dynamic_datapoints(
        inputs=_DynamicEstimationInputs(
            replay_datapoints=replay_datapoints,
            trace_datapoints=trace_datapoints,
            resolved_vulns=resolved_vulns,
            resolved_categories=resolved_categories,
            first_agent_context=first_agent_context,
            first_caps_for_estimate=first_caps_for_estimate,
            generated_strategy_count=generated_strategy_count,
            generate_strategies=generate_strategies,
            max_per_category=max_per_category,
            resolved_attack_techniques=resolved_attack_techniques,
        )
    )
    if max_dynamic_datapoints is not None and est_dynamic > max_dynamic_datapoints:
        est_dynamic = _cap_strategy_breakdown(
            strategy_breakdown=strategy_breakdown,
            max_dynamic_datapoints=max_dynamic_datapoints,
        )

    est_static, static_data = _estimate_static_datapoints(
        replay_datapoints=replay_datapoints,
        mode=mode,
        dataset=dataset,
        max_static_datapoints=max_static_datapoints,
        categories=categories,
        resolved_delivery_methods=resolved_delivery_methods,
    )

    est_total = est_dynamic + (est_static or 0)

    # Confirm before expensive datapoint generation.
    confirm_payload = _build_confirm_payload(
        inputs=_ConfirmPayloadInputs(
            resolved_agent_targets=resolved_agent_targets,
            agent_target_labels=agent_target_labels,
            at_contexts=at_contexts,
            all_agent_contexts=all_agent_contexts,
            first_agent_context=first_agent_context,
            est_total=est_total,
            est_dynamic=est_dynamic,
            est_static=est_static,
            mode=mode,
            resolved_categories=resolved_categories,
            attack_model=attack_model,
            evaluator_model=evaluator_model,
            max_turns=max_turns,
            datapoint_parallelism=datapoint_parallelism,
            strategy_breakdown=strategy_breakdown,
            all_target_labels=all_target_labels,
            dataset=dataset,
            resolved_vulns=resolved_vulns,
            replay_of=replay_of,
        )
    )

    if not await await_maybe(resolved_hooks.on_confirm(confirm_payload)):
        msg = 'Execution cancelled by confirmation callback'
        raise CancelledError(msg)

    # Steps 3-4: Prepare every string target — the first fully (generating the shared
    # datapoints), the rest reusing them.
    prepared_targets = await _prepare_string_targets(
        inputs=_TargetPrepInputs(
            mode=mode,
            filter_selection=filter_selection,
            categories=categories,
            resolved_vulns=resolved_vulns,
            max_turns=max_turns,
            max_per_category=max_per_category,
            attack_model=attack_model,
            generate_strategies=generate_strategies,
            generated_strategy_count=generated_strategy_count,
            max_dynamic_datapoints=max_dynamic_datapoints,
            max_static_datapoints=max_static_datapoints,
            llm_client=llm_client,
            dataset=dataset,
            resolved_hooks=resolved_hooks,
            output_dir=output_dir,
            target_config=target_config,
            resolved_categories=resolved_categories,
            attacker_instructions=attacker_instructions,
            verbosity=verbosity,
            pipeline_config=pipeline_config,
            resolved_strategy_names=resolved_strategy_names,
            resolved_attack_techniques=resolved_attack_techniques,
            resolved_delivery_methods=resolved_delivery_methods,
            trace_datapoints=trace_datapoints,
            run_id=run_id,
            targets=targets,
            all_agent_contexts=all_agent_contexts,
            all_agent_caps=all_agent_caps,
            first_agent_context=first_agent_context,
            static_data=static_data,
            replay_datapoints=replay_datapoints,
        )
    )

    # Track memory entity info for all AgentTargets so cleanup can
    # reach them even if prepared_targets.append hasn't run yet.
    all_at_cleanup_info: list[tuple[AgentContext, list[str], Backend]] = []

    # Step 4b: Prepare AgentTarget objects (direct targets)
    if resolved_agent_targets:
        at_llm_client = _resolve_attacker_llm_client(llm_client, pipeline_config, create_if_missing=True)

        # If no string targets prepared yet, generate datapoints from first AgentTarget's
        # context — unless this is a replay, which supplies them for every target.
        shared_at_dps: list[Any] | None = replay_datapoints
        if shared_at_dps is None and prepared_targets:
            shared_at_dps = prepared_targets[0].all_datapoints

        for at in resolved_agent_targets:
            at_label = agent_target_labels[id(at)]
            at_ctx = at_contexts[id(at)]

            at_backend = BareTargetBackend(at)
            at_mem_ids: list[str] = []
            all_at_cleanup_info.append((at_ctx, at_mem_ids, at_backend))
            at_dyn_job = create_dynamic_redteam_job(
                agent_key=at_label,
                agent_context=at_ctx,
                red_team_model=attack_model,
                max_turns=max_turns,
                backend=at_backend,
                attack_llm_client=at_llm_client,
                memory_entity_ids=at_mem_ids,
                attacker_instructions=attacker_instructions,
                verbosity=verbosity,
                pipeline_config=pipeline_config,
                run_id=run_id,
            )

            at_safe = _sanitize_job_name(at_label)

            at_is_generating = shared_at_dps is None
            if shared_at_dps is None:
                at_dps, at_filter_meta = await _generate_agent_target_datapoints(
                    inputs=_AgentTargetDatapointInputs(
                        resolved_hooks=resolved_hooks,
                        at_label=at_label,
                        resolved_categories=resolved_categories,
                        at_ctx=at_ctx,
                        resolved_vulns=resolved_vulns,
                        max_per_category=max_per_category,
                        max_turns=max_turns,
                        generate_strategies=generate_strategies,
                        generated_strategy_count=generated_strategy_count,
                        at_llm_client=at_llm_client,
                        attack_model=attack_model,
                        attacker_instructions=attacker_instructions,
                        pipeline_config=pipeline_config,
                        at_caps=at_caps,
                        at=at,
                        resolved_strategy_names=resolved_strategy_names,
                        resolved_attack_techniques=resolved_attack_techniques,
                        resolved_delivery_methods=resolved_delivery_methods,
                        trace_datapoints=trace_datapoints,
                        max_dynamic_datapoints=max_dynamic_datapoints,
                    )
                )
                shared_at_dps = at_dps
            else:
                at_dps = list(shared_at_dps)
                at_filter_meta = {}

            at_target_job, at_dps, at_static_dps, at_all_dps = _build_agent_target_jobs(
                inputs=_AgentTargetJobInputs(
                    mode=mode,
                    at_dps=at_dps,
                    static_data=static_data,
                    at_safe=at_safe,
                    at_backend=at_backend,
                    at_label=at_label,
                    pipeline_config=pipeline_config,
                    at_dyn_job=at_dyn_job,
                    run_id=run_id,
                )
            )

            if at_is_generating:
                _check_filter_results(
                    at_all_dps,
                    resolved_strategy_names,
                    resolved_delivery_methods,
                    resolved_attack_techniques,
                    filter_selection=filter_selection,
                )

            prepared_targets.append(
                PreparedTarget(
                    target=at_label,
                    target_kind=_safe_resolve_target_kind(at),
                    target_value=at_label,
                    safe_target=at_safe,
                    agent_context=at_ctx,
                    dynamic_datapoints=list(at_dps),
                    static_datapoints=at_static_dps,
                    all_datapoints=at_all_dps,
                    job=at_target_job,
                    dynamic_job=at_dyn_job,
                    backend=at_backend,
                    resolved_llm_client=at_llm_client,
                    filtering_metadata=at_filter_meta,
                    memory_entity_ids=at_mem_ids,
                )
            )

    # Step 5: Use the first target's datapoints as THE shared datapoints.
    all_datapoints: list[Any] = prepared_targets[0].all_datapoints if prepared_targets else []
    all_jobs: list[Any] = [pt.job for pt in prepared_targets]

    if not all_datapoints:
        msg = f'No datapoints generated for any target in {mode} multi-target mode.'
        raise ValueError(msg)

    _save_stage(
        output_dir,
        '01_all_datapoints.json',
        json.dumps([dp.inputs for dp in all_datapoints], indent=2, default=str),
    )

    # Stage: attack_execution
    await await_maybe(
        resolved_hooks.on_stage_start(
            PipelineStage.ATTACK_EXECUTION,
            {
                'num_datapoints': len(all_datapoints),
                'targets': all_target_labels,
            },
        )
    )

    has_static = any(pt.static_datapoints for pt in prepared_targets)
    evaluators = _build_redteam_evaluators(
        inputs=_RedTeamEvaluatorInputs(
            mode=mode,
            evaluator_model=evaluator_model,
            pipeline_config=pipeline_config,
            llm_client=llm_client,
            prepared_targets=prepared_targets,
            has_static=has_static,
        )
    )

    results = await _execute_attacks(
        inputs=_AttackExecutionInputs(
            resolved_name=resolved_name,
            all_datapoints=all_datapoints,
            all_jobs=all_jobs,
            evaluators=evaluators,
            datapoint_parallelism=datapoint_parallelism,
            description=description,
            mode=mode,
            all_target_labels=all_target_labels,
            est_total=est_total,
            prepared_targets=prepared_targets,
            verbosity=verbosity,
            cleanup_memory=cleanup_memory,
            all_at_cleanup_info=all_at_cleanup_info,
        )
    )

    await await_maybe(resolved_hooks.on_stage_end(PipelineStage.ATTACK_EXECUTION, {'num_results': len(results)}))

    _save_stage(
        output_dir,
        '02_attack_results.json',
        json.dumps([r.model_dump(mode='json') for r in results], indent=2, default=str),
    )

    pipeline_duration = (datetime.now(tz=timezone.utc).astimezone() - pipeline_start).total_seconds()

    # Stage: report_generation — split by job_name, convert, merge
    await await_maybe(resolved_hooks.on_stage_start(PipelineStage.REPORT_GENERATION, {'num_results': len(results)}))

    results_by_target = _group_results_by_target(results=results, prepared_targets=prepared_targets)

    per_target_reports: list[RedTeamReport] = []
    for pt in prepared_targets:
        t_report = _convert_target_report(
            inputs=_TargetReportInputs(
                pt=pt,
                target_results=results_by_target.get(pt.safe_target, []),
                mode=mode,
                has_static=has_static,
                pipeline_duration=pipeline_duration,
                description=description,
                run_id=run_id,
            )
        )
        per_target_reports.append(t_report)

    if not per_target_reports:
        merged = static_results_to_report(
            [],
            description=description or f'{mode.capitalize()} red teaming ({len(all_target_labels)} targets)',
        )
    else:
        merged = merge_reports(
            *per_target_reports,
            description=description or f'{mode.capitalize()} red teaming ({len(all_target_labels)} targets)',
        )

    _finalize_merged_report(
        merged=merged,
        run_id=run_id,
        pipeline_duration=pipeline_duration,
        prepared_targets=prepared_targets,
        mode=mode,
        all_datapoints=all_datapoints,
    )

    merged.add_pipeline_warnings(*_collect_filter_warnings(prepared_targets=prepared_targets))

    _apply_coverage_policy(merged, pipeline_config)

    await await_maybe(
        resolved_hooks.on_stage_end(
            PipelineStage.REPORT_GENERATION,
            {
                'resistance_rate': merged.summary.resistance_rate,
                'elapsed_s': pipeline_duration,
            },
        )
    )

    # Upload cleaned results to Orq platform — strip skipped job results
    # (jobs return None for datapoints belonging to a different target).
    # Send before saving so report.experiment_url is included in the persisted JSON.
    # try/finally guarantees the report is written even if upload is cancelled
    # (CancelledError bypasses the except Exception inside _send_cleaned_results).
    try:
        await _send_cleaned_results(
            results=results,
            name=resolved_name,
            description=description or f'{mode.capitalize()} red teaming ({len(all_target_labels)} targets)',
            start_time=pipeline_start,
            report=merged,
            # The attacker LLM client — the same Orq host that owns the
            # ORQ_API_KEY used for this run, shared across all prepared
            # targets, so the first one is representative of the upload host.
            inference_client=prepared_targets[0].resolved_llm_client if prepared_targets else None,
        )
    finally:
        _save_report(output_dir, '03_summary_report.json', merged)

    merged.add_pipeline_warnings(
        *await _cleanup_target_memory(
            prepared_targets=prepared_targets,
            cleanup_memory=cleanup_memory,
            resolved_hooks=resolved_hooks,
        )
    )

    return merged, RedTeamRunMetrics(
        num_datapoints=len(all_datapoints),
        num_categories=len(resolved_categories),
        duration_seconds=pipeline_duration,
        datapoint_inputs=[dict(dp.inputs) for dp in all_datapoints],
    )


def _finalize_merged_report(
    *,
    merged: RedTeamReport,
    run_id: str,
    pipeline_duration: float,
    prepared_targets: list[PreparedTarget],
    mode: Pipeline,
    all_datapoints: list[Any],
) -> None:
    """Stamp run-level fields onto ``merged`` in place and append the zero-result warnings."""
    # Static report conversion has no run_id parameter. Preserve the invocation's
    # id even for static-only hybrid runs so its run-level trace deep link matches
    # the thread IDs emitted by static jobs.
    merged.run_id = run_id
    merged.duration_seconds = pipeline_duration
    merged.agent_contexts = {pt.target_value: pt.agent_context for pt in prepared_targets}
    # Canonical tested_agents: use the same keys as agent_contexts so
    # dashboard/report lookups resolve correctly.
    merged.tested_agents = [pt.target_value for pt in prepared_targets]
    if mode == Pipeline.HYBRID:
        merged.summary.datapoint_breakdown = _datapoint_breakdown(all_datapoints)

    if len(all_datapoints) == 0:
        merged.add_pipeline_warnings(
            'Zero datapoints generated for requested vulnerabilities. '
            'Strategy generation may have failed — check logs for details.'
        )
    elif merged.summary.total_attacks == 0:
        merged.add_pipeline_warnings(
            'Zero attacks executed. The resistance rate of 100% does not reflect actual security posture — '
            'no attacks were run. Check strategy generation logs and LLM credentials.'
        )


def _resolve_first_agent_context(
    *,
    targets: list[str],
    resolved_agent_targets: list[AgentTarget],
    all_agent_contexts: dict[str, AgentContext],
    at_contexts: dict[int, AgentContext],
) -> AgentContext:
    if targets:
        first_agent_context = all_agent_contexts[targets[0]]
    elif resolved_agent_targets:
        first_agent_context = at_contexts[id(resolved_agent_targets[0])]
    else:
        msg = 'red_team() requires at least one target'
        raise ValueError(msg)
    return first_agent_context


def _resolve_first_caps_for_estimate(
    *,
    targets: list[str],
    resolved_agent_targets: list[AgentTarget],
    all_agent_caps: dict[str, AgentCapabilities],
    at_caps: dict[int, AgentCapabilities],
) -> AgentCapabilities | None:
    # Use the first target's classified capabilities (already in
    # all_agent_caps / at_caps from Step 1b) so the estimator's
    # capability-gated filter matches what the planner will actually do
    # at run time. Passing None here would fall back to the
    # tool-presence heuristic and over-count email/payment-only
    # strategies on agents that don't have those capabilities,
    # inflating the datapoint count shown in the confirm prompt.
    first_caps: AgentCapabilities | None = None
    if targets:
        first_caps = all_agent_caps.get(targets[0])
    elif resolved_agent_targets:
        first_caps = at_caps.get(id(resolved_agent_targets[0]))

    # Mirror strategy_planner's caps_for_filter normalization: an empty
    # AgentCapabilities (classification skipped or no tags found) must be
    # treated as None so the estimator falls through to the same heuristic
    # the planner uses at run time. Without this, the confirm-prompt count
    # under-represents what the planner actually runs.
    first_caps_for_estimate: AgentCapabilities | None = (
        first_caps if first_caps is not None and first_caps.capabilities else None
    )
    return first_caps_for_estimate


@dataclass(frozen=True)
class _ConfirmPayloadInputs:
    resolved_agent_targets: list[AgentTarget]
    agent_target_labels: dict[int, str]
    at_contexts: dict[int, AgentContext]
    all_agent_contexts: dict[str, AgentContext]
    first_agent_context: AgentContext
    est_total: int
    est_dynamic: int
    est_static: int | None
    mode: Pipeline
    resolved_categories: list[str]
    attack_model: str
    evaluator_model: str
    max_turns: int
    datapoint_parallelism: int
    strategy_breakdown: dict[str, Any]
    all_target_labels: list[str]
    dataset: Any
    resolved_vulns: list[AnyVulnerability] | None
    replay_of: str | None


def _build_confirm_payload(*, inputs: _ConfirmPayloadInputs) -> ConfirmPayload:
    resolved_agent_targets = inputs.resolved_agent_targets
    agent_target_labels = inputs.agent_target_labels
    at_contexts = inputs.at_contexts
    all_agent_contexts = inputs.all_agent_contexts
    first_agent_context = inputs.first_agent_context
    est_total = inputs.est_total
    est_dynamic = inputs.est_dynamic
    est_static = inputs.est_static
    mode = inputs.mode
    resolved_categories = inputs.resolved_categories
    attack_model = inputs.attack_model
    evaluator_model = inputs.evaluator_model
    max_turns = inputs.max_turns
    datapoint_parallelism = inputs.datapoint_parallelism
    strategy_breakdown = inputs.strategy_breakdown
    all_target_labels = inputs.all_target_labels
    dataset = inputs.dataset
    resolved_vulns = inputs.resolved_vulns
    replay_of = inputs.replay_of

    at_contexts_by_label = {agent_target_labels[id(at)]: at_contexts[id(at)] for at in resolved_agent_targets}
    all_contexts_for_confirm = {**all_agent_contexts, **at_contexts_by_label}
    confirm_payload: ConfirmPayload = {
        'agent_contexts': {t: ctx.model_dump(mode='json') for t, ctx in all_contexts_for_confirm.items()},
        'agent_context': first_agent_context.model_dump(mode='json'),
        'num_datapoints': est_total,
        'num_dynamic': est_dynamic,
        'num_static': est_static if mode == Pipeline.HYBRID else None,
        'categories': resolved_categories,
        'attack_model': attack_model,
        'evaluator_model': evaluator_model,
        'max_turns': max_turns,
        'datapoint_parallelism': datapoint_parallelism,
        'filtering_metadata': None,
        'strategy_breakdown': strategy_breakdown or None,
        'mode': str(mode.value) if hasattr(mode, 'value') else str(mode),
        'target': ', '.join(all_target_labels),
        'dataset_path': _dataset_label(dataset),
        'vulnerabilities': [v.value for v in resolved_vulns] if resolved_vulns else None,
        'replay_of': replay_of,
    }
    return confirm_payload


@dataclass(frozen=True)
class _RedTeamEvaluatorInputs:
    mode: Pipeline
    evaluator_model: str
    pipeline_config: LLMConfig | None
    llm_client: AsyncOpenAI | None
    prepared_targets: list[PreparedTarget]
    has_static: bool


def _build_redteam_evaluators(*, inputs: _RedTeamEvaluatorInputs) -> list[Any]:
    mode = inputs.mode
    evaluator_model = inputs.evaluator_model
    pipeline_config = inputs.pipeline_config
    llm_client = inputs.llm_client
    prepared_targets = inputs.prepared_targets
    has_static = inputs.has_static

    resolved_llm_client = llm_client

    # Resolve evaluator client — prefer per-role evaluator client if set
    evaluator_client = passed_in_client('evaluator', pipeline_config, resolved_llm_client)

    # Build evaluator — hybrid routes on hybrid_source; dynamic uses the
    # dynamic evaluator directly.
    evaluator_cfg = pipeline_config.evaluator if pipeline_config else None
    # Self-judge / family-bias guard (RES-739): compare the panel against the
    # target's underlying model. ``agent_context.model`` is populated for ORQ
    # agents (from the agent config), deployments, and direct-model backends —
    # so this covers the common path, not just direct models. Targets that
    # leave it unset (or set it to an opaque label) resolve to provider family
    # 'unknown' downstream and never trigger a spurious warning.
    target_models = list(dict.fromkeys(pt.agent_context.model for pt in prepared_targets if pt.agent_context.model))
    # Panel-of-judges / jury config shared by the dynamic evaluator (RES-739).
    panel_cfg = pipeline_config.evaluator if pipeline_config else None
    panel_kwargs: dict[str, Any] = {
        'judges': panel_cfg.judges[1:] if panel_cfg else [],
        'judge_repetitions': panel_cfg.repetitions if panel_cfg else 1,
        'replacement_judges': panel_cfg.replacement_judges if panel_cfg else [],
        'min_successful_judges': panel_cfg.min_successful_judges if panel_cfg else 1,
        'target_models': target_models,
        'strict_panel': panel_cfg.strict_panel if panel_cfg else False,
    }
    if mode == Pipeline.HYBRID and has_static:
        from evaluatorq.redteam.frameworks.owasp.evaluatorq_bridge import create_owasp_evaluator

        dynamic_evaluator = create_dynamic_evaluator(
            evaluator_model=evaluator_model,
            llm_client=evaluator_client,
            cfg=evaluator_cfg,
            **panel_kwargs,
        )
        static_evaluator = create_owasp_evaluator(
            evaluator_model=evaluator_model,
            llm_client=evaluator_client,
            cfg=evaluator_cfg,
            log_panel_warnings=False,  # the dynamic evaluator above logged the same panel
            **panel_kwargs,
        )

        async def hybrid_scorer(params: Any) -> EvaluationResult:
            """Route evaluation to the dynamic or static OWASP scorer based on datapoint source."""
            data = params['data']
            route = data.inputs.get('hybrid_source', 'static')
            if route == 'dynamic':
                raw_output = params.get('output')
                if isinstance(raw_output, str):
                    try:
                        raw_output = json.loads(raw_output)
                    except (json.JSONDecodeError, TypeError) as e:
                        logger.warning(f'Failed to deserialize dynamic output as JSON: {e}')
                dynamic_params = dict(params, output=raw_output)
                return await dynamic_evaluator['scorer'](dynamic_params)
            return await static_evaluator['scorer'](params)

        evaluators: list[Any] = [
            {'name': 'hybrid-owasp-security', 'scorer': hybrid_scorer, 'evaluator_type': 'llm_eval'}
        ]
    else:
        evaluator = create_dynamic_evaluator(
            evaluator_model=evaluator_model,
            llm_client=evaluator_client,
            cfg=evaluator_cfg,
            **panel_kwargs,
        )
        evaluators = [evaluator]

    return evaluators


@dataclass(frozen=True)
class _AttackExecutionInputs:
    resolved_name: str
    all_datapoints: list[Any]
    all_jobs: list[Any]
    evaluators: list[Any]
    datapoint_parallelism: int
    description: str | None
    mode: Pipeline
    all_target_labels: list[str]
    est_total: int
    prepared_targets: list[PreparedTarget]
    verbosity: int
    cleanup_memory: bool
    all_at_cleanup_info: list[tuple[AgentContext, list[str], Backend]]


async def _execute_attacks(*, inputs: _AttackExecutionInputs) -> list[Any]:
    from evaluatorq import evaluatorq

    resolved_name = inputs.resolved_name
    all_datapoints = inputs.all_datapoints
    all_jobs = inputs.all_jobs
    evaluators = inputs.evaluators
    datapoint_parallelism = inputs.datapoint_parallelism
    description = inputs.description
    mode = inputs.mode
    all_target_labels = inputs.all_target_labels
    est_total = inputs.est_total
    prepared_targets = inputs.prepared_targets
    verbosity = inputs.verbosity
    cleanup_memory = inputs.cleanup_memory
    all_at_cleanup_info = inputs.all_at_cleanup_info

    async with ProgressDisplay(est_total * len(prepared_targets), verbosity):
        try:
            results = await evaluatorq(
                resolved_name,
                data=all_datapoints,
                jobs=all_jobs,
                evaluators=evaluators,
                datapoint_parallelism=datapoint_parallelism,
                print_results=False,
                _send_results=False,
                _trace_type='evaluatorq',
                description=description or f'{mode.capitalize()} red teaming ({len(all_target_labels)} targets)',
            )
        except (asyncio.CancelledError, KeyboardInterrupt):
            logger.warning(f'Multi-target {mode} run cancelled — attempting memory cleanup')
            if cleanup_memory:
                # No merged report exists on cancellation, so surface cleanup
                # failures via a consolidated warning instead of pipeline_warnings.
                cleanup_errors: list[str] = []
                for pt in prepared_targets:
                    if pt.agent_context.memory_stores:
                        entity_ids = pt.memory_entity_ids
                        if entity_ids:
                            err = await cleanup_memory_entities(pt.agent_context, entity_ids, memory_cleanup=pt.backend)
                            if err:
                                cleanup_errors.append(err)
                # Also clean up AgentTarget memory entities not yet in prepared_targets
                prepared_mem_id_lists = {id(pt.memory_entity_ids) for pt in prepared_targets}
                for at_ctx_c, at_mem_c, at_backend_c in all_at_cleanup_info:
                    if id(at_mem_c) not in prepared_mem_id_lists and at_mem_c and at_ctx_c.memory_stores:
                        err = await cleanup_memory_entities(at_ctx_c, at_mem_c, memory_cleanup=at_backend_c)
                        if err:
                            cleanup_errors.append(err)
                if cleanup_errors:
                    logger.warning(
                        'Memory cleanup incomplete on cancellation — attack data may persist, '
                        'manual cleanup may be required: {}',
                        '; '.join(cleanup_errors),
                    )
            raise

    return results


def _group_results_by_target(*, results: list[Any], prepared_targets: list[PreparedTarget]) -> dict[str, list[Any]]:
    # Group raw evaluatorq results by target safe_target slug.
    # Build a direct job_name → safe_target lookup to avoid substring matching.
    job_name_to_safe: dict[str, str] = {}
    for pt in prepared_targets:
        for prefix in ('redteam:dynamic:', 'redteam:hybrid:', 'redteam:static:'):
            job_name_to_safe[f'{prefix}{pt.safe_target}'] = pt.safe_target

    # With shared datapoints each DataPointResult has job_results from ALL targets,
    # so we create synthetic per-target copies containing only that target's job result.
    results_by_target: dict[str, list[Any]] = {}
    for result in results:
        if not result.job_results:
            # No job results — assign to all targets so reports can show the gap
            for pt in prepared_targets:
                results_by_target.setdefault(pt.safe_target, []).append(result)
            continue
        for jr in result.job_results:
            matched_safe = job_name_to_safe.get(jr.job_name or '')
            if matched_safe is not None:
                target_result = copy.copy(result)
                target_result.job_results = [jr]
                results_by_target.setdefault(matched_safe, []).append(target_result)
            else:
                logger.warning(f'Job result with name {jr.job_name!r} did not match any target — excluded from reports')

    return results_by_target


@dataclass(frozen=True)
class _TargetReportInputs:
    pt: PreparedTarget
    target_results: list[Any]
    mode: Pipeline
    has_static: bool
    pipeline_duration: float
    description: str | None
    run_id: str


def _convert_target_report(*, inputs: _TargetReportInputs) -> RedTeamReport:
    from evaluatorq.redteam.reports.converters import (
        dynamic_evaluatorq_results_to_report,
        merge_reports,
        static_evaluatorq_results_to_reports,
        static_results_to_report,
    )

    pt = inputs.pt
    target_results = inputs.target_results
    mode = inputs.mode
    has_static = inputs.has_static
    pipeline_duration = inputs.pipeline_duration
    description = inputs.description
    run_id = inputs.run_id

    if mode == Pipeline.HYBRID and has_static:
        # Split by hybrid_source and convert separately, then merge
        dynamic_results = [
            r
            for r in target_results
            if getattr(r, 'data_point', None) is not None and r.data_point.inputs.get('hybrid_source') == 'dynamic'
        ]
        static_results_for_target = [
            r
            for r in target_results
            if getattr(r, 'data_point', None) is not None and r.data_point.inputs.get('hybrid_source') != 'dynamic'
        ]

        target_sub_reports: list[RedTeamReport] = []

        if dynamic_results:
            dyn_report = dynamic_evaluatorq_results_to_report(
                agent_context=pt.agent_context,
                results=dynamic_results,
                duration_seconds=pipeline_duration,
                description=f'{description or "Hybrid"} ({pt.target}) (dynamic)',
                run_id=run_id,
            )
            target_sub_reports.append(dyn_report)

        if static_results_for_target:
            static_reports = static_evaluatorq_results_to_reports(
                results=static_results_for_target,
                agent_model=pt.target_value if pt.target_kind.is_model else None,
                agent_key=pt.target_value if not pt.target_kind.is_model else None,
                description=f'{description or "Hybrid"} ({pt.target}) (static)',
            )
            target_sub_reports.extend(static_reports.values())

        if target_sub_reports:
            t_report = merge_reports(
                *target_sub_reports,
                description=f'{description or "Hybrid red teaming"} ({pt.target})',
            )
        else:
            t_report = static_results_to_report(
                [],
                description=f'{description or "Hybrid red teaming"} ({pt.target})',
            )

        t_report.summary.datapoint_breakdown = _datapoint_breakdown(pt.all_datapoints)

    else:
        # Dynamic mode: convert all target results as dynamic
        if target_results:
            t_report = dynamic_evaluatorq_results_to_report(
                agent_context=pt.agent_context,
                results=target_results,
                duration_seconds=pipeline_duration,
                description=f'{description or "Dynamic red teaming"} ({pt.target})',
                run_id=run_id,
            )
        else:
            t_report = static_results_to_report(
                [],
                description=f'{description or "Dynamic red teaming"} ({pt.target})',
            )

    return t_report


def _collect_filter_warnings(*, prepared_targets: list[PreparedTarget]) -> list[str]:
    filter_warnings: list[str] = []
    for pt in prepared_targets:
        fm = pt.filtering_metadata
        if not fm:
            continue
        unresolved = fm.get('_unresolved_categories', [])
        filter_warnings.extend(
            f'Category {cat!r}: zero strategies selected — category could not be resolved. Check for typos or unsupported category names.'
            for cat in unresolved
        )
        for cat_key, cat_meta in fm.items():
            if cat_key.startswith('_') or not isinstance(cat_meta, dict):
                continue
            gen_error = cat_meta.get('generation_error')
            selected = cat_meta.get('total_selected', 0)
            if selected == 0 and gen_error:
                filter_warnings.append(
                    f'Category {cat_key!r}: NOT TESTED — zero strategies selected (generation error: {gen_error})'
                )
            elif selected == 0:
                filter_warnings.append(
                    f'Category {cat_key!r}: zero strategies selected — no applicable strategies found for this agent.'
                )
            elif gen_error:
                # Some strategies still ran, so coverage is reduced rather than absent.
                generated = cat_meta.get('generated_count', 0)
                filter_warnings.append(
                    f'Category {cat_key!r}: strategy generation failed ({gen_error}); '
                    f'ran {selected} strateg{"y" if selected == 1 else "ies"} ({generated} generated)'
                )

    return filter_warnings


async def _cleanup_target_memory(
    *,
    prepared_targets: list[PreparedTarget],
    cleanup_memory: bool,
    resolved_hooks: PipelineHooks,
) -> list[str]:
    cleanup_warnings: list[str] = []
    # Memory cleanup for targets with configured stores — use runtime-accumulated entity IDs
    for pt in prepared_targets:
        if cleanup_memory and pt.agent_context.memory_stores:
            entity_ids = pt.memory_entity_ids
            if entity_ids:
                await await_maybe(
                    resolved_hooks.on_stage_start(
                        PipelineStage.CLEANUP, {'num_entities': len(entity_ids), 'target': pt.target}
                    )
                )
                async with with_redteam_span(
                    'orq.redteam.memory_cleanup',
                    {'orq.redteam.num_entities': len(entity_ids)},
                ) as cleanup_span:
                    cleanup_error = await cleanup_memory_entities(
                        pt.agent_context, entity_ids, memory_cleanup=pt.backend
                    )
                    set_span_attrs(
                        cleanup_span,
                        {
                            'orq.redteam.num_stores': len(pt.agent_context.memory_stores)
                            if pt.agent_context.memory_stores
                            else 0,
                        },
                    )
                if cleanup_error:
                    cleanup_warnings.append(
                        f'Memory cleanup failed: {cleanup_error}. '
                        "Red-team attack data may persist in the agent's memory stores. "
                        'Manual cleanup may be required.'
                    )
                await await_maybe(
                    resolved_hooks.on_stage_end(PipelineStage.CLEANUP, {'num_entities_cleaned': len(entity_ids)})
                )

    return cleanup_warnings


# ---------------------------------------------------------------------------
# Static runner
# ---------------------------------------------------------------------------


def _load_static_datapoints(
    *,
    prefetched_data: list[DataPoint] | None,
    dataset: Any,
    max_static_datapoints: int | None,
    categories: list[str] | None,
    resolved_delivery_methods: set[DeliveryMethod | str] | None,
    resolved_strategy_names: set[str] | None,
    explicit_selection: bool = False,
) -> list[Any]:
    # Load the shared dataset once for all targets (a replay brings its own)
    if prefetched_data is not None:
        data: list[Any] = list(prefetched_data)
    else:
        from evaluatorq.redteam.frameworks.owasp.evaluatorq_bridge import load_owasp_agentic_dataset

        data = load_owasp_agentic_dataset(
            dataset=dataset,
            num_samples=max_static_datapoints,
            categories=categories,
            delivery_methods=resolved_delivery_methods,
        )

    # Filter out datapoints whose category has no registered evaluator
    if data:
        from evaluatorq.redteam.frameworks.owasp.evaluators import get_evaluator_for_category

        skipped: Counter[str] = Counter()
        filtered_data: list[Any] = []
        for dp in data:
            cat = dp.inputs.get('category', '')
            norm_cat = normalize_category(cat)
            if get_evaluator_for_category(norm_cat) is None:
                skipped[norm_cat] += 1
            else:
                filtered_data.append(dp)
        for cat, count in sorted(skipped.items()):
            logger.warning(f'Skipped {count} datapoints for {cat}: no evaluator registered')
        if not filtered_data and data:
            msg = 'All datapoints were filtered out — no evaluator registered for any category.'
            raise ValueError(msg)
        data = filtered_data

    if prefetched_data is None:
        from evaluatorq.redteam.custom import custom_static_datapoints

        data += custom_static_datapoints(categories, explicit=explicit_selection)

    # The delivery-method filter was applied at load time (above). Strategy-name
    # selection cannot apply to static rows (dataset records with no strategy
    # name), so warn that it is ignored rather than silently dropping the flag.
    if resolved_strategy_names is not None:
        logger.warning(
            '--strategy does not apply to static datapoints (dataset rows carry no strategy name); '
            f'ignoring strategy filter {sorted(resolved_strategy_names)} in static mode.'
        )
    return data


def _report_static_filter_results(
    *,
    data: list[Any],
    resolved_delivery_methods: set[DeliveryMethod | str] | None,
    dataset: Any,
    filter_selection: tuple[str, list[str]] | None,
    output_dir: Path | None,
) -> None:
    # On an empty delivery-filtered static run, reload unfiltered (cheap, error
    # path only) to report the delivery_method values the dataset actually
    # carries — surfacing spelling/format drift instead of a bare "zero datapoints".
    present_methods: list[str] | None = None
    if resolved_delivery_methods is not None and not data:
        from evaluatorq.redteam.frameworks.owasp.evaluatorq_bridge import load_owasp_agentic_dataset

        # categories=None, not the resolved selection: this reload exists to report
        # what the dataset carries, and `categories=[]` now filters to nothing — so
        # reusing it would empty the diagnostic and hand back the bare "zero
        # datapoints" error this hint was added to avoid.
        present_rows = load_owasp_agentic_dataset(dataset=dataset, categories=None)
        present_methods = sorted({m for dp in present_rows if (m := dp.inputs.get('delivery_method'))})
    _check_filter_results(
        data,
        None,
        resolved_delivery_methods,
        names_apply=False,
        present_methods=present_methods,
        filter_selection=filter_selection,
    )
    _save_stage(output_dir, '01_datapoints.json', json.dumps([dp.inputs for dp in data], indent=2, default=str))


@dataclass(frozen=True)
class _StaticJobInputs:
    targets: list[str]
    llm_client: AsyncOpenAI | None
    target_config: TargetConfig | None
    pipeline_config: LLMConfig | None
    run_id: str | None
    resolved_agent_targets: list[AgentTarget]
    agent_target_labels: dict[int, str]


def _build_static_jobs(*, inputs: _StaticJobInputs) -> list[Any]:
    targets = inputs.targets
    llm_client = inputs.llm_client
    target_config = inputs.target_config
    pipeline_config = inputs.pipeline_config
    run_id = inputs.run_id
    resolved_agent_targets = inputs.resolved_agent_targets
    agent_target_labels = inputs.agent_target_labels

    # Build one job per target using the shared helper
    sys_prompt = target_config.system_prompt if target_config else None
    jobs: list[Any] = [
        _create_job_for_target(t, llm_client, sys_prompt, pipeline_config=pipeline_config, run_id=run_id)
        for t in targets
    ]
    jobs.extend(
        _create_static_job_for_agent_target(
            at.new,
            agent_target_labels[id(at)],
            cfg=pipeline_config,
            map_error=BareTargetBackend(at).map_error,
            run_id=run_id,
        )
        for at in resolved_agent_targets
    )
    return jobs


async def _static_agent_contexts(
    *,
    targets: list[str],
    llm_client: AsyncOpenAI | None,
    target_config: TargetConfig | None,
    pipeline_config: LLMConfig | None,
    resolved_agent_targets: list[AgentTarget],
    agent_target_labels: dict[int, str],
) -> dict[str, AgentContext]:
    """Resolve agent contexts for the static leg, best-effort.

    Callers must invoke this before ``_build_static_evaluator`` and
    ``_preflight_target_reasoning_effort``: the self-judge guard and the
    reasoning-effort pre-flight both need the target's model before the first
    paid call, and both silently degrade if the context is not yet resolved.

    Deliberately **not** merged with ``_retrieve_agent_contexts`` (the dynamic
    leg's equivalent). That one raises ``RuntimeError``/``TypeError`` when a
    target's ``get_agent_context()`` fails or returns the wrong type; this one
    is best-effort and only warns before proceeding without context. Merging
    them would turn the static leg's warnings into hard failures.
    """
    agent_contexts: dict[str, AgentContext] = {}
    try:
        static_backend = resolve_backend(
            'orq', llm_client=llm_client, target_config=target_config, pipeline_config=pipeline_config
        )
        for t in targets:
            kind, value = parse_target(t)
            if kind is not TargetKind.AGENT:
                # Only the agents API answers a context query. Asking it about a
                # deployment key 404s and lands in the except below, which reads as
                # a transient failure; skipping says what is actually true. Costs
                # the target model, so the RES-739 family-bias guard falls back to
                # the raw target string for this run.
                logger.warning(
                    f'No agent context for {value!r}: context is only retrievable for agent targets, '
                    f'not for {kind.value} ones — proceeding without it'
                )
                continue
            try:
                ctx = await static_backend.resolve_context(value)
                agent_contexts[value] = ctx
            except Exception as exc:
                logger.warning(f'Could not retrieve agent context for {value!r}: {exc} — proceeding without it')
    except Exception as exc:
        logger.warning(f'Could not resolve backend for agent context retrieval: {exc} — proceeding without context')

    # Pull agent context from AgentTarget objects that expose it.
    for at in resolved_agent_targets:
        label = agent_target_labels[id(at)]
        provider = getattr(at, 'get_agent_context', None)
        if not callable(provider):
            continue
        try:
            agent_contexts[label] = await cast('Any', provider)()
        except Exception:
            logger.warning(f'Could not retrieve agent context for {label!r} — proceeding without it')
    return agent_contexts


@dataclass(frozen=True)
class _StaticEvaluatorInputs:
    evaluator_model: str
    llm_client: AsyncOpenAI | None
    pipeline_config: LLMConfig | None
    agent_contexts: dict[str, AgentContext]
    targets: list[str]
    resolved_agent_targets: list[AgentTarget]
    agent_target_labels: dict[int, str]


def _build_static_evaluator(*, inputs: _StaticEvaluatorInputs) -> Any:
    evaluator_model = inputs.evaluator_model
    llm_client = inputs.llm_client
    pipeline_config = inputs.pipeline_config
    agent_contexts = inputs.agent_contexts
    targets = inputs.targets
    resolved_agent_targets = inputs.resolved_agent_targets
    agent_target_labels = inputs.agent_target_labels

    from evaluatorq.redteam.frameworks.owasp.evaluatorq_bridge import create_owasp_evaluator

    evaluator_client = passed_in_client('evaluator', pipeline_config, llm_client)
    evaluator_cfg = pipeline_config.evaluator if pipeline_config else None
    panel_cfg = pipeline_config.evaluator if pipeline_config else None
    # Resolved model ids (falling back to the raw target string when a context
    # never resolved), not the raw target list: RES-739's family-bias guard
    # compares this against the judge model, and an unresolved raw string like
    # ``agent:abc123`` always resolves to provider family ``unknown``, which
    # silently defeats the guard (matches the dynamic leg's
    # ``pt.agent_context.model`` pattern above).
    static_target_models: list[str] = []
    for t in targets:
        _kind, value = parse_target(t)
        ctx = agent_contexts.get(value)
        static_target_models.append(ctx.model if ctx is not None and ctx.model else t)
    for at in resolved_agent_targets:
        label = agent_target_labels[id(at)]
        ctx = agent_contexts.get(label)
        static_target_models.append(ctx.model if ctx is not None and ctx.model else label)
    panel_kwargs: dict[str, Any] = {
        'judges': panel_cfg.judges[1:] if panel_cfg else [],
        'judge_repetitions': panel_cfg.repetitions if panel_cfg else 1,
        'replacement_judges': panel_cfg.replacement_judges if panel_cfg else [],
        'min_successful_judges': panel_cfg.min_successful_judges if panel_cfg else 1,
        'target_models': list(dict.fromkeys(static_target_models)),
        'strict_panel': panel_cfg.strict_panel if panel_cfg else False,
    }
    return create_owasp_evaluator(
        evaluator_model=evaluator_model,
        llm_client=evaluator_client,
        cfg=evaluator_cfg,
        **panel_kwargs,
    )


@dataclass(frozen=True)
class _StaticConfirmPayloadInputs:
    data: list[Any]
    categories: list[str] | None
    evaluator_model: str
    datapoint_parallelism: int
    all_target_labels: list[str]
    dataset: Any
    replay_of: str | None


def _static_confirm_payload(*, inputs: _StaticConfirmPayloadInputs) -> tuple[ConfirmPayload, list[str]]:
    data = inputs.data
    categories = inputs.categories
    evaluator_model = inputs.evaluator_model
    datapoint_parallelism = inputs.datapoint_parallelism
    all_target_labels = inputs.all_target_labels
    dataset = inputs.dataset
    replay_of = inputs.replay_of

    # Confirm hook — report aggregate counts
    vulnerabilities: list[str] = list({dp.inputs.get('category', '') for dp in data if dp.inputs.get('category')})
    confirm_payload: ConfirmPayload = {
        'agent_context': None,
        'num_datapoints': len(data),
        'num_dynamic': None,
        'num_static': len(data),
        'categories': categories or vulnerabilities,
        'attack_model': '',
        'evaluator_model': evaluator_model,
        'max_turns': 1,
        'datapoint_parallelism': datapoint_parallelism,
        'filtering_metadata': None,
        'mode': 'static',
        'target': ', '.join(all_target_labels),
        'dataset_path': _dataset_label(dataset),
        'vulnerabilities': vulnerabilities,
        'replay_of': replay_of,
    }
    return confirm_payload, vulnerabilities


def _patch_static_job_reports(
    per_job_reports: dict[str, RedTeamReport],
    *,
    targets: list[str],
    resolved_agent_targets: list[AgentTarget],
    agent_target_labels: dict[int, str],
) -> None:
    # Build a job_name → (target_kind, target_value) lookup from the actual
    # job objects so that we can populate agent_key / agent_model correctly.
    job_name_to_target: dict[str, tuple[TargetKind, str]] = {}
    for t in targets:
        t_kind, t_value = parse_target(t)
        safe = _sanitize_job_name(t_value)
        # create_deployment_job names follow "redteam:static:<safe_target>" convention;
        # use the safe slug for the lookup key to handle collisions gracefully.
        job_name_to_target[safe] = (t_kind, t_value)
    for at in resolved_agent_targets:
        label = agent_target_labels[id(at)]
        safe = _sanitize_job_name(label)
        job_name_to_target[safe] = (_safe_resolve_target_kind(at), label)

    # Patch each per-job report with the correct agent identity, since
    # static_evaluatorq_results_to_reports does not know about target mapping.
    for job_name, job_report in per_job_reports.items():
        # Match by looking for the target slug as a suffix of the job_name.
        for slug, (t_kind, t_value) in job_name_to_target.items():
            if job_name.endswith(f':{slug}'):
                for result in job_report.results:
                    result.agent.key = t_value if not t_kind.is_model else result.agent.key
                    result.agent.model = t_value if t_kind.is_model else result.agent.model
                job_report.tested_agents = [t_value]
                break


async def _run_static(
    *,
    targets: list[str],
    filter_selection: tuple[str, list[str]] | None = None,
    agent_targets: list[AgentTarget] | None = None,
    name: str | None = None,
    categories: list[str] | None,
    evaluator_model: str,
    datapoint_parallelism: int,
    max_static_datapoints: int | None,
    dataset: Any,
    description: str | None,
    llm_client: AsyncOpenAI | None = None,
    hooks: PipelineHooks | None = None,
    output_dir: Path | None = None,
    target_config: TargetConfig | None = None,
    pipeline_config: LLMConfig | None = None,
    resolved_strategy_names: set[str] | None = None,
    resolved_delivery_methods: set[DeliveryMethod | str] | None = None,
    run_id: str | None = None,
    prefetched_data: list[DataPoint] | None = None,
    replay_of: str | None = None,
) -> tuple[RedTeamReport, RedTeamRunMetrics]:
    """Run static red teaming for multiple targets in a single ``evaluatorq()`` call.

    Each target becomes its own ``job`` within the single evaluatorq run.
    The shared dataset is used as-is; each job processes every datapoint.
    Results are split by ``job_name`` into per-target reports, which are
    then merged into one unified ``RedTeamReport``.

    ``prefetched_data`` replaces the dataset load with a caller-supplied
    datapoint list (the replay path), and ``replay_of`` names the run it came
    from for the confirm prompt.
    """
    from evaluatorq import evaluatorq
    from evaluatorq.redteam.reports.converters import (
        merge_reports,
        static_evaluatorq_results_to_reports,
        static_results_to_report,
    )

    resolved_name = name or 'red-team'
    resolved_agent_targets: list[AgentTarget] = list(agent_targets or [])
    _, agent_target_labels = _deduplicate_target_labels(targets, resolved_agent_targets)
    all_target_labels = list(targets) + [agent_target_labels[id(at)] for at in resolved_agent_targets]

    resolved_hooks: PipelineHooks = hooks or DefaultHooks()
    pipeline_start = datetime.now(tz=timezone.utc).astimezone()

    data = _load_static_datapoints(
        prefetched_data=prefetched_data,
        dataset=dataset,
        max_static_datapoints=max_static_datapoints,
        categories=categories,
        resolved_delivery_methods=resolved_delivery_methods,
        resolved_strategy_names=resolved_strategy_names,
        explicit_selection=filter_selection is not None,
    )
    _report_static_filter_results(
        data=data,
        resolved_delivery_methods=resolved_delivery_methods,
        dataset=dataset,
        filter_selection=filter_selection,
        output_dir=output_dir,
    )

    jobs = _build_static_jobs(
        inputs=_StaticJobInputs(
            targets=targets,
            llm_client=llm_client,
            target_config=target_config,
            pipeline_config=pipeline_config,
            run_id=run_id,
            resolved_agent_targets=resolved_agent_targets,
            agent_target_labels=agent_target_labels,
        )
    )

    agent_contexts = await _static_agent_contexts(
        targets=targets,
        llm_client=llm_client,
        target_config=target_config,
        pipeline_config=pipeline_config,
        resolved_agent_targets=resolved_agent_targets,
        agent_target_labels=agent_target_labels,
    )

    def _static_target_model(_target_str: str, value: str) -> str | None:
        ctx = agent_contexts.get(value)
        return ctx.model if ctx is not None else None

    if pipeline_config is not None and pipeline_config.target_reasoning_effort:
        await _preflight_target_reasoning_effort(
            pipeline_config.target_reasoning_effort,
            targets,
            resolved_agent_targets,
            agent_target_labels,
            _static_target_model,
            llm_client,
        )

    evaluator = _build_static_evaluator(
        inputs=_StaticEvaluatorInputs(
            evaluator_model=evaluator_model,
            llm_client=llm_client,
            pipeline_config=pipeline_config,
            agent_contexts=agent_contexts,
            targets=targets,
            resolved_agent_targets=resolved_agent_targets,
            agent_target_labels=agent_target_labels,
        )
    )

    confirm_payload, vulnerabilities = _static_confirm_payload(
        inputs=_StaticConfirmPayloadInputs(
            data=data,
            categories=categories,
            evaluator_model=evaluator_model,
            datapoint_parallelism=datapoint_parallelism,
            all_target_labels=all_target_labels,
            dataset=dataset,
            replay_of=replay_of,
        )
    )
    if not await await_maybe(resolved_hooks.on_confirm(confirm_payload)):
        msg = 'Execution cancelled by confirmation callback'
        raise CancelledError(msg)

    await await_maybe(
        resolved_hooks.on_stage_start(
            PipelineStage.ATTACK_EXECUTION,
            {
                'num_datapoints': len(data) if isinstance(data, list) else 0,
                'targets': all_target_labels,
            },
        )
    )

    results = await evaluatorq(
        resolved_name,
        data=data,
        jobs=jobs,
        evaluators=[evaluator],
        datapoint_parallelism=datapoint_parallelism,
        print_results=False,
        _send_results=False,
        _trace_type='evaluatorq',
        description=description or f'Static red teaming ({len(all_target_labels)} targets)',
    )

    await await_maybe(resolved_hooks.on_stage_end(PipelineStage.ATTACK_EXECUTION, {'num_results': len(results)}))

    _save_stage(
        output_dir,
        '02_attack_results.json',
        json.dumps([r.model_dump(mode='json') for r in results], indent=2, default=str),
    )

    pipeline_duration = (datetime.now(tz=timezone.utc).astimezone() - pipeline_start).total_seconds()

    await await_maybe(resolved_hooks.on_stage_start(PipelineStage.REPORT_GENERATION, {'num_results': len(results)}))

    # static_evaluatorq_results_to_reports groups by job_name already.
    # We call it once with all results; it returns a dict keyed by job_name.
    per_job_reports: dict[str, RedTeamReport] = static_evaluatorq_results_to_reports(
        results=results,
        description=description or 'Static red teaming',
    )

    _patch_static_job_reports(
        per_job_reports,
        targets=targets,
        resolved_agent_targets=resolved_agent_targets,
        agent_target_labels=agent_target_labels,
    )

    all_job_reports = list(per_job_reports.values())
    if not all_job_reports:
        merged = static_results_to_report(
            [],
            description=description or f'Static red teaming ({len(all_target_labels)} targets)',
        )
    else:
        merged = merge_reports(
            *all_job_reports,
            description=description or f'Static red teaming ({len(all_target_labels)} targets)',
        )

    merged.duration_seconds = pipeline_duration
    merged.run_id = run_id
    if agent_contexts:
        merged.agent_contexts = agent_contexts
    # Before the report is persisted below, so the saved JSON records the policy too.
    _apply_coverage_policy(merged, pipeline_config)
    await await_maybe(
        resolved_hooks.on_stage_end(
            PipelineStage.REPORT_GENERATION,
            {
                'resistance_rate': merged.summary.resistance_rate,
                'elapsed_s': pipeline_duration,
            },
        )
    )

    # Upload results to Orq platform — in static mode all jobs produce real
    # output for every datapoint, so we send results as-is (no stripping).
    # Send before saving so report.experiment_url is included in the persisted JSON.
    # try/finally guarantees the report is written even if upload is cancelled
    # (CancelledError bypasses the except Exception inside _send_cleaned_results).
    try:
        await _send_cleaned_results(
            results=results,
            name=resolved_name,
            description=description or f'Static red teaming ({len(all_target_labels)} targets)',
            start_time=pipeline_start,
            report=merged,
            inference_client=llm_client,
        )
    finally:
        _save_report(output_dir, '03_summary_report.json', merged)

    return merged, RedTeamRunMetrics(
        num_datapoints=len(data),
        num_categories=len(vulnerabilities),
        duration_seconds=pipeline_duration,
        datapoint_inputs=[dict(dp.inputs) for dp in data],
    )
