"""High-level simulation API functions.

`simulate()` and `generate_and_simulate()` route execution through the
`evaluatorq()` framework so they inherit auto-upload, OTel tracing, results
display, CI gating, and dataset-id support (RES-594 / RES-598). They run
inside an ``Evaluatorq - Agent Simulation`` span and accept the unified
``AgentTarget`` target shape introduced by RES-808.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import sys
import uuid
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from evaluatorq.common.env_config import env_raw
from evaluatorq.common.llm_client import as_llm_client, resolve_orq_credential, resolve_results_base_url
from evaluatorq.common.llm_limit import active_llm_parallelism, llm_concurrency_limit
from evaluatorq.common.parallelism import DEFAULT_DATAPOINT_PARALLELISM, resolve_datapoint_parallelism
from evaluatorq.common.recommendations import resolve_recommendations
from evaluatorq.common.save_mode import resolve_save_mode
from evaluatorq.common.thread_context import _evaluatorq_run_scope, build_thread_id, evaluatorq_pipeline
from evaluatorq.contracts import SaveMode
from evaluatorq.simulation._config import (
    DEFAULT_MAX_TARGET_RETRIES,
    DEFAULT_MAX_TOOL_RESULT_CHARS,
    DEFAULT_TARGET_AGENT_TIMEOUT_MS,
    SimulationConfig,
    check_edge_case_percentage,
    check_repetitions,
    require_sim_models_served,
    sim_llm_config,
    sim_role_config,
)
from evaluatorq.simulation.contracts import DEFAULT_EVALUATOR_NAMES, DEFAULT_MAX_TURNS, DEFAULT_RUN_NAME
from evaluatorq.simulation.reports.recommendations import SimulationRecommendationConfig
from evaluatorq.simulation.utils.run_store import auto_save_run, build_simulation_run, fetch_agent_info, write_report

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from openai import AsyncOpenAI
    from opentelemetry.trace import Span

    from evaluatorq.common.llm_client import LLMClient
    from evaluatorq.common.run_manifest import ManifestWriter
    from evaluatorq.contracts import AgentResponse, AgentTarget, LLMCallConfig, TokenUsage
    from evaluatorq.simulation.agents.base import BaseAgent
    from evaluatorq.simulation.contracts import (
        Message,
        Persona,
        Scenario,
        SimulationDatapoint,
        SimulationResult,
        SimulationRun,
    )
    from evaluatorq.simulation.evaluators.scorers import SimulationScorer, SimulationScoringConfig
    from evaluatorq.simulation.generators import FirstMessageGenerator
    from evaluatorq.simulation.hooks import SimulationHooks, SimulationRunMeta
    from evaluatorq.simulation.replay import SimulationReplay
    from evaluatorq.types import DataPoint, DataPointResult, Evaluator, EvaluatorScore

    EmitDatapoints = Callable[[list[SimulationDatapoint]], None]

logger = logging.getLogger(__name__)
_AliasValue = TypeVar('_AliasValue')

# Re-exported from here for back-compat (``simulation.__init__`` imports it from
# api); the canonical definition lives in ``simulation.exceptions``.
from evaluatorq.simulation.exceptions import SimulationDroppedError


def _resolve_run_name(*, evaluation_name: str, run_name: str | None) -> str:
    """Accept either public name without allowing conflicting labels for one run."""
    if run_name is None:
        return evaluation_name
    if evaluation_name and evaluation_name != run_name:
        raise ValueError('run_name and evaluation_name must match when both are supplied')
    return run_name


def _resolve_keyword_alias(
    *, old_name: str, old_value: _AliasValue | None, new_name: str, new_value: _AliasValue | None
) -> _AliasValue | None:
    """Accept either public keyword and reject conflicting values before starting a run."""
    if old_value is not None and new_value is not None and old_value != new_value:
        raise ValueError(f'{old_name} and {new_name} must match when both are supplied')
    return new_value if new_value is not None else old_value


def _validate_datapoint_sources(
    *,
    datapoints: list[SimulationDatapoint] | None,
    personas: list[Persona] | None,
    scenarios: list[Scenario] | None,
    dataset_id: str | None,
    experiment_id: str | None,
    experiment_run_id: str | None,
    previous_run: str | None,
) -> None:
    """Reject a call that names more than one datapoint source, or a run id without its experiment."""
    sources = [
        ('previous_run', previous_run is not None),
        ('dataset_id', dataset_id is not None),
        ('experiment_id', experiment_id is not None),
        ('datapoints', datapoints is not None),
        ('personas/scenarios', personas is not None or scenarios is not None),
    ]
    chosen = [name for name, present in sources if present]
    if len(chosen) > 1:
        raise ValueError(
            f'Pass exactly one of previous_run, dataset_id, experiment_id, datapoints, '
            f'or personas+scenarios; got: {", ".join(chosen)}'
        )
    if experiment_run_id is not None and experiment_id is None:
        raise ValueError("'experiment_run_id' requires 'experiment_id'")


async def _attach_recommendations(
    run: SimulationRun,
    config: SimulationRecommendationConfig,
    model: str,
    *,
    persisted: bool = True,
    llm_config: LLMCallConfig | None = None,
) -> None:
    """Generate remediation suggestions and attach them to ``run``.

    Best-effort, like the executive summary: a simulation without suggestions is still a
    useful simulation, so credential and LLM failures degrade to a warning. Called from
    inside the pipeline span so the analysis spans nest under the simulation root and
    carry the same run metadata.

    ``persisted=False`` means the caller keeps no copy of the run — ``simulate()`` hands
    back bare results — so the suggestions are generated, paid for and dropped. Cheap next
    to the simulation itself, but it gets a warning rather than billing in silence.
    """
    if not persisted:
        logger.warning(
            'recommendations= is on but neither save nor report is set; the suggestions will be generated and discarded'
        )
    from evaluatorq.common.llm_client import resolve_llm_client
    from evaluatorq.simulation.reports.recommendations import generate_recommendations

    resolved = None
    try:
        # Retry is owned by generate_recommendations' with_retry calls; disable
        # the SDK layer so the two budgets cannot stack.
        client = llm_config.client if llm_config is not None else None
        resolved = resolve_llm_client(client, max_retries=0)
        run.recommendations = (
            await generate_recommendations(run.results, resolved.client, model, config=config, llm_config=llm_config)
            or None
        )
    except Exception:
        logger.warning('Failed to generate remediation suggestions (results still returned)', exc_info=True)
    finally:
        if resolved is not None and resolved.owned:
            await resolved.client.close()


def _agent_key_of(target: object) -> str | None:
    """Best-effort bare agent key from an AgentTarget, or None if not an agent.

    ``ORQAgentTarget`` exposes ``.agent_key`` directly. The Responses-router
    ``OrqResponsesTarget`` (what ``agent:<key>`` actually resolves to) has no
    such attribute — it carries the key as ``config.model == 'agent/<key>'``.
    Both paths must yield the bare ``<key>`` so the run label and the
    ``fetch_agent_info`` snapshot use the real key instead of a literal 'agent'.
    """
    key = getattr(target, 'agent_key', None)
    if key:
        return key
    model = getattr(getattr(target, 'config', None), 'model', None)
    if isinstance(model, str) and model.startswith('agent/'):
        return model.removeprefix('agent/') or None
    return None


# Method names inspected for the sync-hook deprecation nudge. Fired per user
# child BEFORE composing — once composed, the async CompositeSimulationHooks
# would mask a sync child from the runner's own (now-redundant) check.
_SIM_HOOK_METHOD_NAMES: tuple[str, ...] = (
    'on_confirm',
    'on_run_start',
    'on_stage_start',
    'on_stage_end',
    'on_generate_inputs_ready',
    'on_datapoint_start',
    'on_turn_complete',
    'on_datapoint_complete',
    'on_evaluator_complete',
    'on_datapoint_error',
    'on_run_complete',
)


def _compose_sim_hooks(
    hooks: SimulationHooks | Sequence[SimulationHooks] | None,
    *,
    save: bool,
    run_id: str,
    run_name: str,
    report_path: str | Path | None,
) -> tuple[SimulationHooks, ManifestWriter | None]:
    """Compose user hooks (+ manifest) once, at the outer entry point.

    Normalises ``hooks`` to a list, warns per sync child, then builds one
    ``CompositeSimulationHooks``. When ``save`` is set, a fresh
    ``ManifestWriter`` is minted and its ``ManifestStageHooks`` registered
    FIRST so stage status is durable before any user hook runs; the raw writer
    is returned alongside for the runner's terminal ``complete``/``cancel``/
    ``fail`` calls (§4.5). When not saving there is no manifest (``None``).

    Preserves today's default: with no user hooks a ``DefaultHooks()`` is still
    composed in, so the confirm-plan log + completion summary aren't lost.
    """
    from evaluatorq.common.hook_compose import compose_run_hooks
    from evaluatorq.simulation.hooks import CompositeSimulationHooks, DefaultHooks, ManifestStageHooks

    def _make_manifest() -> ManifestWriter:
        from evaluatorq.common.run_manifest import start_manifest
        from evaluatorq.simulation.utils.run_store import get_sim_runs_dir

        manifest_runs_dir = Path(report_path).parent if report_path is not None else get_sim_runs_dir()
        return start_manifest(
            run_id=run_id,
            surface='sim',
            run_name=run_name,
            runs_dir=manifest_runs_dir,
        )

    composed, manifest_writer = compose_run_hooks(
        hooks,
        method_names=_SIM_HOOK_METHOD_NAMES,
        composite_cls=CompositeSimulationHooks,
        default_hooks_factory=DefaultHooks,
        manifest_factory=_make_manifest if save else None,
        manifest_hook_factory=ManifestStageHooks,
    )
    return composed, manifest_writer


async def simulate(
    *,
    evaluation_name: str = '',
    run_name: str | None = None,
    target: str | Callable[[list[Message]], str | Awaitable[str]] | AgentTarget | None = None,
    personas: list[Persona] | None = None,
    scenarios: list[Scenario] | None = None,
    datapoints: list[SimulationDatapoint] | None = None,
    dataset_id: str | None = None,
    experiment_id: str | None = None,
    experiment_run_id: str | None = None,
    memory_entity_id: str | None = None,
    previous_run: str | None = None,
    max_turns: int | None = None,
    repetitions: int | None = None,
    llm_config: LLMCallConfig | None = None,
    evaluator_names: list[str] | None = None,
    scoring: SimulationScoringConfig | None = None,
    datapoint_parallelism: int | None = None,
    llm_parallelism: int | None = None,
    parallelism: int | None = None,
    target_agent_timeout_ms: int = DEFAULT_TARGET_AGENT_TIMEOUT_MS,
    max_target_retries: int = DEFAULT_MAX_TARGET_RETRIES,
    target_reasoning_effort: str | None = None,
    max_tool_result_chars: int = DEFAULT_MAX_TOOL_RESULT_CHARS,
    per_simulation_timeout_s: float | None = None,
    user_simulator: BaseAgent | None = None,
    judge: BaseAgent | None = None,
    hooks: SimulationHooks | Sequence[SimulationHooks] | None = None,
    generation_client: LLMClient | None = None,
    upload_results: bool = True,
    evaluation_description: str | None = None,
    experiment_description: str | None = None,
    orq_results_path: str | None = None,
    orq_folder_path: str | None = None,
    exit_on_failure: bool | None = None,
    raise_on_execution_failure: bool | None = None,
    save: SaveMode = SaveMode.NONE,
    report: str | Path | None = None,
    report_path: str | Path | None = None,
    executive_summary: bool = True,
    recommendations: bool | SimulationRecommendationConfig = True,
) -> list[SimulationResult]:
    """Run agent simulations through the evaluatorq() framework.

    Builds simulation Datapoints (cartesian persona x scenario when needed),
    wraps them as evaluatorq ``DataPoint``s, and delegates execution,
    parallelism, tracing, results display, and (by default) upload to
    ``evaluatorq()``. Returns the raw ``SimulationResult`` list so existing
    callers continue to work.

    Args:
        evaluation_name: Existing label for this simulation run; equivalent to ``run_name``.
        run_name: Optional label for this simulation run, its results, and traces. When both names
            are supplied, they must match.
        target: The agent under test. Accepts a ``str`` (``"agent:<key>"`` or bare
            ``"<key>"`` → hosted Orq agent via the Responses router;
            ``"deployment:<key>"`` → Orq deployment), an ``AgentTarget``
            instance (routed to the runner's ``target_agent`` path; speaks
            ``respond(messages)``), or a callable that receives the conversation
            history and returns the agent's response.
        user_simulator: Pre-constructed ``BaseAgent`` to drive the user side.
            When omitted a default ``UserSimulatorAgent`` is built from
            ``llm_config``, which drives the user-simulator, the judge, and the
            datapoint generators. An injected agent arrives already built,
            so ``llm_config`` does not reach it — the runner warns once when
            you set both.
        judge: Pre-constructed ``BaseAgent`` used to evaluate each turn. Same
            ``llm_config`` caveat as ``user_simulator`` above.
        llm_config: Full ``LLMCallConfig`` for every simulation-side LLM call —
            five roles: the user simulator, the judge, the persona / scenario /
            first-message generators, the recommendations pass and the executive
            summary. Never the target under test: that is the thing being
            measured, and it is configured where it is constructed. It is the
            only place the simulation-side model is named
            (``model``, ``temperature``, ``reasoning_effort``, ``timeout_ms``,
            ``extra_body``). Only the fields you set take effect, so an unset
            ``temperature`` still means the parameter is omitted from the request.
            With no ``model`` set, the judge runs on the smart model role and
            every other role on the fast one; a ``model`` set here applies to
            all five. Three fields are narrower. ``max_tokens``: the two agents and the
            executive summary read it, while the generators and the
            recommendations pass size their own budget from the item count.
            ``api`` and ``retry_count``: the two agents read them, every other
            role owns both itself. A role logs which of the three it ignored
            rather than dropping it silently.
        datapoint_parallelism: Maximum number of concurrent simulations (tasks).
            Defaults to 10.
        llm_parallelism: Ceiling on in-flight LLM requests for the whole
            run, counted per request rather than per simulation. Defaults to
            10; -1 disables it. Set this, not ``datapoint_parallelism``, against a provider
            concurrency limit: one simulation issues a request per turn per
            agent, so ``datapoint_parallelism`` cannot be sized against one.
            Covers the user simulator, the judge and datapoint generation; a
            target's own calls are not counted.
        parallelism: Deprecated alias for ``datapoint_parallelism``.
        target_agent_timeout_ms: Per-call timeout for the target under test.
            Defaults to 240s. Raise this for a slow self-hosted target —
            ``EVALUATORQ_LLM_TIMEOUT_S`` only bounds the simulator's own
            (user-simulator / judge) LLM calls, not the target.
        max_target_retries: Retries after a failed target call. Defaults to 2.
        target_reasoning_effort: Reasoning effort pinned on the agent under
            test (``agent:<key>`` / bare ``<key>`` targets only). ``None``
            (the default) leaves the provider default. The simulation
            counterpart of red team's ``LLMConfig.target_reasoning_effort`` —
            pass this to measure the same agent config red teaming pinned.
        max_tool_result_chars: Cap on each tool result shown to the user
            simulator for a tool-only turn. Defaults to 500. For a tool-heavy
            agent this silently shapes what the simulated user reacts to (and
            what the judge, scoring the same transcript, sees) — raise it if a
            tool result is being cut before its relevant content.
        per_simulation_timeout_s: Overall wall-clock bound for one datapoint's
            simulation (all turns, target + user-simulator + judge calls
            included). ``None`` (the default) leaves no bound beyond the
            per-call timeouts (``target_agent_timeout_ms``, the simulator's
            own LLM timeout) — a stalled conversation is otherwise unbounded,
            since ``simulate()`` runs one datapoint per row rather than
            through ``SimulationRunner.run_batch``'s own timeout. Set this to
            cap a single stuck conversation instead of the whole run.
        hooks: Optional ``SimulationHooks`` for run/datapoint/turn lifecycle
            events. Sync or async; ``async def`` is preferred (a sync hook
            works but emits a one-time ``DeprecationWarning``). Defaults to
            ``DefaultHooks`` (loguru baseline).
        generation_client: Optional pre-built ``AsyncOpenAI`` (or Anthropic SDK client) used for datapoint
            generation (first-message). When omitted, generation falls back to
            the same env-based provider resolution as
            `generate_and_simulate`; see `evaluatorq.common.llm_client.resolve_llm_client` for provider precedence.
        dataset_id: When set, fetch simulation datapoints from the named Orq
            dataset instead of taking them inline. Mutually exclusive with
            ``datapoints``, ``personas``, ``scenarios``. Each dataset row's
            ``inputs`` must already match one of the simulation input shapes
            (``datapoint`` / ``persona`` + ``scenario`` / etc.).
        experiment_id: When set, fetch simulation datapoints from the named Orq
            experiment's rows instead of taking them inline (direct mode of
            "experiments as input"). Same mutual exclusivity and row-shape
            rules as ``dataset_id``; rows uploaded by a previous simulation
            run round-trip as-is. Requires ``ORQ_API_KEY``. To generate *new*
            datapoints seeded by an experiment instead, see
            `evaluatorq.simulation.extend_from_experiment`.
        experiment_run_id: A specific run (manifest) of ``experiment_id`` to
            load. Latest run when omitted. Only valid with ``experiment_id``.
        memory_entity_id: Memory ``entity_id`` sent with every call to an
            ``agent:<key>`` (or bare ``<key>``) target. The Responses router
            requires a memory scope when the target agent has a memory store
            attached; pass this to run against a specific (e.g. seeded) entity.
            When omitted, a fresh id is minted per conversation so memory-backed
            agents work out of the box and parallel conversations never share
            memory. One explicit id is shared across the run's conversations.
            Only valid for string agent targets.
        max_turns: Cap on conversation turns. Defaults to 10, or — when
            replaying via ``previous_run`` — to the cap the replayed run used.
            An explicit value always wins.
        repetitions: How many separate conversations to run for each case.
            Defaults to 1, or — when replaying via ``previous_run`` — to the
            count the replayed run used. An explicit value always wins. Every
            repetition is a fresh conversation with the same persona,
            scenario, opening message and criteria, so the results show how
            much the outcome varies from run to run. It does not create more
            cases and it does not repeat the judge call. The run holds
            ``cases x repetitions`` results; each result's ``metadata``
            carries ``base_datapoint_id`` and ``repetition_index``. With more than
            one repetition, a case id must not already end in ``#r<digits>``.
        previous_run: Replay a saved run instead of building new cases. Accepts
            a run's file name, its run id (full or an unambiguous 8+ character
            prefix), a path to a saved run JSON, or ``"latest"``, resolved
            against ``.evaluatorq/sim-runs/``. The stored personas, scenarios,
            and first messages are re-used verbatim — no generation, no dataset
            fetch — so only the target and evaluators change between runs.
            Mutually exclusive with ``datapoints``, ``dataset_id``,
            ``experiment_id``, and ``personas``/``scenarios``.
        upload_results: When ``True`` (the default) and ``ORQ_API_KEY`` is set,
            results are uploaded to the Orq platform as an experiment. Pass
            ``False`` to suppress the upload (e.g. for local-only runs).
        experiment_description: Optional human-readable note passed straight
            through to ``evaluatorq(description=...)`` and shown as the
            experiment's description in the Orq UI. Pure metadata — nothing
            branches on it, and it only matters when results are uploaded
            (``upload_results=True``). Leave ``None`` for local-only runs.
        evaluation_description: Existing alias for ``experiment_description``.
        orq_folder_path: Optional Orq folder path (e.g. ``"MyProject/MyFolder"``).
        orq_results_path: Existing alias for ``orq_folder_path``.
        raise_on_execution_failure: When ``True`` (the default), raise if any
            datapoint failed to produce a conversation — *dropped* (a job raised
            with no result cached) or ended in ``error``/``timeout`` — by raising
            ``SimulationDroppedError`` from ``simulate()`` itself (the "CI gating
            for free" benefit). Scorer verdicts (``pass_``, e.g. goal not
            achieved) are reporting only and never raise: an
            underperforming but otherwise healthy run still returns its results.
            Pass ``False`` for interactive / exploratory runs where a dead row
            should surface as a warning + error metadata instead.
        exit_on_failure: Existing alias for ``raise_on_execution_failure``.
        save: ``SaveMode.FINAL`` persists the completed run to the local run store
            (``.evaluatorq/sim-runs/`` unless ``report_path`` is set). Unlike the CLI
            (which auto-saves to ``.evaluatorq/sim-runs/`` by default), the SDK
            defaults to ``SaveMode.NONE`` — the caller opts in. ``SaveMode.DETAIL``
            raises ``ValueError``. ``True`` and ``False`` still work but are deprecated.
        report_path: Optional path for the full SimulationRun report JSON
            (results + scorer averages + metadata), written with ``SaveMode.FINAL``.
            When omitted and ``save`` is ``SaveMode.FINAL``, the run is auto-saved under
            ``.evaluatorq/sim-runs/``.
        report: Existing alias for ``report_path``.
        executive_summary: When ``True`` (the default), generate the LLM
            narrative summary and store it on the returned run — and in any
            saved file — so the dashboard shows saved prose instead of the
            computed fallback sentence. Best-effort: no-op without LLM creds.
            Set ``False`` to skip the extra LLM call.
        scoring: Policy knobs for the two built-in scorers that make a judgement
            call: ``turn_efficiency`` (how many turns the goal took) and
            ``conversation_quality`` (the weighted composite of the other three).
            ``None`` — the default — uses the shipped values, so behaviour is
            unchanged. Pass a ``SimulationScoringConfig`` to move the turn-count
            cliffs (a task that legitimately needs many turns is otherwise
            penalised) or to reweight the composite. See
            ``SimulationScoringConfig`` for what each field means.
        recommendations: Generate per-result remediation suggestions and store
            them on the run — and in any saved file. On by default, matching
            ``red_team()`` and the CLI. The returned ``SimulationResult`` list has
            nowhere to carry them, so without ``save``/``report`` they are
            generated and discarded with a warning; pass ``False`` to skip the
            extra LLM call. ``True`` uses ``SimulationRecommendationConfig()``
            defaults, a config instance tunes the trigger thresholds and prompt
            budgets. Best-effort, like the summary: no-op without LLM creds.

    Usage:

    ```python
    import asyncio

    from evaluatorq.simulation import CommunicationStyle, Criterion, Persona, Scenario, simulate

    persona = Persona(
        name='Impatient Customer',
        patience=0.2,
        assertiveness=0.8,
        politeness=0.4,
        technical_level=0.3,
        communication_style=CommunicationStyle.terse,
        background='Wants a refund urgently',
    )
    scenario = Scenario(
        name='Refund',
        goal='Get a full refund',
        criteria=[Criterion(description='Agent asks for order details', type='must_happen')],
    )


    async def support_agent(messages: list) -> str:
        return 'Thanks for reaching out. How can I assist you today?'


    async def main() -> None:
        results = await simulate(
            run_name='basic-simulation-example',
            target=support_agent,
            personas=[persona],
            scenarios=[scenario],
            max_turns=6,
            evaluator_names=['goal_achieved', 'criteria_met'],
        )
        print(f'{sum(r.goal_achieved for r in results)}/{len(results)} reached the goal')


    asyncio.run(main())
    ```
    """
    run_name = _resolve_run_name(evaluation_name=evaluation_name, run_name=run_name)
    experiment_description = _resolve_keyword_alias(
        old_name='evaluation_description',
        old_value=evaluation_description,
        new_name='experiment_description',
        new_value=experiment_description,
    )
    orq_folder_path = _resolve_keyword_alias(
        old_name='orq_results_path',
        old_value=orq_results_path,
        new_name='orq_folder_path',
        new_value=orq_folder_path,
    )
    raise_on_execution_failure = _resolve_keyword_alias(
        old_name='exit_on_failure',
        old_value=exit_on_failure,
        new_name='raise_on_execution_failure',
        new_value=raise_on_execution_failure,
    )
    report_path = _resolve_keyword_alias(
        old_name='report',
        old_value=report,
        new_name='report_path',
        new_value=report_path,
    )

    datapoint_parallelism = resolve_datapoint_parallelism(datapoint_parallelism, parallelism, caller='simulate')
    run = await _simulate_run(
        run_name=run_name,
        target=target,
        personas=personas,
        scenarios=scenarios,
        datapoints=datapoints,
        dataset_id=dataset_id,
        experiment_id=experiment_id,
        experiment_run_id=experiment_run_id,
        memory_entity_id=memory_entity_id,
        previous_run=previous_run,
        max_turns=max_turns,
        repetitions=repetitions,
        llm_config=llm_config,
        evaluator_names=evaluator_names,
        scoring=scoring,
        datapoint_parallelism=datapoint_parallelism,
        llm_parallelism=llm_parallelism,
        target_agent_timeout_ms=target_agent_timeout_ms,
        max_target_retries=max_target_retries,
        target_reasoning_effort=target_reasoning_effort,
        max_tool_result_chars=max_tool_result_chars,
        per_simulation_timeout_s=per_simulation_timeout_s,
        user_simulator=user_simulator,
        judge=judge,
        hooks=hooks,
        generation_client=generation_client,
        upload_results=upload_results,
        experiment_description=experiment_description,
        orq_folder_path=orq_folder_path,
        raise_on_execution_failure=raise_on_execution_failure,
        save=resolve_save_mode(save=save, allow_detail=False) == SaveMode.FINAL,
        report_path=report_path,
        executive_summary=executive_summary,
        recommendations=recommendations,
    )
    return run.results


async def _simulate_run(
    *,
    run_name: str | None = None,
    target: str | Callable[[list[Message]], str | Awaitable[str]] | AgentTarget | None = None,
    personas: list[Persona] | None = None,
    scenarios: list[Scenario] | None = None,
    datapoints: list[SimulationDatapoint] | None = None,
    dataset_id: str | None = None,
    experiment_id: str | None = None,
    experiment_run_id: str | None = None,
    memory_entity_id: str | None = None,
    previous_run: str | None = None,
    max_turns: int | None = None,
    repetitions: int | None = None,
    llm_config: LLMCallConfig | None = None,
    evaluator_names: list[str] | None = None,
    scoring: SimulationScoringConfig | None = None,
    datapoint_parallelism: int | None = None,
    llm_parallelism: int | None = None,
    target_agent_timeout_ms: int = DEFAULT_TARGET_AGENT_TIMEOUT_MS,
    max_target_retries: int = DEFAULT_MAX_TARGET_RETRIES,
    target_reasoning_effort: str | None = None,
    max_tool_result_chars: int = DEFAULT_MAX_TOOL_RESULT_CHARS,
    per_simulation_timeout_s: float | None = None,
    user_simulator: BaseAgent | None = None,
    judge: BaseAgent | None = None,
    hooks: SimulationHooks | Sequence[SimulationHooks] | None = None,
    generation_client: LLMClient | None = None,
    upload_results: bool = True,
    experiment_description: str | None = None,
    orq_folder_path: str | None = None,
    raise_on_execution_failure: bool | None = None,
    save: bool = False,
    report_path: str | Path | None = None,
    executive_summary: bool = False,
    recommendations: bool | SimulationRecommendationConfig = False,
) -> SimulationRun:
    """Internal counterpart of `simulate` that returns the full ``SimulationRun``.

    Same keyword-only signature as `simulate` (which is a thin
    ``.results`` unwrapper around this). Exists so callers that need the full
    run (e.g. the CLI, for its experiment URL / executive summary / save
    plumbing) don't have to rebuild it from the results list.
    """
    from evaluatorq.simulation.exceptions import SimulationCancelledError
    from evaluatorq.simulation.tracing import with_simulation_span
    from evaluatorq.tracing.setup import flush_tracing, init_tracing_if_needed

    await init_tracing_if_needed()

    run_name = run_name or ''
    datapoint_parallelism = DEFAULT_DATAPOINT_PARALLELISM if datapoint_parallelism is None else datapoint_parallelism
    raise_on_execution_failure = True if raise_on_execution_failure is None else raise_on_execution_failure

    # Mint the run id + manifest at the outer entry so the same id flows to the
    # manifest and to _simulate_core's experiment linking, and so the manifest
    # brackets the whole run (bare simulate has only the SIMULATE stage — no
    # GENERATE phase). Minted before the span opens so it can be stamped as a
    # span attribute rather than set after the fact.
    resolved_llm_config = sim_llm_config(llm_config)
    # The generator writes first messages for persona x scenario runs, the summary and the recommendations.
    require_sim_models_served(
        resolved_llm_config,
        generation_client=generation_client,
        user_simulator=user_simulator,
        judge=judge,
        generating=datapoints is None or executive_summary or bool(recommendations),
    )
    if repetitions is not None:
        check_repetitions(repetitions)
    run_id = uuid.uuid4().hex

    try:
        async with with_simulation_span(
            'Evaluatorq - Agent Simulation',
            {
                'orq.simulation.evaluation_name': run_name,
                # max_turns is None until _simulate_core resolves it (an explicit
                # value, else a replayed run's cap, else the default), and
                # set_span_attrs drops None — so the resolved value is stamped
                # there rather than guessed here.
                'orq.simulation.parallelism': datapoint_parallelism,
            },
        ) as pipeline_span:
            # Compose once; the manifest hook is registered first, and the raw
            # writer is retained for terminal complete/cancel/fail calls. The
            # run-id bind is what reaches every LLM call — a ContextVar set here
            # is visible to the nested evaluatorq() and copied into child tasks.
            with (
                _evaluatorq_run_scope(run_id, pipeline_span),
                evaluatorq_pipeline('agent_simulation'),
                llm_concurrency_limit(llm_parallelism),
            ):
                composed_hooks, manifest_writer = _compose_sim_hooks(
                    hooks,
                    save=save,
                    run_id=run_id,
                    run_name=run_name or DEFAULT_RUN_NAME,
                    report_path=report_path,
                )
                # Outer manifest guard (FIX 1): _simulate_core owns the terminal
                # transition, but any failure between manifest creation and
                # _simulate_core (e.g. building SimulationConfig) would otherwise
                # leave the manifest stuck 'running'. Terminal calls are idempotent,
                # so this composes safely with _simulate_core's own finalization.
                try:
                    config = SimulationConfig(
                        run_name=run_name,
                        target=target,
                        personas=personas,
                        scenarios=scenarios,
                        datapoints=datapoints,
                        dataset_id=dataset_id,
                        experiment_id=experiment_id,
                        experiment_run_id=experiment_run_id,
                        memory_entity_id=memory_entity_id,
                        previous_run=previous_run,
                        max_turns=max_turns,
                        repetitions=repetitions,
                        llm_config=resolved_llm_config,
                        evaluator_names=evaluator_names,
                        scoring=scoring,
                        datapoint_parallelism=datapoint_parallelism,
                        target_agent_timeout_ms=target_agent_timeout_ms,
                        max_target_retries=max_target_retries,
                        target_reasoning_effort=target_reasoning_effort,
                        max_tool_result_chars=max_tool_result_chars,
                        per_simulation_timeout_s=per_simulation_timeout_s,
                        user_simulator=user_simulator,
                        judge=judge,
                        generation_client=generation_client,
                        upload_results=upload_results,
                        experiment_description=experiment_description,
                        orq_folder_path=orq_folder_path,
                        raise_on_execution_failure=raise_on_execution_failure,
                        save=save,
                        report_path=report_path,
                        executive_summary=executive_summary,
                        recommendations=resolve_recommendations(recommendations, SimulationRecommendationConfig),
                        hooks=composed_hooks,
                    )
                    return await _simulate_core(
                        config=config,
                        caller='simulate',
                        pipeline_span=pipeline_span,
                        run_id=run_id,
                        manifest_writer=manifest_writer,
                    )
                except SimulationCancelledError:
                    if manifest_writer is not None:
                        manifest_writer.cancel()
                    raise
                except BaseException as exc:
                    if manifest_writer is not None:
                        manifest_writer.fail(str(exc) or type(exc).__name__)
                    raise
    finally:
        await flush_tracing()


async def generate_and_simulate(
    *,
    evaluation_name: str = '',
    run_name: str | None = None,
    agent_description: str | None = None,
    target: str | Callable[[list[Message]], str | Awaitable[str]] | AgentTarget | None = None,
    memory_entity_id: str | None = None,
    num_personas: int = 5,
    num_scenarios: int = 5,
    edge_case_percentage: float | None = None,
    persona_seeds: list[str] | None = None,
    scenario_seeds: list[str] | None = None,
    generation_instructions: str = '',
    max_turns: int | None = None,
    repetitions: int | None = None,
    llm_config: LLMCallConfig | None = None,
    evaluator_names: list[str] | None = None,
    scoring: SimulationScoringConfig | None = None,
    datapoint_parallelism: int | None = None,
    llm_parallelism: int | None = None,
    parallelism: int | None = None,
    target_agent_timeout_ms: int = DEFAULT_TARGET_AGENT_TIMEOUT_MS,
    max_target_retries: int = DEFAULT_MAX_TARGET_RETRIES,
    target_reasoning_effort: str | None = None,
    max_tool_result_chars: int = DEFAULT_MAX_TOOL_RESULT_CHARS,
    per_simulation_timeout_s: float | None = None,
    user_simulator: BaseAgent | None = None,
    judge: BaseAgent | None = None,
    hooks: SimulationHooks | Sequence[SimulationHooks] | None = None,
    generation_client: LLMClient | None = None,
    upload_results: bool = True,
    evaluation_description: str | None = None,
    experiment_description: str | None = None,
    orq_results_path: str | None = None,
    orq_folder_path: str | None = None,
    exit_on_failure: bool | None = None,
    raise_on_execution_failure: bool | None = None,
    emit_datapoints: EmitDatapoints | None = None,
    save: SaveMode = SaveMode.NONE,
    report: str | Path | None = None,
    report_path: str | Path | None = None,
    executive_summary: bool = True,
    recommendations: bool | SimulationRecommendationConfig = True,
) -> list[SimulationResult]:
    """Generate personas/scenarios, then run simulations via evaluatorq().

    ``run_name`` labels the run, its results, and traces. The existing ``evaluation_name`` keyword
    remains equivalent; if both are supplied, their values must match.

    Accepts the same ``target`` shapes as `simulate` — a plain callable,
    an ``AgentTarget`` instance, or a string (``"agent:<key>"`` / bare ``"<key>"``
    for a hosted Orq agent, ``"deployment:<key>"`` for the Orq deployment bridge).
    ``memory_entity_id`` mirrors `simulate` too: it is sent as the memory
    scope with every call to a string agent target (``agent:<key>`` or bare
    ``<key>``), for agents with a memory store attached. When omitted, a fresh
    per-target id is minted so memory-backed agents still work out of the box.
    Persona/scenario/first-message generation resolves its provider via
    the shared factory: an injected ``generation_client``, then ``llm_config.client``, then the environment
    (see `evaluatorq.common.llm_client.resolve_llm_client` for provider precedence). No API key is
    needed when a client is injected.
    ``llm_config`` drives persona/scenario/first-message generation, the
    user-simulator, and the judge — the model name and anything beyond it
    (temperature, reasoning effort, timeouts) on those same calls; see
    `simulate` for the full semantics. ``upload_results`` defaults to ``True``; set
    it to ``False`` to skip uploading the final experiment. ``raise_on_execution_failure``
    defaults to ``True``; see `simulate` for the full semantics of the
    CI-gate behaviour and how to opt out. ``hooks`` mirrors `simulate`;
    note the ``on_confirm`` gate fires AFTER persona/scenario/first-message
    generation, so those generation tokens are already spent when the gate is
    consulted. ``agent_description`` takes precedence when supplied. Otherwise,
    an ``agent:<key>`` target (or bare agent key) resolves its description from
    Orq; other targets must provide ``agent_description``. A missing or blank
    description from both sources raises ``ValueError`` before generation begins.

    ``datapoint_parallelism``: Maximum number of concurrent simulations (tasks).
    Defaults to 10. ``llm_parallelism`` bounds concurrent LLM requests instead —
    see `simulate` for the full distinction. ``parallelism`` is a deprecated
    alias for ``datapoint_parallelism``.

    ``target_agent_timeout_ms`` / ``max_target_retries`` / ``target_reasoning_effort``:
    same knobs as `simulate` — see its docstring. Threaded straight through to the
    generated simulate stage.

    ``edge_case_percentage``: Fraction of generated personas/scenarios that are
    edge cases, applied to both dimensions. ``None`` (the default) leaves each
    generator's own default (0.2 for personas, 0.3 for scenarios). Only affects
    the auto-generated portion of a dimension — a seeded persona/scenario
    (``persona_seeds`` / ``scenario_seeds``) never gets edge-case padding.
    Must be between 0 and 1; the count is rounded down, and an out-of-range
    value raises ``ValueError`` before anything is generated.

    ``persona_seeds`` / ``scenario_seeds``: Archetype seeds (e.g. ``"angry
    retiree"``) that steer a dimension — one persona/scenario per seed, LLM-
    fleshed out — instead of auto-generating ``num_personas`` / ``num_scenarios``
    for it. The other dimension still auto-generates; seeded x auto still
    crosses into the full grid. See `generate` for the full semantics.

    ``generation_instructions``: Free-text steer applied to every generated
    persona AND scenario (e.g. ``"enterprise B2B buyers, frustrated, replying
    in German"``). Unlike a seed — which names one archetype and fans out to one
    object — this stacks on top of the whole batch and composes with seeds and
    ``edge_case_percentage``. Empty string (the default) leaves the built-in
    prompts unchanged. To steer personas and scenarios differently, call
    `generate_personas` / `generate_scenarios` separately.

    ``experiment_description``: Optional human-readable note passed straight
    through to the uploaded experiment (shown as its description in the Orq UI).
    Pure metadata — nothing branches on it, and it only matters when
    ``upload_results`` is ``True``. Leave ``None`` for local-only runs.
    ``orq_folder_path``: Optional folder path for uploaded results in Orq.
    ``evaluation_description`` and ``orq_results_path`` remain equivalent aliases.
    Supplying both names for one option requires matching values.

    ``emit_datapoints``: Optional callback invoked with the generated datapoints
    before simulation — used by the CLI's ``--datapoints`` to persist the
    exact inputs.

    ``save``: ``SaveMode.FINAL`` persists the completed run to the local run store
    (``.evaluatorq/sim-runs/`` unless ``report_path`` is set). Unlike the CLI (which
    auto-saves to ``.evaluatorq/sim-runs/`` by default), the SDK defaults to
    ``SaveMode.NONE`` — the caller opts in. ``SaveMode.DETAIL`` raises ``ValueError``.
    ``True`` and ``False`` still work but are deprecated.

    ``report_path``: Optional path for the full SimulationRun report JSON
    (results + scorer averages + metadata), written with ``SaveMode.FINAL``.
    When omitted and ``save`` is ``SaveMode.FINAL``, the run is auto-saved under
    ``.evaluatorq/sim-runs/``.
    ``report`` remains an equivalent alias.
    ``exit_on_failure`` remains an alias for ``raise_on_execution_failure``.

    ``executive_summary``: When ``True`` (the default), generate the LLM
    narrative summary and store it on the returned run — and in any saved file.
    Best-effort: no-op without LLM creds. Set ``False`` to skip the LLM call.

    ``scoring``: Policy knobs for the ``turn_efficiency`` / ``conversation_quality``
    scorers — turn-count cliffs, decay, floor, and the composite weights. ``None``
    (the default) uses the shipped values. See ``SimulationScoringConfig``.

    ``recommendations``: Generate per-result remediation suggestions and store
    them on the run. On by default, matching ``red_team()`` and the CLI. The
    returned ``SimulationResult`` list has nowhere to carry them, so without
    ``save``/``report`` they are generated and discarded with a warning; pass
    ``False`` to skip the extra LLM call. ``True`` for defaults, a
    ``SimulationRecommendationConfig`` to tune. Best-effort: no-op without LLM creds.

    Usage:

    ```python
    import asyncio

    from evaluatorq.simulation import generate_and_simulate


    async def main() -> None:
        results = await generate_and_simulate(
            run_name='support-agent-sim',
            target='agent:my-support-agent',  # hosted Orq agent, routed via ORQ_API_KEY
            agent_description=(
                'Customer support agent for an e-commerce store; handles refunds, orders, and product questions.'
            ),
            num_personas=3,
            num_scenarios=4,  # -> 12 persona x scenario simulations
            max_turns=6,
            evaluator_names=['goal_achieved', 'criteria_met'],
        )
        passed = sum(r.goal_achieved for r in results)
        print(f'Pass rate: {passed}/{len(results)}')


    asyncio.run(main())
    ```
    """
    run_name = _resolve_run_name(evaluation_name=evaluation_name, run_name=run_name)
    experiment_description = _resolve_keyword_alias(
        old_name='evaluation_description',
        old_value=evaluation_description,
        new_name='experiment_description',
        new_value=experiment_description,
    )
    orq_folder_path = _resolve_keyword_alias(
        old_name='orq_results_path',
        old_value=orq_results_path,
        new_name='orq_folder_path',
        new_value=orq_folder_path,
    )
    raise_on_execution_failure = _resolve_keyword_alias(
        old_name='exit_on_failure',
        old_value=exit_on_failure,
        new_name='raise_on_execution_failure',
        new_value=raise_on_execution_failure,
    )
    report_path = _resolve_keyword_alias(
        old_name='report',
        old_value=report,
        new_name='report_path',
        new_value=report_path,
    )
    datapoint_parallelism = resolve_datapoint_parallelism(
        datapoint_parallelism, parallelism, caller='generate_and_simulate'
    )
    run = await _generate_and_simulate_run(
        run_name=run_name,
        agent_description=agent_description,
        target=target,
        memory_entity_id=memory_entity_id,
        num_personas=num_personas,
        num_scenarios=num_scenarios,
        edge_case_percentage=edge_case_percentage,
        persona_seeds=persona_seeds,
        scenario_seeds=scenario_seeds,
        generation_instructions=generation_instructions,
        max_turns=max_turns,
        repetitions=repetitions,
        llm_config=llm_config,
        evaluator_names=evaluator_names,
        scoring=scoring,
        datapoint_parallelism=datapoint_parallelism,
        llm_parallelism=llm_parallelism,
        target_agent_timeout_ms=target_agent_timeout_ms,
        max_target_retries=max_target_retries,
        target_reasoning_effort=target_reasoning_effort,
        max_tool_result_chars=max_tool_result_chars,
        per_simulation_timeout_s=per_simulation_timeout_s,
        user_simulator=user_simulator,
        judge=judge,
        hooks=hooks,
        generation_client=generation_client,
        upload_results=upload_results,
        experiment_description=experiment_description,
        orq_folder_path=orq_folder_path,
        raise_on_execution_failure=raise_on_execution_failure,
        emit_datapoints=emit_datapoints,
        save=resolve_save_mode(save=save, allow_detail=False) == SaveMode.FINAL,
        report_path=report_path,
        executive_summary=executive_summary,
        recommendations=recommendations,
    )
    return run.results


async def _generate_datapoints_inner(
    *,
    caller: str,
    agent_description: str,
    num_personas: int,
    num_scenarios: int,
    llm_config: LLMCallConfig,
    generation_client: LLMClient | None = None,
    hooks: SimulationHooks | None = None,
    persona_seeds: list[str] | None = None,
    scenario_seeds: list[str] | None = None,
    edge_case_percentage: float | None = None,
    generation_instructions: str = '',
) -> tuple[list[SimulationDatapoint], AsyncOpenAI, bool, TokenUsage | None]:
    """Shared generation trio: personas/scenarios + first-message datapoints.

    Builds one shared generation client (mirrors the pattern both callers
    used inline) and runs the two-step pipeline shared by `generate`
    and `_generate_and_simulate_run`: ``_generate_personas_scenarios``
    followed by ``_resolve_or_generate_datapoints``, with the
    ``on_generate_inputs_ready`` hook fired in between exactly as both
    callers previously did inline. Must be called from inside the caller's
    own tracing span so child spans nest correctly (span nesting is
    implicit via OTel contextvars).

    Returns ``(datapoints, gen_client, gen_owned, generation_usage)``. Callers
    own closing the client: `generate` has no further use for it and closes it
    right away, while `_generate_and_simulate_run` keeps it open to pass
    into ``SimulationConfig.generation_client`` for the simulate stage and
    closes it only after ``_simulate_core`` returns. On any exception raised
    from within this helper (before the client is handed back to the
    caller), the client is closed here so it can't leak. ``generation_usage``
    is the persona+scenario cost from `_generate_personas_scenarios` (``None``
    if nothing was billed); first-message generation cost is not included.
    """
    from evaluatorq.common.async_utils import await_maybe
    from evaluatorq.openresponses.client import build_simulation_client
    from evaluatorq.simulation.hooks import DefaultHooks

    gen_client, gen_owned = build_simulation_client(generation_client or llm_config.client, max_retries=0)
    try:
        gen_hooks = hooks or DefaultHooks()
        gen_personas, gen_scenarios, generation_usage = await _generate_personas_scenarios(
            agent_description=agent_description,
            num_personas=num_personas,
            num_scenarios=num_scenarios,
            llm_config=llm_config,
            generation_client=gen_client,
            persona_seeds=persona_seeds,
            scenario_seeds=scenario_seeds,
            edge_case_percentage=edge_case_percentage,
            generation_instructions=generation_instructions,
        )
        await await_maybe(gen_hooks.on_generate_inputs_ready(len(gen_personas), len(gen_scenarios)))

        datapoints = await _resolve_or_generate_datapoints(
            caller=caller,
            datapoints=None,
            personas=gen_personas,
            scenarios=gen_scenarios,
            dataset_id=None,
            experiment_id=None,
            experiment_run_id=None,
            previous_run=None,
            llm_config=llm_config,
            generation_client=gen_client,
        )
    except BaseException:
        if gen_owned:
            await gen_client.close()
        raise
    return datapoints, gen_client, gen_owned, generation_usage


async def _generate_and_simulate_run(
    *,
    run_name: str | None = None,
    agent_description: str | None = None,
    target: str | Callable[[list[Message]], str | Awaitable[str]] | AgentTarget | None = None,
    memory_entity_id: str | None = None,
    num_personas: int = 5,
    num_scenarios: int = 5,
    edge_case_percentage: float | None = None,
    persona_seeds: list[str] | None = None,
    scenario_seeds: list[str] | None = None,
    generation_instructions: str = '',
    max_turns: int | None = None,
    repetitions: int | None = None,
    llm_config: LLMCallConfig | None = None,
    evaluator_names: list[str] | None = None,
    scoring: SimulationScoringConfig | None = None,
    datapoint_parallelism: int | None = None,
    llm_parallelism: int | None = None,
    target_agent_timeout_ms: int = DEFAULT_TARGET_AGENT_TIMEOUT_MS,
    max_target_retries: int = DEFAULT_MAX_TARGET_RETRIES,
    target_reasoning_effort: str | None = None,
    max_tool_result_chars: int = DEFAULT_MAX_TOOL_RESULT_CHARS,
    per_simulation_timeout_s: float | None = None,
    user_simulator: BaseAgent | None = None,
    judge: BaseAgent | None = None,
    hooks: SimulationHooks | Sequence[SimulationHooks] | None = None,
    generation_client: LLMClient | None = None,
    upload_results: bool = True,
    experiment_description: str | None = None,
    orq_folder_path: str | None = None,
    raise_on_execution_failure: bool | None = None,
    emit_datapoints: EmitDatapoints | None = None,
    save: bool = False,
    report_path: str | Path | None = None,
    executive_summary: bool = False,
    recommendations: bool | SimulationRecommendationConfig = False,
) -> SimulationRun:
    """Internal counterpart of `generate_and_simulate` returning the full ``SimulationRun``.

    Same keyword-only signature as `generate_and_simulate` (which is a
    thin ``.results`` unwrapper around this). See `_simulate_run` for
    why this split exists.
    """
    from evaluatorq.common.async_utils import await_maybe
    from evaluatorq.simulation.exceptions import SimulationCancelledError
    from evaluatorq.simulation.hooks import SimStage
    from evaluatorq.simulation.tracing import with_simulation_span
    from evaluatorq.tracing.setup import flush_tracing, init_tracing_if_needed

    check_edge_case_percentage(edge_case_percentage)
    if repetitions is not None:
        check_repetitions(repetitions)
    await init_tracing_if_needed()

    run_name = run_name or ''
    datapoint_parallelism = DEFAULT_DATAPOINT_PARALLELISM if datapoint_parallelism is None else datapoint_parallelism
    raise_on_execution_failure = True if raise_on_execution_failure is None else raise_on_execution_failure

    # Mint the run id + manifest at the outer entry, BEFORE the generate phase,
    # gated on save (D3: the GENERATE stage must reach the manifest too). The SAME
    # composed hooks thread through both the generate phase and _simulate_core, so
    # both stages are recorded. Minted before the span opens so it can be stamped
    # as a span attribute rather than set after the fact.
    resolved_llm_config = sim_llm_config(llm_config)
    require_sim_models_served(
        resolved_llm_config, generation_client=generation_client, user_simulator=user_simulator, judge=judge
    )
    run_id = uuid.uuid4().hex

    try:
        async with with_simulation_span(
            'Evaluatorq - Agent Simulation',
            {
                'orq.simulation.evaluation_name': run_name,
                'orq.simulation.mode': 'generate_and_simulate',
                'orq.simulation.num_personas': num_personas,
                'orq.simulation.num_scenarios': num_scenarios,
                # max_turns is None until _simulate_core resolves it (an explicit
                # value, else a replayed run's cap, else the default), and
                # set_span_attrs drops None — so the resolved value is stamped
                # there rather than guessed here.
                'orq.simulation.parallelism': datapoint_parallelism,
            },
        ) as pipeline_span:
            # The raw writer is retained for terminal complete/cancel/fail calls.
            with (
                _evaluatorq_run_scope(run_id, pipeline_span),
                evaluatorq_pipeline('agent_simulation'),
                llm_concurrency_limit(llm_parallelism),
            ):
                composed_hooks, manifest_writer = _compose_sim_hooks(
                    hooks,
                    save=save,
                    run_id=run_id,
                    run_name=run_name or DEFAULT_RUN_NAME,
                    report_path=report_path,
                )
                # Outer manifest guard (FIX 1): the terminal manifest calls live in
                # _simulate_core, but a failure in the GENERATE phase (before
                # _simulate_core is ever reached) would otherwise leave the manifest
                # stuck 'running'. Guard the whole generate→simulate span: a declined
                # confirm cancels, any other failure fails. Terminal calls are
                # idempotent (guarded by status != RUNNING), so this composes safely
                # with _simulate_core's own finalization — whichever fires first wins.
                try:
                    resolved_agent_description = await _resolve_generation_agent_description(
                        agent_description=agent_description,
                        target=target,
                    )
                    datapoints: list[SimulationDatapoint] = []
                    gen_client: AsyncOpenAI | None = None
                    gen_owned = False
                    # One try/finally owns the client close so it fires even if the
                    # emit_datapoints callback raises between generation and simulate.
                    try:
                        await await_maybe(composed_hooks.on_stage_start(SimStage.GENERATE, {}))
                        generation_usage: TokenUsage | None = None
                        try:
                            datapoints, gen_client, gen_owned, generation_usage = await _generate_datapoints_inner(
                                caller='generate_and_simulate',
                                agent_description=resolved_agent_description,
                                num_personas=num_personas,
                                num_scenarios=num_scenarios,
                                llm_config=resolved_llm_config,
                                generation_client=generation_client,
                                hooks=composed_hooks,
                                persona_seeds=persona_seeds,
                                scenario_seeds=scenario_seeds,
                                edge_case_percentage=edge_case_percentage,
                                generation_instructions=generation_instructions,
                            )
                            if emit_datapoints is not None:
                                emit_datapoints(datapoints)
                        finally:
                            # Thread the in-flight exception into the GENERATE
                            # stage-end meta so a failed generate records the stage as
                            # 'error', mirroring SIMULATE (§4.4). None on the success
                            # path → 'completed'.
                            meta: dict[str, Any] = {'num_cases': len(datapoints)} if datapoints else {}
                            meta['error'] = sys.exc_info()[1]
                            await await_maybe(composed_hooks.on_stage_end(SimStage.GENERATE, meta))

                        config = SimulationConfig(
                            run_name=run_name,
                            target=target,
                            personas=None,
                            scenarios=None,
                            datapoints=datapoints,
                            dataset_id=None,
                            memory_entity_id=memory_entity_id,
                            max_turns=max_turns,
                            repetitions=repetitions,
                            llm_config=resolved_llm_config,
                            evaluator_names=evaluator_names,
                            scoring=scoring,
                            datapoint_parallelism=datapoint_parallelism,
                            target_agent_timeout_ms=target_agent_timeout_ms,
                            max_target_retries=max_target_retries,
                            target_reasoning_effort=target_reasoning_effort,
                            max_tool_result_chars=max_tool_result_chars,
                            per_simulation_timeout_s=per_simulation_timeout_s,
                            user_simulator=user_simulator,
                            judge=judge,
                            generation_client=gen_client,
                            generation_token_usage=generation_usage,
                            upload_results=upload_results,
                            experiment_description=experiment_description,
                            orq_folder_path=orq_folder_path,
                            raise_on_execution_failure=raise_on_execution_failure,
                            save=save,
                            report_path=report_path,
                            executive_summary=executive_summary,
                            recommendations=resolve_recommendations(recommendations, SimulationRecommendationConfig),
                            hooks=composed_hooks,
                        )
                        return await _simulate_core(
                            config=config,
                            caller='generate_and_simulate',
                            pipeline_span=pipeline_span,
                            run_id=run_id,
                            manifest_writer=manifest_writer,
                        )
                    finally:
                        if gen_owned and gen_client is not None:
                            await gen_client.close()
                except SimulationCancelledError:
                    if manifest_writer is not None:
                        manifest_writer.cancel()
                    raise
                except BaseException as exc:
                    if manifest_writer is not None:
                        manifest_writer.fail(str(exc) or type(exc).__name__)
                    raise
    finally:
        await flush_tracing()


async def generate(
    *,
    agent_description: str,
    num_personas: int = 5,
    num_scenarios: int = 5,
    llm_config: LLMCallConfig | None = None,
    hooks: SimulationHooks | Sequence[SimulationHooks] | None = None,
    generation_client: LLMClient | None = None,
    persona_seeds: list[str] | None = None,
    scenario_seeds: list[str] | None = None,
    generation_instructions: str = '',
    edge_case_percentage: float | None = None,
    llm_parallelism: int | None = None,
) -> list[SimulationDatapoint]:
    """Generate ready-to-run simulation ``SimulationDatapoint``s from an agent description.

    Produces personas and scenarios, then builds one ``SimulationDatapoint`` per
    persona x scenario pair (each with a generated first message). Returns the
    datapoints without running any simulation — feed them to `simulate`
    via ``datapoints=...``, or persist them (e.g. JSONL) and reuse.

    Pass ``persona_seeds`` / ``scenario_seeds`` to steer a dimension: each seed
    is an archetype (e.g. ``"angry retiree"``) the LLM fleshes out into one full
    object, overriding ``num_personas`` / ``num_scenarios`` for that dimension.
    The other dimension still auto-generates. Seeded x auto still crosses into
    the full persona x scenario grid.

    ``generation_instructions`` is a free-text steer applied to every generated
    persona and scenario (e.g. ``"enterprise B2B buyers, replying in German"``),
    stacked on top of the auto/seed prompt. It composes with seeds and
    ``edge_case_percentage``; empty string (the default) changes nothing.

    ``edge_case_percentage`` overrides the fraction of the auto-generated
    portion of each dimension that are edge cases (default 0.2 for personas,
    0.3 for scenarios, applied independently per generator). Has no effect on
    a seeded dimension, which never gets edge-case padding. Must be between 0
    and 1; the count is rounded down, and an out-of-range value raises
    ``ValueError`` before anything is generated.

    This freezes the simulation *inputs* (personas, scenarios, first messages)
    so every `simulate` run scores the same fixed dataset — useful for
    apples-to-apples comparison across agent versions. It does **not** make
    simulation deterministic: the agent under test, the user-simulator, and the
    judge remain stochastic at simulate time, so scores still vary run to run.

    Provider resolution matches `generate_and_simulate`: an injected
    ``generation_client``, then ``llm_config.client``, then the environment (see
    `evaluatorq.common.llm_client.resolve_llm_client` for provider precedence).
    ``llm_config`` drives persona/scenario/first-message generation — the model
    name, temperature, reasoning effort and timeouts on those calls; see
    `simulate` for the full semantics.
    """
    from evaluatorq.common.async_utils import await_maybe
    from evaluatorq.simulation.hooks import SimStage
    from evaluatorq.simulation.tracing import with_simulation_span
    from evaluatorq.tracing.setup import flush_tracing, init_tracing_if_needed

    check_edge_case_percentage(edge_case_percentage)
    await init_tracing_if_needed()

    resolved_llm_config = sim_llm_config(llm_config)
    require_sim_models_served(resolved_llm_config, generation_client=generation_client, simulating=False)
    # Minted before the span opens so it can be stamped as a span attribute.
    run_id = uuid.uuid4().hex

    try:
        async with with_simulation_span(
            'orq.simulation.generate',
            {
                'orq.simulation.mode': 'generate',
                'orq.simulation.num_personas': num_personas,
                'orq.simulation.num_scenarios': num_scenarios,
            },
        ) as pipeline_span:
            with (
                _evaluatorq_run_scope(run_id, pipeline_span),
                evaluatorq_pipeline('agent_simulation'),
                llm_concurrency_limit(llm_parallelism),
            ):
                # Bracket generation with the same GENERATE stage hooks the
                # generate_and_simulate path uses, so the standalone command
                # isn't silent. The on_stage_end meta carries only the in-flight
                # exception: the CLI prints its own "✓ Generated N datapoint(s)"
                # line, so the count isn't doubled.
                gen_hooks, _ = _compose_sim_hooks(
                    hooks,
                    save=False,
                    run_id='',
                    run_name='generate',
                    report_path=None,
                )
                await await_maybe(gen_hooks.on_stage_start(SimStage.GENERATE, {}))
                try:
                    datapoints, gen_client, gen_owned, _generation_usage = await _generate_datapoints_inner(
                        caller='generate',
                        agent_description=agent_description,
                        num_personas=num_personas,
                        num_scenarios=num_scenarios,
                        llm_config=resolved_llm_config,
                        generation_client=generation_client,
                        hooks=gen_hooks,
                        persona_seeds=persona_seeds,
                        scenario_seeds=scenario_seeds,
                        edge_case_percentage=edge_case_percentage,
                        generation_instructions=generation_instructions,
                    )
                finally:
                    # Thread the in-flight exception into the stage-end meta, as
                    # generate_and_simulate does: without it a generation that
                    # raised closes the stage exactly like one that succeeded.
                    # None on the success path.
                    await await_maybe(gen_hooks.on_stage_end(SimStage.GENERATE, {'error': sys.exc_info()[1]}))
                # generate() has no further use for the client (unlike
                # _generate_and_simulate_run, which keeps it open for the
                # simulate stage), so close it here once generation is done.
                if gen_owned:
                    await gen_client.close()
                return datapoints
    finally:
        await flush_tracing()


# ---------------------------------------------------------------------------
# Seeded generation — the intermediate tier (archetype → full object)
# ---------------------------------------------------------------------------


async def generate_personas(
    seeds: list[str],
    *,
    agent_description: str = '',
    context: str = '',
    generation_instructions: str = '',
    llm_config: LLMCallConfig | None = None,
    generation_client: LLMClient | None = None,
) -> list[Persona]:
    """Generate one ``Persona`` per archetype seed (e.g. ``"angry customer"``).

    The intermediate tier between fully-auto generation
    (`generate_and_simulate`) and hand-built ``Persona`` objects: you name
    each archetype, the LLM fills every trait. Provider resolves via the shared
    factory: an injected ``generation_client``, then ``llm_config.client``, then the
    environment (see `evaluatorq.common.llm_client.resolve_llm_client` for provider precedence).

    ``generation_instructions`` is an optional free-text steer applied to every
    persona on top of its seed (e.g. ``"all replying in German"``).

    ``llm_config`` carries the model and everything around it: only the fields you set take effect,
    so an unset ``temperature`` still omits the parameter from the request.
    """
    from evaluatorq.simulation.exceptions import SimulationError
    from evaluatorq.simulation.generators import PersonaGenerator

    if not seeds:
        raise ValueError('generate_personas requires at least one seed')
    description = agent_description or 'a general-purpose conversational assistant'
    # No run id is bound here: this entrypoint owns no root span, so an id would
    # be undiscoverable. The calls are still traced — PersonaGenerator.generate
    # opens `orq.simulation.persona_generation` with a child LLM span, and on the
    # sim paths those already nest under the run's root span.
    gen = PersonaGenerator(
        client=as_llm_client(generation_client),
        config=sim_llm_config(llm_config),
    )
    try:
        batches = await asyncio.gather(*[
            gen.generate(
                agent_description=description,
                context=context,
                num_personas=1,
                edge_case_percentage=0.0,
                seed=seed,
                generation_instructions=generation_instructions,
            )
            for seed in seeds
        ])
    finally:
        await gen.close()
    personas: list[Persona] = []
    for seed, batch in zip(seeds, batches, strict=True):
        if not batch:
            raise SimulationError(f'persona generation returned nothing for seed: {seed!r}')
        personas.append(batch[0])
    return personas


async def generate_persona(
    seed: str,
    *,
    agent_description: str = '',
    context: str = '',
    generation_instructions: str = '',
    llm_config: LLMCallConfig | None = None,
    generation_client: LLMClient | None = None,
) -> Persona:
    """Generate one ``Persona`` from a short archetype seed (e.g. ``"angry customer"``).

    See `generate_personas` for the batch form, ``generation_instructions``, and
    provider resolution.

    ``llm_config`` carries the model and everything around it: only the fields you set take effect,
    so an unset ``temperature`` still omits the parameter from the request.
    """
    personas = await generate_personas(
        [seed],
        agent_description=agent_description,
        context=context,
        generation_instructions=generation_instructions,
        llm_config=llm_config,
        generation_client=generation_client,
    )
    return personas[0]


async def generate_scenarios(
    seeds: list[str],
    *,
    agent_description: str = '',
    context: str = '',
    generation_instructions: str = '',
    llm_config: LLMCallConfig | None = None,
    generation_client: LLMClient | None = None,
) -> list[Scenario]:
    """Generate one ``Scenario`` per situation seed (e.g. ``"disputes a refund denial"``).

    The scenario counterpart to `generate_personas`: you name each
    situation, the LLM fills the goal, context, and success/failure criteria.

    ``generation_instructions`` is an optional free-text steer applied to every
    scenario on top of its seed (e.g. ``"all EU consumer-law framing"``).

    ``llm_config`` carries the model and everything around it: only the fields you set take effect,
    so an unset ``temperature`` still omits the parameter from the request.
    """
    from evaluatorq.simulation.exceptions import SimulationError
    from evaluatorq.simulation.generators import ScenarioGenerator

    if not seeds:
        raise ValueError('generate_scenarios requires at least one seed')
    description = agent_description or 'a general-purpose conversational assistant'
    # No run id bound here — see the note in generate_personas.
    gen = ScenarioGenerator(
        client=as_llm_client(generation_client),
        config=sim_llm_config(llm_config),
    )
    try:
        batches = await asyncio.gather(*[
            gen.generate(
                agent_description=description,
                context=context,
                num_scenarios=1,
                edge_case_percentage=0.0,
                seed=seed,
                generation_instructions=generation_instructions,
            )
            for seed in seeds
        ])
    finally:
        await gen.close()
    scenarios: list[Scenario] = []
    for seed, batch in zip(seeds, batches, strict=True):
        if not batch:
            raise SimulationError(f'scenario generation returned nothing for seed: {seed!r}')
        scenarios.append(batch[0])
    return scenarios


async def generate_scenario(
    seed: str,
    *,
    agent_description: str = '',
    context: str = '',
    generation_instructions: str = '',
    llm_config: LLMCallConfig | None = None,
    generation_client: LLMClient | None = None,
) -> Scenario:
    """Generate one ``Scenario`` from a short situation seed.

    See `generate_scenarios` for the batch form, ``generation_instructions``, and
    provider resolution.

    ``llm_config`` carries the model and everything around it: only the fields you set take effect,
    so an unset ``temperature`` still omits the parameter from the request.
    """
    scenarios = await generate_scenarios(
        [seed],
        agent_description=agent_description,
        context=context,
        generation_instructions=generation_instructions,
        llm_config=llm_config,
        generation_client=generation_client,
    )
    return scenarios[0]


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


async def _resolve_generation_agent_description(
    *,
    agent_description: str | None,
    target: str | Callable[[list[Message]], str | Awaitable[str]] | AgentTarget | None,
) -> str:
    """Return an explicit description or resolve one from an Orq agent target.

    Generation needs a reliable, user-facing account of the target's role. An
    ``agent:<key>`` target (or a bare agent key) can supply that through the
    Orq agent context; a deployment, callable, and direct model cannot. Keep
    this separate from
    `_resolve_target`: the execution target is a stateless Responses
    target, while the composite red-team backend resolves platform metadata.
    """
    if agent_description and agent_description.strip():
        return agent_description

    if isinstance(target, str):
        from evaluatorq.redteam.backends.registry import make_agent_backend
        from evaluatorq.redteam.contracts import LLMConfig, TargetConfig, TargetKind, parse_target

        kind, agent_key = parse_target(target)
        if kind is TargetKind.AGENT:
            backend = make_agent_backend(
                target_config=TargetConfig(system_prompt=None),
                pipeline_config=LLMConfig(),
            )
            context = await backend.resolve_context(agent_key)
        else:
            context = None
    else:
        context = None

    description = context.description if context is not None else None
    if description and description.strip():
        return description

    raise ValueError(
        'generate_and_simulate requires agent_description or an agent target with a non-empty description.'
    )


async def _generate_personas_scenarios(
    *,
    agent_description: str,
    num_personas: int,
    num_scenarios: int,
    llm_config: LLMCallConfig,
    generation_client: AsyncOpenAI | None = None,
    persona_seeds: list[str] | None = None,
    scenario_seeds: list[str] | None = None,
    edge_case_percentage: float | None = None,
    generation_instructions: str = '',
) -> tuple[list[Persona], list[Scenario], TokenUsage | None]:
    """Generate personas and scenarios concurrently from an agent description.

    Shared by `generate` and `generate_and_simulate`. When
    ``persona_seeds`` / ``scenario_seeds`` are given, that dimension is built one
    object per seed — each seed is an archetype the LLM fleshes out (e.g.
    ``"angry retiree"``) — instead of auto-generating ``num_*``; the other
    dimension still auto-generates. Provider is resolved via the shared factory;
    the client is closed only when owned here (i.e. not injected).

    ``edge_case_percentage``, when given, overrides each generator's own default
    (0.2 for personas, 0.3 for scenarios) on the auto-generated (non-seeded)
    branch only — a seeded dimension already fixes ``edge_case_percentage=0.0``
    on purpose (one object per seed, no padding) and must not be overridden.

    Returns ``(personas, scenarios, usage)`` — ``usage`` is the combined,
    priced cost of every generator call made here (including the seeded
    fan-out and any structured-output fallback rungs), or ``None`` when
    nothing was billed. Callers that reach a ``SimulationRun`` fold this into
    ``token_usage_total``; `generate()` (which returns no run) discards it —
    `log_structured_usage` below is still the record of what it cost.
    """
    from evaluatorq.common.structured_output import log_structured_usage, sum_structured_usage
    from evaluatorq.openresponses.client import build_simulation_client
    from evaluatorq.simulation.exceptions import SimulationError
    from evaluatorq.simulation.generators import PersonaGenerator, ScenarioGenerator

    resolved = llm_config
    gen_client, gen_owned = build_simulation_client(generation_client or resolved.client, max_retries=0)
    try:
        persona_gen = PersonaGenerator(client=gen_client, config=resolved)
        scenario_gen = ScenarioGenerator(client=gen_client, config=resolved)

        async def _seeded(gen: Any, seeds: list[str], kind: str, kwarg: str) -> list[Any]:
            # One object per seed (seed=archetype, LLM fills the rest); no
            # edge-case padding so the output maps 1:1 to the seeds given.
            # generation_instructions still applies on top of each seed.
            batches = await asyncio.gather(*[
                gen.generate(
                    agent_description=agent_description,
                    edge_case_percentage=0.0,
                    seed=s,
                    generation_instructions=generation_instructions,
                    **{kwarg: 1},
                )
                for s in seeds
            ])
            out: list[Any] = []
            for seed, batch in zip(seeds, batches, strict=True):
                if not batch:
                    raise SimulationError(f'{kind} generation returned nothing for seed: {seed!r}')
                out.append(batch[0])
            return out

        # generation_instructions is passed unconditionally, like agent_description and the seeded
        # path above: its default '' is a no-op in the generators, so no truthiness guard is needed.
        # edge_case_percentage stays conditional because its default (None here) diverges from the
        # generators' own default and only `is not None` preserves that.
        persona_kwargs: dict[str, Any] = {
            'agent_description': agent_description,
            'num_personas': num_personas,
            'generation_instructions': generation_instructions,
        }
        scenario_kwargs: dict[str, Any] = {
            'agent_description': agent_description,
            'num_scenarios': num_scenarios,
            'generation_instructions': generation_instructions,
        }
        if edge_case_percentage is not None:
            persona_kwargs['edge_case_percentage'] = edge_case_percentage
            scenario_kwargs['edge_case_percentage'] = edge_case_percentage

        personas_coro = (
            _seeded(persona_gen, persona_seeds, 'persona', 'num_personas')
            if persona_seeds
            else persona_gen.generate(**persona_kwargs)
        )
        scenarios_coro = (
            _seeded(scenario_gen, scenario_seeds, 'scenario', 'num_scenarios')
            if scenario_seeds
            else scenario_gen.generate(**scenario_kwargs)
        )
        gen_personas, gen_scenarios = await asyncio.gather(personas_coro, scenarios_coro)
        # No run object exists yet: generate_and_simulate folds this into
        # SimulationRun.token_usage_total, and the log line is the record for
        # bare `generate()` (RES-1295).
        generation_usage = sum_structured_usage([persona_gen.get_usage(), scenario_gen.get_usage()])
        log_structured_usage(generation_usage, phase='Persona/scenario generation')
    finally:
        if gen_owned:
            await gen_client.close()
    return gen_personas, gen_scenarios, generation_usage


def _log_saved_run(path: Path) -> None:
    """Log a saved run with a cwd-relative path + the dashboard-load hint."""
    try:
        display = path.relative_to(Path.cwd())
    except ValueError:
        display = path
    logger.info(f'Run saved: {display} — explore with: eq dashboard {display.parent}')


@dataclass(frozen=True)
class _RunSettings:
    """Run-level identity derived from the resolved target, for `_simulate_core`.

    ``run_meta`` is the payload the ``on_confirm``/``on_run_start`` hooks receive;
    the other fields are what `build_simulation_run` needs and are deliberately
    not re-read off ``run_meta``, whose keys are display strings.
    """

    evaluator_names: list[str]
    target_name: str
    target_model: str | None
    run_meta: SimulationRunMeta


@dataclass(frozen=True)
class _ExecutionOutcome:
    """What a completed `_execute_simulation` hands back to `_simulate_core`."""

    results: list[SimulationResult]
    experiment_url: str | None


def _resolve_max_turns(*, config: SimulationConfig, replayed: SimulationReplay | None) -> int:
    """Pick the turn cap: explicit ``config.max_turns`` wins, then the replay's, then the default."""
    return (
        config.max_turns
        if config.max_turns is not None
        else ((replayed.max_turns if replayed is not None else None) or DEFAULT_MAX_TURNS)
    )


def _resolve_repetitions(*, config: SimulationConfig, replayed: SimulationReplay | None) -> int:
    """Pick the conversations per case: explicit ``config.repetitions`` wins, then the replay's, then 1."""
    return (
        config.repetitions
        if config.repetitions is not None
        else ((replayed.repetitions if replayed is not None else None) or 1)
    )


def _resolve_run_settings(
    *,
    config: SimulationConfig,
    target_callable: Callable[[list[Message]], str | Awaitable[str] | Awaitable[AgentResponse]] | None,
    target_agent: AgentTarget | None,
    target_kind_hint: str | None,
    sim_datapoints: Sequence[SimulationDatapoint],
    max_turns: int,
    repetitions: int,
) -> _RunSettings:
    """Derive the run's identity (evaluators, target label/name/model, hook meta) from ``config``.

    ``config`` is the single source for every scalar but ``max_turns`` and
    ``repetitions``, which are passed separately only because their config
    fields are typed optional while the hook payload needs the resolved ``int``.
    """
    # The sync-hook deprecation nudge fires once in SimulationRunner.__init__
    # (the single choke point both this path and direct runner use share).
    resolved_evaluator_names = config.evaluator_names if config.evaluator_names is not None else DEFAULT_EVALUATOR_NAMES
    # Derive a human-readable target label mirroring the target_kind precedence
    # `_simulate_core` applies when it builds the run:
    # AgentTarget instances → "agent:<key>" (or, for the self-describing
    # openai_model/vercel targets, their own `.name`), deployment strings →
    # "deployment:<key>", plain callables → "callback".
    if target_agent is not None and target_kind_hint in ('openai_model', 'vercel'):
        target_name = getattr(target_agent, 'name', None) or target_kind_hint
        target_label = target_name
    elif target_agent is not None:
        agent_key_attr = _agent_key_of(target_agent)
        target_label = f'agent:{agent_key_attr}' if agent_key_attr else 'agent'
        target_name = agent_key_attr or 'agent'
    elif target_kind_hint == 'orq_deployment':
        dep_key = getattr(target_callable, 'deployment_key', None)
        target_label = f'deployment:{dep_key}' if dep_key else 'deployment'
        target_name = dep_key or 'deployment'
    else:
        target_label = 'callback'
        target_name = 'callback'
    # Model the target ran, only when the client knows it (e.g. an OpenAI-model
    # target exposes ``.model``); orq agents/deployments resolve it server-side.
    # Narrowed here rather than at the consumer: a non-str ``.model`` attribute
    # is not something `build_simulation_run` can record, so it never escapes.
    raw_target_model = getattr(target_agent, 'model', None) or getattr(target_callable, 'model', None)
    target_model = raw_target_model if isinstance(raw_target_model, str) else None
    run_meta: SimulationRunMeta = {
        'num_cases': len(sim_datapoints),
        'num_conversations': len(sim_datapoints) * repetitions,
        'repetitions': repetitions,
        'model': config.model,
        'max_turns': max_turns,
        'datapoint_parallelism': config.datapoint_parallelism,
        'evaluation_name': config.run_name,
        'evaluator_names': resolved_evaluator_names,
        'target': target_label,
    }
    return _RunSettings(
        evaluator_names=resolved_evaluator_names,
        target_name=target_name,
        target_model=target_model,
        run_meta=run_meta,
    )


async def _execute_simulation(
    *,
    config: SimulationConfig,
    caller: str,
    target_callable: Callable[[list[Message]], str | Awaitable[str] | Awaitable[AgentResponse]] | None,
    target_agent: AgentTarget | None,
    sim_datapoints: list[SimulationDatapoint],
    pipeline_span: Span | None,
    resolved_hooks: SimulationHooks,
    run_id: str,
    run_meta: SimulationRunMeta,
) -> _ExecutionOutcome:
    """Run the confirm gate, the SIMULATE stage bracket and the simulation itself.

    Owns the run-level lifecycle: ``on_confirm`` (a decline raises
    ``SimulationCancelledError``) → ``on_stage_start`` → ``on_run_start`` →
    ``_simulate_via_evaluatorq`` → ``on_run_complete`` → ``on_stage_end``. The
    terminal hooks always fire, including on failure. Nothing here touches the
    manifest: `_simulate_core` owns every terminal manifest transition, because a
    raise from this function's own ``finally`` has to reach it.

    Raises whatever the run raised, with the primary failure preserved — a hook
    that raises while a run failure is in flight is logged, not propagated in its
    place. ``SimulationDroppedError`` propagates carrying its partial results,
    which ``on_run_complete`` has already been handed.
    """
    from evaluatorq.common.async_utils import await_maybe
    from evaluatorq.simulation.exceptions import SimulationCancelledError
    from evaluatorq.simulation.hooks import SimStage

    # Gate first — before the evaluatorq run is built. A decline is a clean
    # cancel: `_simulate_core` turns the SimulationCancelledError into
    # manifest_writer.cancel(), never an error.
    if not await await_maybe(resolved_hooks.on_confirm(run_meta)):
        raise SimulationCancelledError('Simulation run declined by on_confirm hook')

    # SIMULATE stage brackets the run: start fires after on_confirm passes and
    # before on_run_start (which opens the live Progress region); end fires in
    # the finally after on_run_complete (which closes it). Never emit between
    # on_run_start and on_run_complete — that would tear the live render.
    await await_maybe(resolved_hooks.on_stage_start(SimStage.SIMULATE, {}))
    # Terminal hook always pairs with on_run_start; results is [] on early
    # failure. on_run_complete is unguarded (a raising hook propagates, per the
    # hook exception policy); runner/target cleanup lives inside
    # _simulate_via_evaluatorq's own finally, so it runs regardless.
    results: list[SimulationResult] = []
    # Filled by evaluatorq() with the uploaded experiment's URL (if any) so we
    # can persist it on the SimulationRun and surface it in terminal/dashboard.
    experiment_url_out: list[str] = []
    # One entry per evaluator score, errored ones included — the payload
    # on_evaluator_complete is fired from once results are assembled.
    evaluator_events: list[tuple[SimulationResult, EvaluatorScore]] = []
    await await_maybe(resolved_hooks.on_run_start(run_meta))
    primary_error: BaseException | None = None
    try:
        results = await _simulate_via_evaluatorq(
            config=config,
            caller=caller,
            target=target_callable,
            target_agent=target_agent,
            sim_datapoints=sim_datapoints,
            pipeline_span=pipeline_span,
            hooks=resolved_hooks,
            run_id=run_id,
            experiment_url_out=experiment_url_out,
            evaluator_events_out=evaluator_events,
        )
        # Fire on_evaluator_complete here — AFTER results is assigned and
        # OUTSIDE evaluatorq's per-scorer try/except — so an unguarded hook
        # raise propagates (per the contract) while on_run_complete in the
        # finally still receives the real results, not []. The events were
        # collected by _stamp_evaluator_scores alongside the metadata stamp.
        await _notify_evaluator_complete(evaluator_events, resolved_hooks)
    except SimulationDroppedError as dropped:
        # raise_on_execution_failure aborted the run, but the rows that succeeded are real
        # results — hand them to on_run_complete (via the finally) instead of [].
        primary_error = dropped
        results = dropped.partial_results
        # The drop is raised after evaluator scores have been stamped, so the
        # buffered callbacks still belong to this run and must be delivered
        # before the drop propagates.
        try:
            await _notify_evaluator_complete(evaluator_events, resolved_hooks)
        except BaseException:
            # The drop is the primary run failure. An observer hook is
            # unguarded on the success path, but must not hide the reason a
            # fail-fast run was dropped.
            logger.exception('on_evaluator_complete hook failed while preserving SimulationDroppedError')
        raise
    except BaseException as error:
        primary_error = error
        raise
    finally:
        # Truthful stage status (§4.4): on_stage_end always fires (RichHooks
        # render pairing) but reports the captured in-flight exception — None
        # on the success path (stage → 'completed'), the live exception on
        # failure (stage → 'error' in the manifest). Do not use sys.exc_info()
        # here: a successful simulate() called from another except block can
        # otherwise inherit the caller's unrelated exception.
        stage_error = primary_error
        try:
            await await_maybe(resolved_hooks.on_run_complete(results))
        except BaseException as error:
            if primary_error is None:
                primary_error = error
                stage_error = error
            else:
                logger.exception('on_run_complete hook raised while preserving the primary run failure')
        try:
            await await_maybe(
                resolved_hooks.on_stage_end(
                    SimStage.SIMULATE,
                    {'num_results': len(results), 'error': stage_error},
                )
            )
        except BaseException:
            if primary_error is None:
                raise
            logger.exception('on_stage_end hook raised while preserving the primary run failure')
        if primary_error is not None:
            raise primary_error.with_traceback(primary_error.__traceback__)

    return _ExecutionOutcome(
        results=results,
        experiment_url=experiment_url_out[0] if experiment_url_out else None,
    )


async def _publish_run(*, run: SimulationRun, config: SimulationConfig) -> None:
    """Attach the report enrichments (recommendations, executive summary) to ``run`` in place.

    Called before `_persist_run` so a saved report carries them, and while the
    pipeline span and evaluatorq run context are still active so their LLM spans
    land under the simulation root with the same run metadata bound. The
    executive summary is best-effort and logs on failure; a recommendations
    failure propagates.
    """
    # Remediation suggestions, generated before persistence so a saved run carries
    # them, and inside the pipeline span so their LLM calls bind the run metadata.
    if config.recommendations is not None:
        await _attach_recommendations(
            run,
            config.recommendations,
            sim_role_config(config.llm_config, 'sim.generator').model,
            persisted=config.save or config.report_path is not None,
            llm_config=config.llm_config,
        )

    # Generate the LLM narrative before persistence so a saved report carries
    # it. This is best-effort: simulations remain useful without LLM creds or
    # if summary generation itself fails.
    if config.executive_summary:
        from evaluatorq.simulation.reports.executive_summary import populate_run_executive_summary

        try:
            await populate_run_executive_summary(
                run,
                enabled=True,
                model=sim_role_config(config.llm_config, 'sim.generator').model,
                llm_config=config.llm_config,
            )
        except Exception:
            logger.warning('Failed to generate executive summary (results still returned)', exc_info=True)


def _persist_run(
    *,
    run: SimulationRun,
    config: SimulationConfig,
    manifest_writer: ManifestWriter | None,
) -> None:
    """Write the report when the caller opted in, then close the manifest out.

    Never raises on a write failure: a completed, paid-for run must survive a
    full disk or a read-only directory, so the failure is logged and the
    manifest is still marked completed (with no report path). The manifest
    transition happens on every path, saved or not.
    """
    # Persist only when the caller opts in (save=SaveMode.FINAL).
    # TODO(RES-963): inline because on_run_complete carries no run metadata and
    # hooks aren't yet composable; move to a save hook once that lands.
    saved_path = None
    if config.save:
        # A persistence failure (disk full, read-only .evaluatorq/, perms, or the
        # collision-exhaustion RuntimeError) must NOT discard a completed, paid-for
        # run. Log and still return the run — the saved file is a convenience.
        try:
            if config.report_path is not None:
                write_report(run, Path(config.report_path))
                saved_path = Path(config.report_path)
            else:
                saved_path = auto_save_run(run=run, run_name=run.run_name)
            _log_saved_run(saved_path)
        except Exception as exc:
            # Broad by design: this guards a disk-write side-effect that must
            # never discard already-completed work. Covers OSError, the
            # collision RuntimeError, and pydantic serialization errors
            # (PydanticSerializationError <: ValueError) from model_dump_json.
            logger.exception(f'Failed to save simulation run (results still returned): {exc}')

    # Fully finished — mark the manifest completed (with the report path when
    # the save succeeded) even if the report write itself failed. Embed a
    # compact summary (the exact fields the `runs` table + dashboard sim card
    # render) so a list row needs zero full-report reads.
    if manifest_writer is not None:
        manifest_writer.complete(report_path=saved_path, summary=run.manifest_summary())


async def _simulate_core(
    *,
    config: SimulationConfig,
    caller: str,
    pipeline_span: Span | None,
    run_id: str,
    manifest_writer: ManifestWriter | None = None,
) -> SimulationRun:
    """Core simulation logic (runs inside the Evaluatorq - Agent Simulation span).

    Resolves the target (callable, ``AgentTarget``, or ``"agent:"``/``"deployment:"`` string),
    resolves/generates the datapoints, then drives the run-level lifecycle
    hooks (``on_confirm`` gate → ``on_run_start`` → ``on_run_complete``) around
    ``_simulate_via_evaluatorq``, which routes execution through evaluatorq's
    upload, CI gating, and results display. Per-datapoint / per-turn hooks fire
    inside ``SimulationRunner``. Always builds and returns the full
    ``SimulationRun`` on the success path; only persists it to disk when
    ``save`` is ``True``. The ``SimulationDroppedError`` abort path re-raises
    with partial results instead of returning a run.
    """
    from evaluatorq.common.tracing import set_span_attrs
    from evaluatorq.simulation.exceptions import SimulationCancelledError
    from evaluatorq.simulation.hooks import DefaultHooks, SimStage
    from evaluatorq.simulation.replay import load_simulation_replay

    run_name = config.run_name

    target_callable, target_agent, target_kind_hint = _resolve_target(
        config.target,
        memory_entity_id=config.memory_entity_id,
        target_reasoning_effort=config.target_reasoning_effort,
    )

    # ``run_id`` is minted at the outer entry (_simulate_run /
    # _generate_and_simulate_run) so the same id brackets the manifest and this
    # core's experiment linking. Each conversation's Orq thread id is
    # f"{run_id}:{index}"; persisted on SimulationRun / SimulationResult so the
    # dashboard can deep-link to the run's traces in Orq observability.

    replayed = load_simulation_replay(config.previous_run) if config.previous_run is not None else None
    sim_datapoints = await _resolve_or_generate_datapoints(
        caller=caller,
        datapoints=config.datapoints,
        personas=config.personas,
        scenarios=config.scenarios,
        dataset_id=config.dataset_id,
        experiment_id=config.experiment_id,
        experiment_run_id=config.experiment_run_id,
        previous_run=config.previous_run,
        llm_config=config.llm_config,
        generation_client=config.generation_client,
        replayed=replayed,
    )
    # An explicit max_turns wins; otherwise a replay restores the cap its cases
    # ran under, and only then do we fall back to the default. Rebind config so
    # every downstream reader (run meta, the runner, the saved run) agrees.
    max_turns = _resolve_max_turns(config=config, replayed=replayed)
    # Same precedence for the conversations per case, so a replay of a repeated run
    # repeats it again instead of quietly running each case once.
    repetitions = _resolve_repetitions(config=config, replayed=replayed)
    if config.max_turns != max_turns or config.repetitions != repetitions:
        config = config.model_copy(update={'max_turns': max_turns, 'repetitions': repetitions})
    _check_repetition_ids(sim_datapoints, repetitions=repetitions)

    set_span_attrs(
        span=pipeline_span,
        attrs={
            'orq.simulation.cases_count': len(sim_datapoints),
            'orq.simulation.conversations_count': len(sim_datapoints) * repetitions,
            'orq.simulation.repetitions': repetitions,
            'orq.simulation.max_turns': max_turns,
        },
    )

    resolved_hooks = config.hooks or DefaultHooks()
    run_settings = _resolve_run_settings(
        config=config,
        target_callable=target_callable,
        target_agent=target_agent,
        target_kind_hint=target_kind_hint,
        sim_datapoints=sim_datapoints,
        max_turns=max_turns,
        repetitions=repetitions,
    )
    resolved_evaluator_names = run_settings.evaluator_names
    target_name = run_settings.target_name
    # The manifest was minted at the outer entry and composed in as the first
    # hook (ManifestStageHooks), so stage transitions reach disk automatically.
    # The raw ``manifest_writer`` reference is retained here purely for the
    # terminal complete/cancel/fail transitions (§4.5) — those cannot be a hook
    # because a hook can't guarantee a terminal write on crash.
    #
    # Everything from the confirm gate through save is guarded by this try/except:
    # any failure — including one `_execute_simulation` raises out of its own
    # confirm gate or its finally — marks the manifest 'error' (or 'cancelled' on
    # a declined confirm), so a run can never stay 'running' once it has finished.
    # Terminal transitions are idempotent, so the single one that lands first wins.
    try:
        execution = await _execute_simulation(
            config=config,
            caller=caller,
            target_callable=target_callable,
            target_agent=target_agent,
            sim_datapoints=sim_datapoints,
            pipeline_span=pipeline_span,
            resolved_hooks=resolved_hooks,
            run_id=run_id,
            run_meta=run_settings.run_meta,
        )
        results = execution.results

        # Always build the run on the success path (an aborted run already
        # re-raised out of `_execute_simulation`) so every caller — SDK and CLI
        # alike — gets the full SimulationRun (target/agent metadata, run_id,
        # experiment_url) without having to rebuild it from the bare results list.
        # _resolve_target's kind hint resolves the target_kind the dashboard reads;
        # hint is 'orq_agent' for AgentTarget / "agent:" strings, 'orq_deployment'
        # for "deployment:" strings, and None for plain callables.
        target_kind = cast(
            "Literal['orq_agent', 'orq_deployment', 'vercel', 'openai_model', 'callback']",
            target_kind_hint or 'callback',
        )
        agent_info = None
        if target_kind == 'orq_agent':
            agent_key = _agent_key_of(target_agent) or target_name.removeprefix('agent:')
            if agent_key and agent_key != 'agent':
                agent_info = await fetch_agent_info(agent_key)
        run = build_simulation_run(
            run_name=run_name or DEFAULT_RUN_NAME,
            mode='simulate' if caller == 'simulate' else 'run',
            target_kind=target_kind,
            target=target_name,
            target_model=run_settings.target_model,
            max_turns=max_turns,
            agent_info=agent_info,
            evaluator_names=resolved_evaluator_names,
            results=results,
            run_id=run_id,
            experiment_url=execution.experiment_url,
            # Persist the cases themselves so this run can be replayed later. These are
            # the base cases, one per persona and scenario pair, never the expanded repetitions;
            # the count is stored next to them, and a replay restores both.
            datapoints=sim_datapoints,
            repetitions=repetitions,
        )

        # Seeded from the two sources known here; updated again below once the
        # executive summary — the third, later-arriving source — has run.
        from evaluatorq.common.structured_output import sum_structured_usage
        from evaluatorq.contracts import Usage

        results_usage = sum((r.token_usage for r in results), Usage())
        run.token_usage_total = sum_structured_usage([results_usage, config.generation_token_usage])

        # Enrichments run before persistence while the pipeline span and
        # evaluatorq run context are still active, so their LLM spans stay under
        # the main simulation root and bind the same run metadata.
        await _publish_run(run=run, config=config)
        _persist_run(run=run, config=config, manifest_writer=manifest_writer)
    except SimulationCancelledError:
        # A declined on_confirm is a clean cancel, not a failure (Dec1): the run
        # is 'cancelled' and any already-completed stage (e.g. GENERATE in the
        # generate_and_simulate path) stays 'completed' — nothing is relabeled.
        if manifest_writer is not None:
            manifest_writer.cancel()
        raise
    except BaseException as exc:
        # Any other failure marks the manifest errored before propagating —
        # otherwise it would read as 'running' forever. fail() closes only
        # still-open stages 'error' (a stage that already finished stays
        # truthful). BaseException so KeyboardInterrupt / CancelledError are
        # captured too; always re-raised.
        if manifest_writer is not None:
            manifest_writer.fail(str(exc) or type(exc).__name__, stage=SimStage.SIMULATE)
        raise
    return run


def _warn_if_reasoning_effort_unforwarded(target: object, effort: str) -> None:
    """Warn when ``target`` is a kind `_resolve_target` cannot pin ``effort`` on.

    Only the ``agent:<key>`` / bare ``<key>`` string path pins the setting (onto the
    ``LLMConfig`` fed to ``make_agent_backend``). Everything else — a
    ``deployment:<key>`` string, an ``AgentTarget`` instance, a callable — reaches a
    transport with nowhere to put it. Red team's
    ``_preflight_target_reasoning_effort`` announces the same situation; this is the
    simulation twin, so the two surfaces do not differ in whether a dropped knob
    logs. Warn and continue rather than raise: the run itself is still valid, only
    the setting is inert.
    """
    from evaluatorq.redteam.contracts import TargetKind, parse_target

    if isinstance(target, str) and target.strip():
        kind, _value = parse_target(target)
        if kind is TargetKind.AGENT:
            return
        description = f'target {target!r} (kind={kind.value})'
    elif isinstance(target, str):
        # Blank string: the branch below raises on it, so say nothing here.
        return
    else:
        description = f'a {type(target).__name__} target'
    logger.warning(
        f'target_reasoning_effort={effort!r} is set but {description} does not forward it; '
        "it is only pinned on 'agent:<key>' (or bare '<key>') string targets. Ignoring it. "
        'Set the effort on the target object itself if it supports one.'
    )


def _resolve_target(
    target: str | Callable[..., Any] | AgentTarget | None,
    *,
    memory_entity_id: str | None = None,
    target_reasoning_effort: str | None = None,
) -> tuple[
    Callable[[list[Message]], str | Awaitable[str] | Awaitable[AgentResponse]] | None, AgentTarget | None, str | None
]:
    """Resolve the simulation target into ``(callback, agent, kind_hint)`` for the runner.

    Accepts:

    * an ``AgentTarget`` instance → routed to the runner's ``target_agent`` path
      (it speaks ``respond(messages)``); kind hint is ``"orq_agent"`` for the
      generic/Orq case, but the two concrete non-Orq subclasses self-describe
      via a distinct hint (``"openai_model"`` for ``OpenAIModelTarget``,
      ``"vercel"`` for ``VercelAISdkTarget``) so CLI ``--openai-model`` /
      ``--vercel-url`` runs don't get mislabeled as Orq agents (and don't
      trigger a spurious ``fetch_agent_info`` round-trip);
    * a ``str`` → ``"agent:<key>"`` or bare ``"<key>"`` builds a hosted Orq agent
      target via the Responses router (hint ``"orq_agent"``) — the same backend
      the ``eq sim`` CLI uses for ``--target agent:<key>``; ``"deployment:<key>"``
      bridges to an Orq deployment callback (hint ``"orq_deployment"``);
    * a plain callable → callback path (hint ``None`` → ``"callback"``).

    ``target_reasoning_effort`` only applies to the ``str`` (agent:<key> / bare
    <key>) path — it is pinned on the ``LLMConfig`` fed to ``make_agent_backend``,
    the simulation counterpart of red team's ``LLMConfig.target_reasoning_effort``.
    Every other target kind warns and ignores it rather than dropping it silently,
    mirroring red team's ``_preflight_target_reasoning_effort``: a knob a target
    cannot carry must say so, or the caller has no way to tell a configured run
    from an unconfigured one.
    """
    from evaluatorq.contracts import AgentTarget
    from evaluatorq.integrations.vercel_ai_sdk_integration import VercelAISdkTarget
    from evaluatorq.redteam.backends.openai import OpenAIModelTarget
    from evaluatorq.simulation.adapters import from_orq_deployment

    resolved = target

    if memory_entity_id is not None and not memory_entity_id.strip():
        # A blank id would be silently dropped downstream (falsy check in the
        # target) and reproduce the exact 400 this parameter exists to prevent.
        raise ValueError('memory_entity_id cannot be blank; pass a real entity id or omit it.')
    if memory_entity_id is not None and not isinstance(resolved, str):
        raise ValueError(
            "memory_entity_id is only supported with string 'agent:<key>' (or bare '<key>') targets; "
            'for an AgentTarget instance, set memory_entity_id on the instance directly.'
        )

    if target_reasoning_effort:
        _warn_if_reasoning_effort_unforwarded(resolved, target_reasoning_effort)

    if isinstance(resolved, str):
        from evaluatorq.redteam.contracts import TargetKind, parse_target

        if not resolved.strip():
            raise ValueError("Target string is empty; use 'agent:<key>', 'deployment:<key>', or a bare '<key>'.")
        kind, value = parse_target(resolved)
        if kind is TargetKind.AGENT:
            # Same composite backend the CLI / red-team runner use for
            # ``agent:<key>``: exec via the Responses router (``agent/<key>``),
            # NOT the ORQ SDK agents endpoint. Keeps SDK and CLI on one path.
            from evaluatorq.redteam.backends.registry import make_agent_backend
            from evaluatorq.redteam.contracts import LLMConfig, TargetConfig

            backend = make_agent_backend(
                target_config=TargetConfig(system_prompt=None),
                pipeline_config=LLMConfig(target_reasoning_effort=target_reasoning_effort),
            )
            agent_target = backend.create_target(value)
            if memory_entity_id is not None:
                agent_target.memory_entity_id = memory_entity_id
            return None, agent_target, 'orq_agent'
        if kind is TargetKind.DEPLOYMENT:
            if memory_entity_id is not None:
                raise ValueError("memory_entity_id is only supported with 'agent:<key>' (or bare '<key>') targets.")
            return from_orq_deployment(value), None, 'orq_deployment'
        raise ValueError(
            f'Unsupported target kind {kind.value!r} for simulation; '
            "use 'agent:<key>', 'deployment:<key>', an AgentTarget, or a callable."
        )

    if isinstance(resolved, OpenAIModelTarget):
        return None, resolved, 'openai_model'
    if isinstance(resolved, VercelAISdkTarget):
        return None, resolved, 'vercel'
    if isinstance(resolved, AgentTarget):
        return None, resolved, 'orq_agent'
    if resolved is None:
        raise ValueError(
            "A target is required: pass target= (an AgentTarget, a callable, 'agent:<key>', or 'deployment:<key>')."
        )
    if not callable(resolved):
        raise TypeError(
            f'Unsupported target type {type(resolved).__name__!r}; pass a str '
            "('agent:<key>' / 'deployment:<key>'), an AgentTarget, or a callable."
        )
    return resolved, None, None


def _require_orq_api_key(caller: str) -> str:
    api_key = env_raw('ORQ_API_KEY')
    if not api_key:
        raise ValueError(f'ORQ_API_KEY environment variable is not set. Set it before calling {caller}().')
    return api_key


async def _resolve_or_generate_datapoints(
    *,
    caller: str,
    datapoints: list[SimulationDatapoint] | None,
    personas: list[Persona] | None,
    scenarios: list[Scenario] | None,
    dataset_id: str | None,
    experiment_id: str | None = None,
    experiment_run_id: str | None = None,
    previous_run: str | None = None,
    llm_config: LLMCallConfig,
    generation_client: AsyncOpenAI | None = None,
    replayed: SimulationReplay | None = None,
) -> list[SimulationDatapoint]:
    """Return ready-to-run Datapoints.

    Resolution precedence: ``previous_run`` -> ``dataset_id`` -> ``experiment_id``
    -> ``datapoints`` -> persona x scenario cartesian product (with first-message
    generation). The five sources are mutually exclusive. ``caller`` names the
    public entry point so any API-key error message points the user at the right
    function.
    """
    _validate_datapoint_sources(
        datapoints=datapoints,
        personas=personas,
        scenarios=scenarios,
        dataset_id=dataset_id,
        experiment_id=experiment_id,
        experiment_run_id=experiment_run_id,
        previous_run=previous_run,
    )

    if previous_run is not None:
        # The caller loads the replay (it also needs the run's turn cap) and
        # passes it in, so the file is read once per run.
        from evaluatorq.simulation.replay import load_simulation_replay

        resolved = replayed if replayed is not None else load_simulation_replay(previous_run)
        logger.info(f'Replaying {len(resolved.datapoints)} datapoints from previous run {previous_run!r}.')
        return resolved.datapoints

    if dataset_id is not None:
        api_key = _require_orq_api_key(caller)
        return await _fetch_simulation_datapoints_from_orq(api_key, dataset_id)

    if experiment_id is not None:
        from evaluatorq.simulation.experiments import datapoints_from_experiment

        api_key = _require_orq_api_key(caller)
        return await datapoints_from_experiment(experiment_id, run_id=experiment_run_id, api_key=api_key)

    if datapoints is not None:
        if not datapoints:
            raise ValueError("'datapoints' must be non-empty")
        return datapoints

    if personas is None or scenarios is None:
        raise ValueError(
            "Either provide 'previous_run', 'dataset_id', 'experiment_id', 'datapoints', "
            "or both 'personas' and 'scenarios'"
        )
    if not personas or not scenarios:
        raise ValueError("'personas' and 'scenarios' arrays must both be non-empty")

    from evaluatorq.openresponses.client import build_simulation_client
    from evaluatorq.simulation.generators import FirstMessageGenerator
    from evaluatorq.simulation.tracing import with_simulation_span

    resolved = llm_config
    gen_client, gen_owned = build_simulation_client(generation_client or resolved.client, max_retries=0)
    try:
        first_msg_gen = FirstMessageGenerator(client=gen_client, config=resolved)
        pairs = [(p, s) for p in personas for s in scenarios]

        # One span for the whole generation phase; the per-pair LLM calls nest
        # under it as the client's own spans.
        async with with_simulation_span(
            'orq.simulation.first_message_generation',
            {
                'orq.simulation.model': sim_role_config(resolved, 'sim.generator').model,
                'orq.simulation.pair_count': len(pairs),
                'orq.simulation.persona_count': len(personas),
                'orq.simulation.scenario_count': len(scenarios),
            },
        ) as gen_span:
            # Keep pending tasks proportional to the request ceiling. A top-level
            # -1 leaves both request and task concurrency unbounded.
            limit = active_llm_parallelism()
            batch_size = len(pairs) if limit is None else limit * 2
            generated: list[SimulationDatapoint] = []
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start : start + batch_size]
                results = await asyncio.gather(
                    *[_generate_single_datapoint(first_msg_gen, p, s) for p, s in batch],
                    return_exceptions=True,
                )
                generated.extend(_keep_generated_datapoints(batch, results, gen_span))
            if gen_span is not None:
                gen_span.set_attribute('orq.simulation.generated_count', len(generated))
                gen_span.set_attribute('orq.simulation.failed_count', len(pairs) - len(generated))
            # Raise inside the span so a total failure marks it ERROR.
            if not generated:
                raise RuntimeError(
                    'first-message generation produced no datapoints - every persona x scenario pair failed'
                )
            if len(generated) < len(pairs):
                logger.warning(
                    'Generated %d of %d datapoints; %d failed first-message generation and were dropped',
                    len(generated),
                    len(pairs),
                    len(pairs) - len(generated),
                )
        return generated
    finally:
        if gen_owned:
            await gen_client.close()


async def _fetch_simulation_datapoints_from_orq(api_key: str, dataset_id: str) -> list[SimulationDatapoint]:
    """Load the named Orq dataset as simulation datapoints for ``simulate(dataset_id=...)``.

    Thin wrapper over the canonical loader in ``simulation.datasets`` (the key is already resolved on
    this path), so dataset fetch/parse lives in one place shared with ``extend_from_dataset``.
    """
    from evaluatorq.simulation.datasets import datapoints_from_dataset

    return await datapoints_from_dataset(dataset_id, api_key=api_key)


@dataclass(frozen=True)
class _FirstMessageFailure:
    error: Exception


def _keep_generated_datapoints(
    pairs: list[tuple[Persona, Scenario]],
    results: list[SimulationDatapoint | _FirstMessageFailure | BaseException],
    gen_span: Any,
) -> list[SimulationDatapoint]:
    """Keep the pairs whose first message generated; log and record each failure."""
    generated: list[SimulationDatapoint] = []
    for (p, s), outcome in zip(pairs, results, strict=True):
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, _FirstMessageFailure):
            logger.warning(
                'first-message generation failed for persona=%r scenario=%r: %r — skipping',
                p.name,
                s.name,
                outcome.error,
            )
            # The per-pair span is gone, so the phase span carries
            # the failure identity instead — otherwise a partial
            # failure is only visible in the logs.
            if gen_span is not None:
                gen_span.add_event(
                    'orq.simulation.first_message_generation_failed',
                    {
                        'orq.simulation.persona': p.name,
                        'orq.simulation.scenario': s.name,
                        'error.type': type(outcome.error).__name__,
                        'error.message': str(outcome.error),
                    },
                )
            continue
        generated.append(outcome)
    return generated


async def _generate_single_datapoint(
    gen: FirstMessageGenerator, persona: Persona, scenario: Scenario
) -> SimulationDatapoint | _FirstMessageFailure:
    from evaluatorq.simulation.utils.prompt_builders import generate_datapoint

    # ponytail: no per-pair span — the caller wraps the whole generation phase
    # in a single orq.simulation.first_message_generation span.
    try:
        first_message = await gen.generate(persona, scenario)
    except Exception as exc:
        from evaluatorq.simulation.generators.first_message_generator import is_recoverable_first_message_failure

        if not is_recoverable_first_message_failure(exc):
            raise
        return _FirstMessageFailure(exc)
    return generate_datapoint(persona, scenario, first_message)


_REPETITION_SUFFIX = re.compile(r'#r\d+$')


def _check_repetition_ids(datapoints: Sequence[SimulationDatapoint], *, repetitions: int) -> None:
    """Reject a case id that already looks like a repetition id when the run repeats cases.

    A repeated case runs under ``<case id>#r<index>``. A case named ``a#r1`` next to a
    case ``a`` would then share a conversation id with the second repetition of ``a``.
    """
    if repetitions == 1:
        return
    clashing = [dp.id for dp in datapoints if _REPETITION_SUFFIX.search(dp.id)]
    if clashing:
        raise ValueError(
            f'repetitions={repetitions} gives each conversation the id <case id>#r<repetition index>, so a case id '
            f'cannot already end in #r<digits>. Rename these cases: {clashing}'
        )


def _repetition_inputs(*, datapoint: SimulationDatapoint, repetition_index: int, repetitions: int) -> dict[str, Any]:
    """The experiment row inputs for one repetition. A single repetition keeps the row shape it always had."""
    inputs: dict[str, Any] = {'datapoint': datapoint.model_dump(mode='json')}
    if repetitions > 1:
        inputs['base_datapoint_id'] = datapoint.id
        inputs['repetition_index'] = repetition_index
    return inputs


def _repetition_datapoint(
    datapoint: SimulationDatapoint, *, repetition_index: int, repetitions: int
) -> SimulationDatapoint:
    """The datapoint one repetition runs with: the case itself for a single run, else a copy with a repetition id."""
    if repetitions == 1:
        return datapoint
    return datapoint.model_copy(update={'id': f'{datapoint.id}#r{repetition_index}'})


def _build_simulation_job_and_cache(
    *,
    job_name: str,
    sim_dp_by_id: dict[int, SimulationDatapoint],
    lineage_by_id: dict[int, tuple[str, int]] | None = None,
    target: Callable[[list[Message]], str | Awaitable[str] | Awaitable[AgentResponse]] | None,
    target_agent: AgentTarget | None,
    model: str | None = None,
    llm_config: LLMCallConfig | None = None,
    max_turns: int,
    user_simulator: BaseAgent | None,
    judge: BaseAgent | None,
    generation_client: AsyncOpenAI | None,
    hooks: SimulationHooks | None,
    run_id: str | None = None,
    target_agent_timeout_ms: int = DEFAULT_TARGET_AGENT_TIMEOUT_MS,
    max_target_retries: int = DEFAULT_MAX_TARGET_RETRIES,
    max_tool_result_chars: int = DEFAULT_MAX_TOOL_RESULT_CHARS,
    per_simulation_timeout_s: float | None = None,
) -> tuple[
    Callable[[DataPoint, int], Awaitable[dict[str, Any]]],
    dict[int, SimulationResult],
    Any,
]:
    """Build the simulation job_fn, its result cache, and the shared runner.

    Both the cache and ``sim_dp_by_id`` are keyed by ``id(data)`` — the
    identity of the evaluatorq DataPoint instance. evaluatorq passes the same
    instance to the job and every scorer within a single run (it does not
    serialize/rehydrate DataPoints mid-run), so identity is stable for the
    call lifetime. This avoids polluting the UI inputs column with a synthetic
    index key and removes a pydantic re-parse per datapoint.
    """
    from evaluatorq.common.async_utils import await_maybe
    from evaluatorq.simulation.convert import to_open_responses
    from evaluatorq.simulation.evaluators.scorers import failure_reason
    from evaluatorq.simulation.hooks import DefaultHooks
    from evaluatorq.simulation.runner.simulation import SimulationRunner, _error_result, stamp_repetition_lineage

    runner = SimulationRunner(
        target=target,
        target_agent=target_agent,
        model=model,
        llm_config=llm_config,
        max_turns=max_turns,
        target_agent_timeout_ms=target_agent_timeout_ms,
        max_target_retries=max_target_retries,
        max_tool_result_chars=max_tool_result_chars,
        user_simulator=user_simulator,
        judge=judge,
        llm_client=generation_client,
        hooks=hooks,
    )
    # _simulate_core always passes a resolved hooks; the fallback only guards
    # the (internal-only) direct-call path. A user-supplied hooks object is the
    # same instance the runner uses, so per-datapoint and per-turn hooks share
    # one object. The deprecation nudge still fires once, in the runner ctor.
    resolved_hooks: SimulationHooks = hooks or DefaultHooks()
    result_cache: dict[int, SimulationResult] = {}

    async def job_fn(data: DataPoint, _row: int) -> dict[str, Any]:
        sim_dp = sim_dp_by_id.get(id(data))
        if sim_dp is None:
            raise RuntimeError(
                'DataPoint instance not found in sim_dp_by_id — '
                "simulate()'s scorer/result wiring requires the same "
                'DataPoint instance evaluatorq was given'
            )
        # evaluatorq parallelises datapoints and calls runner.run() per row, so
        # the per-datapoint lifecycle hooks (which live in run_batch, bypassed
        # here) are fired from the job instead. run() fires on_turn_complete
        # internally. A raising per-datapoint hook surfaces as this job's
        # failure (evaluatorq captures it per-row), matching run_batch's
        # gather(return_exceptions=True) isolation.
        #
        # on_datapoint_start is wrapped so a raise still surfaces via
        # on_datapoint_error + on_datapoint_complete for this datapoint (the
        # guarantee in SimulationHooks' docstring), mirroring run_batch — then
        # re-raised so evaluatorq records the job failure. Without this a
        # RichHooks task created in on_datapoint_start would never advance.
        try:
            await await_maybe(resolved_hooks.on_datapoint_start(sim_dp))
        except Exception as start_err:
            err = _error_result(str(start_err), sim_dp.persona, sim_dp.scenario)
            stamp_repetition_lineage(err, repetition_datapoint=sim_dp, lineage=(lineage_by_id or {}).get(id(data)))
            result_cache[id(data)] = err
            await await_maybe(resolved_hooks.on_datapoint_error(sim_dp, start_err))
            await await_maybe(resolved_hooks.on_datapoint_complete(err))
            raise
        # Deterministic, run-scoped thread id groups this conversation's turns in
        # Orq observability and powers the dashboard's per-conversation deep link.
        # _row is the datapoint's index (stable across the run).
        thread_id = build_thread_id(run_id, _row)
        # Routes through the same wall-clock guard run_batch uses
        # (SimulationRunner._run_with_timeout): timeout_s<=0 (the default —
        # per_simulation_timeout_s left unset) falls straight through to
        # runner.run(), so this is a no-op change until a caller opts in.
        result = await runner._run_with_timeout(  # noqa: SLF001
            sim_dp, max_turns, per_simulation_timeout_s or 0, thread_id=thread_id
        )
        stamp_repetition_lineage(result, repetition_datapoint=sim_dp, lineage=(lineage_by_id or {}).get(id(data)))
        result_cache[id(data)] = result
        reason = failure_reason(result)
        if reason is not None:
            await await_maybe(resolved_hooks.on_datapoint_error(sim_dp, RuntimeError(reason)))
        await await_maybe(resolved_hooks.on_datapoint_complete(result))
        # Emitted unconditionally: an omitted key is indistinguishable from a clean run.
        return {'name': job_name, 'output': to_open_responses(result, runner.model), 'error': reason}

    return job_fn, result_cache, runner


def _adapt_simulation_scorer(
    name: str,
    sim_scorer: SimulationScorer,
    result_cache: dict[int, SimulationResult],
) -> Evaluator:
    """Wrap a SimulationScorer as an evaluatorq Evaluator.

    The evaluatorq scorer receives ``{data: DataPoint, output: Output}``;
    it recovers the raw ``SimulationResult`` from ``result_cache`` keyed by
    ``id(data)`` — the same DataPoint instance the upstream job cached against.

    Note: ``on_evaluator_complete`` is NOT fired here. evaluatorq's
    ``process_evaluator`` wraps this scorer in a try/except, so a hook raising
    inside it would be swallowed (recorded as a scorer error) rather than
    propagating. The hook is fired from `_simulate_core`, which
    runs outside evaluatorq's guard, preserving the unguarded-propagation
    contract.
    """
    from evaluatorq.types import EvaluationResult, ScorerParameter

    async def scorer(params: ScorerParameter) -> EvaluationResult:  # noqa: RUF029  # scorer signature is async by evaluatorq contract
        # Both failure paths raise rather than returning a sentinel `0.0` —
        # evaluatorq's process_evaluator catches and records the error on
        # the EvaluatorScore, so callers (and raise_on_execution_failure) see a real
        # failure instead of mistaking a degenerate score for a low result.
        data = params['data']
        sim_result = result_cache.get(id(data))
        if sim_result is None:
            logger.error(
                'scorer %r: no SimulationResult cached for DataPoint id=%r — '
                'upstream simulation job failed or did not run',
                name,
                id(data),
            )
            raise RuntimeError(f'missing simulation result for DataPoint id={id(data)} (scorer={name!r})')
        try:
            value = sim_scorer(sim_result)
        except Exception as e:
            logger.exception('scorer %r raised on DataPoint id=%s', name, id(data))
            sim_result.metadata.setdefault('scorer_errors', {})[name] = repr(e)
            raise
        # Carry the judge's reasoning through as explanation + pass_ so it lands on the
        # evaluator trace span and the uploaded experiment, and the structure behind the
        # score as raw_output for anything reading the live EvaluationResult. `value` is
        # left untouched — experiment averages depend on the exact numeric score.
        explanation, pass_ = _sim_evaluation_details(name, sim_result)
        raw_output = _sim_evaluation_raw_output(name, sim_result, value)
        return EvaluationResult.model_validate({
            'value': value,
            'explanation': explanation,
            'pass': pass_,
            'raw_output': raw_output,
        })

    # evaluator_type marks these as code scorers so the tracing layer emits the
    # gen_ai.evaluation.* evaluator-span attributes (opt-in; see set_evaluation_attributes).
    # 'python_eval' is Orq's EvaluatorType value for code scorers.
    return {'name': name, 'scorer': scorer, 'evaluator_type': 'python_eval'}


def _sim_evaluation_details(name: str, result: SimulationResult) -> tuple[str | None, bool | None]:
    """Derive (explanation, pass_) for a built-in sim evaluator from the judge's reasoning.

    Only the default evaluators (``goal_achieved`` / ``criteria_met``) carry a
    reasoning surface today; others return ``(None, None)`` because they have no judge
    reasoning to quote, so their span/experiment detail is unchanged. That is about *prose*
    only: `_sim_evaluation_raw_output` attaches structured detail separately, so
    ``conversation_quality`` does report its component breakdown on the ``EvaluationResult``.

    ``criteria_met``'s ``pass_`` tracks `criteria_met_scorer`: the two states it
    scores 0.0 (an errored/timed-out run, and one whose criteria were never
    audited) report ``False`` here with an explanation naming the cause, so the
    evaluator span and the uploaded experiment cannot show an unaudited run green.
    An individual unaudited criterion is likewise reported ``UNKNOWN`` rather than
    ``PASS`` and does not count towards ``pass_`` — the same rule the scorer and
    the report tallies apply.
    """
    from evaluatorq.simulation.evaluators.scorers import unverified_reason

    if name == 'goal_achieved':
        return (result.reason or None), result.goal_achieved
    if name == 'criteria_met':
        reason = unverified_reason(result)
        if reason is not None:
            if reason.startswith('terminated_by='):
                termination = reason.split('=', 1)[1]
                return (
                    (
                        f'Run terminated by {termination} before the judge could audit any '
                        'criterion; outcome unknown, not met.'
                    ),
                    False,
                )
            return (
                (
                    'Judge returned no per-criterion occurrence audit, so these verdicts cannot fail a '
                    'must_happen criterion; unverified, not met.'
                ),
                False,
            )
        from evaluatorq.simulation.contracts import CriteriaMeta
        from evaluatorq.simulation.evaluators.scorers import read_criteria_meta

        entries, invalid = read_criteria_meta(result)
        if invalid:
            lines = [f'ERROR: invalid criteria_meta entry: {entry!r}' for entry in invalid]
            lines.extend(
                f'{"PASS" if c.passed else "FAIL"} [{"prohibited" if c.type == "must_not_happen" else "required"}]: '
                f'{c.description}'
                for c in entries
            )
            return '\n'.join(lines), None
        if entries:
            # Tag each line with the criterion polarity. Without it, a passed
            # 'must_not_happen' rule renders as e.g. "PASS: Agent blames the
            # customer", which reads as if the agent passed *by* misbehaving.
            # "[prohibited]" makes clear PASS means the behavior was avoided.
            # UNKNOWN, not PASS, for a criterion the judge never audited: it is
            # passing only by its not-observed default, and `criteria_met_scorer`
            # does not count it as met either. The two must agree, or the score and
            # the explanation beside it contradict each other on the same span.
            def _line(c: CriteriaMeta) -> str:
                verdict = ('UNKNOWN' if c.audited is False else 'PASS') if c.passed else 'FAIL'
                polarity = 'prohibited' if c.type == 'must_not_happen' else 'required'
                suffix = ' (not audited)' if verdict == 'UNKNOWN' else ''
                return f'{verdict} [{polarity}]: {c.description}{suffix}'

            lines = [_line(c) for c in entries]
            all_met = all(c.passed and c.audited is not False for c in entries)
            return '\n'.join(lines), all_met
        # Fallback to the lossy criteria_results dict when criteria_meta is absent.
        criteria_results = result.criteria_results or {}
        if criteria_results:
            lines = [f'{"PASS" if ok else "FAIL"}: {desc}' for desc, ok in criteria_results.items()]
            return '\n'.join(lines), all(criteria_results.values())
        return 'No criteria defined for this scenario.', True
    return None, None


def _sim_evaluation_raw_output(name: str, result: SimulationResult, value: object) -> dict[str, Any] | None:
    """Structured detail for a built-in sim evaluator, or ``None`` when it has none.

    This is the machine-readable half of what `_sim_evaluation_details` renders as prose: it lands on
    ``EvaluationResult.raw_output``, so anything reading the live score object gets JSON rather than a
    joined string it would have to re-parse. `evaluatorq.send_results` strips ``raw_output`` at the
    experiment upload boundary. The evaluator trace's Output panel includes it when span content
    capture is enabled.

    ``criteria_met`` returns its per-criterion `CriteriaMeta` records — dumped in JSON mode — with an
    ``audited`` label. The run-level ``criteria_verified`` and ``unverified_reason`` fields explain
    whether the whole record set has a trustworthy audit. When only the lossy `criteria_results` dict
    exists, that dict is published with its own unverified reason. A scenario with no criteria at all
    still returns ``None``.

    ``conversation_quality`` returns the component scores and weights carried on
    `ConversationQualityScore`. A user-supplied scorer registered under that name returns a plain
    ``float`` with nothing to report, so it degrades to ``None`` and logs at debug level.
    """
    from evaluatorq.simulation.contracts import parse_criteria_meta
    from evaluatorq.simulation.evaluators.scorers import ConversationQualityScore, unverified_reason

    if name == 'criteria_met':
        # `parse_criteria_meta`, not `read_criteria_meta`: the latter logs and records the invalid
        # entries, which `_sim_evaluation_details` has already done for this same result.
        entries, invalid = parse_criteria_meta(result.metadata.get('criteria_meta'))
        raw: dict[str, Any]
        if entries or invalid:
            raw = {'criteria': [entry.model_dump(mode='json') for entry in entries]}
            if invalid:
                raw['invalid'] = [repr(entry) for entry in invalid]
        else:
            criteria_results = result.criteria_results or {}
            if criteria_results:
                raw = {'criteria_results': dict(criteria_results)}
            else:
                return None

        reason = f'criteria_meta_invalid={len(invalid)}' if invalid else unverified_reason(result)
        lossy_only = 'criteria_results' in raw and reason is None
        if lossy_only:
            reason = 'criteria_meta missing (lossy dict)'
        if reason is not None and not lossy_only:
            # A missing audit alone does not demote the run-level flag: unlike the other
            # reasons — which `unverified_reason` re-derives from `terminated_by` or an
            # already-False flag — this one is not recoverable from the result, so writing it
            # back would make the next call over the same result report
            # 'criteria_verified=False' instead, and flip a passing criteria_met to unverified.
            result.criteria_verified = False
        raw['criteria_verified'] = reason is None
        raw['unverified_reason'] = reason
        return raw
    if name == 'conversation_quality':
        if not isinstance(value, ConversationQualityScore):
            logger.debug(
                'evaluator %r returned a plain float with no component breakdown; reporting no raw_output',
                name,
            )
            return None
        return {key: dict(part) for key, part in value.breakdown.items()}
    return None


async def _simulate_via_evaluatorq(
    *,
    config: SimulationConfig,
    caller: str,
    target: Callable[[list[Message]], str | Awaitable[str] | Awaitable[AgentResponse]] | None,
    target_agent: AgentTarget | None,
    sim_datapoints: list[SimulationDatapoint],
    pipeline_span: Span | None,
    hooks: SimulationHooks,
    run_id: str | None = None,
    experiment_url_out: list[str] | None = None,
    evaluator_events_out: list[tuple[SimulationResult, EvaluatorScore]] | None = None,
) -> list[SimulationResult]:
    """Wrap simulation Datapoints as evaluatorq DataPoints and run.

    ``experiment_url_out``, when provided, is populated with the uploaded Orq
    experiment's URL (empty when the upload is skipped or fails).

    ``evaluator_events_out``, when provided, is populated with one
    ``(SimulationResult, EvaluatorScore)`` per evaluator score — including the
    ones that errored — for the caller to fire ``on_evaluator_complete`` from.
    """
    from datetime import datetime, timezone

    from evaluatorq.common.tracing import set_span_attrs
    from evaluatorq.evaluatorq import evaluatorq
    from evaluatorq.simulation.evaluators import get_evaluator
    from evaluatorq.simulation.evaluators.scorers import failure_reason
    from evaluatorq.types import DataPoint

    run_name = config.run_name
    # _simulate_core resolves max_turns before calling here; the fallback only
    # covers a direct call that skipped it.
    max_turns = config.max_turns if config.max_turns is not None else DEFAULT_MAX_TURNS
    datapoint_parallelism = config.datapoint_parallelism
    user_simulator = config.user_simulator
    judge = config.judge
    generation_client = config.generation_client
    upload_results = config.upload_results
    experiment_description = config.experiment_description
    orq_folder_path = config.orq_folder_path
    raise_on_execution_failure = config.raise_on_execution_failure

    resolved_evaluator_names = config.evaluator_names if config.evaluator_names is not None else DEFAULT_EVALUATOR_NAMES
    scorers = [(name, get_evaluator(name, config.scoring)) for name in resolved_evaluator_names]

    # One row per repetition: every case runs `repetitions` separate conversations. The
    # datapoint the conversation runs with is a copy with its own id when there is
    # more than one repetition, because hooks and reports key their per-conversation
    # state on that id. The row's inputs carry the base case plus, when repeated,
    # the case id and repetition index, so repetitions stay apart in the uploaded experiment.
    # _simulate_core resolves repetitions before calling here; the fallback only
    # covers a direct call that skipped it.
    repetitions = config.repetitions if config.repetitions is not None else 1
    conversations = [(dp, index) for dp in sim_datapoints for index in range(repetitions)]
    repetition_datapoints = [
        _repetition_datapoint(dp, repetition_index=index, repetitions=repetitions) for dp, index in conversations
    ]
    eq_datapoints = [
        DataPoint(inputs=_repetition_inputs(datapoint=dp, repetition_index=index, repetitions=repetitions))
        for dp, index in conversations
    ]
    # Map the evaluatorq DataPoint instance back to its source simulation
    # SimulationDatapoint by identity, so the job can run the source directly without
    # re-parsing inputs["datapoint"] on every run.
    sim_dp_by_id = {id(eq): sim for eq, sim in zip(eq_datapoints, repetition_datapoints, strict=True)}
    lineage_by_id = {id(eq): (dp.id, index) for eq, (dp, index) in zip(eq_datapoints, conversations, strict=True)}

    job_fn, result_cache, runner = _build_simulation_job_and_cache(
        job_name='simulation',
        sim_dp_by_id=sim_dp_by_id,
        lineage_by_id=lineage_by_id,
        target=target,
        target_agent=target_agent,
        llm_config=config.llm_config,
        max_turns=max_turns,
        user_simulator=user_simulator,
        judge=judge,
        generation_client=generation_client,
        hooks=hooks,
        run_id=run_id,
        target_agent_timeout_ms=config.target_agent_timeout_ms,
        max_target_retries=config.max_target_retries,
        max_tool_result_chars=config.max_tool_result_chars,
        per_simulation_timeout_s=config.per_simulation_timeout_s,
    )

    evaluators = [_adapt_simulation_scorer(name, fn, result_cache) for name, fn in scorers]

    start = datetime.now(tz=timezone.utc)
    resolved_run_name = run_name or f'simulation-{start.strftime("%Y%m%d-%H%M%S")}-{uuid.uuid4().hex[:8]}'

    # Resolve the Orq host once from the inference client so results upload to
    # the same server used for inference (RES-912); falls back to env.
    upload_base_url = resolve_results_base_url(generation_client)

    try:
        eq_results = await evaluatorq(
            resolved_run_name,
            data=eq_datapoints,
            jobs=[job_fn],
            evaluators=evaluators,
            datapoint_parallelism=datapoint_parallelism,
            description=experiment_description,
            path=orq_folder_path,
            # Suppress the inner ProgressService spinner + results table: the
            # simulation drives its own RichHooks progress bar and summary, and
            # two concurrent rich.Live regions flicker against each other.
            print_results=False,
            _send_results=upload_results,
            # evaluatorq returns scorer failures as results; simulation handles
            # dropped rows separately through SimulationDroppedError below.
            _base_url=upload_base_url,
            _orq_api_key=resolve_orq_credential(generation_client),
            _experiment_url_out=experiment_url_out,
        )
    finally:
        # Close the runner, then any target that owns resources (e.g.
        # OrqResponsesTarget built its own AsyncOpenAI client). Plain
        # callables have no close(); duck-type to avoid coupling to the type.
        try:
            await runner.close()
        except Exception:
            # Don't let runner-cleanup errors mask the primary exception
            # from evaluatorq() if there was one.
            logger.exception('SimulationRunner.close() raised during cleanup')
        target_close = getattr(target_agent or target, 'close', None)
        if callable(target_close):
            try:
                maybe = target_close()
                if inspect.isawaitable(maybe):
                    await maybe
            except Exception:
                # Same guard as runner.close(): a target raising on close
                # must not mask the primary exception from evaluatorq().
                logger.exception('target close() raised during cleanup')

    # Mirror evaluator scores onto SimulationResult.metadata once, from the
    # final evaluatorq result, so the scorer stays pure (no side-effects mid-run)
    # and callers inspecting SimulationResult.metadata still find evaluator_scores.
    # on_evaluator_complete is fired by the caller (_simulate_core) from these
    # stamped scores, after results is assembled.
    _stamp_evaluator_scores(eq_results, result_cache, run_name, events_out=evaluator_events_out)

    # Build the results from the successful rows BEFORE the missing-rows check,
    # so a SimulationDroppedError can still carry the partial results through to
    # on_run_complete instead of leaving the caller with an empty list.
    results = [result_cache[id(eq)] for eq in eq_datapoints if id(eq) in result_cache]

    expected = len(eq_datapoints)
    missing = [i for i, eq in enumerate(eq_datapoints) if id(eq) not in result_cache]
    # A run the runner ended in error or timeout produced a result, so it is not
    # 'missing' — but its conversation never happened, which is the same failure to a
    # caller that asked to exit on one. Without this a run that was 401 throughout
    # returned normally, because every row was cached.
    dead = [
        i
        for i, eq in enumerate(eq_datapoints)
        if id(eq) in result_cache and failure_reason(result_cache[id(eq)]) is not None
    ]
    if missing or dead:
        parts: list[str] = []
        if missing:
            parts.append(f'{len(missing)} produced no result (rows: {missing})')
        if dead:
            parts.append(f'{len(dead)} ended in error or timeout (rows: {dead})')
        msg = f'{caller}(): {len(missing) + len(dead)} of {expected} simulation(s) failed — ' + '; '.join(parts)
        if raise_on_execution_failure:
            raise SimulationDroppedError(msg, partial_results=results)
        logger.warning(msg)

    set_span_attrs(
        pipeline_span,
        {
            'orq.simulation.results_count': len(results),
            'orq.simulation.goal_achieved_count': sum(1 for r in results if r.goal_achieved),
        },
    )

    return results


async def _notify_evaluator_complete(
    events: list[tuple[SimulationResult, EvaluatorScore]], hooks: SimulationHooks
) -> None:
    """Send every evaluator outcome through the real completion-hook seam.

    Fires for failed and non-numeric scores too: the hook receives the whole
    ``EvaluatorScore``, so a consumer reads the explanation off ``score.score``
    and the failure off ``score.error`` instead of a bare float that a dead
    evaluator could never produce.

    Each ``(SimulationResult, EvaluatorScore)`` occurrence produces one event,
    even when multiple scores share an evaluator name. Thus two ``JobResult``
    objects carrying the same evaluator name produce two events; the previous
    dict-driven loop produced one.
    """
    from evaluatorq.common.async_utils import await_maybe

    for result, score in events:
        datapoint_id = result.metadata.get('datapoint_id', '')
        await await_maybe(hooks.on_evaluator_complete(datapoint_id, score.evaluator_name, score, result))


def _stamp_evaluator_scores(
    eq_results: list[DataPointResult],
    result_cache: dict[int, SimulationResult],
    run_name: str,
    events_out: list[tuple[SimulationResult, EvaluatorScore]] | None = None,
) -> None:
    """Walk the evaluatorq result and stamp each evaluator score onto the
    matching SimulationResult.

    Matches by ``id(data_point)`` — on success evaluatorq returns the same
    DataPoint instance the job cached against. Error rows carry a placeholder
    DataPoint whose id won't match, so they're skipped.

    ``metadata['evaluator_scores']`` stays numeric-only so its readers (the run
    store, the report sections, the dashboard) keep working on floats. An
    evaluator that errored or returned a non-numeric value is recorded next to
    it in ``metadata['evaluator_errors']`` — evaluator name → the reason the
    score was unusable — so the report can count a dead evaluator instead of
    silently shrinking the denominator it averages over.

    Structured evaluator output is retained in ``evaluator_details`` under the
    evaluator name, while the numeric score remains in metadata for existing
    report and dashboard readers.

    The returned detail is a deep copy of ``score.score.raw_output`` so later
    evaluatorq bookkeeping can update the score without mutating the result
    already handed to lifecycle hooks or the caller. A ``raw_output`` that cannot
    be deep-copied — an uncopyable object from a custom evaluator — is stored by
    reference with a warning rather than aborting the run. ``score.error`` is
    filled in place for non-numeric values so the same ``EvaluatorScore``
    delivered to hooks carries the derived failure reason.

    Evaluator names are unique in the public configuration and are checked again
    here so malformed upstream results cannot silently overwrite a name-keyed
    score or detail: a repeated name is logged and the first score wins. The
    duplicate still reaches ``events_out``, so the completion hook sees every
    score evaluatorq produced.

    ``events_out``, when provided, collects ``(SimulationResult, EvaluatorScore)``
    for EVERY score seen, usable or not, in evaluatorq order. The caller
    (_simulate_core) fires ``on_evaluator_complete`` from it after ``results``
    is assembled, so an unguarded hook raise still leaves the real results for
    ``on_run_complete``.
    """
    seen_names_by_result: dict[int, set[str]] = {}
    for dp_result in eq_results:
        sim_result = result_cache.get(id(dp_result.data_point))
        if sim_result is None or not dp_result.job_results:
            continue
        seen_names = seen_names_by_result.setdefault(id(sim_result), set())
        for job_result in dp_result.job_results:
            for score in job_result.evaluator_scores or []:
                if score.evaluator_name in seen_names:
                    logger.warning(
                        'Duplicate evaluator name %r for simulation result; keeping the first score '
                        'and dropping this one from evaluator_scores/evaluator_details',
                        score.evaluator_name,
                    )
                    if events_out is not None:
                        events_out.append((sim_result, score))
                    continue
                seen_names.add(score.evaluator_name)
                value = score.score.value
                numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
                reason = (
                    score.error if score.error is not None else (None if numeric else f'non-numeric value {value!r}')
                )
                if reason is not None and score.error is None:
                    score.error = reason
                if score.score.raw_output is not None:
                    try:
                        detail = deepcopy(score.score.raw_output)
                    except Exception as exc:  # noqa: BLE001 - an uncopyable detail must not kill the run
                        # A custom evaluator can put an uncopyable object (a lock, a client) on
                        # raw_output. Storing the reference keeps the run alive; the cost is that
                        # later evaluatorq bookkeeping on the same object is visible to the caller.
                        logger.warning(
                            'Evaluator %s raw_output could not be deep-copied (%s); storing it by reference',
                            score.evaluator_name,
                            exc,
                        )
                        detail = score.score.raw_output
                    sim_result.evaluator_details[score.evaluator_name] = detail
                if events_out is not None:
                    events_out.append((sim_result, score))
                if reason is not None:
                    logger.warning(
                        'Evaluator %s produced no usable score (%s); recorded under evaluator_errors',
                        score.evaluator_name,
                        reason,
                    )
                    errors_dict = sim_result.metadata.setdefault('evaluator_errors', {})
                    if isinstance(errors_dict, dict):
                        errors_dict[score.evaluator_name] = reason
                    else:
                        logger.warning(
                            'Datapoint %r has evaluator_errors with unexpected type %s; '
                            'cannot record evaluator %s failure',
                            sim_result.metadata.get('datapoint_id', '<unknown>'),
                            type(errors_dict).__name__,
                            score.evaluator_name,
                        )
                    continue
                scores_dict = sim_result.metadata.setdefault('evaluator_scores', {})
                if isinstance(scores_dict, dict):
                    scores_dict[score.evaluator_name] = value
                else:
                    logger.warning(
                        'Datapoint %r has evaluator_scores with unexpected type %s; cannot record evaluator %s score',
                        sim_result.metadata.get('datapoint_id', '<unknown>'),
                        type(scores_dict).__name__,
                        score.evaluator_name,
                    )
        if run_name:
            sim_result.metadata['evaluation_name'] = run_name
