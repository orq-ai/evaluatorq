"""CLI for evaluatorq agent simulation.

Three execution verbs:
    generate  — datapoints only (no simulation)
    simulate  — simulate pre-built datapoints
    run       — generate then simulate in one shot

``run`` is a convenience: it generates datapoints in-process and simulates them
under a single pipeline span (via ``generate_and_simulate``). It is not a literal
``generate`` + ``simulate`` pipe — it does not require an intermediate file. To
capture the exact generated inputs for reproducible re-runs, pass
``--datapoints PATH`` (then re-feed that file to ``sim simulate --input``).

Usage:

```bash
evaluatorq sim generate --agent-description "..." --datapoints dp.jsonl
evaluatorq sim simulate --input dp.jsonl --target my-agent
evaluatorq sim run --agent-description "..." --openai-model gpt-5.6-luna
evaluatorq sim run --agent-description "..." --target my-agent --datapoints dp.jsonl
evaluatorq sim export --input results.jsonl --output payload.json
evaluatorq sim validate-dataset dp.jsonl
evaluatorq sim runs
```
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import sys
import warnings
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, NoReturn, cast

import typer
from loguru import logger

from evaluatorq.common import cli_width  # noqa: F401  — import for its non-TTY width side effect
from evaluatorq.common.cli_config import (
    JSON_OUTPUT_HELP,
    Flag,
    config_option_help,
    echo_schema,
    explicitly_set,
    json_flag,
    model_kwargs,
    reserve_stdout_for_json,
    resolve_config,
)
from evaluatorq.common.cli_epilog import examples as _examples
from evaluatorq.common.cli_errors import emit_error
from evaluatorq.common.cli_help import CONTEXT_SETTINGS, MODEL_OPTION_NOTE
from evaluatorq.common.cli_json import echo_json
from evaluatorq.common.cli_tty import shell_path, should_skip_confirm
from evaluatorq.common.env_config import DEFAULT_ORQ_BASE_URL, env_raw
from evaluatorq.common.llm_client import (
    ModelClientMismatchError,
    configured_llm_provider,
    require_models_served_by_provider,
)
from evaluatorq.common.llm_limit import DEFAULT_LLM_PARALLELISM, check_llm_parallelism_option, llm_concurrency_limit
from evaluatorq.common.model_roles import role_model
from evaluatorq.common.parallelism import DEFAULT_DATAPOINT_PARALLELISM
from evaluatorq.common.run_manifest import read_manifest
from evaluatorq.contracts import LLMCallConfig, SaveMode
from evaluatorq.dashboard.library import _manifest_card_id, report_id
from evaluatorq.simulation.contracts import DEFAULT_MAX_TURNS, DEFAULT_RUN_NAME
from evaluatorq.simulation.run_config import (
    GenerateAndSimulateCliConfig,
    SimulateCliConfig,
)
from evaluatorq.simulation.utils.run_store import get_sim_runs_dir as _get_sim_runs_dir
from evaluatorq.simulation.utils.run_store import sanitise_run_name as _sanitise_run_name
from evaluatorq.simulation.utils.run_store import write_report as _write_report

if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic import BaseModel

    from evaluatorq.common.cli_config import ModelT
    from evaluatorq.simulation.contracts import SimulationDatapoint, SimulationRun


class _SchemaCommand(str, Enum):
    SIMULATE = 'simulate'
    RUN = 'run'


app = typer.Typer(
    name='sim',
    help=(
        'Agent simulation pipeline.\n\n'
        '  generate  ->  simulate  ->  dashboard   freeze inputs, run them, explore\n'
        '  run                                  generate + simulate in one shot\n'
        '  upload-dataset / --dataset-id       round-trip through an Orq dataset\n'
        '  simulate --experiment-id            replay a prior Orq experiment run\n\n'
        'Use `eq sim COMMAND --help` for command-specific options.'
    ),
    no_args_is_help=True,
    rich_markup_mode='rich',
    context_settings=CONTEXT_SETTINGS,
)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def _configure_logging(verbosity: int, console: Any = None) -> None:
    if verbosity < 0:
        level = logging.ERROR
    elif verbosity == 0:
        level = logging.WARNING
    elif verbosity == 1:
        level = logging.INFO
    else:
        level = logging.DEBUG

    # When a Rich console is provided (a live Progress region is active), route
    # both log streams through it so writes are serialised with the live region
    # instead of racing it on raw stderr — that race is what caused the flicker.
    logger = logging.getLogger('evaluatorq')
    logger.setLevel(level)
    if not logger.handlers:
        if console is not None:
            from rich.logging import RichHandler

            handler: logging.Handler = RichHandler(console=console, show_path=False, rich_tracebacks=True)
        else:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))
        logger.addHandler(handler)
    try:
        from loguru import logger as loguru_logger

        loguru_logger.remove()
        # markup=False: loguru lines start with a literal '[simulation]' tag which
        # Rich would otherwise parse as a (non-existent) style and silently strip.
        sink = (lambda m: console.print(m, end='', markup=False)) if console is not None else sys.stderr
        loguru_logger.add(sink, level=level)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Target resolution
# ---------------------------------------------------------------------------


def _resolve_target(
    *,
    target: str | None,
    vercel_url: str | None,
    openai_model: str | None,
    memory_entity_id: str | None = None,
) -> Any:
    """Resolve exactly one target flag to an AgentTarget.

    Raises typer.BadParameter when zero or more than one flag is set.
    """
    supplied = {
        '--target': target,
        '--vercel-url': vercel_url,
        '--openai-model': openai_model,
    }
    active = {k: v for k, v in supplied.items() if v is not None}

    if len(active) == 0:
        raise typer.BadParameter('Provide exactly one of: --target, --vercel-url, --openai-model')
    if len(active) > 1:
        raise typer.BadParameter(f'Only one target flag allowed; got: {", ".join(active)}')
    if memory_entity_id is not None and not memory_entity_id.strip():
        # A blank id would be silently dropped downstream (falsy check in the
        # target) and reproduce the exact 400 the flag exists to prevent.
        raise typer.BadParameter('--memory-entity cannot be blank.')
    if memory_entity_id is not None and target is None:
        raise typer.BadParameter('--memory-entity requires --target agent:<key> (or a bare <key>).')

    if target is not None:
        from evaluatorq.redteam.contracts import TargetKind

        kind, value = _parse_target_spec(target)
        if kind == TargetKind.AGENT:
            agent_target = _make_sim_agent_backend().create_target(value)
            if memory_entity_id is not None:
                agent_target.memory_entity_id = memory_entity_id
            return agent_target
        if kind == TargetKind.DEPLOYMENT:
            if memory_entity_id is not None:
                raise typer.BadParameter('--memory-entity requires --target agent:<key> (or a bare <key>).')
            _require_orq_api_key('--target deployment:<key>')
            from evaluatorq.simulation.adapters import from_orq_deployment

            return from_orq_deployment(value)
        raise typer.BadParameter(f'Unsupported target kind for sim: {kind}')

    if vercel_url is not None:
        from evaluatorq.integrations.vercel_ai_sdk_integration import VercelAISdkTarget

        return VercelAISdkTarget(vercel_url)

    # openai_model
    if configured_llm_provider() is None:
        raise typer.BadParameter(
            '--openai-model requires OPENAI_API_KEY (or ORQ_API_KEY for the AI Router, or ANTHROPIC_API_KEY for Claude) '
            'to be set in the environment.'
        )
    from evaluatorq.redteam.backends.openai import OpenAIModelTarget

    if openai_model is None:
        raise typer.BadParameter('--openai-model is required for an OpenAI model target')
    return OpenAIModelTarget(model=openai_model)


def _require_orq_api_key(flag: str) -> None:
    if not env_raw('ORQ_API_KEY'):
        raise typer.BadParameter(f'{flag} requires ORQ_API_KEY to be set in the environment.')


def _parse_target_spec(target: str) -> tuple[Any, str]:
    from evaluatorq.redteam.contracts import parse_target

    return parse_target(target)


def _make_sim_agent_backend() -> Any:
    from evaluatorq.redteam.backends.registry import make_agent_backend
    from evaluatorq.redteam.contracts import LLMConfig, TargetConfig

    return make_agent_backend(
        target_config=TargetConfig(system_prompt=None),
        pipeline_config=LLMConfig(),
    )


async def _resolve_agent_description(
    *,
    agent_description: str | None,
    target: str | None,
) -> str:
    if agent_description:
        return agent_description
    if target is None:
        raise ValueError('This command requires --agent-description unless --target is an agent target')

    from evaluatorq.redteam.contracts import TargetKind

    kind, value = _parse_target_spec(target)
    if kind != TargetKind.AGENT:
        raise ValueError('This command requires --agent-description unless --target is an agent target')

    ctx = await _make_sim_agent_backend().resolve_context(value)
    if not ctx.description:
        raise ValueError(f'Agent {value!r} has no description; pass --agent-description explicitly.')
    return ctx.description


def _handle_cli_error(exc: Exception) -> NoReturn:
    emit_error(exc)
    raise typer.Exit(1) from None


def _clean_cli_error_types() -> tuple[type[Exception], ...]:
    # Guard the lazy imports: this runs while evaluating an `except` clause, so a
    # failed import here would replace the exception being handled with an
    # ImportError. Fall back to the base types instead of masking the real error.
    try:
        from evaluatorq.common.llm_client import MissingLLMCredentialsError
        from evaluatorq.redteam.exceptions import BackendError, CredentialError
    except ImportError:
        return (ValueError, RuntimeError)
    return (ValueError, RuntimeError, BackendError, CredentialError, MissingLLMCredentialsError)


# ---------------------------------------------------------------------------
# Remediation suggestions
# ---------------------------------------------------------------------------


async def _generate_recommendations_async(results: list[Any], model: str) -> list[Any] | None:
    """Generate best-effort recommendations inside the active run context."""
    from evaluatorq.common.llm_client import resolve_llm_client
    from evaluatorq.simulation.reports.recommendations import generate_recommendations

    try:
        # Retry is owned by generate_recommendations' with_retry calls; disable
        # the SDK layer so the two budgets cannot stack.
        resolved = resolve_llm_client(max_retries=0)
    except Exception as exc:
        typer.echo(f'Warning: remediation suggestion generation failed ({exc}); continuing without.', err=True)
        return None

    try:
        recs = await generate_recommendations(results, resolved.client, model)
    except Exception as exc:
        typer.echo(f'Warning: remediation suggestion generation failed ({exc}); continuing without.', err=True)
        return None
    finally:
        if resolved.owned:
            await resolved.client.close()
    typer.echo(f'Generated remediation suggestions for {len(recs)} conversation(s).', err=True)
    return recs or None


def _maybe_generate_recommendations(results: list[Any], model: str) -> list[Any] | None:
    """Generate recommendations from a synchronous CLI command such as export."""
    return asyncio.run(_generate_recommendations_async(results, model))


# ---------------------------------------------------------------------------
# Evaluator resolution
# ---------------------------------------------------------------------------


def _resolve_evaluators(evaluators: list[str] | None) -> list[str] | None:
    """Validate evaluator names and raise BadParameter on unknown names."""
    if not evaluators:
        return None

    from evaluatorq.simulation.evaluators import SIMULATION_EVALUATORS, get_evaluator

    for name in evaluators:
        try:
            get_evaluator(name)
        except ValueError:  # noqa: PERF203
            known = ', '.join(SIMULATION_EVALUATORS)
            raise typer.BadParameter(f'Unknown evaluator: {name!r}. Known: {known}') from None

    return list(evaluators)


_OPENAI_MODEL_HELP = (
    f'Model name for the target. {MODEL_OPTION_NOTE} ORQ_BASE_URL overrides the Orq host. '
    "Namespace the model for the provider (e.g. 'openai/gpt-5.6-luna' for the Orq router, "
    "'gpt-5.6-luna' for OpenAI, 'claude-sonnet-5-5' for Anthropic)."
)

_PROVIDER_LABELS: dict[str | None, str] = {
    'orq': 'Orq router',
    'openai': 'OpenAI-compatible',
    'anthropic': 'Anthropic',
}


def _provider_label() -> str:
    """The provider branch the environment resolves to for generation LLM calls."""
    return _PROVIDER_LABELS.get(configured_llm_provider(), 'unresolved provider')


def _sim_llm_config(sim_model: str | None) -> LLMCallConfig:
    """An unset ``--sim-model`` leaves the model unset so each role resolves its own."""
    return LLMCallConfig(model=sim_model) if sim_model else LLMCallConfig()


def _generation_model(sim_model: str | None) -> str:
    """The model for generation, recommendations and summaries: the flag, else the fast role."""
    return sim_model or role_model('fast', task='sim.generator')


def _require_models_served(models: dict[str, str]) -> None:
    """Exit with one clear error before any work when Anthropic was chosen and a model is not a Claude id."""
    try:
        require_models_served_by_provider(models)
    except ModelClientMismatchError as exc:
        _handle_cli_error(exc)


def _echo_using(model: str) -> None:
    """Show the provider branch selected by the environment for generations."""
    typer.echo(f'Using for generations: {_provider_label()} · {model}', err=True)


def _echo_generate_plan(
    *,
    console: Any,
    source: str,
    model: str,
    num_personas: int,
    num_scenarios: int,
    output: Path,
) -> None:
    """Render the informational 'Generate Plan' box (beats: input + what will happen).

    Mirrors the simulate Run Plan box for a consistent pipeline look, but never
    prompts — generation is cheap and approval is file-mediated (edit the JSONL),
    so a confirm gate here would be friction, not clarity.
    """
    from evaluatorq.common.reports import render_plan_table

    total = num_personas * num_scenarios
    rows = [
        ('Source', source),
        ('Provider', f'{_provider_label()} · {model}'),
        ('Building', f'{num_personas} personas x {num_scenarios} scenarios = {total} datapoints'),
        ('Output', str(output)),
    ]
    render_plan_table(console, title='Generate Plan', rows=rows)


def _dashboard_command(directory: Path) -> str:
    """Build the canonical multi-run dashboard command for *directory*."""
    return f'eq dashboard {shell_path(directory)}'


_TARGET_PLACEHOLDER = 'agent:<your-agent-key>'
_TARGET_HINT = f'Replace {_TARGET_PLACEHOLDER} with your agent key, e.g. agent:support-bot.'


def _simulate_command(datapoints_path: Path, target: str | None) -> str:
    """Build the follow-on ``sim simulate`` command for a generated datapoints file.

    When *target* is unknown, use a self-documenting placeholder (paired with
    ``_TARGET_HINT`` at the call site) rather than a bare ``<target>``.
    """
    target_part = target or _TARGET_PLACEHOLDER
    return f'eq sim simulate -i {shell_path(datapoints_path)} --target {target_part}'


def _render_rich(renderable: Any, *, soft_wrap: bool = False) -> str:
    """Render a Rich renderable to text at the current terminal width.

    Written to a buffer (not Rich's own handle) so Typer/Click redirection and
    test capture both see it. ``rich`` is a core runtime dep, so no fallback.
    """
    import io
    import shutil

    from rich.console import Console

    width = shutil.get_terminal_size(fallback=(100, 24)).columns
    buffer = io.StringIO()
    # highlight=False: only our explicit markup styles apply, not Rich's
    # repr auto-highlighter (which mis-colours things like "datapoint(s)").
    Console(file=buffer, width=width, soft_wrap=soft_wrap, highlight=False).print(renderable)
    return buffer.getvalue()


def _recho(renderable: Any, *, soft_wrap: bool = False, err: bool = True) -> None:
    """Echo a Rich renderable onto the Typer output stream (stderr by default)."""
    typer.echo(_render_rich(renderable, soft_wrap=soft_wrap), nl=False, err=err)


def _echo_next(command: str, intent: str, *, hint: str | None = None) -> None:
    """Print the signposted next-step call-to-action between commands.

    Two-line form: a bold intent line ("▸ Next — run the simulation:"), then the
    command on its own indented line so it reads as a clear, copyable action.
    *hint* adds a dim follow-up line — used to explain a placeholder to fill in.
    """
    from rich.markup import escape

    body = f'\n[bold cyan]▸ Next[/] — {escape(intent)}:\n\n    [cyan]{escape(command)}[/]'
    if hint:
        body += f'\n  [dim]{escape(hint)}[/]'
    _recho(body, soft_wrap=True)


def _echo_saved(label: str, path: Path) -> None:
    """Print a styled ``✓ <label> saved → <path>`` line (green tick, bold label)."""
    from rich.markup import escape

    _recho(f'[green]✓[/] [bold]{label}[/] saved [dim]→[/] {escape(str(path))}', soft_wrap=True)


def _echo_generate_preview(datapoints: list[Any]) -> None:
    """Print a compact persona/scenario preview of freshly generated datapoints.

    Best-effort and cosmetic: silently skips anything that doesn't expose the
    expected persona/scenario shape, so it can never break ``generate``.
    """
    from rich.table import Table

    personas: dict[str, Any] = {}
    scenarios: dict[str, Any] = {}
    for dp in datapoints:
        persona = getattr(dp, 'persona', None)
        scenario = getattr(dp, 'scenario', None)
        if persona is not None:
            personas.setdefault(persona.name, persona)
        if scenario is not None:
            scenarios.setdefault(scenario.name, scenario)

    if personas:
        ptable = Table(
            title='Personas', title_style='bold', title_justify='left', header_style='dim', border_style='cyan'
        )
        ptable.add_column('Name', style='cyan', no_wrap=True)
        ptable.add_column('Patience', justify='right')
        ptable.add_column('Assertive', justify='right')
        ptable.add_column('Style')
        for p in personas.values():
            ptable.add_row(p.name, f'{p.patience:g}', f'{p.assertiveness:g}', str(p.communication_style))
        _recho(ptable)

    if scenarios:
        stable = Table(
            title='Scenarios', title_style='bold', title_justify='left', header_style='dim', border_style='cyan'
        )
        stable.add_column('Name', style='green')
        stable.add_column('Goal', style='dim')
        for s in scenarios.values():
            stable.add_row(s.name, str(getattr(s, 'goal', '') or ''))
        _recho(stable)


_SIMULATE_EPILOG = _examples(
    '# run a frozen datapoints file against an orq agent',
    'eq sim simulate -i dp.jsonl --target agent:my-agent',
    '# against any OpenAI-compatible model',
    'eq sim simulate -i dp.jsonl --openai-model gpt-5.6-luna',
    '# from an orq dataset instead of a local file',
    'eq sim simulate --dataset-id ds_abc --target agent:my-agent',
    "# replay a previous orq experiment run's datapoints",
    'eq sim simulate --experiment-id ex_abc --target agent:my-agent',
    '# replay the last saved run against a new agent version',
    'eq sim simulate --from-run latest --target agent:my-agent-v2',
)

_RUN_EPILOG = _examples(
    '# generate + simulate in one shot',
    'eq sim run --target agent:my-agent',
    '# --datapoints saves the generated inputs; --results saves the simulation output',
    'eq sim run --target agent:my-agent --datapoints dp.jsonl --results out.jsonl',
    '# a non-orq target',
    'eq sim run --agent-description "refund bot" --openai-model gpt-5.6-luna',
)

_GENERATE_EPILOG = _examples(
    "# auto-generate personas x scenarios from an agent's description",
    'eq sim generate --target agent:my-agent --datapoints dp.jsonl',
    '# steer with archetype seeds (overrides --num-personas)',
    'eq sim generate --agent-description "refund bot" --persona-seed "angry retiree" --datapoints dp.jsonl',
    '# then run the frozen set',
    'eq sim simulate -i dp.jsonl --target agent:my-agent',
)

_UPLOAD_DATASET_EPILOG = _examples(
    '# push a local datapoints file to a new orq dataset',
    'eq sim upload-dataset -i dp.jsonl -n "my sim set"',
    '# append to an existing dataset',
    'eq sim upload-dataset -i more.jsonl --dataset-id ds_abc',
)


# ---------------------------------------------------------------------------
# simulate
# ---------------------------------------------------------------------------


_CONFIG_HELP_TAIL = (
    'Explicit flags override it. --sim-model wins over "llm_config.model" when passed; '
    '"target" takes the agent:<key> / deployment:<key> string forms only.'
)

_SIMULATE_CONFIG_HELP = f'{config_option_help("simulate()", "eq sim schema")} {_CONFIG_HELP_TAIL}'
_RUN_CONFIG_HELP = f'{config_option_help("generate_and_simulate()", "eq sim schema --command run")} {_CONFIG_HELP_TAIL}'

_LLM_CONFIG_HELP = (
    'LLMCallConfig for every simulation-side LLM call as a JSON object, e.g. '
    '\'{"model": "openai/gpt-5.6-luna", "temperature": 0.2}\'. Merged field by field into "llm_config" '
    'from --config. --sim-model wins over its "model" when passed.'
)


def _run_default(field: str) -> Any:
    """`GenerateAndSimulateCliConfig`'s default for ``field``, for a flag's help text."""
    return GenerateAndSimulateCliConfig.model_fields[field].default


_EDGE_CASE_HELP = (
    'Fraction (0 to 1) of the generated personas and scenarios that are edge cases. Omit to keep each '
    "generator's default (0.2 for personas, 0.3 for scenarios). Has no effect on seeded personas or scenarios. The count is rounded down."
)

_NAME_HELP = (
    f'Run name. Unset unless passed: the SDK then saves the run as "{DEFAULT_RUN_NAME}" and names an uploaded '
    'experiment simulation-<timestamp>-<id>.'
)
_DATAPOINT_PARALLELISM_HELP = f'Concurrent simulations. Defaults to {DEFAULT_DATAPOINT_PARALLELISM}.'
_LLM_PARALLELISM_HELP = (
    f'Ceiling on in-flight LLM requests for the whole run. Defaults to {DEFAULT_LLM_PARALLELISM}, -1 for no limit; '
    'size it against your provider concurrency limit.'
)
_SAVE_HELP = (
    f'Write the run to .evaluatorq/sim-runs/. Defaults to {_run_default("save")}; --no-save skips it. '
    'The SDK writes it, after the recommendations and executive summary are attached.'
)
_RECOMMENDATIONS_HELP = (
    'Generate LLM remediation suggestions for failures with a concrete cause '
    '(broken rules/criteria, poor quality metrics). '
    f'Defaults to {_run_default("recommendations")}; --no-recommendations skips the extra LLM cost. '
    'Uses --sim-model.'
)
_EXECUTIVE_SUMMARY_HELP = (
    'Generate an LLM narrative executive summary at the top of the report (needs LLM creds). '
    f'Defaults to {_run_default("executive_summary")}.'
)


def _load_datapoints(path: Path) -> list[SimulationDatapoint]:
    """Read the ``--input`` JSONL into the config's ``datapoints`` field.

    A missing file is a bad parameter (exit 2); an empty or unparseable one raises ``ValueError``, which the
    command reports as a one-line error with exit 1.
    """
    from evaluatorq.simulation.utils.dataset_export import load_datapoints_from_jsonl

    if not path.exists():
        raise typer.BadParameter(f'Datapoints file not found: {path}')
    loaded = load_datapoints_from_jsonl(str(path))
    if not loaded:
        raise ValueError(f'No datapoints loaded from {path}')
    return loaded


def _resolve_cli_config(
    ctx: typer.Context,
    model: type[ModelT],
    flags: tuple[Flag, ...],
    cli_args: dict[str, Any],
    config_source: str | None,
) -> ModelT:
    """`resolve_config`, with the errors a flag's value converter raises (``ValueError``) reported as exit 1."""
    try:
        return resolve_config(ctx, model, flags, cli_args, config_source=config_source)
    except _clean_cli_error_types() as exc:
        _handle_cli_error(exc)


# Order matters: later rows win for a shared field, so ``--sim-model`` beats ``--llm-config``. Each row names the
# config field the click parameter sets. ``--target``, ``--vercel-url`` and ``--openai-model`` each replace the
# file's ``target``; the last two build the target object outside the config, so they have no path.
_SHARED_FLAGS: tuple[Flag, ...] = (
    Flag('target'),
    Flag('vercel_url', None, replaces=('target',)),
    Flag('openai_model', None, replaces=('target',)),
    Flag('memory_entity', 'memory_entity_id'),
    Flag('report_path', replaces=('report',)),
    Flag('name', 'run_name', replaces=('evaluation_name',)),
    Flag('max_turns'),
    Flag('repetitions'),
    Flag('datapoint_parallelism', replaces=('parallelism',)),
    Flag('llm_parallelism'),
    Flag('target_reasoning_effort'),
    Flag('evaluator', 'evaluator_names'),
    Flag('save'),
    Flag('recommendations'),
    Flag('executive_summary'),
    json_flag('llm_config_json', 'llm_config', LLMCallConfig, flag='--llm-config'),
    Flag('sim_model', 'llm_config.model'),
)

# Choosing an input on the command line replaces every input the file chose, so a flag never collides with the
# file in the "exactly one source" check. --experiment-run-id is no trigger: alone it narrows the file's experiment.
_INPUT_FIELDS = (
    'datapoints',
    'personas',
    'scenarios',
    'dataset_id',
    'experiment_id',
    'experiment_run_id',
    'previous_run',
)

_SIMULATE_FLAGS: tuple[Flag, ...] = (
    *_SHARED_FLAGS,
    Flag('datapoints', to_value=_load_datapoints, replaces=_INPUT_FIELDS),
    Flag('dataset_id', replaces=_INPUT_FIELDS),
    Flag('experiment_id', replaces=_INPUT_FIELDS),
    Flag('experiment_run_id'),
    Flag('from_run', 'previous_run', replaces=_INPUT_FIELDS),
)

_RUN_FLAGS: tuple[Flag, ...] = (
    *_SHARED_FLAGS,
    Flag('agent_description'),
    Flag('num_personas'),
    Flag('num_scenarios'),
    Flag('persona_seed', 'persona_seeds'),
    Flag('scenario_seed', 'scenario_seeds'),
    Flag('generation_instructions'),
    Flag('edge_case_percentage'),
)

# Config fields the CLI consumes itself: ``target`` and ``memory_entity_id`` become the resolved target object
# (the SDK rejects a ``memory_entity_id`` beside an object target), and ``--report`` also accepts a directory.
# Aliases are resolved to current names by the config model; internal run functions receive only those names.
_CLI_OWNED_FIELDS = frozenset({
    'target',
    'memory_entity_id',
    'report_path',
    'evaluation_name',
    'evaluation_description',
    'orq_results_path',
    'exit_on_failure',
    'report',
    'parallelism',
})


def _forwarded_kwargs(cfg: BaseModel) -> dict[str, Any]:
    """The keyword arguments of the internal run function that ``cfg`` supplies: every field the CLI does not own.

    ``save`` goes in as the bool the internal run functions take.
    """
    kwargs = {name: value for name, value in model_kwargs(cfg).items() if name not in _CLI_OWNED_FIELDS}
    if 'save' in kwargs:
        kwargs['save'] = kwargs['save'] == SaveMode.FINAL
    return kwargs


def _require_sim_models_served(cfg: SimulateCliConfig | GenerateAndSimulateCliConfig, openai_model: str | None) -> None:
    """Check every model a simulation run will call, the ``--openai-model`` target included, before any work."""
    from evaluatorq.simulation._config import sim_models

    models = sim_models(cfg.llm_config)
    if openai_model is not None:
        models['--openai-model'] = openai_model
    _require_models_served(models)


@app.command()
def schema(
    input_schema: Annotated[  # noqa: FBT002
        bool,
        typer.Option(
            '--input/--output',
            help='--input (default): the shape --config accepts. --output: the SimulationRun that --json prints.',
        ),
    ] = True,
    command: Annotated[
        _SchemaCommand,
        typer.Option(
            '--command',
            help="Which command's --config to describe with --input: `sim simulate` or `sim run`.",
        ),
    ] = _SchemaCommand.SIMULATE,
) -> None:
    """Print the JSON schema of `sim simulate` / `sim run`'s config or of their JSON result."""
    from evaluatorq.simulation.contracts import SimulationRun

    if not input_schema:
        echo_schema(SimulationRun, output=True)
        return
    echo_schema(SimulateCliConfig if command == 'simulate' else GenerateAndSimulateCliConfig, output=False)


def _setup_run_output(
    *,
    verbose: int,
    quiet: bool,
    yes: bool,
    cfg: SimulateCliConfig | GenerateAndSimulateCliConfig,
    openai_model: str | None,
) -> Any:
    """Configure logging, build the run hooks (``None`` under ``--quiet``), check the models and echo the simulation model.

    Runs before the input-source validation so a validation error is rendered by the same console
    the run would have used.
    """
    if quiet:
        verbose = -1

    hooks: Any = None
    log_console: Any = None
    if not quiet:
        from rich.console import Console

        from evaluatorq.simulation.hooks import RichHooks

        log_console = Console(stderr=True)
        hooks = RichHooks(
            console=log_console,
            skip_confirm=should_skip_confirm(yes),
            defer_summary=cfg.executive_summary,
            verbose=verbose,
        )
    _configure_logging(verbose, console=log_console)
    _require_sim_models_served(cfg, openai_model)
    from evaluatorq.simulation._config import sim_role_config

    _echo_using(sim_role_config(cfg.llm_config, 'sim.user').model)
    return hooks


def _validate_input_sources(ctx: typer.Context, cfg: SimulateCliConfig) -> None:
    """Require exactly one input source on the resolved config, and its credentials.

    ``personas`` and ``scenarios`` together count as one inline source. Raises ``typer.BadParameter``
    when the number of sources is not one, when ``--experiment-run-id`` is given without
    ``--experiment-id``, or when ``--dataset-id`` / ``--experiment-id`` lack ``ORQ_API_KEY``.
    """
    datapoints_label = '--input' if explicitly_set(ctx, 'datapoints') else 'inline datapoints in --config'
    sources = [
        label
        for label, given in (
            (datapoints_label, cfg.datapoints is not None),
            ('--dataset-id', cfg.dataset_id is not None),
            ('--experiment-id', cfg.experiment_id is not None),
            ('--from-run', cfg.previous_run is not None),
            ('inline personas/scenarios in --config', cfg.personas is not None or cfg.scenarios is not None),
        )
        if given
    ]
    if len(sources) != 1:
        got = f' (got: {", ".join(sources)})' if sources else ''
        raise typer.BadParameter(f'Provide exactly one of --input, --dataset-id, --experiment-id, or --from-run{got}.')
    if cfg.experiment_run_id is not None and cfg.experiment_id is None:
        raise typer.BadParameter('--experiment-run-id requires --experiment-id.')
    if cfg.dataset_id is not None:
        _require_orq_api_key('--dataset-id')
    if cfg.experiment_id is not None:
        _require_orq_api_key('--experiment-id')


def _saved_run_path(run: SimulationRun) -> Path | None:
    """Where the SDK saved ``run``, from its run manifest; ``None`` when it was not saved."""
    manifest = read_manifest(_get_sim_runs_dir(), run.run_id) if run.run_id else None
    return Path(manifest.report_path) if manifest is not None and manifest.report_path else None


def _finish_run(
    run: SimulationRun,
    *,
    cfg: SimulateCliConfig | GenerateAndSimulateCliConfig,
    hooks: Any,
    results_path: Path | None,
    report_md: Path | None,
    report_html: Path | None,
    emit_json: Callable[[BaseModel], None] | None,
) -> None:
    """Write the CLI-owned outputs of a finished run and point at the run the SDK saved."""
    if results_path:
        _write_results(run.results, results_path)

    if hooks is not None and cfg.executive_summary:
        hooks.print_summary(run.results, executive_summary=run.executive_summary, experiment_url=run.experiment_url)

    if report_md is not None:
        _export_report(run, report_md, fmt='md')
    if report_html is not None:
        _export_report(run, report_html, fmt='html')

    report_path = cfg.report_path
    if report_path is not None:
        report_path = _resolve_report_target(report_path, ext='json', run=run)
        _write_report(run, report_path)
        _echo_saved('Report', report_path)

    if emit_json is not None:
        emit_json(run)

    if cfg.save == SaveMode.FINAL:
        run_path = _saved_run_path(run)
        if run_path is None:
            logger.warning(
                f'Run {run.run_id} was not saved: no saved report in the run manifests under {_get_sim_runs_dir()} '
                '(the cause is logged above).'
            )
        else:
            _echo_saved('Run', run_path)
            _echo_next(_dashboard_command(_get_sim_runs_dir()), 'explore the results')
    elif report_path is None:
        _recho('[yellow]Tip:[/] run without --no-save to browse results in the dashboard.', soft_wrap=True)


@app.command(no_args_is_help=True, epilog=_SIMULATE_EPILOG)
def simulate(
    ctx: typer.Context,
    datapoints: Annotated[
        Path | None,
        typer.Option(
            '--input',
            '-i',
            help='Path to datapoints JSONL file (or use --dataset-id / --from-run).',
        ),
    ] = None,
    dataset_id: Annotated[
        str | None,
        typer.Option(
            '--dataset-id',
            help='Fetch datapoints from this Orq dataset instead of a local file. Requires ORQ_API_KEY.',
        ),
    ] = None,
    experiment_id: Annotated[
        str | None,
        typer.Option(
            '--experiment-id',
            help="Fetch datapoints from this Orq experiment's rows instead of a local file. Requires ORQ_API_KEY.",
        ),
    ] = None,
    experiment_run_id: Annotated[
        str | None,
        typer.Option(
            '--experiment-run-id',
            help='Specific run of --experiment-id to load. Latest run when omitted.',
        ),
    ] = None,
    from_run: Annotated[
        str | None,
        typer.Option(
            '--from-run',
            help=(
                'Replay a previous run from .evaluatorq/sim-runs/: pass its file name, '
                'run id, path, or "latest". Re-runs the exact same personas, scenarios, '
                'and first messages, so only the target and evaluators may differ.'
            ),
        ),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option(
            '--target',
            help=('Target to simulate: agent:<key> or deployment:<key>. Bare values default to agent:<key>.'),
        ),
    ] = None,
    memory_entity: Annotated[
        str | None,
        typer.Option(
            '--memory-entity',
            help=(
                'Memory entity_id sent with every agent:<key> (or bare <key>) target call, '
                'for agents with a memory store attached. Omit to mint a fresh id per run; '
                'pass one to reuse a specific (e.g. seeded) entity, shared across the run.'
            ),
        ),
    ] = None,
    vercel_url: Annotated[
        str | None,
        typer.Option('--vercel-url', help='Vercel AI SDK endpoint URL.'),
    ] = None,
    openai_model: Annotated[
        str | None,
        typer.Option(
            '--openai-model',
            help=_OPENAI_MODEL_HELP,
        ),
    ] = None,
    results_path: Annotated[
        Path | None,
        typer.Option('--results', '-r', help='Path to write results JSONL.'),
    ] = None,
    report_path: Annotated[
        Path | None,
        typer.Option(
            '--report',
            help=(
                'Write the full SimulationRun report JSON (results + scorer '
                'averages + metadata). Pass a file to write it there, or a '
                'directory for an auto-named sim-report-*.json inside it — the '
                'same target rule as --report-md / --report-html. The auto-save '
                'under .evaluatorq/sim-runs/ still happens unless --no-save.'
            ),
        ),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option('--name', '-n', help=_NAME_HELP),
    ] = None,
    sim_model: Annotated[
        str | None,
        typer.Option(
            '--sim-model',
            help=f'Model for the user-simulator, the judge, the recommendations pass and the executive summary. Default: the fast model role, and the smart model role for the judge. {MODEL_OPTION_NOTE}',
        ),
    ] = None,
    max_turns: Annotated[
        int | None,
        typer.Option(
            '--max-turns',
            min=1,
            help=f"Maximum conversation turns. Defaults to {DEFAULT_MAX_TURNS}, or to the replayed run's cap with --from-run.",
        ),
    ] = None,
    repetitions: Annotated[
        int | None,
        typer.Option(
            '--repetitions',
            min=1,
            help='Separate conversations to run for each case. Each one is a fresh conversation with the same persona, scenario and opening message. Defaults to 1. This repeats the conversation, not the judge call.',
        ),
    ] = None,
    datapoint_parallelism: Annotated[
        int | None,
        typer.Option('--datapoint-parallelism', '--parallelism', min=1, help=_DATAPOINT_PARALLELISM_HELP),
    ] = None,
    llm_parallelism: Annotated[
        int | None,
        typer.Option('--llm-parallelism', callback=check_llm_parallelism_option, help=_LLM_PARALLELISM_HELP),
    ] = None,
    target_reasoning_effort: Annotated[
        str | None,
        typer.Option(
            '--target-reasoning-effort',
            help='Reasoning effort pinned on the target agent under test (agent:<key> targets only).',
        ),
    ] = None,
    evaluator: Annotated[
        list[str] | None,
        typer.Option('--evaluator', help='Evaluator name (repeatable). Defaults to API defaults.'),
    ] = None,
    save: Annotated[
        bool | None,
        typer.Option('--save/--no-save', help=_SAVE_HELP),
    ] = None,
    recommendations: Annotated[
        bool | None,
        typer.Option(
            '--recommendations/--no-recommendations',
            help=_RECOMMENDATIONS_HELP,
        ),
    ] = None,
    verbose: Annotated[
        int,
        typer.Option(
            '--verbose',
            '-v',
            count=True,
            help='Increase verbosity (-v info logs, -vv debug logs).',
        ),
    ] = 0,
    quiet: Annotated[  # noqa: FBT002
        bool,
        typer.Option('--quiet', '-q', help='Suppress non-error output.'),
    ] = False,
    yes: Annotated[  # noqa: FBT002
        bool,
        typer.Option('--yes', '-y', help='Skip interactive confirmation prompt.'),
    ] = False,
    report_md: Annotated[
        Path | None,
        typer.Option(
            '--report-md',
            help=(
                'Write a Markdown report. Pass a file to write it there, or a '
                'directory for an auto-named sim-report-*.md inside it.'
            ),
        ),
    ] = None,
    report_html: Annotated[
        Path | None,
        typer.Option(
            '--report-html',
            help=(
                'Write an HTML report. Pass a file to write it there, or a '
                'directory for an auto-named sim-report-*.html inside it.'
            ),
        ),
    ] = None,
    executive_summary: Annotated[
        bool | None,
        typer.Option(
            '--executive-summary/--no-executive-summary',
            help=_EXECUTIVE_SUMMARY_HELP,
        ),
    ] = None,
    config_source: Annotated[
        str | None,
        typer.Option('--config', metavar='PATH|JSON|-', help=_SIMULATE_CONFIG_HELP),
    ] = None,
    llm_config_json: Annotated[
        str | None,
        typer.Option('--llm-config', metavar='JSON', help=_LLM_CONFIG_HELP),
    ] = None,
    json_output: Annotated[  # noqa: FBT002
        bool,
        typer.Option('--json', help=JSON_OUTPUT_HELP),
    ] = False,
) -> None:
    """Run simulations from a pre-built datapoints file, an Orq dataset, experiment, or previous run.

    Inputs (provide exactly one):

    - --input PATH       datapoints JSONL file.
    - --dataset-id ID    Orq dataset.
    - --experiment-id ID Orq experiment; optionally select a run with --experiment-run-id.
    - --from-run REF     replay a saved run's exact cases ("latest", file name, or run id).

    Targets (provide exactly one):

    - --target TARGET    agent:<key> (default for bare key) or deployment:<key>.
    - --vercel-url URL   Vercel AI SDK HTTP endpoint.
    - --openai-model M   Model on the provider the environment selects; the option's own help names the precedence.

    Note: --target agent:<key> invokes a hosted Orq agent through the Responses
    router. --target deployment:<key> uses the deployment callback path.

    Every option above can also come from --config, which accepts inline JSON, a config path, or "-" for stdin.
    The config additionally accepts "datapoints", or "personas" and "scenarios", as the input source.
    """
    cli_args = dict(locals())
    emit_json = reserve_stdout_for_json(ctx) if json_output else None
    cfg = _resolve_cli_config(ctx, SimulateCliConfig, _SIMULATE_FLAGS, cli_args, config_source)
    hooks = _setup_run_output(verbose=verbose, quiet=quiet, yes=yes, cfg=cfg, openai_model=openai_model)
    _validate_input_sources(ctx, cfg)

    try:
        resolved_target = _resolve_target(
            target=cfg.target,
            vercel_url=vercel_url,
            openai_model=openai_model,
            memory_entity_id=cfg.memory_entity_id,
        )
        cfg = cfg.model_copy(update={'evaluator_names': _resolve_evaluators(cfg.evaluator_names)})
        run = asyncio.run(_simulate_impl(cfg, target=resolved_target, hooks=hooks))
    except KeyboardInterrupt:
        typer.echo('^C aborted.', err=True)
        raise typer.Exit(130) from None
    except asyncio.CancelledError:
        typer.echo('^C aborted.', err=True)
        raise typer.Exit(130) from None
    except typer.BadParameter:
        raise
    except _clean_cli_error_types() as exc:
        # RuntimeError covers "no datapoints produced" (generation) and
        # SimulationDroppedError (dropped jobs) — surface as one line, not a
        # traceback. Exit 1 keeps the CI-gate behaviour (still non-zero).
        _handle_cli_error(exc)

    _finish_run(
        run,
        cfg=cfg,
        hooks=hooks,
        results_path=results_path,
        report_md=report_md,
        report_html=report_html,
        emit_json=emit_json,
    )


async def _simulate_impl(cfg: SimulateCliConfig, *, target: Any, hooks: Any) -> SimulationRun:
    """Run ``_simulate_run`` with every field of ``cfg`` the CLI does not own.

    ``target`` is the CLI's resolved object, built from the target flag and ``memory_entity_id``.
    """
    from evaluatorq.simulation.api import _simulate_run

    return await _simulate_run(**_forwarded_kwargs(cfg), target=target, hooks=hooks)


# ---------------------------------------------------------------------------
# run  (generate + simulate)
# ---------------------------------------------------------------------------


@app.command(no_args_is_help=True, epilog=_RUN_EPILOG)
def run(
    ctx: typer.Context,
    agent_description: Annotated[
        str | None,
        typer.Option('--agent-description', help='Free-text description of the agent under test.'),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option(
            '--target',
            help=('Target to simulate: agent:<key> or deployment:<key>. Bare values default to agent:<key>.'),
        ),
    ] = None,
    memory_entity: Annotated[
        str | None,
        typer.Option(
            '--memory-entity',
            help=(
                'Memory entity_id sent with every agent:<key> (or bare <key>) target call, '
                'for agents with a memory store attached. Omit to mint a fresh id per run; '
                'pass one to reuse a specific (e.g. seeded) entity, shared across the run.'
            ),
        ),
    ] = None,
    vercel_url: Annotated[
        str | None,
        typer.Option('--vercel-url', help='Vercel AI SDK endpoint URL.'),
    ] = None,
    openai_model: Annotated[
        str | None,
        typer.Option(
            '--openai-model',
            help=_OPENAI_MODEL_HELP,
        ),
    ] = None,
    results_path: Annotated[
        Path | None,
        typer.Option('--results', '-r', help='Path to write results JSONL.'),
    ] = None,
    report_path: Annotated[
        Path | None,
        typer.Option(
            '--report',
            help=(
                'Write the full SimulationRun report JSON (results + scorer '
                'averages + metadata). Pass a file to write it there, or a '
                'directory for an auto-named sim-report-*.json inside it — the '
                'same target rule as --report-md / --report-html. The auto-save '
                'under .evaluatorq/sim-runs/ still happens unless --no-save.'
            ),
        ),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option('--name', '-n', help=_NAME_HELP),
    ] = None,
    sim_model: Annotated[
        str | None,
        typer.Option(
            '--sim-model',
            help=(
                'Model for the user-simulator, the judge, persona/scenario/first-message '
                'generation, the recommendations pass and the executive summary. Default: the fast model role, '
                'and the smart model role for the judge. '
                f'{MODEL_OPTION_NOTE}'
            ),
        ),
    ] = None,
    max_turns: Annotated[
        int | None,
        typer.Option('--max-turns', min=1, help=f'Maximum conversation turns. Defaults to {DEFAULT_MAX_TURNS}.'),
    ] = None,
    repetitions: Annotated[
        int | None,
        typer.Option(
            '--repetitions',
            min=1,
            help='Separate conversations to run for each case. Each one is a fresh conversation with the same persona, scenario and opening message. Defaults to 1. This repeats the conversation, not the judge call.',
        ),
    ] = None,
    datapoint_parallelism: Annotated[
        int | None,
        typer.Option('--datapoint-parallelism', '--parallelism', min=1, help=_DATAPOINT_PARALLELISM_HELP),
    ] = None,
    llm_parallelism: Annotated[
        int | None,
        typer.Option('--llm-parallelism', callback=check_llm_parallelism_option, help=_LLM_PARALLELISM_HELP),
    ] = None,
    num_personas: Annotated[
        int | None,
        typer.Option(
            '--num-personas',
            min=1,
            help=f'Number of personas to generate. Defaults to {_run_default("num_personas")}.',
        ),
    ] = None,
    num_scenarios: Annotated[
        int | None,
        typer.Option(
            '--num-scenarios',
            min=1,
            help=f'Number of scenarios to generate. Defaults to {_run_default("num_scenarios")}.',
        ),
    ] = None,
    persona_seed: Annotated[
        list[str] | None,
        typer.Option(
            '--persona-seed',
            help=(
                'Archetype seed for a persona, e.g. "angry retiree" (repeatable). '
                'Each seed becomes one persona the LLM fleshes out — overrides '
                '--num-personas. Omit to auto-generate.'
            ),
        ),
    ] = None,
    scenario_seed: Annotated[
        list[str] | None,
        typer.Option(
            '--scenario-seed',
            help=(
                'Situation seed for a scenario, e.g. "disputes a refund denial" '
                '(repeatable). Each seed becomes one scenario — overrides '
                '--num-scenarios. Omit to auto-generate.'
            ),
        ),
    ] = None,
    generation_instructions: Annotated[
        str | None,
        typer.Option(
            '--generation-instructions',
            help=(
                'Free-text steer applied to every generated persona AND scenario, '
                'e.g. "enterprise B2B buyers, replying in German". Stacks on top of '
                'any seeds and --edge-case-percentage. Empty leaves the built-in prompts unchanged.'
            ),
        ),
    ] = None,
    edge_case_percentage: Annotated[
        float | None,
        typer.Option(
            '--edge-case-percentage',
            min=0.0,
            max=1.0,
            help=_EDGE_CASE_HELP,
        ),
    ] = None,
    target_reasoning_effort: Annotated[
        str | None,
        typer.Option(
            '--target-reasoning-effort',
            help='Reasoning effort pinned on the target agent under test (agent:<key> targets only).',
        ),
    ] = None,
    evaluator: Annotated[
        list[str] | None,
        typer.Option('--evaluator', help='Evaluator name (repeatable). Defaults to API defaults.'),
    ] = None,
    save: Annotated[
        bool | None,
        typer.Option('--save/--no-save', help=_SAVE_HELP),
    ] = None,
    recommendations: Annotated[
        bool | None,
        typer.Option(
            '--recommendations/--no-recommendations',
            help=_RECOMMENDATIONS_HELP,
        ),
    ] = None,
    datapoints_path: Annotated[
        Path | None,
        typer.Option(
            '--datapoints',
            '-d',
            help=(
                'Also write the generated datapoints (the simulate inputs) to this '
                'JSONL path, for reproducible re-runs via `sim simulate --input`.'
            ),
        ),
    ] = None,
    verbose: Annotated[
        int,
        typer.Option(
            '--verbose',
            '-v',
            count=True,
            help='Increase verbosity (-v info logs, -vv debug logs).',
        ),
    ] = 0,
    quiet: Annotated[  # noqa: FBT002
        bool,
        typer.Option('--quiet', '-q', help='Suppress non-error output.'),
    ] = False,
    yes: Annotated[  # noqa: FBT002
        bool,
        typer.Option('--yes', '-y', help='Skip interactive confirmation prompt.'),
    ] = False,
    report_md: Annotated[
        Path | None,
        typer.Option(
            '--report-md',
            help=(
                'Write a Markdown report. Pass a file to write it there, or a '
                'directory for an auto-named sim-report-*.md inside it.'
            ),
        ),
    ] = None,
    report_html: Annotated[
        Path | None,
        typer.Option(
            '--report-html',
            help=(
                'Write an HTML report. Pass a file to write it there, or a '
                'directory for an auto-named sim-report-*.html inside it.'
            ),
        ),
    ] = None,
    executive_summary: Annotated[
        bool | None,
        typer.Option(
            '--executive-summary/--no-executive-summary',
            help=_EXECUTIVE_SUMMARY_HELP,
        ),
    ] = None,
    config_source: Annotated[
        str | None,
        typer.Option('--config', metavar='PATH|JSON|-', help=_RUN_CONFIG_HELP),
    ] = None,
    llm_config_json: Annotated[
        str | None,
        typer.Option('--llm-config', metavar='JSON', help=_LLM_CONFIG_HELP),
    ] = None,
    json_output: Annotated[  # noqa: FBT002
        bool,
        typer.Option('--json', help=JSON_OUTPUT_HELP),
    ] = False,
) -> None:
    """Generate personas and scenarios, then run simulations (generate + simulate).

    Targets (provide exactly one):

    - --target TARGET    agent:<key> (default for bare key) or deployment:<key>.
    - --vercel-url URL   Vercel AI SDK HTTP endpoint.
    - --openai-model M   Model on the provider the environment selects; the option's own help names the precedence.

    If --target is an agent target, --agent-description may be omitted and is
    fetched from Orq agent context. Other targets require --agent-description.

    Every option above can also come from --config, which accepts inline JSON, a config path, or "-" for stdin.
    This config object can also reach options without a flag, such as "target_agent_timeout_ms".
    """
    cli_args = dict(locals())
    emit_json = reserve_stdout_for_json(ctx) if json_output else None
    cfg = _resolve_cli_config(ctx, GenerateAndSimulateCliConfig, _RUN_FLAGS, cli_args, config_source)
    hooks = _setup_run_output(verbose=verbose, quiet=quiet, yes=yes, cfg=cfg, openai_model=openai_model)

    try:
        resolved_agent_description = asyncio.run(
            _resolve_agent_description(agent_description=cfg.agent_description, target=cfg.target)
        )
        resolved_target = _resolve_target(
            target=cfg.target,
            vercel_url=vercel_url,
            openai_model=openai_model,
            memory_entity_id=cfg.memory_entity_id,
        )
        cfg = cfg.model_copy(update={'evaluator_names': _resolve_evaluators(cfg.evaluator_names)})
        run = asyncio.run(
            _run_impl(
                cfg,
                agent_description=resolved_agent_description,
                target=resolved_target,
                hooks=hooks,
                save_datapoints=datapoints_path,
            )
        )
    except KeyboardInterrupt:
        typer.echo('^C aborted.', err=True)
        raise typer.Exit(130) from None
    except asyncio.CancelledError:
        typer.echo('^C aborted.', err=True)
        raise typer.Exit(130) from None
    except typer.BadParameter:
        raise
    except _clean_cli_error_types() as exc:
        # RuntimeError covers "no datapoints produced" (generation) and
        # SimulationDroppedError (dropped jobs) — surface as one line, not a
        # traceback. Exit 1 keeps the CI-gate behaviour (still non-zero).
        _handle_cli_error(exc)

    _finish_run(
        run,
        cfg=cfg,
        hooks=hooks,
        results_path=results_path,
        report_md=report_md,
        report_html=report_html,
        emit_json=emit_json,
    )


async def _run_impl(
    cfg: GenerateAndSimulateCliConfig,
    *,
    agent_description: str,
    target: Any,
    hooks: Any,
    save_datapoints: Path | None = None,
) -> SimulationRun:
    """Run ``_generate_and_simulate_run`` with every field of ``cfg`` the CLI does not own.

    ``agent_description`` and ``target`` are the CLI's resolved values: the description may have been
    fetched from the agent, and the target is an object built from the target flag.
    """
    from evaluatorq.simulation.api import _generate_and_simulate_run

    emit = None
    if save_datapoints is not None:
        save_path = save_datapoints

        def _emit(dps: list[Any]) -> None:
            # Echo at write time, not after the run succeeds: the file lands on
            # disk before simulation, so a later sim failure must not swallow the
            # confirmation — the saved datapoints are exactly what you re-feed.
            _write_datapoints(dps, save_path)
            typer.echo(f'Datapoints saved: {save_path}', err=True)

        emit = _emit

    kwargs = _forwarded_kwargs(cfg)
    kwargs['agent_description'] = agent_description
    return await _generate_and_simulate_run(**kwargs, target=target, hooks=hooks, emit_datapoints=emit)


# ---------------------------------------------------------------------------
# generate  (datapoints only, no simulation)
# ---------------------------------------------------------------------------


@app.command(no_args_is_help=True, epilog=_GENERATE_EPILOG)
def generate(
    datapoints_path: Annotated[
        Path,
        typer.Option('--datapoints', '-d', help='Path to write the generated datapoints JSONL.'),
    ],
    agent_description: Annotated[
        str | None,
        typer.Option('--agent-description', help='Free-text description of the agent under test.'),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option(
            '--target',
            help=(
                'Agent target used to fetch the description when --agent-description '
                'is omitted. Accepts agent:<key>; bare values default to agent:<key>.'
            ),
        ),
    ] = None,
    sim_model: Annotated[
        str | None,
        typer.Option(
            '--sim-model',
            help=f'Model for persona/scenario/first-message generation. Default: the fast model role. {MODEL_OPTION_NOTE}',
            show_default=False,
        ),
    ] = None,
    num_personas: Annotated[
        int,
        typer.Option('--num-personas', min=1, help='Number of personas to generate.'),
    ] = 5,
    num_scenarios: Annotated[
        int,
        typer.Option('--num-scenarios', min=1, help='Number of scenarios to generate.'),
    ] = 5,
    persona_seed: Annotated[
        list[str] | None,
        typer.Option(
            '--persona-seed',
            help=(
                'Archetype seed for a persona, e.g. "angry retiree" (repeatable). '
                'Each seed becomes one persona the LLM fleshes out — overrides '
                '--num-personas. Omit to auto-generate.'
            ),
        ),
    ] = None,
    scenario_seed: Annotated[
        list[str] | None,
        typer.Option(
            '--scenario-seed',
            help=(
                'Situation seed for a scenario, e.g. "disputes a refund denial" '
                '(repeatable). Each seed becomes one scenario — overrides '
                '--num-scenarios. Omit to auto-generate.'
            ),
        ),
    ] = None,
    generation_instructions: Annotated[
        str,
        typer.Option(
            '--generation-instructions',
            help=(
                'Free-text steer applied to every generated persona AND scenario, '
                'e.g. "enterprise B2B buyers, replying in German". Stacks on top of '
                'any seeds and --edge-case-percentage.'
            ),
        ),
    ] = '',
    edge_case_percentage: Annotated[
        float | None,
        typer.Option(
            '--edge-case-percentage',
            min=0.0,
            max=1.0,
            help=_EDGE_CASE_HELP,
        ),
    ] = None,
    dataset_format: Annotated[  # noqa: FBT002
        bool,
        typer.Option(
            '--dataset-format',
            help=(
                'Write the orq.ai dataset-row envelope (inputs/expected_output, '
                'persona & scenario JSON-stringified) instead of raw datapoints. '
                'Feed the raw form to `sim simulate --input`; feed this form '
                'to `sim upload-dataset` (or upload straight from the raw file).'
            ),
        ),
    ] = False,
    verbose: Annotated[
        int,
        typer.Option(
            '--verbose',
            '-v',
            count=True,
            help='Increase verbosity (-v info logs, -vv debug logs).',
        ),
    ] = 0,
    quiet: Annotated[  # noqa: FBT002
        bool,
        typer.Option('--quiet', '-q', help='Suppress non-error output.'),
    ] = False,
) -> None:
    """Generate simulation datapoints from an agent description (no simulation).

    Builds personas x scenarios with generated first messages and writes them
    as a datapoints JSONL file. Feed that file to ``sim simulate --input``
    to run — splitting generation out keeps the datapoint set frozen across
    simulate runs. No execution target is contacted; ``--target agent:<key>``
    is only used to fetch the agent description when ``--agent-description`` is
    omitted.
    """
    if quiet:
        verbose = -1

    hooks: Any = None
    log_console: Any = None
    if not quiet:
        from rich.console import Console

        from evaluatorq.simulation.hooks import RichHooks

        log_console = Console(stderr=True)
        hooks = RichHooks(console=log_console, verbose=verbose)
    _configure_logging(verbose, console=log_console)
    from evaluatorq.simulation._config import sim_models

    _require_models_served(sim_models(_sim_llm_config(sim_model), ('sim.generator',)))
    if not quiet:
        # Plan box (beats 1+2: input + what will happen). Subsumes the plain
        # "Using: <provider>" line — provider·model is a row here.
        source = 'inline description' if agent_description else (target or '—')
        _echo_generate_plan(
            console=log_console,
            source=source,
            model=_generation_model(sim_model),
            num_personas=num_personas,
            num_scenarios=num_scenarios,
            output=datapoints_path,
        )

    try:
        resolved_agent_description = asyncio.run(
            _resolve_agent_description(agent_description=agent_description, target=target)
        )
        datapoints = asyncio.run(
            _generate_impl(
                agent_description=resolved_agent_description,
                sim_model=sim_model,
                num_personas=num_personas,
                num_scenarios=num_scenarios,
                hooks=hooks,
                persona_seeds=persona_seed,
                scenario_seeds=scenario_seed,
                generation_instructions=generation_instructions,
                edge_case_percentage=edge_case_percentage,
            )
        )
    except KeyboardInterrupt:
        typer.echo('^C aborted.', err=True)
        raise typer.Exit(130) from None
    except asyncio.CancelledError:
        typer.echo('^C aborted.', err=True)
        raise typer.Exit(130) from None
    except typer.BadParameter:
        raise
    except _clean_cli_error_types() as exc:
        # RuntimeError covers "first-message generation produced no datapoints"
        # from _resolve_or_generate_datapoints — surface as one line, not a
        # traceback (per the spec error-handling contract).
        _handle_cli_error(exc)

    _write_datapoints(datapoints, datapoints_path, dataset_format=dataset_format)
    if not quiet:
        # The "Generating Datapoints" stage rule (from RichHooks.on_stage_start)
        # already heads this block; the persona/scenario tables are self-titled,
        # so no second "Generated inputs" rule is needed.
        _echo_generate_preview(datapoints)
    from rich.markup import escape

    _recho(
        f'[green]✓[/] Generated [bold]{len(datapoints)}[/] datapoint(s) → {escape(str(datapoints_path))}',
        soft_wrap=True,
    )
    # --quiet is for scripts/pipes: the next-step CTA is non-error signposting,
    # so suppress it. The one-line result above is the only kept confirmation.
    if not quiet:
        _echo_next(
            _simulate_command(datapoints_path, target),
            'run the simulation against your agent',
            hint=None if target else _TARGET_HINT,
        )


# ---------------------------------------------------------------------------
# from-traces  (datapoints from Orq production traces)
# ---------------------------------------------------------------------------


@app.command('from-traces', no_args_is_help=True)
def from_traces(
    output: Annotated[
        Path,
        typer.Option('--output', '-o', help='Path to write the generated datapoints JSONL.'),
    ],
    limit: Annotated[
        int,
        typer.Option('--limit', min=1, help='Maximum number of traces to fetch.'),
    ] = 20,
    lookback_hours: Annotated[
        float | None,
        typer.Option(
            '--lookback-hours',
            min=0.0,
            help='Only fetch traces from the last N hours. Default: no time filter.',
        ),
    ] = None,
    search: Annotated[
        str,
        typer.Option('--search', help='Free-text search applied to the trace list.'),
    ] = '',
    extend: Annotated[
        int,
        typer.Option(
            '--extend',
            min=0,
            help=(
                'Also generate N distribution-matched datapoints on top of the '
                'direct per-trace ones (extra LLM calls). 0 disables extension.'
            ),
        ),
    ] = 0,
    agent_description: Annotated[
        str | None,
        typer.Option(
            '--agent-description',
            help=(
                'Agent description used by --extend generation. Optional; when omitted, a generic '
                'placeholder is used and the traffic profile alone steers generation.'
            ),
        ),
    ] = None,
    sim_model: Annotated[
        str | None,
        typer.Option(
            '--sim-model',
            help=(
                'Model for every LLM call: summarize, persona/scenario inference, first-message generation '
                'and --extend generation. '
                f'Default: the fast model role. {MODEL_OPTION_NOTE}'
            ),
            show_default=False,
        ),
    ] = None,
    replay_first_message: Annotated[  # noqa: FBT002
        bool,
        typer.Option(
            '--replay-first-message/--generate-first-message',
            help=(
                "Open each conversation with the real user's recorded first message "
                'instead of one written from the inferred persona and scenario. '
                'Faithful to the recording, but turn one then sounds like production '
                'and every turn after it like the persona — and recorded text carries '
                'whatever PII was in it into the dataset.'
            ),
        ),
    ] = False,
    redact_pii: Annotated[  # noqa: FBT002
        bool,
        typer.Option(
            '--redact-pii/--no-redact-pii',
            help=(
                'Instruct the model to replace identifying values (names, emails, '
                'order numbers) with placeholders as it writes. On by default: these '
                'datapoints come from real conversations and land in a file that gets '
                'committed. Pass --no-redact-pii when the concrete values are the '
                'point. Either way it is a model instruction, not a guarantee.'
            ),
        ),
    ] = True,
    max_summaries: Annotated[
        int,
        typer.Option(
            '--max-summaries',
            min=1,
            help=(
                'How many trace summaries the --extend traffic-profile call carries. '
                'Traces beyond this are dropped from the profile with a warning.'
            ),
        ),
    ] = 50,
    llm_parallelism: Annotated[
        int | None,
        typer.Option(
            '--llm-parallelism',
            callback=check_llm_parallelism_option,
            help='Ceiling on in-flight LLM requests while building datapoints from traces. '
            'Defaults to 10, -1 for no limit; size it against your provider concurrency limit.',
        ),
    ] = None,
    verbose: Annotated[
        int,
        typer.Option(
            '--verbose',
            '-v',
            count=True,
            help='Increase verbosity (-v info logs, -vv debug logs).',
        ),
    ] = 0,
    quiet: Annotated[  # noqa: FBT002
        bool,
        typer.Option('--quiet', '-q', help='Suppress non-error output.'),
    ] = False,
) -> None:
    """Build simulation datapoints from Orq production traces.

    Fetches recent traces from the Orq traces API (requires ``ORQ_API_KEY``)
    and builds one datapoint per trace conversation: the persona and scenario
    are inferred from a short summary of the conversation — every conversation
    is summarized once, and that one summary serves both the per-trace
    datapoints and any ``--extend`` traffic profile — and the
    opening message is written from that persona and scenario — pass
    ``--replay-first-message`` to reuse the recorded one instead. Pass
    ``--extend N`` to additionally generate N new datapoints matching the traffic
    distribution of the fetched traces. Feed the output file to
    ``sim simulate --input`` to run.
    """
    if quiet:
        verbose = -1
    _configure_logging(verbose)

    from evaluatorq.simulation.traces import (
        TraceAnalysisConfig,
        datapoints_from_traces,
        extend_from_traces,
        fetch_trace_conversations,
        summarize_conversations,
    )

    trace_config = TraceAnalysisConfig(
        generate_first_message=not replay_first_message,
        max_reduce_summaries=max_summaries,
        redact_pii=redact_pii,
    )

    async def _impl() -> tuple[int, int, list[Any]]:
        start_date_ms: int | None = None
        if lookback_hours is not None:
            import time

            start_date_ms = int((time.time() - lookback_hours * 3600) * 1000)
        conversations = await fetch_trace_conversations(
            limit=limit,
            start_date_ms=start_date_ms,
            search=search,
        )
        if not conversations:
            raise RuntimeError(
                'No traces with a usable conversation found. Widen --lookback-hours, raise --limit, or drop --search.'
            )
        # Bounds the per-conversation summarize/inference/first-message fan-out.
        async with llm_concurrency_limit(llm_parallelism):
            summaries = await summarize_conversations(conversations, model=sim_model, config=trace_config)
            datapoints = await datapoints_from_traces(
                conversations,
                model=sim_model,
                config=trace_config,
                summaries=summaries,
            )
            num_direct = len(datapoints)
            if extend > 0:
                datapoints += await extend_from_traces(
                    conversations,
                    num_datapoints=extend,
                    agent_description=agent_description,
                    model=sim_model,
                    config=trace_config,
                    summaries=summaries,
                )
        return len(conversations), num_direct, datapoints

    try:
        num_traces, num_direct, datapoints = asyncio.run(_impl())
    except KeyboardInterrupt:
        typer.echo('^C aborted.', err=True)
        raise typer.Exit(130) from None
    except asyncio.CancelledError:
        typer.echo('^C aborted.', err=True)
        raise typer.Exit(130) from None
    except typer.BadParameter:
        raise
    except _clean_cli_error_types() as exc:
        # ValueError covers missing ORQ_API_KEY; RuntimeError covers "no usable
        # traces" and profile-generation failures — surface as one line.
        _handle_cli_error(exc)

    if not datapoints:
        typer.echo('Error: no datapoints could be built from the fetched traces.', err=True)
        raise typer.Exit(1)

    _write_datapoints(datapoints, output)
    num_extension = len(datapoints) - num_direct
    summary = f'Built {num_direct} datapoint(s) from {num_traces} trace(s)'
    if num_extension:
        summary += f' + {num_extension} distribution-matched datapoint(s) (--extend)'
    typer.echo(f'{summary} -> {output}', err=True)


async def _generate_impl(
    *,
    agent_description: str,
    sim_model: str | None,
    num_personas: int,
    num_scenarios: int,
    hooks: Any = None,
    persona_seeds: list[str] | None = None,
    scenario_seeds: list[str] | None = None,
    generation_instructions: str = '',
    edge_case_percentage: float | None = None,
) -> list[Any]:
    from evaluatorq.simulation.api import generate

    return await generate(
        agent_description=agent_description,
        num_personas=num_personas,
        num_scenarios=num_scenarios,
        llm_config=_sim_llm_config(sim_model),
        hooks=hooks,
        persona_seeds=persona_seeds,
        scenario_seeds=scenario_seeds,
        generation_instructions=generation_instructions,
        edge_case_percentage=edge_case_percentage,
    )


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------


def _load_results_for_export(input_path: Path) -> tuple[list[Any], list[Any]]:
    """Load ``(results, stored_recommendations)`` from a results JSONL or a
    full ``SimulationRun`` report JSON (the ``--report`` file)."""
    from evaluatorq.simulation.contracts import SimulationResult, SimulationRun
    from evaluatorq.simulation.utils.dataset_export import parse_jsonl

    content = input_path.read_text(encoding='utf-8')
    stripped = content.lstrip()
    if stripped.startswith('{'):
        try:
            run = SimulationRun.model_validate_json(content)
        except Exception:
            run = None
        if run is not None:
            return list(run.results), list(run.recommendations or [])
    results = parse_jsonl(content, cls=SimulationResult)
    return results, []


@app.command(no_args_is_help=True)
def export(
    ctx: typer.Context,
    input_path: Annotated[
        Path,
        typer.Option(
            '--input',
            '-i',
            help='Path to a results JSONL file (--results) or a SimulationRun report JSON (--report).',
        ),
    ],
    output: Annotated[
        Path,
        typer.Option('--output', '-o', help='Path to write the exported file.'),
    ],
    fmt: Annotated[
        str,
        typer.Option(
            '--format',
            help='Export format: openresponses (payload JSON), md (Markdown report), html (HTML report).',
        ),
    ] = 'openresponses',
    recommendations: Annotated[  # noqa: FBT002
        bool,
        typer.Option(
            '--recommendations',
            help=(
                'For md/html: generate LLM remediation suggestions at export time when the '
                'input has none stored. Extra LLM cost; uses --sim-model.'
            ),
        ),
    ] = False,
    sim_model: Annotated[
        str | None,
        typer.Option(
            '--sim-model',
            help=f'Model for --recommendations generation. Default: the fast model role. {MODEL_OPTION_NOTE}',
            show_default=False,
        ),
    ] = None,
    target: Annotated[
        str,
        typer.Option('--target-label', help='Target name shown in md/html report headers.'),
    ] = 'agent',
) -> None:
    """Export simulation results: OpenResponses payload JSON, or an HTML/Markdown report.

    Markdown and HTML exports include remediation suggestions when the input
    run JSON carries them (a run executed with ``--recommendations``), or when
    ``--recommendations`` is passed here to generate them at export time.
    """
    if not input_path.exists():
        raise typer.BadParameter(f'Input file not found: {input_path}')
    if fmt not in ('openresponses', 'md', 'html'):
        raise typer.BadParameter(f'Unknown --format {fmt!r}; use openresponses, md, or html.')

    try:
        results, stored_recs = _load_results_for_export(input_path)
    except Exception as exc:
        raise typer.BadParameter(f'Failed to read {input_path}: {exc}') from exc

    if fmt == 'openresponses':
        from evaluatorq.simulation.convert import to_open_responses

        payloads = [to_open_responses(result) for result in results]
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps([p if isinstance(p, dict) else p.model_dump(mode='json') for p in payloads], indent=2),
            encoding='utf-8',
        )
        typer.echo(f'Exported {len(payloads)} result(s) to {output}')
        return

    recs = stored_recs or None
    if recommendations and not recs:
        recs = _maybe_generate_recommendations(results, _generation_model(sim_model))
    elif recs:
        typer.echo(f'Using {len(recs)} stored remediation suggestion(s) from the input run.', err=True)

    if fmt == 'md':
        from evaluatorq.simulation.reports import export_markdown

        rendered = export_markdown(results, target=target, recommendations=recs)
    else:
        from evaluatorq.simulation.contracts import SimulationRun
        from evaluatorq.simulation.reports import export_html

        content = input_path.read_text(encoding='utf-8')
        try:
            saved_run = SimulationRun.model_validate_json(content)
        except ValueError:
            saved_run = None
        if saved_run is not None:
            saved_run.recommendations = recs
            if explicitly_set(ctx, 'target'):
                saved_run.target = target
            rendered = export_html(saved_run)
        else:
            rendered = export_html(results, target=target, recommendations=recs)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered, encoding='utf-8')
    typer.echo(f'Exported {len(results)} result(s) to {output}')


# ---------------------------------------------------------------------------
# validate-dataset
# ---------------------------------------------------------------------------


def _validate_datapoints(path: Path) -> None:
    """Validate a simulation datapoints JSONL file."""
    if not path.exists():
        raise typer.BadParameter(f'File not found: {path}')

    from evaluatorq.simulation.contracts import SimulationDatapoint

    try:
        content = path.read_text(encoding='utf-8')
    except Exception as exc:
        raise typer.BadParameter(f'Cannot read {path}: {exc}') from exc

    bad_count = 0
    lines = [line for line in content.splitlines() if line.strip()]

    valid_datapoints: list[SimulationDatapoint] = []
    for i, line in enumerate(lines, start=1):
        try:
            # extra='forbid' rejects unknown keys at every depth, as `--config` does: the
            # runner drops them silently, so a misspelt `"emotinal_arc"` would otherwise
            # validate clean and run a cooperative user.
            dp = SimulationDatapoint.model_validate_json(line, extra='forbid')
            valid_datapoints.append(dp)
        except Exception as exc:  # noqa: PERF203
            typer.echo(f'Line {i}: {exc}', err=True)
            bad_count += 1

    from rich.markup import escape

    if bad_count:
        _recho(f'[red]✗[/] [bold]{bad_count}[/] invalid line(s) in {escape(str(path))}', soft_wrap=True)
        raise typer.Exit(1)
    if not lines:
        # A run on an empty file simulates nothing and exits clean, so a CI gate that
        # validates an export which silently came out empty would otherwise pass.
        _recho(f'[red]✗[/] no datapoints in {escape(str(path))}', soft_wrap=True)
        raise typer.Exit(1)

    _recho(
        f'[green]✓[/] [bold]{len(valid_datapoints)}[/] valid datapoint(s) in {escape(str(path))}',
        soft_wrap=True,
        err=False,
    )
    _echo_next(_simulate_command(path, None), 'run the simulation', hint=_TARGET_HINT)


@app.command('validate', no_args_is_help=True)
def validate(
    input_path: Annotated[
        Path | None,
        typer.Option('--input', '-i', help='Path to datapoints JSONL file to validate.'),
    ] = None,
    path: Annotated[
        Path | None,
        typer.Argument(help='Path to datapoints JSONL file (legacy positional form).'),
    ] = None,
) -> None:
    """Validate a simulation datapoints JSONL file before running it."""
    if input_path is not None and path is not None:
        raise typer.BadParameter('Provide the input path once, either as an argument or with --input.')
    selected_path = input_path or path
    if selected_path is None:
        raise typer.BadParameter('Provide a datapoints file with --input PATH.')
    _validate_datapoints(selected_path)


@app.command('validate-dataset', no_args_is_help=True)
def validate_dataset(
    path: Annotated[
        Path,
        typer.Argument(help='Path to datapoints JSONL file to validate.'),
    ],
) -> None:
    """Deprecated alias for `validate`."""
    _validate_datapoints(path)


# ---------------------------------------------------------------------------
# upload-dataset
# ---------------------------------------------------------------------------


def _create_orq_dataset(datasets: Any, *, display_name: str, path: str) -> Any:
    """Create an Orq dataset on any supported orq-ai-sdk.

    4.16 and later take ``display_name`` and ``path`` keywords; 4.15 takes
    one ``request`` dict. Read off the signature rather than catching the
    ``TypeError``, which would also swallow a real error from the call. Only a
    visible ``request`` parameter selects the old form, so a signature hidden
    behind a wrapper gets the current one. The old
    form warns with ``FutureWarning``, not ``DeprecationWarning``, because Python
    hides the latter by default and a CLI user would never see it. The old
    form goes away in RES-1944.
    """
    if 'request' not in inspect.signature(datasets.create).parameters:
        return datasets.create(display_name=display_name, path=path)
    warnings.warn(
        'Support for orq-ai-sdk older than 4.16 is deprecated and will be removed in a future release. '
        "Upgrade with: pip install -U 'orq-ai-sdk>=4.16'",
        FutureWarning,
        stacklevel=2,
    )
    return datasets.create(request={'display_name': display_name, 'path': path})


@app.command('upload-dataset', no_args_is_help=True, epilog=_UPLOAD_DATASET_EPILOG)
def upload_dataset(
    input_path: Annotated[
        Path,
        typer.Option('--input', '-i', help='Datapoints JSONL to upload (raw or --dataset-format).'),
    ],
    name: Annotated[
        str | None,
        typer.Option('--name', '-n', help='Display name for a new dataset (required unless --dataset-id).'),
    ] = None,
    path: Annotated[
        str,
        typer.Option('--path', help='Orq folder path for a new dataset.'),
    ] = 'Default',
    dataset_id: Annotated[
        str | None,
        typer.Option('--dataset-id', help='Append to this existing dataset instead of creating one.'),
    ] = None,
) -> None:
    """Convert a simulation datapoints JSONL into an Orq dataset and upload it.

    Accepts either the raw ``sim generate`` output or a ``--dataset-format`` file;
    both are normalised, then persona/scenario are JSON-stringified into the
    scalar-only ``inputs`` shape the datasets API requires (see
    ``to_orq_dataset_rows``). Pass ``--dataset-id`` to *extend* an existing
    dataset rather than create a new one. Requires ``ORQ_API_KEY``.
    """
    if not input_path.exists():
        raise typer.BadParameter(f'File not found: {input_path}')
    if dataset_id is None and not name:
        raise typer.BadParameter('Provide --name to create a dataset, or --dataset-id to extend one.')

    _require_orq_api_key('upload-dataset')

    from evaluatorq.fetch_data import setup_orq_client
    from evaluatorq.simulation.utils.dataset_export import load_datapoints_from_jsonl, to_orq_dataset_rows

    try:
        datapoints = load_datapoints_from_jsonl(str(input_path))
    except Exception as exc:
        raise typer.BadParameter(f'Failed to read {input_path}: {exc}') from exc
    if not datapoints:
        raise typer.BadParameter(f'No datapoints found in {input_path}')

    rows = to_orq_dataset_rows(datapoints)
    client = setup_orq_client(env_raw('ORQ_API_KEY') or '')

    if dataset_id is None:
        # name is guaranteed non-None here (validated above).
        created = _create_orq_dataset(client.datasets, display_name=name or '', path=path)
        dataset_id = created.id
        typer.echo(f'Created dataset {dataset_id} ("{name}")', err=True)

    # ponytail: single bulk create; chunk if a set ever exceeds the API's array cap.
    # rows are plain dicts matching the SDK's CreateDatasetItem TypedDict shape.
    client.datasets.create_datapoint(dataset_id=dataset_id, request_body=cast('Any', rows))

    base = env_raw('ORQ_BASE_URL', DEFAULT_ORQ_BASE_URL).rstrip('/')
    typer.echo(f'Uploaded {len(rows)} datapoint(s) -> dataset {dataset_id} ({base})')
    _echo_next(
        f'eq sim simulate --dataset-id {dataset_id} --target {_TARGET_PLACEHOLDER}',
        'run the simulation on the uploaded dataset',
        hint=_TARGET_HINT,
    )


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------


def _record(manifest: Any, report_path: Path | None) -> dict[str, Any] | None:
    """Normalize a (manifest, report_path) record to display/JSON fields.

    Manifest rows read the compact ``summary`` (no full-report read); legacy
    rows (manifest is None) read the full report. Returns None on a legacy
    report that can't be parsed.
    """
    if manifest is not None:
        summary = manifest.summary or {}
        rid = report_id(report_path) if report_path is not None else _manifest_card_id(manifest.run_id)
        return {
            'report_id': rid,
            'run_name': manifest.run_name,
            'created_at': manifest.started_at.isoformat(),
            'status': manifest.status.value,
            'mode': summary.get('mode'),
            'target_kind': summary.get('target_kind'),
            'total_results': summary.get('total_results'),
            'scorer_averages': summary.get('scorer_averages', {}),
            'file': report_path.name if report_path is not None else None,
            # Which summary shape these stats came from; None on a legacy row
            # built by reading the report itself (see RUN_SUMMARY_VERSION).
            'summary_version': manifest.summary_version,
        }
    if report_path is None:
        return None
    try:
        data = json.loads(report_path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict):
        return None
    return {
        'report_id': report_id(report_path),
        'run_name': data.get('run_name'),
        'created_at': data.get('created_at'),
        'status': 'completed',
        'mode': data.get('mode'),
        'target_kind': data.get('target_kind'),
        'total_results': data.get('total_results'),
        'scorer_averages': data.get('scorer_averages', {}),
        'file': report_path.name,
        'summary_version': None,  # read from the report, not from a stored summary
    }


def _fmt_date(created: Any) -> str:
    return created[:19].replace('T', ' ') if isinstance(created, str) else str(created or '—')


@app.command()
def runs(
    directory: Annotated[
        Path | None,
        typer.Argument(help='Directory to scan (default: .evaluatorq/sim-runs/).'),
    ] = None,
    limit: Annotated[
        int,
        typer.Option('--limit', '-n', help='Maximum number of runs to show.'),
    ] = 20,
    full: Annotated[  # noqa: FBT002
        bool,
        typer.Option('--full', '-f', help='Render at full content width; do not truncate columns to the terminal.'),
    ] = False,
    json_output: Annotated[  # noqa: FBT002
        bool,
        typer.Option('--json', help='Emit runs as a JSON array on stdout (machine-readable).'),
    ] = False,
) -> None:
    """List recent simulation runs."""
    runs_dir = directory or _get_sim_runs_dir()

    if not runs_dir.exists():
        if json_output:
            echo_json([])
            raise typer.Exit(0)
        typer.echo(f'No sim-runs directory found at {runs_dir}')
        raise typer.Exit(0)

    from evaluatorq.common.run_manifest import list_run_records

    # Manifest-first: build rows from the tiny manifest sidecars (status + compact
    # summary), falling back to a full-report read only for legacy runs with no
    # manifest. A single table with a Status column shows running/error/cancelled/
    # completed runs together (no separate 'Active runs' block, no double-listing).
    records_src = list_run_records(runs_dir)[:limit]

    if not records_src:
        if json_output:
            echo_json([])
            raise typer.Exit(0)
        typer.echo(f'No runs found in {runs_dir}')
        raise typer.Exit(0)

    records: list[dict[str, Any]] = []
    malformed = 0
    for manifest, report_path in records_src:
        rec = _record(manifest, report_path)
        if rec is None:
            malformed += 1
            continue
        records.append(rec)

    if json_output:
        echo_json(records)
        if malformed:
            typer.echo(f'Warning: {malformed} malformed file(s) skipped.', err=True)
        raise typer.Exit(0)

    rows: list[dict[str, Any]] = [
        {
            'name': str(rec.get('run_name') or '—'),
            'date': _fmt_date(rec.get('created_at')),
            'status': str(rec.get('status') or '—'),
            'mode': str(rec.get('mode') or '—'),
            'target': str(rec.get('target_kind') or '—'),
            'n': str(rec.get('total_results') if rec.get('total_results') is not None else '—'),
            'scores': _format_scorer_averages(rec.get('scorer_averages') or {}),
            'file': str(rec.get('file') or '—'),
        }
        for rec in records
    ]

    try:
        import io

        from rich.console import Console
        from rich.table import Table

        table = Table(title='Simulation Runs')
        for col in ('Name', 'Date', 'Status', 'Mode', 'Target', 'N', 'Scores'):
            table.add_column(col)
        # File is the unique identifier you copy into `eq dashboard`, so it must
        # never be ellipsised away on a narrow terminal — fold it onto extra
        # lines instead of dropping characters.
        table.add_column('File', overflow='fold')
        for row in rows:
            table.add_row(
                row['name'],
                row['date'],
                row['status'],
                row['mode'],
                row['target'],
                row['n'],
                row['scores'],
                row['file'],
            )
        # Render through an explicit buffer + typer.echo rather than letting
        # Rich write straight to its own stdout handle: this keeps output on
        # the Click/Typer stream so redirection and test capture both see it.
        # Width is taken from the real terminal (falling back to 80 when there
        # is no tty) so layout still adapts instead of being pinned to a
        # constant. --full renders at natural content width (a Table sizes to
        # its content, not the console, when given ample room) so nothing is
        # truncated — useful when piping/redirecting.
        import shutil

        width = 10_000 if full else shutil.get_terminal_size(fallback=(80, 24)).columns
        buffer = io.StringIO()
        Console(file=buffer, width=width).print(table)
        typer.echo(buffer.getvalue(), nl=False)
    except ImportError:
        header = f'{"Name":<20} {"Date":<20} {"Status":<10} {"Mode":<10} {"Target":<16} {"N":>4}  {"Scores":<30} File'
        typer.echo(header)
        typer.echo('-' * len(header))
        for row in rows:
            typer.echo(
                f'{row["name"]:<20} {row["date"]:<20} {row["status"]:<10} {row["mode"]:<10} '
                f'{row["target"]:<16} {row["n"]:>4}  {row["scores"]:<30} {row["file"]}'
            )

    if malformed:
        typer.echo(f'Warning: {malformed} malformed run file(s) skipped.', err=True)
    if rows:
        typer.echo(f'open: {_dashboard_command(runs_dir)}')


def _format_scorer_averages(averages: dict[str, float]) -> str:
    if not averages:
        return '—'
    return '  '.join(f'{k}={v:.2f}' for k, v in averages.items())


def _resolve_report_target(target: Path, *, ext: str, run: Any) -> Path:
    """Resolve a ``--report*`` target that may be a directory or an explicit file.

    Uniform rule across ``--report`` / ``--report-md`` / ``--report-html``: a
    directory (an existing dir, a trailing separator, or a suffixless path) gets
    an auto-named ``sim-report-<name>-<timestamp>.<ext>`` inside it; an explicit
    file path (one carrying a suffix) is honoured verbatim. Parent directories
    are created either way. This is what makes the three report flags read the
    same — same target semantics, only the format differs.
    """
    treat_as_dir = target.is_dir() or target.suffix == '' or str(target).endswith(('/', os.sep))
    if treat_as_dir:
        stem = f'sim-report-{_sanitise_run_name(run.run_name)}-{run.created_at:%Y%m%d-%H%M%S}'
        target = target / f'{stem}.{ext}'
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _export_report(run: Any, target: Path, *, fmt: str) -> None:
    """Write a Markdown or HTML report for *run* to *target* (file or directory)."""
    from evaluatorq.simulation.reports.export_html import export_html
    from evaluatorq.simulation.reports.export_md import export_markdown

    if fmt == 'md':
        content = export_markdown(
            run.results,
            run_date=run.created_at,
            executive_summary=run.executive_summary,
            recommendations=run.recommendations,
        )
    else:
        content = export_html(run)
    path = _resolve_report_target(target, ext=fmt, run=run)
    path.write_text(content, encoding='utf-8')
    typer.echo(f'Report written to {path}', err=True)


def _write_results(results: list[Any], output: Path) -> None:
    from evaluatorq.simulation.utils.dataset_export import export_results_to_jsonl

    output.parent.mkdir(parents=True, exist_ok=True)
    export_results_to_jsonl(results, str(output))
    typer.echo(f'Results written to {output}')


def _write_datapoints(datapoints: list[Any], output: Path, *, dataset_format: bool = False) -> None:
    """Write datapoints as JSONL — one row per line.

    Default (raw) is the canonical local handoff format: it preserves the
    datapoint ``id``, round-trips through ``load_datapoints_from_jsonl`` (which
    ``simulate`` uses), and validates under ``validate-dataset``. With
    ``dataset_format`` it writes the Orq-dataset envelope instead
    (``to_orq_dataset_rows`` — inputs/expected_output, persona & scenario
    JSON-stringified) for hand-off to ``sim upload-dataset`` or manual upload.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    if dataset_format:
        from evaluatorq.simulation.utils.dataset_export import to_orq_dataset_rows

        lines = [json.dumps(row) for row in to_orq_dataset_rows(datapoints)]
    else:
        lines = [dp.model_dump_json() for dp in datapoints]
    output.write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    app()
