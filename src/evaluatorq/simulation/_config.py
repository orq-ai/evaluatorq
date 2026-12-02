"""Internal ``SimulationConfig`` — carries shared simulation params through the
internal call layers (``_simulate_run`` / ``_generate_and_simulate_run`` ->
``_simulate_core`` -> ``_simulate_via_evaluatorq``).

INTERNAL ONLY. Not exported from ``evaluatorq.simulation``'s public surface —
the public ``simulate()`` / ``generate_and_simulate()`` / ``generate()``
signatures are unaffected by this type; it exists purely to reduce the
parameter-threading boilerplate between the internal layers.

Field names here are the public keyword names of ``simulate()`` /
``generate_and_simulate()``, except where noted at the one seam where they're
built (``_simulate_run`` / ``_generate_and_simulate_run``):

* ``model`` (was the public ``sim_model``)

Never call ``model_dump`` / serialize this model — several fields hold
callables, an ``AsyncOpenAI`` client, an ``AgentTarget`` instance, and hook
objects that aren't JSON-serializable.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import (  # noqa: TC003 — used in real (non-TYPE_CHECKING) field annotations pydantic resolves at runtime
    Awaitable,
    Callable,
)
from pathlib import Path  # noqa: TC003 — used in a real (non-TYPE_CHECKING) field annotation, see note below
from typing import Annotated, Any

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, PlainValidator, WithJsonSchema, field_validator

# NOTE: these two are used directly in field annotations below (not just for
# static typing) — pydantic resolves annotations at class-creation time even
# with `from __future__ import annotations`, so they must be real, importable
# names in this module's namespace and can't live behind `TYPE_CHECKING`.
from evaluatorq.common.parallelism import DEFAULT_DATAPOINT_PARALLELISM
from evaluatorq.contracts import DEFAULT_TARGET_TIMEOUT_MS, AgentTarget, LLMCallConfig, TokenUsage
from evaluatorq.simulation.contracts import Message, Persona, Scenario, SimulationDatapoint  # noqa: TC001
from evaluatorq.simulation.evaluators.scorers import SimulationScoringConfig  # noqa: TC001
from evaluatorq.simulation.hooks import SimulationHooks  # noqa: TC001
from evaluatorq.simulation.reports.recommendations import SimulationRecommendationConfig  # noqa: TC001

# Named because every `simulate` overload repeats them; as literals they drifted one
# signature at a time. DEFAULT_DATAPOINT_PARALLELISM is shared with red team, so it lives in common.
DEFAULT_TARGET_AGENT_TIMEOUT_MS = DEFAULT_TARGET_TIMEOUT_MS
DEFAULT_MAX_TARGET_RETRIES = 2
DEFAULT_MAX_TOOL_RESULT_CHARS = 500


def check_repetitions(value: object) -> int:
    """Return *value* if it is a whole number of at least 1, else raise ``ValueError``.

    The one check behind every ``repetitions`` input: the SDK entry points call it
    before anything is generated, and `RepetitionCount` runs it inside the config
    models. ``True`` and ``2.0`` are rejected instead of read as a count.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'repetitions must be an integer of at least 1, got {value!r}')
    return value


def check_edge_case_percentage(value: object) -> float | None:
    """Return *value* if it is ``None`` or a number from 0 to 1, else raise ``ValueError``.

    The one check behind every ``edge_case_percentage`` input: the SDK entry points call it
    before anything is generated, and `EdgeCasePercentage` runs it inside the config models.
    The generators call it again on their own public methods; the `DatapointGenerator` call is
    an early duplicate of the persona and scenario generators' check, kept so it fails before
    any work starts. ``True`` and a string such as ``"0.5"`` are rejected instead of coerced.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f'edge_case_percentage must be between 0 and 1, got {value!r}')
    return float(value)


RepetitionCount = Annotated[int, PlainValidator(check_repetitions), WithJsonSchema({'type': 'integer', 'minimum': 1})]
"""A ``repetitions`` field type: validated by `check_repetitions` alone."""

EdgeCasePercentage = Annotated[
    float,
    PlainValidator(check_edge_case_percentage),
    WithJsonSchema({'type': 'number', 'minimum': 0.0, 'maximum': 1.0}),
]
"""An ``edge_case_percentage`` field type (use as ``EdgeCasePercentage | None``): validated by `check_edge_case_percentage` alone."""


class SimulationConfig(BaseModel):
    """Shared simulation parameters, threaded through the internal call layers.

    Built once at the CLI/SDK seam (``_simulate_run`` /
    ``_generate_and_simulate_run``) and read from thereafter by
    ``_simulate_core`` and ``_simulate_via_evaluatorq``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra='forbid')

    # --- Run identity / target resolution inputs -------------------------
    run_name: str = ''
    target: str | Callable[[list[Message]], str | Awaitable[str]] | AgentTarget | None = None
    personas: list[Persona] | None = None
    scenarios: list[Scenario] | None = None
    datapoints: list[SimulationDatapoint] | None = None
    dataset_id: str | None = None
    experiment_id: str | None = None
    experiment_run_id: str | None = None
    memory_entity_id: str | None = None
    """Memory ``entity_id`` sent with every ``agent:<key>`` (or bare ``<key>``)
    target call — the Responses router requires a memory scope when the target
    agent has a memory store. ``None`` means a fresh per-target id is minted."""
    previous_run: str | None = None

    # --- Run behaviour -----------------------------------------------------
    max_turns: int | None = None
    """None means "unset": resolved in ``_simulate_core`` to a replayed run's
    cap when replaying, else to ``DEFAULT_MAX_TURNS``."""
    repetitions: RepetitionCount | None = None
    """Separate conversations run per case. None means "unset": resolved in
    ``_simulate_core`` to a replayed run's count when replaying, else to 1."""
    llm_config: LLMCallConfig = Field(default_factory=LLMCallConfig)
    """Sampling/transport settings for every simulation-side LLM call — five roles:
    the user simulator, the judge, the persona / scenario / first-message
    generators, the recommendations pass and the executive summary. Never the
    target under test — that is the thing being measured, and it is configured
    where it is constructed.

    The model is left unset by default, so each call site resolves its own
    model role through `sim_role_config`: the judge runs on the smart role,
    everything else on the fast role. A model set here explicitly applies to
    every call site, the judge included.

    Three fields are narrower than the rest. ``max_tokens`` is read by the two
    agents and the executive summary; the generators and the recommendations
    pass size their own budget from the item count, because a batched structured
    call that truncates is unrecoverable. ``api`` and ``retry_count`` are read by
    the two agents only — every other role is pinned to one endpoint and owns its
    own retry. A role that ignores one of the three logs it rather than dropping
    it silently."""
    evaluator_names: list[str] | None = None
    scoring: SimulationScoringConfig | None = None
    """Policy knobs for the ``turn_efficiency`` / ``conversation_quality`` scorers
    (cliffs, decay, floor, composite weights). ``None`` uses
    ``DEFAULT_SCORING_CONFIG`` — the shipped defaults."""

    @property
    def model(self) -> str:
        """Resolved user-simulator model, derived from ``llm_config`` — no second field to keep in step."""
        return sim_role_config(self.llm_config, 'sim.user').model

    datapoint_parallelism: int = DEFAULT_DATAPOINT_PARALLELISM
    target_agent_timeout_ms: int = Field(default=DEFAULT_TARGET_AGENT_TIMEOUT_MS, gt=0)
    """Per-call timeout for the target under test, threaded into
    ``SimulationRunner``. Mirrors red team's equivalent knob — a slow
    self-hosted target needs this raised; ``EVALUATORQ_LLM_TIMEOUT_S`` only
    covers the simulator's own (user-simulator / judge) LLM calls."""
    max_target_retries: int = Field(default=DEFAULT_MAX_TARGET_RETRIES, ge=0)
    """Retries for a failed target call, threaded into ``SimulationRunner``.
    Mirrors red team's equivalent knob."""
    target_reasoning_effort: str | None = None
    """Reasoning effort pinned on the agent *under test* (``agent:<key>`` /
    bare ``<key>`` targets only) — the simulation counterpart of red team's
    ``LLMConfig.target_reasoning_effort``. ``None`` leaves the provider
    default. Distinct from the simulator's own ``EVALUATORQ_REASONING_EFFORT``
    fallback (see ``simulation.agents.base``), which drives the user-simulator
    and judge, not the target."""
    max_tool_result_chars: int = Field(default=DEFAULT_MAX_TOOL_RESULT_CHARS, gt=0)
    """Cap on each tool result rendered into the text the user-simulator sees
    for a tool-only turn (``runner.simulation._tool_traffic_text``). 500 by
    default; raise it for a tool-heavy agent whose results are being cut
    before the simulator — and the judge, which scores the same transcript —
    can react to them."""
    per_simulation_timeout_s: float | None = Field(default=None, gt=0)
    """Overall wall-clock bound for one datapoint's simulation (all turns,
    target + user-simulator + judge calls included), applied via
    ``SimulationRunner._run_with_timeout`` — the same guard ``run_batch`` uses.
    ``None`` (the default) leaves no bound beyond the per-call timeouts
    (``target_agent_timeout_ms`` / the simulator's own LLM timeout): a stalled
    conversation was previously unbounded on the ``simulate()`` path, since it
    calls ``runner.run()`` per row instead of ``run_batch``. ``None`` is the only
    spelling of "unbounded" — ``gt=0`` rejects ``0`` and negatives at construction,
    which the ``timeout_s <= 0`` sentinel downstream would otherwise read as
    unbounded, the opposite of what typing ``0`` means."""
    user_simulator: Any = None
    """``BaseAgent | None`` — ``Any`` at runtime, see module note above."""
    judge: Any = None
    """``BaseAgent | None`` — ``Any`` at runtime, see module note above."""
    hooks: SimulationHooks | None = None
    generation_client: Any = None
    """``AsyncOpenAI | None`` — ``Any`` at runtime, see module note above."""
    generation_token_usage: TokenUsage | None = None
    """Combined persona+scenario generation cost from `generate_and_simulate`'s
    GENERATE stage (``None`` for `simulate`, which never generates), folded into
    ``SimulationRun.token_usage_total`` by ``_simulate_core``."""
    upload_results: bool = True
    experiment_description: str | None = None
    orq_folder_path: str | None = None
    raise_on_execution_failure: bool = True
    save: bool = False
    report_path: str | Path | None = None
    recommendations: SimulationRecommendationConfig | None = None
    """Generate remediation suggestions in-core (before save), mirroring red teaming's
    ``recommendations=`` on ``red_team``. ``None`` means off. The public
    ``simulate``/``generate_and_simulate`` leave it off (they return bare results, which
    have nowhere to carry suggestions); the CLI resolves its ``--recommendations`` flag
    into a config here."""

    executive_summary: bool = False
    """Generate the LLM narrative summary in-core (before save). Off by default;
    the public ``simulate``/``generate_and_simulate`` flip it on. The CLI keeps
    it off here and generates its own after the run (avoids double generation)."""

    @field_validator('evaluator_names')
    @classmethod
    def _reject_duplicate_evaluator_names(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        duplicates = sorted(name for name, count in Counter(value).items() if count > 1)
        if duplicates:
            names = ', '.join(repr(name) for name in duplicates)
            raise ValueError(f'duplicate evaluator name(s): {names}')
        return value


def sim_llm_config(llm_config: LLMCallConfig | None) -> LLMCallConfig:
    """The caller's simulation-side config, or the default one.

    ``llm_config`` is the only place the simulation-side model is named, so an
    omitted config means every field stays unset and each call site resolves
    its own model role through `sim_role_config`.
    """
    return llm_config if llm_config is not None else LLMCallConfig()


def sim_role_config(llm_config: LLMCallConfig | None, task: str) -> LLMCallConfig:
    """The config one simulation call site sends, with its model role resolved.

    An explicitly set ``llm_config.model`` applies to every call site, so the
    config comes back unchanged. Otherwise the model is the one configured for
    ``task``'s role (``sim.user`` and ``sim.generator`` are fast, ``sim.judge``
    is smart), resolved now so a settings change reaches the next run.

    Raises ``KeyError`` for a task not in `TASKS`.
    """
    from evaluatorq.common.model_roles import TASKS, role_model

    config = sim_llm_config(llm_config)
    if 'model' in config.model_fields_set:
        return config
    return config.model_copy(update={'model': role_model(TASKS[task], task=task)})


SIM_TASKS: tuple[str, ...] = ('sim.user', 'sim.judge', 'sim.generator')


def sim_models(llm_config: LLMCallConfig | None, tasks: tuple[str, ...] = SIM_TASKS) -> dict[str, str]:
    """The models the simulation call sites for ``tasks`` will send, keyed by the setting that supplied each.

    Resolves through `sim_role_config`, the resolver the call sites use, so a pre-flight check sees the same models
    the run calls. An explicit ``llm_config.model`` supplies every task and appears once.
    """
    from evaluatorq.common.model_roles import TASKS, model_source

    config = sim_llm_config(llm_config)
    if 'model' in config.model_fields_set:
        return {'--sim-model / llm_config.model': config.model}
    return {model_source(TASKS[task], task)[1]: sim_role_config(config, task).model for task in tasks}


def require_sim_models_served(
    llm_config: LLMCallConfig | None,
    *,
    generation_client: Any,
    user_simulator: Any = None,
    judge: Any = None,
    simulating: bool = True,
    generating: bool = True,
) -> None:
    """Stop a run before any work when the client that serves a simulation call site is Anthropic and its model is not a Claude id.

    Every call site without an agent of its own runs on one client: ``generation_client`` when given, else
    ``llm_config.client``, else one resolved from the environment. The generator and the runner both resolve it in
    that order. A client that was passed in is checked when it is an Anthropic client; with none, the environment is
    checked when ``ANTHROPIC_API_KEY`` is the one LLM key set. An injected agent brings its own client and model, so
    its role is not checked.

    The programmatic entry points call this so they fail at the start, as the ``sim`` CLI does, instead of at the
    first LLM call. ``simulating=False`` checks generation only, for an entry point that never runs a conversation;
    ``generating=False`` skips the generator, for a run that is handed its datapoints and writes no summary or
    recommendations.

    Raises:
        ModelClientMismatchError: The serving side is Anthropic and a model the run will call is not served by it.
    """
    from evaluatorq.common.llm_client import require_models_served

    config = sim_llm_config(llm_config)
    wanted = {'sim.generator': generating, 'sim.user': simulating, 'sim.judge': simulating}
    own_agent = {'sim.generator': None, 'sim.user': user_simulator, 'sim.judge': judge}
    tasks = tuple(task for task in SIM_TASKS if wanted[task] and own_agent[task] is None)
    if tasks:
        passed_in = generation_client if generation_client is not None else config.client
        require_models_served(sim_models(config, tasks), client=passed_in)


def resolve_sim_llm_config(*, model: str | None, llm_config: LLMCallConfig | None, caller: str) -> LLMCallConfig:
    """Fold a ``model`` shorthand and a full ``llm_config`` into one config.

    For the constructors that still take a bare model string beside the config
    (`SimulationRunner`, the generators, the trace helpers). The public
    ``simulate`` / ``generate`` entry points no longer have that pair — they take
    ``llm_config`` only and call `sim_llm_config`.

    A ``model`` of ``None`` means the caller chose none, so the config keeps
    its model unset and `sim_role_config` picks one per call site. A non-``None``
    ``model`` is folded into the config, where it counts as explicit for every
    call site.

    An explicitly set ``llm_config.model`` wins: a caller who set it said
    everything they wanted to say about the simulation-side calls. A ``model``
    that contradicts it is a mistake worth a warning rather than a silent loss.

    Presence is read from ``model_fields_set``, never from the value:
    ``LLMCallConfig.model`` has a non-``None`` default, so a value check would
    flag ``LLMCallConfig(temperature=0.2)`` beside a ``model`` as a
    contradiction and fall back to the default model.

    Args:
        model: The bare model keyword as the constructor spells it, or ``None``.
        llm_config: The full config, or ``None``.
        caller: Class or function name, for the contradiction warning.
    """
    config = sim_llm_config(llm_config)
    if model is None:
        return config
    if 'model' not in config.model_fields_set:
        return config.model_copy(update={'model': model})
    if config.model != model:
        logger.warning(
            '{}(): model={!r} contradicts llm_config.model={!r}; using llm_config.model. '
            'Drop the model argument, or set the model on llm_config only.',
            caller,
            model,
            config.model,
        )
    return config
