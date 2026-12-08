"""Orq's model catalogue: per-model prices, provider ids, and endpoint support.

Fetched once per process (per host) from ``GET /v2/models`` and used for four things:

* **Pricing calls the router does not price.** ``/v3/router/responses`` returns
  ``usage.input_cost``/``output_cost``/``total_cost``; ``/v3/router/chat/completions``
  returns token counts only. Judges now default to Responses, but any caller
  still on Chat Completions gets its cost filled in here rather than recording a
  billed-to-nobody call (RES-1295).
* **Qualifying a bare model id.** The router's Responses endpoint requires
  ``provider/model`` (``openai/gpt-5-mini``); Chat Completions accepts the bare
  ``gpt-5-mini`` that configs are written with. The catalogue maps one to the other.
* **Knowing which models serve Responses at all.** Entries carry
  ``metadata.supports_responses_api``, so a caller can ask before it calls
  instead of discovering it from a 400.
* **Knowing which models serve ``/decisions``.** Entries carry
  ``metadata.supports_classify``, which is how a judge is seated on the classify
  endpoint instead of a chat one (`supports_classify`).

A model absent from the catalogue stays unpriced — ``total_cost`` ``None``,
``priced_calls`` 0 — which the dashboard already renders as "no cost data"
rather than "$0.00", and unqualified, which sends the caller back to Chat
Completions rather than guessing a provider.

Payload shape confirmed against live ``my.orq.ai/v2/models`` (2026-08-13): a bare
JSON list of 109 entries, no pagination envelope. Prices are **per 1k tokens** —
``gpt-5-mini`` returns ``input_cost: 0.00025`` / ``output_cost: 0.002``, matching
OpenAI's published $0.25 / $2.00 per 1M. ``input_currency``/``output_currency``
are ``''`` on most entries and ``'usd'`` on the rest; a non-empty non-USD entry
is skipped rather than silently mixed into a USD total.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import math
import re
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeVar, cast

import httpx
from loguru import logger

from evaluatorq.common.env_config import env_float
from evaluatorq.common.llm_client import (
    MissingLLMCredentialsError,
    orq_base_url,
    resolve_orq_credential,
    resolve_results_base_url,
)
from evaluatorq.contracts import DEFAULT_CLASSIFIER_MODEL

T = TypeVar('T')

if TYPE_CHECKING:
    from collections.abc import Callable

    from openai import AsyncOpenAI

    from evaluatorq.contracts import Usage


@dataclass(frozen=True)
class ContextTier:
    """Extended-context rates, USD per 1k tokens; exists only when the card's tier is complete.

    Applies to the whole call once ``input_tokens`` is strictly greater than ``threshold``.
    ``cache_read`` is always set when `Pricing.cache_read` is. When it is ``None``, cached tokens
    bill at the tier ``input`` rate.
    """

    threshold: int
    input: float
    output: float
    cache_read: float | None


@dataclass(frozen=True)
class Pricing:
    """Cache, audio and extended-context rates of a card, USD per 1k tokens (the ``million_tokens_*`` metadata).

    ``tier`` is set only when the card publishes a complete ``all_tokens`` tier at 200k. A card
    that advertises such a tier but cannot yield one (a missing above-threshold rate, or a
    threshold other than the 200k its ``above_200k`` keys are named for) has ``tier=None``, so
    `cost_of` bills every call at the standard rates. Cache writes and audio never use the tier.
    """

    cache_read: float | None = None
    cache_write: float | None = None
    audio_input: float | None = None
    tier: ContextTier | None = None
    # True when the flat input, output and cache rates are the simple mean of a peak and an
    # off-peak rate (DeepSeek's time-of-day pricing); see `_card_rates`.
    time_of_day_average: bool = False


class _ModelInfoFields(NamedTuple):
    """Field layout for `ModelInfo`; see that class for the contract."""

    # ``None`` when the catalogue lists the model without a usable USD price.
    input_cost_per_1k: float | None
    output_cost_per_1k: float | None
    provider: str
    supports_responses: bool
    # Accepted ``reasoning.effort`` values. ``None`` means the catalogue does not say
    # — absence is "unknown", never "empty".
    reasoning_efforts: frozenset[str] | None = None
    # Whether the model serves the router's ``/decisions`` endpoint rather than a
    # chat/responses one. Defaulted so the positional call sites keep working.
    supports_classify: bool = False
    # The catalogue's ``model_type`` (``chat``, ``embedding``, ``tts``, …); ``''`` when unstated.
    model_type: str = ''
    # The effort the provider applies when none is sent. ``None`` when the
    # catalogue names no default.
    default_reasoning_effort: str | None = None
    # Cache, audio and extended-context rates from the card's ``metadata``; see `Pricing`.
    pricing: Pricing = Pricing()


class ModelInfo(_ModelInfoFields):
    """One catalogue entry.

    Costs are USD **per 1000 tokens** — the unit ``/v2/models`` publishes, and the
    reason `price_usage` divides by 1000. The names carry the unit so the
    arithmetic stays self-checking: ``Usage.input_cost`` is absolute USD for a
    call, 1000x away from this field, and the two meet in one expression.

    Split over a ``_ModelInfoFields`` base purely so ``__new__`` can normalize:
    ``typing.NamedTuple`` refuses to let a class body override it.
    """

    __slots__ = ()

    def __new__(  # noqa: PYI034 — a NamedTuple subclass really does construct the subclass
        cls,
        input_cost_per_1k: float | None,
        output_cost_per_1k: float | None,
        provider: str,
        supports_responses: bool,  # noqa: FBT001 — positional to match the tuple field order
        reasoning_efforts: frozenset[str] | None = None,
        supports_classify: bool = False,  # noqa: FBT001, FBT002 — positional to match the tuple field order
        model_type: str = '',
        default_reasoning_effort: str | None = None,
        pricing: Pricing | None = None,
    ) -> ModelInfo:
        """Normalize an empty ``reasoning_efforts`` to ``None``.

        The two are not the same thing and the field's contract allows only one of
        them: ``None`` is "unknown, cannot validate"; an empty set would have to
        mean "this model accepts no effort at all". `validate_reasoning_effort`
        branches on ``is not None``, so an empty set makes it reject *every* value —
        including the defaults — with an empty accepted-values list, killing a run at
        pre-flight over a state that means nothing. `_parse_reasoning_efforts` already
        collapses the two; doing it in the type closes the same hole for
        `register_model`, which takes whatever a caller hands it.
        """
        # One rate without the other cannot price a call; keep "unpriced" a single state.
        if input_cost_per_1k is None or output_cost_per_1k is None:
            input_cost_per_1k = output_cost_per_1k = None
        return super().__new__(
            cls,
            input_cost_per_1k,
            output_cost_per_1k,
            provider,
            supports_responses,
            reasoning_efforts or None,
            supports_classify,
            model_type,
            default_reasoning_effort,
            Pricing() if pricing is None else pricing,
        )


class ModelCatalogueError(RuntimeError):
    """The catalogue request failed; ``status_code`` is set for HTTP responses."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


# (host, credential) -> (model_id -> ModelInfo). Absent until its first fetch, and
# {} when the fetch failed or the account has no models. A long-lived process
# (jobs runner, dashboard) can serve prod and staging in turn, and switch between
# workspaces on one host; each workspace enables its own models.
_catalogues: dict[tuple[str, str], dict[str, ModelInfo]] = {}
_failed_catalogues: set[tuple[str, str]] = set()
# The same fetches unparsed, for readers that need card fields `ModelInfo` drops
# (the benchmark scores the Pareto view ranks on, `enabled`, `metadata.region`).
_raw_catalogues: dict[tuple[str, str], tuple[dict[str, object], ...]] = {}
# OAuth card reads, kept for a minute: the session can switch workspace under the
# same key, so they are not kept for the process, but a page that re-sorts the
# same catalogue on every filter change must not refetch it (about 0.6 s).
_OAUTH_CARDS_TTL_S = 60.0
_oauth_cards: dict[tuple[str, str], tuple[float, tuple[dict[str, object], ...]]] = {}
# The parsed table for the same OAuth reads, under the same minute, so a lookup
# per model (the Insights run form checks two on every start) does not refetch.
_oauth_catalogues: dict[tuple[str, str], tuple[float, dict[str, ModelInfo], tuple[dict[str, object], ...]]] = {}
# Bumped by `forget_catalogue`, so a fetch already in flight when the catalogue
# changed does not store the old copy (it still returns what it read).
_generation = 0
# Values built from one card tuple (the parsed model garden), one per builder.
# ponytail: one slot per builder; a process alternating two credentials re-parses each switch.
_derived: dict[Callable[..., object], tuple[tuple[dict[str, object], ...], object]] = {}
# Built lazily: a module-level asyncio.Lock() binds to the loop running at import
# time, and the CLI and test suite both drive several asyncio.run() loops, where
# a lock bound to a dead loop raises "attached to a different loop".
_lock: asyncio.Lock | None = None
# Caller-registered entries, consulted before the fetched catalogue — the only way
# to price or correct a model /v2/models does not list. Keyed on the BARE id:
# `register_model` strips any `provider/` prefix so both spellings collapse to one.
_overrides: dict[str, ModelInfo] = {}
# Consecutive failed fetches per host: retry a few times, then give up for the
# process rather than hammering a host that is genuinely down.
_fetch_failures: dict[tuple[str, str], int] = {}
_MAX_FETCH_FAILURES = 3
# Env var rather than a parameter: `_load_catalogue` is called from pricing paths
# with no config object to thread.
_CATALOGUE_TIMEOUT_S = env_float('EVALUATORQ_CATALOGUE_TIMEOUT_S')

# Classify models by their fully qualified id, for the case where the catalogue is
# empty or its fetch failed. Seating a judge is a construction-time decision, so
# without this a catalogue outage would quietly demote a classify judge to a chat
# call the model cannot serve. Exact ids only — no ``typesafe/`` prefix matching.
KNOWN_CLASSIFY_MODELS = frozenset({DEFAULT_CLASSIFIER_MODEL})
# Models already warned about falling back to KNOWN_CLASSIFY_MODELS: the same judge
# is constructed once per datapoint, and one line per run is the useful volume.
_classify_fallback_warned: set[str] = set()


def _bare_id(model: str) -> str:
    """``model`` without its ``provider/`` prefix.

    One spelling rule in one place: ``_overrides`` is keyed on the bare id, so
    `register_model` (write), `_lookup` and `is_known_classify_model` (read) must
    strip the prefix identically or an override becomes a silent no-op.
    """
    return model.split('/', 1)[-1]


def _catalogue_lock() -> asyncio.Lock:
    global _lock
    if _lock is None:
        _lock = asyncio.Lock()
    return _lock


async def _fetch_catalogue_payload(host: str, api_key: str | None, oauth_fetch: Any) -> object:
    """Fetch via OAuth when available, otherwise via the authenticated HTTP client."""
    if callable(oauth_fetch):
        return await oauth_fetch()
    if not api_key:
        raise ValueError('No Orq API key or CLI OAuth session is available for the model catalogue.')
    async with httpx.AsyncClient(timeout=_CATALOGUE_TIMEOUT_S) as http_client:
        response = await http_client.get(
            f'{host}/v2/models',
            headers={'Authorization': f'Bearer {api_key}'},
        )
        response.raise_for_status()
        try:
            return response.json()
        except ValueError as exc:
            raise ModelCatalogueError(
                'Orq returned invalid JSON for the model catalogue.',
                status_code=response.status_code,
            ) from exc


def forget_catalogue() -> None:
    """Drop every cached catalogue, so the next read of each refetches it.

    For a caller that just changed a catalogue, such as enabling a model. Every
    host and credential is dropped, not only the one that changed: working out
    the changed one would mean building a client, which can fail, and a stale
    API-key catalogue is kept for the life of the process.
    """
    global _generation
    _catalogues.clear()
    _raw_catalogues.clear()
    _oauth_cards.clear()
    _oauth_catalogues.clear()
    _failed_catalogues.clear()
    _derived.clear()
    _generation += 1


def reset_catalogue_cache() -> None:
    """Clear the process-lifetime catalogues; exists for test isolation.

    Leaves `register_model` overrides in place — they are caller intent, not
    cached state. Use `clear_model_overrides` for those.
    """
    global _lock
    _catalogues.clear()
    _raw_catalogues.clear()
    _oauth_cards.clear()
    _oauth_catalogues.clear()
    _derived.clear()
    _failed_catalogues.clear()
    _fetch_failures.clear()
    _classify_fallback_warned.clear()
    _lock = None


def register_model(model_id: str, info: ModelInfo) -> None:
    """Register or override one catalogue entry for the rest of the process.

    Takes priority over the fetched catalogue, so this both adds a model Orq
    does not list and corrects one it lists wrongly. Without it an unknown model
    is silently unpriced (`price_usage`), silently forced off the Responses
    endpoint (`qualified_model`), and unvalidatable (`validate_reasoning_effort`)
    — three degradations a caller could previously neither see nor fix.

    ``model_id`` is stored **unprefixed**: ``'openai/gpt-x'`` and ``'gpt-x'`` name
    the same model and register the same entry. Normalizing on write rather than
    on read is what makes the two spellings interchangeable — the internal lookups
    ask for the bare id (that is what `qualified_model` produces), so a qualified
    registration stored verbatim would never be found and the override would be a
    silent no-op. A second registration under the other spelling replaces the
    first, which is correct: there is one model.

    ```python
    from evaluatorq.common.model_catalogue import ModelInfo, register_model

    register_model(
        'my-self-hosted-llama',
        ModelInfo(
            input_cost_per_1k=0.0002,
            output_cost_per_1k=0.0008,
            provider='self',
            supports_responses=False,
            reasoning_efforts=None,
        ),
    )
    ```
    """
    _overrides[_bare_id(model_id)] = info


def clear_model_overrides() -> None:
    """Drop every `register_model` entry."""
    _overrides.clear()


async def get_model_info(model: str, client: AsyncOpenAI | None = None) -> ModelInfo | None:
    """The catalogue entry for ``model``, or ``None`` if nothing knows it.

    Public counterpart of the internal lookup, so a caller can ask what the
    catalogue believes instead of inferring it from an unpriced result.
    """
    return await _lookup(model, client)


def _finite_nonneg(raw: object) -> float | None:
    """``raw`` as a finite, non-negative float, or ``None`` for anything else.

    Rejects bool (an int subclass: ``input_cost: true`` would otherwise price at
    $1.00/1k), non-numbers, JSON integers too large for a float, NaN/inf and negatives.
    """
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    try:
        value = float(raw)
    except OverflowError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _usd_price(entry: dict[str, object], side: str) -> float | None:
    """The entry's ``<side>_cost`` per 1k tokens in USD, or ``None`` when it has no usable one."""
    price = _finite_nonneg(entry.get(f'{side}_cost'))
    if price is None:
        return None
    # Currency is '' on most entries and 'usd' on the rest; only a stated non-USD
    # price is refused, so the common empty case still prices.
    if str(entry.get(f'{side}_currency') or '') not in {'', 'usd'}:
        return None
    return price


def _entry_metadata(entry: dict[str, object]) -> dict[str, object]:
    """One entry's ``metadata`` mapping, or ``{}`` when it is any other shape.

    Providers have returned ``metadata`` as a list. ``(x or {}).get(...)`` survives
    an empty one and raises ``AttributeError`` on a populated one, which aborts the
    whole catalogue parse over a single malformed entry.
    """
    metadata = entry.get('metadata')
    return metadata if isinstance(metadata, dict) else {}


def _metadata_price_per_1k(metadata: dict[str, object], key: str) -> float | None:
    """``metadata[key]`` (USD per 1M tokens) as USD per 1k, or ``None`` when absent or unusable.

    Same rules as `_usd_price`: bool, non-numeric, non-finite and negative values are
    dropped. A bad field costs only itself, never the card.
    """
    per_million = _finite_nonneg(metadata.get(key))
    return None if per_million is None else per_million / 1000


def _metadata_threshold(metadata: dict[str, object]) -> int | None:
    """``extended_context_threshold`` as a positive token count, or ``None``."""
    raw = metadata.get('extended_context_threshold')
    value = _finite_nonneg(raw)
    # A fractional threshold is a malformed card, not a count to truncate.
    if value is None or value <= 0 or (isinstance(raw, float) and not raw.is_integer()):
        return None
    return raw if isinstance(raw, int) else int(value)


def _metadata_mode(metadata: dict[str, object]) -> str | None:
    """``extended_context_pricing_mode`` as a non-empty string, or ``None``."""
    raw = metadata.get('extended_context_pricing_mode')
    return raw.strip() or None if isinstance(raw, str) else None


def _reasoning_effort_config(entry: dict[str, object]) -> dict[str, object] | None:
    """The ``reasoningEffort`` parameter's ``config`` for one catalogue entry, or ``None``."""
    parameters = entry.get('parameters')
    if not isinstance(parameters, list):
        return None
    for parameter in parameters:
        if isinstance(parameter, dict) and parameter.get('parameter') == 'reasoningEffort':
            config = parameter.get('config')
            return config if isinstance(config, dict) else None
    return None


def _parse_reasoning_efforts(entry: dict[str, object]) -> frozenset[str] | None:
    """Accepted ``reasoning.effort`` values for one catalogue entry, or ``None``.

    Read from ``parameters[parameter == 'reasoningEffort'].config.options[].value``
    rather than the ``metadata.supports_reasoning_effort_*`` booleans: the two
    disagree on 50 of the 148 live entries (``kimi-k3`` advertises low/high in the
    flags and low/high/max in the options), and only the options list grows a new
    level without a schema change. ``None`` when the entry has no such parameter,
    which the caller must treat as "cannot validate", not "nothing allowed".
    """
    config = _reasoning_effort_config(entry)
    options = config.get('options') if config else None
    if not isinstance(options, list):
        return None
    values = {o['value'] for o in options if isinstance(o, dict) and isinstance(o.get('value'), str)}
    return frozenset(values) or None


def _parse_default_reasoning_effort(entry: dict[str, object]) -> str | None:
    """The effort the provider applies when none is sent, from the same parameter's ``config.default``."""
    config = _reasoning_effort_config(entry)
    default = config.get('default') if config else None
    return default if isinstance(default, str) and default else None


_ABOVE_THRESHOLD_TOKENS = 200_000
_ABOVE_TIER = ('input', 'output', 'cache_read')


def _parse_context_tier(
    provider: str, model_id: str, metadata: dict[str, object], cache_read: float | None
) -> ContextTier | None:
    """The card's complete ``all_tokens`` tier, or ``None``; long-context rates it cannot use bill at standard rates."""
    mode = _metadata_mode(metadata)
    threshold = _metadata_threshold(metadata)
    above_input, above_output, above_cache = (
        _metadata_price_per_1k(metadata, f'million_tokens_above_200k_{name}_cost') for name in _ABOVE_TIER
    )
    if mode == 'all_tokens':
        if threshold is None:
            reason = 'it publishes no usable extended_context_threshold'
        # The rate keys are literally named `above_200k`; under any other threshold they are mislabelled.
        elif threshold != _ABOVE_THRESHOLD_TOKENS:
            reason = f'its extended_context_threshold is {threshold}, not {_ABOVE_THRESHOLD_TOKENS}'
        elif above_input is not None and above_output is not None and (cache_read is None or above_cache is not None):
            return ContextTier(threshold, above_input, above_output, above_cache)
        else:
            needed = (('input', above_input), ('output', above_output), ('cache_read', above_cache))
            missing = [
                name for name, rate in needed if rate is None and (name != 'cache_read' or cache_read is not None)
            ]
            reason = f'it publishes no usable above_200k {"/".join(missing)} rate'
    elif any(rate is not None for rate in (above_input, above_output, above_cache)):
        reason = (
            'it publishes no usable extended_context_pricing_mode'
            if mode is None
            else f'its extended_context_pricing_mode is {mode!r}, not all_tokens'
        )
    else:
        if mode not in (None, 'none'):
            logger.debug('Unknown extended_context_pricing_mode {!r}; billing the call at flat rates', mode)
        return None
    logger.warning(
        'Model catalogue entry {}/{} has long-context pricing it cannot use: {}; long calls bill at the standard rates',
        provider,
        model_id,
        reason,
    )
    return None


def _parse_pricing(provider: str, model_id: str, metadata: dict[str, object]) -> Pricing:
    """Build a card's `Pricing`; a `ContextTier` only when the card publishes a complete one."""
    cache_read = _metadata_price_per_1k(metadata, 'million_tokens_cache_read_cost')
    return Pricing(
        cache_read=cache_read,
        cache_write=_metadata_price_per_1k(metadata, 'million_tokens_cache_write_cost'),
        audio_input=_metadata_price_per_1k(metadata, 'million_tokens_audio_input_cost'),
        tier=_parse_context_tier(provider, model_id, metadata, cache_read),
    )


# --- time-of-day pricing -----------------------------------------------------------------------
#
# A card's ``metadata.pricing.variants`` is a list of conditional price overrides, each a CEL
# ``when`` plus optional price dimensions. The platform cascades every matching variant in
# declaration order, later values winning per dimension. DeepSeek publishes time-of-day prices
# this way: a dated set ``request_unix >= N`` (the off-peak rate from that moment on) followed by
# the same date ANDed with a UTC peak-hour window (the peak rate). Only those two clause shapes
# are read here; a variant with any other condition (``tier == "batch"``, ``input_tokens > ...``)
# is left to the flat and extended-context logic above.

_DATED_CLAUSE = re.compile(r'request_unix\s*>=\s*(\d+)')
_IDENTIFIER = re.compile(r'[A-Za-z_]\w*')
# The UTC second of the day, which every peak-hour window compares against.
_SECOND_OF_DAY = re.compile(r'request_unix\s*%\s*86400\b')
# Rate dimensions this reader fills, mapped to the variant keys that carry them (first one wins).
_VARIANT_DIMENSIONS: dict[str, tuple[str, ...]] = {
    'input': ('input',),
    'output': ('output',),
    'cache_read': ('cache_read',),
    'cache_write': ('cache_write', 'cache_write_5m'),
}
_Rates = dict[str, float | None]


@dataclass(frozen=True)
class _TimeVariant:
    """One date / time-of-day variant: its dated-set start (0 when undated), whether it is a peak window, its rates per 1k."""

    start: int
    peak: bool
    rates: _Rates


@dataclass(frozen=True)
class _TimeOfDayOverride:
    """Hand-kept averaged rates for a card whose variants carry no prices (USD per 1M tokens)."""

    # The ``request_unix >= N`` start of the card's dated set these rates were copied for.
    dated_set_start: int
    input: float
    output: float
    cache_read: float | None
    sources: tuple[str, ...]


# Rates for time-of-day-priced cards whose ``pricing.variants`` hold only ``when`` (no prices),
# so the card's flat rates are the stale pre-time-of-day ones. Each rate is the simple mean of
# the peak and off-peak rate. This table goes away with BACK-2442, the platform fix that puts
# prices on the variants; once a card carries them, `_card_rates` reads them and ignores the entry.
_TIME_OF_DAY_PRICE_OVERRIDES: dict[str, _TimeOfDayOverride] = {
    # Peak $1.32 in / $0.044 cache hit / $3.96 out; off-peak $0.66 / $0.022 / $1.98 per 1M,
    # since 2026-08-16 16:00 UTC (request_unix >= 1786896000).
    'deepseek/deepseek-v4-pro': _TimeOfDayOverride(
        dated_set_start=1786896000,
        input=0.99,
        output=2.97,
        cache_read=0.033,
        sources=(
            'https://api-docs.deepseek.com/quick_start/pricing',
            'orquesta-web libs/models/catalog/data/providers/deepseek/offerings/deepseek-v4-pro.toml',
        ),
    ),
    # Peak $0.30 in / $0.006 cache hit / $1.20 out; off-peak $0.15 / $0.003 / $0.60 per 1M,
    # since 2026-09-10 04:00 UTC (request_unix >= 1789012800).
    'deepseek/deepseek-flash': _TimeOfDayOverride(
        dated_set_start=1789012800,
        input=0.225,
        output=0.9,
        cache_read=0.0045,
        sources=(
            'https://api-docs.deepseek.com/quick_start/pricing',
            'orquesta-web libs/models/catalog/data/providers/deepseek/offerings/deepseek-v4-flash.toml',
        ),
    ),
}


def _and_clauses(expr: str) -> list[str] | None:
    """The top-level ``&&`` clauses of a CEL expression, outer parentheses removed; ``None`` if unbalanced."""
    # Unwrap first: `(a && b)` has no top-level `&&` until its outer pair is gone.
    expr = _strip_parens(expr.strip())
    clauses: list[str] = []
    depth, begin = 0, 0
    for i, char in enumerate(expr):
        if char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
            if depth < 0:
                return None
        elif depth == 0 and expr.startswith('&&', i):
            clauses.append(expr[begin:i])
            begin = i + 2
    if depth != 0:
        return None
    clauses.append(expr[begin:])
    stripped = [_strip_parens(clause.strip()) for clause in clauses]
    return None if any(not clause for clause in stripped) else stripped


def _strip_parens(clause: str) -> str:
    """``clause`` without parentheses that wrap all of it."""
    while clause.startswith('(') and clause.endswith(')'):
        depth = 0
        for i, char in enumerate(clause):
            depth += {'(': 1, ')': -1}.get(char, 0)
            if depth == 0 and i < len(clause) - 1:
                return clause  # the first paren closes early: `(a) || (b)`
        clause = clause[1:-1].strip()
    return clause


def _variant_rate_per_1k(raw: object) -> float | None:
    """A variant price as USD per 1k: a ``{cost, currency, unit, per}`` object, or a bare per-1M number."""
    if not isinstance(raw, dict):
        per_million = _finite_nonneg(raw)
        return None if per_million is None else per_million / 1000
    cost, per = _finite_nonneg(raw.get('cost')), raw.get('per', 1_000_000)
    if cost is None or str(raw.get('currency') or 'usd').lower() != 'usd':
        return None
    if raw.get('unit', 'tokens') != 'tokens' or per not in (1, 1_000, 1_000_000) or isinstance(per, bool):
        return None
    return cost * 1000 / per


def _time_variant(variant: object) -> _TimeVariant | None:
    """``variant`` when its condition is only a date and/or a ``request_unix`` time-of-day window, else ``None``."""
    if not isinstance(variant, dict):
        return None
    when = variant.get('when')
    clauses = _and_clauses(when) if isinstance(when, str) else None
    if not clauses:
        return None
    start, calendar, hour_window = 0, False, False
    for clause in clauses:
        dated = _DATED_CLAUSE.fullmatch(clause)
        if dated:
            start = max(start, int(dated.group(1)))
        elif '%' in clause and set(_IDENTIFIER.findall(clause)) == {'request_unix'}:
            calendar = True
            hour_window = hour_window or bool(_SECOND_OF_DAY.search(clause))
        else:
            return None
    # A modulo condition counts as a peak window only alongside a UTC hour-of-day bound;
    # anything else (`request_unix % 2 == 0`) is not a time-of-day price.
    if calendar and not hour_window:
        return None
    peak = hour_window
    rates = {
        dim: next((r for key in keys if (r := _variant_rate_per_1k(variant.get(key))) is not None), None)
        for dim, keys in _VARIANT_DIMENSIONS.items()
    }
    return _TimeVariant(start, peak, rates)


def _cascade(flat: _Rates, variants: list[_TimeVariant], now: float, *, peak: bool) -> _Rates:
    """The rates the platform bills at ``now``, off-peak or at peak: matching variants overlaid in order."""
    rates = dict(flat)
    for variant in variants:
        if variant.start <= now and (peak or not variant.peak):
            rates.update({dim: rate for dim, rate in variant.rates.items() if rate is not None})
    return rates


def _mean(a: float | None, b: float | None) -> float | None:
    """The mean of two rates, or ``None`` when either is missing."""
    return None if a is None or b is None else (a + b) / 2


def _time_of_day_rates(flat: _Rates, raw_variants: object, *, now: float | None = None) -> tuple[_Rates, bool]:
    """*flat* (USD per 1k) with priced date and time-of-day variants folded in, and whether a peak split was averaged.

    The rule `_card_rates` documents: the currently effective dated set, at the simple mean of its
    off-peak and peak rates when it has a peak variant. Variants that carry no prices leave *flat* as is.
    """
    variants = [v for v in map(_time_variant, raw_variants) if v] if isinstance(raw_variants, list) else []
    now = time.time() if now is None else now
    current = max((v.start for v in variants if v.start <= now), default=None)
    if current is None or not any(rate is not None for v in variants for rate in v.rates.values()):
        return dict(flat), False
    off_peak = _cascade(flat, variants, now, peak=False)
    if not any(v.peak and v.start == current for v in variants):
        return off_peak, False
    at_peak = _cascade(flat, variants, now, peak=True)
    return {dim: _mean(off_peak[dim], at_peak[dim]) for dim in flat}, True


def _card_rates(entry: dict[str, object], *, now: float | None = None) -> tuple[float | None, float | None, Pricing]:
    """A card's flat input and output rates (USD per 1k) and its `Pricing`, with time-of-day pricing folded in.

    A card whose ``metadata.pricing.variants`` split the currently effective dated set (the latest
    ``request_unix >= N`` that has passed) into an off-peak and a peak variant is priced at the
    **simple mean** of the two, per dimension: input, output, cache read and cache write. The mean
    is not weighted by how many hours are peak, nor by when a caller's traffic runs; a run made
    entirely off-peak is overstated and one made entirely at peak is understated. `Pricing.time_of_day_average`
    is then ``True``. A dated set without a peak variant prices at its own rates.

    Cards whose variants carry no prices fall back to `_TIME_OF_DAY_PRICE_OVERRIDES`, but only
    while the card's current dated set starts where the entry was copied for; a newer set means
    the entry is stale, which logs a warning and keeps the card's flat rates.
    """
    provider, model_id = str(entry.get('provider')), str(entry.get('model_id'))
    metadata = _entry_metadata(entry)
    inp, out = _usd_price(entry, 'input'), _usd_price(entry, 'output')
    pricing = _parse_pricing(provider, model_id, metadata)
    table = metadata.get('pricing')
    raw_variants = table.get('variants') if isinstance(table, dict) else None
    variants = [v for v in map(_time_variant, raw_variants) if v] if isinstance(raw_variants, list) else []
    now = time.time() if now is None else now
    current = max((v.start for v in variants if v.start <= now), default=None)
    if current is None:
        return inp, out, pricing
    card_id = f'{provider}/{model_id}'
    override = _TIME_OF_DAY_PRICE_OVERRIDES.get(card_id)
    split = any(v.peak and v.start == current for v in variants)
    if any(rate is not None for v in variants for rate in v.rates.values()):
        if override is not None:
            logger.debug('{} carries variant prices; ignoring its time-of-day override', card_id)
        flat = {'input': inp, 'output': out, 'cache_read': pricing.cache_read, 'cache_write': pricing.cache_write}
        rates, split = _time_of_day_rates(flat, raw_variants, now=now)
        pricing = replace(
            pricing, cache_read=rates['cache_read'], cache_write=rates['cache_write'], time_of_day_average=split
        )
        return rates['input'], rates['output'], pricing
    if override is None:
        return inp, out, pricing
    if override.dated_set_start != current:
        logger.warning(
            'Time-of-day price override for {} is stale: it was copied for the price set starting at '
            'request_unix {}, but the card now starts one at {}; pricing it at the card flat rates',
            card_id,
            override.dated_set_start,
            current,
        )
        return inp, out, pricing
    if not split:
        return inp, out, pricing
    cache_read = None if override.cache_read is None else override.cache_read / 1000
    return (
        override.input / 1000,
        override.output / 1000,
        replace(pricing, cache_read=cache_read, time_of_day_average=True),
    )


def _parse_catalogue(payload: object, *, now: float | None = None) -> dict[str, ModelInfo]:
    """Build the model table from a ``/v2/models`` payload.

    Keyed twice: on the bare ``model_id`` (``gpt-5-mini``), which is how callers
    name models, and on ``provider/model_id``, which is how the router names a
    host-pinned one. The same model_id appears once per hosting provider
    (openai, azure, …), so the bare key keeps the entry whose provider matches
    ``model_developer`` — the one the router resolves ``openai/gpt-5-mini`` to —
    and otherwise the first seen. The qualified key is what makes a pinned id
    price at its own host: hosts republish each other's models and do not always
    match on price, and collapsing them returned tensorix's $1.75/$3.50 for
    ``deepseek/deepseek-v4-pro``, whose own card then read $0.435/$0.87, a fourfold
    overstate on a seated judge. Provider-specific entries retain their own prices.

    ``now`` (epoch seconds, default the current time) picks the dated price set of a
    card with time-of-day pricing; see `_card_rates`.
    """
    if not isinstance(payload, list):
        logger.warning(
            'Model catalogue had unexpected shape {} (expected a JSON list); costs and Responses routing unavailable',
            type(payload).__name__,
        )
        return {}
    models: dict[str, ModelInfo] = {}
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        model_id, provider = entry.get('model_id'), entry.get('provider')
        if not isinstance(model_id, str) or not isinstance(provider, str):
            continue
        metadata = _entry_metadata(entry)
        classify_flag = metadata.get('supports_classify')
        if classify_flag is not None and not isinstance(classify_flag, bool):
            logger.warning(
                'Model catalogue entry {}/{} has non-boolean supports_classify={!r}; treating it as unsupported',
                provider,
                model_id,
                classify_flag,
            )
        inp, out, pricing = _card_rates(entry, now=now)
        info = ModelInfo(
            input_cost_per_1k=inp,
            output_cost_per_1k=out,
            provider=provider,
            # `metadata` is provider-shaped and has arrived as a list; `.get` on a
            # non-mapping took the whole catalogue down rather than one model.
            supports_responses=bool(metadata.get('supports_responses_api')),
            reasoning_efforts=_parse_reasoning_efforts(entry),
            supports_classify=classify_flag is True,
            model_type=str(entry.get('model_type') or ''),
            default_reasoning_effort=_parse_default_reasoning_effort(entry),
            pricing=pricing,
        )
        models[f'{provider}/{model_id}'] = info
        existing = models.get(model_id)
        if existing is not None and provider != entry.get('model_developer'):
            continue
        models[model_id] = info
    if isinstance(payload, list) and payload and not models:
        logger.warning(
            'Model catalogue returned {} entries but none parsed (payload shape change?); '
            'catalogue-based endpoint qualification and local pricing are unavailable, '
            'though the built-in classify fallback still applies',
            len(payload),
        )
    return models


def _catalogue_source(client: AsyncOpenAI | None) -> tuple[str, str | None, Any, tuple[str, str]]:
    """The host, API key, OAuth fetch and cache key one catalogue read would use."""
    host = resolve_results_base_url(client) if client is not None else orq_base_url()
    oauth_method = inspect.getattr_static(type(client), 'get_model_catalogue', None) if client is not None else None
    oauth_fetch = (
        getattr(client, 'get_model_catalogue')  # noqa: B009 — capability is confirmed statically above
        if inspect.iscoroutinefunction(oauth_method)
        else None
    )
    # A non-Orq client's key is a provider key and never goes to the Orq host.
    api_key = None if callable(oauth_fetch) else resolve_orq_credential(client)
    credential = (
        'cli-oauth'
        if callable(oauth_fetch)
        else hashlib.sha256(api_key.encode()).hexdigest()[:16]
        if isinstance(api_key, str)
        else ''
    )
    return host, api_key, oauth_fetch, (host, credential)


async def _load_catalogue(client: AsyncOpenAI | None = None, *, strict: bool = False) -> dict[str, ModelInfo]:
    """Fetch the Orq model catalogue once per process, per host and credential.

    The host is taken from ``client`` when it routes through the Orq router, so an
    injected staging/on-prem client is not priced against prod; otherwise
    ``ORQ_BASE_URL``.

    Tolerant callers cache a final failure as an empty table: a run makes dozens of judge calls and
    must not re-pay a failing HTTP round-trip on each one. Cost simply stays
    unknown for the run, which is the honest reading — but note this also
    disables Responses routing for the run, so it is logged at WARNING with that
    consequence spelled out.
    """
    return (await _read_catalogue(client, strict=strict))[0]


def _cached_catalogue(
    cache_key: tuple[str, str], *, oauth: bool, strict: bool
) -> tuple[dict[str, ModelInfo], tuple[dict[str, object], ...] | None] | None:
    """The kept catalogue for *cache_key*: an OAuth read for a minute, an API-key read for the process."""
    if oauth:
        hit = _oauth_catalogues.get(cache_key)
        return (hit[1], hit[2]) if hit is not None and hit[0] > time.monotonic() else None
    cached = _catalogues.get(cache_key)
    if cached is not None and (not strict or cache_key not in _failed_catalogues):
        return cached, _raw_catalogues.get(cache_key)
    return None


async def _read_catalogue(
    client: AsyncOpenAI | None, *, strict: bool
) -> tuple[dict[str, ModelInfo], tuple[dict[str, object], ...] | None]:
    """`_load_catalogue`, plus the raw cards it read (None when it read none).

    The cards come back to the caller even when a `forget_catalogue` during the
    fetch stopped them being cached, so a read racing a switch still succeeds.
    """
    host, api_key, oauth_fetch, cache_key = _catalogue_source(client)
    cacheable = not callable(oauth_fetch)
    if (hit := _cached_catalogue(cache_key, oauth=not cacheable, strict=strict)) is not None:
        return hit
    async with _catalogue_lock():
        if (hit := _cached_catalogue(cache_key, oauth=not cacheable, strict=strict)) is not None:
            return hit
        if not callable(oauth_fetch) and not api_key:
            logger.debug('No ORQ_API_KEY and no client credential; model catalogue unavailable')
            if strict:
                raise MissingLLMCredentialsError(
                    'No Orq API key or CLI OAuth session is available for the model catalogue.'
                )
            _catalogues[cache_key] = {}
            _failed_catalogues.add(cache_key)
            return _catalogues[cache_key], None
        generation = _generation
        try:
            payload = await _fetch_catalogue_payload(host=host, api_key=api_key, oauth_fetch=oauth_fetch)
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            if strict:
                if isinstance(exc, httpx.HTTPError):
                    response = getattr(exc, 'response', None)
                    raise ModelCatalogueError(str(exc), status_code=getattr(response, 'status_code', None)) from exc
                raise
            if not cacheable:
                logger.warning('Orq OAuth model catalogue unavailable ({}): {}', type(exc).__name__, exc)
                return {}, None
            # Narrow on purpose: a bug inside _parse_catalogue must not be cached
            # away as "the network was down", so parsing happens outside the try.
            failures = _fetch_failures[cache_key] = _fetch_failures.get(cache_key, 0) + 1
            give_up = failures >= _MAX_FETCH_FAILURES
            logger.warning(
                'Orq model catalogue unavailable ({}: {}) at {}/v2/models (attempt {} of {}) — '
                'catalogue-based endpoint qualification and local pricing are unavailable {} '
                '(the built-in classify fallback still applies)',
                type(exc).__name__,
                exc,
                host,
                failures,
                _MAX_FETCH_FAILURES,
                'for the rest of this process' if give_up else 'until a later call succeeds',
            )
            if give_up:
                _catalogues[cache_key] = {}
                _failed_catalogues.add(cache_key)
                return _catalogues[cache_key], None
            # Not cached: a transient hiccup must not degrade the whole run.
            return {}, None
        _fetch_failures.pop(cache_key, None)
        parsed = _parse_catalogue(payload)
        malformed = not isinstance(payload, list) or (bool(payload) and not parsed)
        if strict and malformed:
            raise ModelCatalogueError('Orq returned an unreadable model catalogue.')
        if malformed:
            _failed_catalogues.add(cache_key)
        else:
            _failed_catalogues.discard(cache_key)
        cards = _cards(payload)
        if cacheable and _generation == generation:
            _catalogues[cache_key] = parsed
            _raw_catalogues[cache_key] = cards
        elif not malformed and _generation == generation:
            expires = time.monotonic() + _OAUTH_CARDS_TTL_S
            _oauth_catalogues[cache_key] = (expires, parsed, cards)
            _oauth_cards[cache_key] = (expires, cards)
        logger.debug('Loaded catalogue for {} models from {}', len(parsed), host)
        return parsed, cards


def _cards(payload: object) -> tuple[dict[str, object], ...]:
    """The mapping entries of a ``/v2/models`` payload, read-only by convention."""
    return tuple(entry for entry in payload if isinstance(entry, dict)) if isinstance(payload, list) else ()


async def model_cards(client: AsyncOpenAI | None = None) -> tuple[dict[str, object], ...]:
    """The raw ``/v2/models`` cards, for readers that need fields `ModelInfo` drops.

    The Pareto view's garden (`common.model_frontier.load_workspace_garden`)
    reads ``metadata.autorouter.v2`` benchmark scores, per reasoning effort,
    and ``enabled``; neither belongs on `ModelInfo`, whose job is pricing and
    routing one call. Same host, credential and process cache as the parsed
    table, so the two cannot describe different catalogues.

    Always strict: a garden derived from an empty table would show nothing,
    so a missing key raises
    `MissingLLMCredentialsError` and a failed or malformed fetch raises
    `ModelCatalogueError`. OAuth reads are kept for a minute
    (`_OAUTH_CARDS_TTL_S`), not for the process.
    """
    host, _api_key, oauth_fetch, cache_key = _catalogue_source(client)
    if callable(oauth_fetch):
        hit = _oauth_cards.get(cache_key)
        if hit is not None and hit[0] > time.monotonic():
            return hit[1]
        generation = _generation
        try:
            payload = await _fetch_catalogue_payload(host=host, api_key=None, oauth_fetch=oauth_fetch)
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            raise ModelCatalogueError(f'Orq model catalogue fetch failed: {exc}') from exc
        if not isinstance(payload, list) or not payload:
            raise ModelCatalogueError('Orq returned an unreadable or empty model catalogue.')
        cards = _cards(payload)
        if _generation == generation:
            _oauth_cards[cache_key] = (time.monotonic() + _OAUTH_CARDS_TTL_S, cards)
        return cards
    cached = _raw_catalogues.get(cache_key)
    if cached is not None and cache_key not in _failed_catalogues:
        return cached
    _parsed, cards = await _read_catalogue(client, strict=True)
    if cards is None:
        raise ModelCatalogueError('Orq model catalogue was not read.')
    return cards


def derived_from_cards(cards: tuple[dict[str, object], ...], build: Callable[[tuple[dict[str, object], ...]], T]) -> T:
    """`build(cards)`, reused while *cards* is the cached tuple; `forget_catalogue` drops it with the cards."""
    hit = _derived.get(build)
    if hit is not None and hit[0] is cards:
        return cast('T', hit[1])
    value = build(cards)
    _derived[build] = (cards, value)
    return value


ModelKind = Literal['chat', 'classify', 'embedding']


async def models_by_provider(
    client: AsyncOpenAI | None = None, *, kind: ModelKind = 'chat', strict: bool = False
) -> dict[str, list[str]]:
    """Catalogue ids as ``provider/model``, grouped by provider, both levels sorted.

    ``kind='classify'`` lists the models that serve ``/decisions``, ``'embedding'`` the
    embedding models and ``'chat'`` the chat models. Empty when the catalogue is unavailable, so a caller can fall back to
    free text. Set ``strict=True`` to propagate request errors and raise ``ModelCatalogueError`` for malformed
    payloads; strict calls reuse successful cache entries and retry failed ones. OAuth results are kept for a minute
    (`_OAUTH_CARDS_TTL_S`), not for the process, and `forget_catalogue` drops them.
    """
    # `_parse_catalogue` files each entry under its bare and its qualified key with
    # the same ModelInfo object; the qualified key is the longer of the two.
    qualified: dict[int, tuple[ModelInfo, str]] = {}
    catalogue = await _load_catalogue(client, strict=True) if strict else await _load_catalogue(client)
    for key, info in catalogue.items():
        if key.startswith(f'{info.provider}/') and len(key) > len(qualified.get(id(info), (info, ''))[1]):
            qualified[id(info)] = (info, key)
    grouped: dict[str, list[str]] = {}
    for info, key in qualified.values():
        if info.supports_classify if kind == 'classify' else info.model_type == kind:
            grouped.setdefault(info.provider, []).append(key)
    return {provider: sorted(ids) for provider, ids in sorted(grouped.items())}


def _names_router(model_id: str, info: ModelInfo | None) -> bool:
    """Whether ``model_id`` is an Orq router rather than a model.

    Read from the catalogue entry as well as the ``orq/`` prefix, because the
    router reports ids without their provider prefix.
    """
    return model_id.startswith('orq/') or (info is not None and info.provider == 'orq')


async def _lookup(model: str, client: AsyncOpenAI | None = None) -> ModelInfo | None:
    """Catalogue entry for ``model``, trying the id as given then unprefixed.

    Caller `register_model` overrides win over the fetched catalogue.
    """
    bare = _bare_id(model)
    # One probe, not two: `register_model` normalizes to the bare id on write, so
    # the override key space has a single canonical spelling.
    override = _overrides.get(bare)
    if override is not None:
        return override
    catalogue = await _load_catalogue(client)
    return catalogue.get(model) or catalogue.get(bare)


async def qualified_model(model: str, client: AsyncOpenAI | None = None) -> str | None:
    """The ``provider/model`` id to send to the router's Responses endpoint.

    A bare id is qualified from the catalogue and yields ``None`` when the model
    is absent or its entry says it does not serve Responses — the caller must
    then stay on Chat Completions. An already-qualified id (one containing
    ``/``) passes through unchecked, since the caller has named a provider
    explicitly and the catalogue has nothing to add.
    """
    if '/' in model:
        return model
    info = await _lookup(model, client)
    if info is None or not info.supports_responses:
        return None
    return f'{info.provider}/{model}'


def is_known_classify_model(model: str) -> bool:
    """Whether ``model`` is a built-in classify id, without touching the catalogue.

    The synchronous counterpart of `supports_classify`, for callers that decide how
    to seat a judge before any await is available. `register_model` overrides answer
    first — keyed on the bare id, exactly as `_lookup` reads them — and an override
    that says ``supports_classify=False`` is believed even for a model in
    `KNOWN_CLASSIFY_MODELS`, since a caller correcting an entry outranks this
    package's built-in list. `KNOWN_CLASSIFY_MODELS` answers when there is no
    override.

    A model known only to the fetched catalogue reads as ``False`` here and ``True``
    from `supports_classify`. Jury construction treats this function as an early hint
    for validation and warnings; runtime routing still follows the catalogue, so no
    registration is required for that model to work.
    """
    override = _overrides.get(_bare_id(model))
    if override is not None:
        return override.supports_classify
    return model in KNOWN_CLASSIFY_MODELS


async def supports_classify(model: str, client: AsyncOpenAI | None = None) -> bool:
    """Whether ``model`` serves the router's ``/decisions`` endpoint.

    The catalogue is the authority: an entry answers for itself, including saying
    ``False``. `KNOWN_CLASSIFY_MODELS` answers only when there is no entry at all —
    an empty or failed catalogue — and logs once per model when it does, because a
    fallback that decided the endpoint silently is indistinguishable from a
    catalogue that said so.
    """
    info = await _lookup(model, client)
    if info is not None:
        return info.supports_classify
    if model in KNOWN_CLASSIFY_MODELS:
        if model not in _classify_fallback_warned:
            _classify_fallback_warned.add(model)
            logger.warning('Model catalogue has no entry for {}; routing it to classify from the built-in list', model)
        return True
    return False


async def validate_reasoning_effort(effort: str, model: str, client: AsyncOpenAI | None = None) -> None:
    """Fail a run up front when ``model`` cannot serve ``effort``.

    Raises ``ValueError`` only when the catalogue actually lists the accepted
    values for ``model`` and ``effort`` is not among them. Every other case —
    model absent from the catalogue (an ``agent/<key>`` id always is), catalogue
    fetch failed, entry carries no ``reasoningEffort`` parameter — logs and
    returns, leaving the provider as the authority. The point is to fail before
    strategy generation and attack generation are paid for, not to become a
    second source of truth about what a model accepts.
    """
    info = await _lookup(model, client)
    if info is None or info.reasoning_efforts is None:
        logger.warning(
            'Cannot pre-validate reasoning effort {!r}: model {} is {} — the provider will '
            'reject an unsupported value at call time instead.',
            effort,
            model,
            'absent from the Orq catalogue' if info is None else 'listed without a reasoningEffort parameter',
        )
        return
    if effort not in info.reasoning_efforts:
        raise ValueError(
            f'Reasoning effort {effort!r} is not accepted by {model}. '
            f'Accepted values: {", ".join(sorted(info.reasoning_efforts))}.'
        )


class CallCost(NamedTuple):
    """Absolute USD cost of one call, split by side. Unpacks as ``(input, output)``."""

    input: float
    output: float


def cost_of(
    info: ModelInfo,
    input_tokens: int,
    output_tokens: int,
    *,
    cached_tokens: int = 0,
    cache_creation_tokens: int = 0,
    audio_input_tokens: int = 0,
) -> CallCost | None:
    """Price one call as a `CallCost` (``.input``, ``.output``; unpacks as a pair) in absolute USD, or ``None`` without flat rates.

    ``cached_tokens``, ``cache_creation_tokens`` and ``audio_input_tokens`` are subsets
    of ``input_tokens`` (as in `Usage`) and are clamped to what is left, in that order.
    Each bills at its own rate when the card has one: cache reads at the cache-read
    rate, cache writes at the cache-write rate, audio at the audio-input rate. The
    rest of the input, and any subset whose rate is missing, bills at the input rate.
    1h and 5m cache writes are both billed at the card's single
    ``million_tokens_cache_write_cost``, because ``/v2/models`` publishes no 1h write rate
    (checked across all 187 live cards on 2026-11-12); `Usage` keeps the 1h/5m split for
    when a rate appears.

    The extended-context tier (`Pricing.tier`) applies when ``input_tokens`` is strictly greater
    than its threshold (the usual provider rule: a prompt of exactly the threshold is still
    standard). The whole call is repriced: input and output at the tier rates, cache reads at the
    tier cache-read rate. Cache writes and audio always use the standard `Pricing` rates. A card
    whose advertised tier could not be built has no `Pricing.tier` and bills at the standard
    rates at any length.
    """
    if info.input_cost_per_1k is None or info.output_cost_per_1k is None:
        return None
    pricing = info.pricing
    tier = pricing.tier
    input_rate = standard_input_rate = info.input_cost_per_1k
    output_rate = info.output_cost_per_1k
    cache_read_rate = pricing.cache_read
    if tier is not None and input_tokens > tier.threshold:
        input_rate, output_rate, cache_read_rate = tier.input, tier.output, tier.cache_read
    remaining = max(input_tokens, 0)
    cached = min(max(cached_tokens, 0), remaining)
    remaining -= cached
    written = min(max(cache_creation_tokens, 0), remaining)
    remaining -= written
    audio = min(max(audio_input_tokens, 0), remaining)
    remaining -= audio
    cache_write_rate = standard_input_rate if pricing.cache_write is None else pricing.cache_write
    audio_rate = standard_input_rate if pricing.audio_input is None else pricing.audio_input
    input_cost = (
        remaining * input_rate
        + cached * (input_rate if cache_read_rate is None else cache_read_rate)
        + written * cache_write_rate
        + audio * audio_rate
    ) / 1000
    return CallCost(input_cost, max(output_tokens, 0) / 1000 * output_rate)


async def price_usage(
    usage: Usage | None,
    model: str,
    client: AsyncOpenAI | None = None,
    *,
    served_model: str | None = None,
) -> Usage | None:
    """Fill in cost on a **single call's** ``usage`` when the provider reported none.

    Returns ``usage`` unchanged when it is ``None``, already priced, spans more
    than one call, the model is absent from the catalogue, or it is a router
    whose served model cannot be priced. The multi-call guard matters: pricing
    an aggregate at one model's rate would also set ``priced_calls == calls``,
    asserting full pricing for calls this function never saw and defeating
    `Usage.cost_is_partial`.

    The call is priced at ``served_model``, the id the response came back
    under, and falls back to the requested id when that is not listed. A
    router's own catalogue rate is never used, because it is one headline rate
    for every model the router can pick, measured 4.55x over on a live router.
    So a served id that names a router is skipped even when it is listed, and a
    requested router stays unpriced with a warning unless `register_model` set
    its rate. See `_names_router` for how a router is recognised. Ids compare
    without the provider prefix, since ``gpt-5.6-luna`` answering
    ``openai/gpt-5.6-luna`` is the same model.
    """
    if usage is None or usage.total_cost is not None or usage.calls > 1:
        return usage
    served = served_model if served_model and served_model.split('/', 1)[-1] != model.split('/', 1)[-1] else None
    served_info = await _lookup(served, client) if served is not None else None
    served_is_router = served is not None and _names_router(served, served_info)
    if served_info is not None and not served_is_router and served_info.input_cost_per_1k is not None:
        logger.debug('Pricing the call at {}, which served the request for {}', served, model)
        info = served_info
    else:
        info = await _lookup(model, client)
        if _names_router(model, info) and model.split('/', 1)[-1] not in _overrides:
            if served is not None and not served_is_router:
                reason = f'was served by {served}, which the Orq catalogue does not price'
            elif served_model:
                reason = f'answered under router id {served_model}, not the model that served it'
            else:
                reason = 'did not report which model served it'
            logger.warning(
                'Router {} {}; call stays unpriced rather than billed at the router headline rate', model, reason
            )
            return usage
        if info is None:
            logger.debug(
                'Model {} is not in the Orq catalogue{}; call stays unpriced',
                model,
                '' if served is None else f', nor is {served}, which served it',
            )
            return usage
        if served is not None:
            logger.debug('Pricing the call at the requested {}; {} served it but has no model price', model, served)
    costs = cost_of(
        info,
        usage.input_tokens,
        usage.output_tokens,
        cached_tokens=usage.cached_tokens,
        cache_creation_tokens=usage.cache_creation_tokens,
        audio_input_tokens=usage.audio_input_tokens,
    )
    if costs is None:
        logger.debug('Model {} is listed without a USD price; call stays unpriced', model)
        return usage
    input_cost, output_cost = costs
    return usage.model_copy(
        update={
            'input_cost': input_cost,
            'output_cost': output_cost,
            'total_cost': input_cost + output_cost,
            'priced_calls': usage.calls,
        }
    )


__all__ = [
    'KNOWN_CLASSIFY_MODELS',
    'CallCost',
    'ContextTier',
    'ModelInfo',
    'Pricing',
    'clear_model_overrides',
    'cost_of',
    'get_model_info',
    'is_known_classify_model',
    'model_cards',
    'models_by_provider',
    'price_usage',
    'qualified_model',
    'register_model',
    'reset_catalogue_cache',
    'supports_classify',
    'validate_reasoning_effort',
]
