"""Intelligence/price frontier over the model garden (RES-1347, RES-1346).

Presets rot because models move, and until now the only computable axis was
price, so "is this successor better?" was a judgement call. Every autorouter
eligible model card carries Artificial Analysis intelligence scores in
`metadata.autorouter.v2`, per reasoning effort where the model has one, beside
its own input and output rates. That is the pair RES-1285 used to show 19 of 24
models on a live workspace are dominated and structurally unselectable, and it
is enough to decide seating arithmetically rather than by taste.

Both axes are read where a judge actually runs. Judges are called with no
reasoning effort, so the provider applies the catalogue default
(`/v2/models` `parameters[reasoningEffort].config.default`), and each card is
ranked on its score at that rung. Price is the cache-aware `agentic` blend
(`AGENTIC_MIX`) for seating and the Pareto view alike; `PriceMix` sets another.

Dominance is the whole rule: B dominates A when B is at least as intelligent and
no more expensive, and strictly better on one of them. A dominated seat is dead
weight the user cannot see. A successor that dominates the incumbent is a
straight upgrade; one that does not is a trade the preset's `use_when` has to
justify in words.

This is shared by all four preset sets in RES-1347, since router pools, juries,
classifiers and evaluator groups all pick models out of the same garden.

Nothing here is committed: the garden is derived from the live `/v2/models`
cards on every process (`load_garden`), read through `common.model_catalogue`
so the pricing table and the garden can never describe different catalogues.
The registers below (MANUAL_MODEL_CARDS, AA_FILLS, SUPERSEDED, UNROUTABLE,
NEVER_SEAT) are reviewed judgements about that live data, each with its source.
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, get_args

import httpx
from loguru import logger
from pydantic import BaseModel, Field, model_validator

from evaluatorq.common.llm_client import orq_base_url
from evaluatorq.common.model_catalogue import (
    _card_rates,
    _entry_metadata,
    _finite_nonneg,
    _parse_default_reasoning_effort,
    _parse_reasoning_efforts,
    _reasoning_effort_config,
    derived_from_cards,
    model_cards,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from openai import AsyncOpenAI


CacheSource = Literal['host', 'artificial_analysis', 'input']
"""Where a cache rate on the price axis came from: this host's card, the
Artificial Analysis price on the same card, or the input rate (no cache price
anywhere on the card)."""


class ScoredModel(BaseModel):
    """A garden model with the two axes seating decisions are made on."""

    # A misspelled field in a hand-written MANUAL_MODEL_CARDS entry must fail, not fall back to a default. Frozen
    # because `load_garden` hands every caller the cached models.
    model_config = {'extra': 'forbid', 'frozen': True}

    router_id: str
    intelligence_index: float = Field(
        description=(
            'The headline Artificial Analysis index on the card, with no reasoning level. '
            'Ranked on when the card exposes no reasoning effort, or has no score at its '
            'default effort; otherwise `default_index` reads the ladder.'
        )
    )
    input_price: float = Field(description='USD per 1M input tokens.')
    output_price: float = Field(description='USD per 1M output tokens.')
    cache_read_price: float | None = Field(
        default=None, description="USD per 1M cache-read tokens on this host's card. None when the card lists none."
    )
    cache_write_price: float | None = Field(
        default=None,
        description="USD per 1M cache-write tokens on this host's card. None when the card lists none. On Gemini "
        'cards this field holds the hourly cache storage price, not a per-token write premium.',
    )
    aa_cache_read_price: float | None = Field(
        default=None,
        description="Artificial Analysis' cache-hit price on the same card (the developer's own or the median "
        "across hosts, not this host's), USD per 1M. The cache-read fallback when the host lists none.",
    )
    region: str | None = None
    provider: str | None = None
    # The rung the headline was measured at, resolved through the benchmark
    # slug where possible. Only used to catch a card contradicting itself.
    headline_effort: str | None = None
    effort_indices: dict[str, float] = {}
    effort_parameter: bool = Field(
        default=False, description='Whether the card exposes a reasoningEffort parameter at all.'
    )
    default_effort: str | None = Field(
        default=None,
        description='The catalogue default effort. None on a card with an effort parameter '
        'means the default is unknown (missing, or not among the parameter options).',
    )
    # False means the workspace has the model switched off: listed, scored,
    # not servable.
    enabled: bool | None = None
    # The card's own `id` (a UUID): the key `/v2/workspace-models` enables and disables a model by.
    catalogue_id: str | None = None
    display_name: str | None = None
    developer: str | None = Field(
        default=None, description="The card's `model_developer`, e.g. `openai` for a GPT model served by Azure."
    )
    aa_slug: str | None = Field(
        default=None, description='The Artificial Analysis entry the headline index comes from.'
    )
    is_estimated: bool = Field(
        default=False,
        description='The headline index is estimated (`aa_index_is_estimated`), not measured on the current index version.',
    )
    category_indices: dict[str, float] = Field(
        default_factory=dict,
        description='Artificial Analysis domain indices (e.g. `legal`, `economics`) at the headline effort, keyed without the '
        '`artificial_analysis_` prefix and `_index` suffix. Only finite values are kept.',
    )
    output_tokens_per_second: float | None = Field(default=None, description='Artificial Analysis median output speed.')
    time_to_first_token_seconds: float | None = Field(
        default=None, description='Artificial Analysis median time to the first token.'
    )

    @property
    def price(self) -> float:
        """USD per 1M tokens under the `agentic` blend (`AGENTIC_MIX`), lower is better."""
        return AGENTIC_MIX.price(self)

    @property
    def free(self) -> bool:
        """A zero rate on either side. Free cards are never ranked, seated or pooled."""
        return self.input_price <= 0 or self.output_price <= 0

    @property
    def default_index(self) -> float:
        """The index a model is ranked on: its score at the catalogue default effort, else its headline.

        The default rung is where the judge runs, so its ladder score wins when the
        card has one. A card that never benchmarked its default (deepseek-v4-pro
        runs at high while Artificial Analysis measures max and none) ranks on its
        headline index instead, which carries no reasoning level;
        `ranked_on_headline` says when that happened.
        """
        if self.effort_parameter and self.default_effort is not None and self.default_effort in self.effort_indices:
            return self.effort_indices[self.default_effort]
        return self.intelligence_index

    @property
    def ranked_on_headline(self) -> bool:
        """Whether a card with an effort parameter is ranked on its headline for want of a default-rung score."""
        if not self.effort_parameter:
            return False
        if self.default_effort is None:
            return True
        return self.default_effort not in self.effort_indices and self.headline_effort != self.default_effort

    @property
    def pareto_score(self) -> float | None:
        """Ranked intelligence index per blended USD per 1M tokens, higher is better. None for a free card."""
        if self.free:
            return None
        return self.default_index / self.price

    @property
    def is_contributor(self) -> bool:
        """A contributor listing: discounted because the vendor may train on your prompts and responses."""
        return self.router_id.endswith(CONTRIBUTOR_SUFFIX)

    def dominates(self, other: ScoredModel) -> bool:
        """At least as good on both axes, strictly better on one: intelligence at the default effort against price."""
        # The default axes are valid by construction, so this skips the `check_axes` call `dominates()` makes per pair.
        mine, theirs = placement(self), placement(other)
        return not isinstance(mine, str) and not isinstance(theirs, str) and point_dominates(mine, theirs, x='price')

    def cache_read_rate(self) -> tuple[float, CacheSource]:
        """USD per 1M cache-read tokens for the price axis, and where it came from.

        The host's own rate when its card lists one. Otherwise the Artificial
        Analysis cache-hit price on the same card, capped at this host's input
        rate (a cache hit never costs more than sending the tokens fresh).
        Otherwise the input rate, the same rule `cost_of` bills a real call by.
        """
        if self.cache_read_price is not None:
            return self.cache_read_price, 'host'
        if self.aa_cache_read_price is not None:
            return min(self.aa_cache_read_price, self.input_price), 'artificial_analysis'
        return self.input_price, 'input'

    def cache_write_rate(self) -> tuple[float, CacheSource]:
        """USD per 1M cache-write tokens for the price axis: the host's rate, else the input rate (as `cost_of` bills)."""
        if self.cache_write_price is not None:
            return self.cache_write_price, 'host'
        return self.input_price, 'input'


class PriceMix(BaseModel):
    """How the price axis blends a card's rates: token shares as READ:WRITE:FRESH:OUTPUT.

    `read` is cache-read input, `write` is cache-write input, `fresh` is input
    that neither reads nor writes a cache, `output` is output. Only the ratio
    matters: `7:0:2:1` and `70:0:20:10` price the same.
    """

    model_config = {'frozen': True, 'extra': 'forbid'}

    read: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    write: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    fresh: float = Field(ge=0, allow_inf_nan=False)
    output: float = Field(ge=0, allow_inf_nan=False)
    name: str | None = Field(
        default=None, description="The named blend ('agentic', 'list'), None for an explicit ratio."
    )
    tag: str | None = Field(default=None, description="How labels name a named blend, e.g. '7:2:1 cached'.")

    @model_validator(mode='after')
    def _has_a_share(self) -> PriceMix:
        if self.total <= 0:
            raise ValueError('a price mix needs at least one non-zero share')
        return self

    @property
    def total(self) -> float:
        """The sum of the four shares."""
        return self.read + self.write + self.fresh + self.output

    @property
    def ratio(self) -> str:
        """The mix as READ:WRITE:FRESH:OUTPUT, e.g. `7:0:2:1`."""
        return ':'.join(f'{v:g}' for v in (self.read, self.write, self.fresh, self.output))

    @property
    def title(self) -> str:
        """What a long axis label calls this blend: the tag of a named one, else the ratio with its field names."""
        return self.tag or f'{self.ratio} read:write:fresh:output'

    @property
    def short_title(self) -> str:
        """What a short axis label calls this blend: the tag of a named one, else the ratio."""
        return self.tag or self.ratio

    def same_shares(self, other: PriceMix) -> bool:
        """Whether both mixes put the same fraction of tokens in each bucket."""
        mine = (self.read, self.write, self.fresh, self.output)
        theirs = (other.read, other.write, other.fresh, other.output)
        return all(
            math.isclose(a / self.total, b / other.total, abs_tol=1e-12) for a, b in zip(mine, theirs, strict=True)
        )

    def price(self, model: ScoredModel) -> float:
        """`model`'s USD per 1M tokens under this blend.

        A bucket with no share is skipped, so a mix without cache shares never reads a cache rate.
        """
        terms: list[float] = []
        if self.read:
            terms.append(self.read * model.cache_read_rate()[0])
        if self.write:
            terms.append(self.write * model.cache_write_rate()[0])
        if self.fresh:
            terms.append(self.fresh * model.input_price)
        if self.output:
            terms.append(self.output * model.output_price)
        return sum(terms) / self.total


# The two named blends. `agentic` is Artificial Analysis' published blend: "we
# calculate a blended price assuming a 7:2:1 ratio of cache hit, input, and
# output tokens" (artificialanalysis.ai/methodology, read 2026-11-20). `list`
# is the 3:1 input/output blend the Orq smart router ranks on.
PRICE_MIXES: dict[str, PriceMix] = {
    'agentic': PriceMix(read=7, write=0, fresh=2, output=1, name='agentic', tag='7:2:1 cached'),
    'list': PriceMix(read=0, write=0, fresh=3, output=1, name='list', tag='3:1 list'),
}
AGENTIC_MIX = PRICE_MIXES['agentic']


def parse_mix(mix: str | PriceMix) -> PriceMix:
    """A `PriceMix` from a name (`agentic`, `list`) or a `READ:WRITE:FRESH:OUTPUT` ratio such as `7:1:1:1`.

    A ratio with the same shares as a named blend returns that blend, so
    `7:0:2:1` is labelled as the `agentic` one.

    Raises:
        ValueError: Not a known name, not four numbers, a negative or
            non-finite share, or every share zero.
        TypeError: `mix` is neither a string nor a `PriceMix`.
    """
    if isinstance(mix, PriceMix):
        return mix
    if not isinstance(mix, str):
        raise TypeError(f'a price mix is a name, a ratio or a PriceMix, not {type(mix).__name__}')
    text = mix.strip().lower()
    if text in PRICE_MIXES:
        return PRICE_MIXES[text]
    usage = f'choose {", ".join(PRICE_MIXES)}, or a READ:WRITE:FRESH:OUTPUT ratio such as 7:0:2:1'
    parts = text.split(':')
    if len(parts) != 4:
        raise ValueError(f'unknown price mix {mix!r}; {usage}')
    try:
        shares = [float(part) for part in parts]
    except ValueError:
        raise ValueError(f'price mix {mix!r} has a share that is not a number; {usage}') from None
    if any(not math.isfinite(v) or v < 0 for v in shares):
        raise ValueError(f'price mix {mix!r} has a negative or non-finite share; {usage}')
    if sum(shares) <= 0:
        raise ValueError(f'price mix {mix!r} has no non-zero share; {usage}')
    read, write, fresh, output = shares
    custom = PriceMix(read=read, write=write, fresh=fresh, output=output)
    return next((named for named in PRICE_MIXES.values() if named.same_shares(custom)), custom)


Index = Literal[
    'intelligence',
    'economics',
    'engineering',
    'finance_and_accounting',
    'healthcare_and_medical',
    'legal',
    'strategy_and_ops',
]
"""The score on the y axis: the AA intelligence index, or one AA domain index."""

XAxis = Literal['price', 'output_speed', 'time_to_first_token']
"""The second axis: blended price under a `PriceMix` (lower is better), median
output tokens per second (higher is better), or median time to first token
(lower is better)."""

INDICES: tuple[str, ...] = get_args(Index)
X_AXES: tuple[str, ...] = get_args(XAxis)


@dataclass(frozen=True, kw_only=True)
class AxisSpec:
    """How one Pareto axis is named, compared and printed. Every surface reads its labels from here."""

    key: str
    label: str
    short_label: str
    lower_is_better: bool = False
    digits: int = 1

    def format(self, value: float | None) -> str:
        """`value` at this axis's precision, or an em dash when there is none."""
        return '—' if value is None else f'{value:.{self.digits}f}'

    def best_first(self, value: float) -> float:
        """A sort key that puts the best value first."""
        return value if self.lower_is_better else -value

    def at_least_as_good(self, a: float, b: float) -> bool:
        """Whether `a` is no worse than `b` on this axis."""
        return a <= b if self.lower_is_better else a >= b

    def strictly_better(self, a: float, b: float) -> bool:
        """Whether `a` beats `b` on this axis."""
        return a < b if self.lower_is_better else a > b


INDEX_AXES: dict[str, AxisSpec] = {
    spec.key: spec
    for spec in (
        AxisSpec(key='intelligence', label='Intelligence', short_label='Intelligence'),
        AxisSpec(key='economics', label='Economics', short_label='Economics'),
        AxisSpec(key='engineering', label='Engineering', short_label='Engineering'),
        AxisSpec(key='finance_and_accounting', label='Finance and accounting', short_label='Finance and accounting'),
        AxisSpec(key='healthcare_and_medical', label='Healthcare and medical', short_label='Healthcare and medical'),
        AxisSpec(key='legal', label='Legal', short_label='Legal'),
        AxisSpec(key='strategy_and_ops', label='Strategy and ops', short_label='Strategy and ops'),
    )
}
X_AXIS_SPECS: dict[str, AxisSpec] = {
    spec.key: spec
    for spec in (
        # Labels name no blend: `x_axis_spec` adds the mix, so no surface can show a price without one.
        AxisSpec(
            key='price', label='Price, USD per 1M tokens', short_label='Price $/1M', lower_is_better=True, digits=3
        ),
        AxisSpec(key='output_speed', label='Output speed, tokens per second', short_label='Output tok/s', digits=1),
        AxisSpec(
            key='time_to_first_token',
            label='Time to first token, seconds',
            short_label='TTFT s',
            lower_is_better=True,
            digits=2,
        ),
    )
}


def x_axis_spec(x: str, mix: PriceMix | None = None) -> AxisSpec:
    """The `X_AXIS_SPECS` row for `x`, with the price blend named in both labels when `x` is price."""
    spec = X_AXIS_SPECS[x]
    if x != 'price' or mix is None:
        return spec
    return dataclasses.replace(
        spec, label=f'{spec.label} ({mix.title})', short_label=f'{spec.short_label} ({mix.short_title})'
    )


# Reasoning efforts from least to most, for display order only: the catalogue sends no ranking of its own. An
# effort it adds later still shows, sorted after these.
_EFFORT_ORDER = ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'reasoning')


class AxesError(ValueError):
    """An axis combination a Pareto analysis cannot be run on; `axis` names the argument at fault."""

    def __init__(self, message: str, *, axis: Literal['index', 'x', 'effort']) -> None:
        super().__init__(message)
        self.axis = axis


def check_axes(*, index: str, effort: str | None, x: str) -> None:
    """Refuse an unknown index or x axis, and an effort on a domain index.

    Raises:
        AxesError: The combination is not one a Pareto analysis can be run on.
    """
    if index not in INDEX_AXES:
        raise AxesError(f'unknown index {index!r}; choose one of {", ".join(INDICES)}', axis='index')
    if x not in X_AXIS_SPECS:
        raise AxesError(f'unknown x axis {x!r}; choose one of {", ".join(X_AXES)}', axis='x')
    if effort is not None and index != 'intelligence':
        raise AxesError(
            'domain indices exist only at the one effort Artificial Analysis benchmarked: pass effort=None',
            axis='effort',
        )


def score_of(model: ScoredModel, *, index: Index = 'intelligence', effort: str | None = None) -> float | None:
    """A model's score on `index`, or None when the catalogue has none.

    With `effort=None` the intelligence index is read at the catalogue's default
    reasoning effort (the effort a call without one runs at), falling back to the
    headline index. A named effort reads that rung only.

    Raises:
        AxesError: `index` is unknown, or `effort` is set on a domain index.
    """
    check_axes(index=index, effort=effort, x='price')
    if index != 'intelligence':
        return model.category_indices.get(index)
    if effort is None:
        return model.default_index
    if effort in model.effort_indices:
        return model.effort_indices[effort]
    # A card without an effort ladder was measured at one effort only; its
    # headline counts for the rung it was measured at.
    if not model.effort_indices and model.headline_effort == effort:
        return model.intelligence_index
    return None


def x_of(model: ScoredModel, x: XAxis = 'price', *, mix: str | PriceMix = AGENTIC_MIX) -> float | None:
    """A model's value on the x axis, or None when it has none (a free model has no place on price).

    Price is blended under `mix`, the `agentic` blend by default.

    Raises:
        AxesError: `x` is not a known x axis.
    """
    check_axes(index='intelligence', effort=None, x=x)
    if x == 'price':
        return None if model.free else parse_mix(mix).price(model)
    value = model.output_tokens_per_second if x == 'output_speed' else model.time_to_first_token_seconds
    return value if value is not None and value > 0 else None


def placement(
    model: ScoredModel,
    *,
    index: Index = 'intelligence',
    effort: str | None = None,
    x: XAxis = 'price',
    exclude_estimated: bool = False,
    mix: str | PriceMix = AGENTIC_MIX,
) -> tuple[float, float] | str:
    """The model's `(score, x)` point, or the reason it has no place on these axes.

    Expects axes `check_axes` accepted. `mix` is the price blend (see `x_of`).
    """
    if exclude_estimated and model.is_estimated:
        return 'estimated score'
    score = score_of(model, index=index, effort=effort)
    if score is None:
        return f'no {index} score at effort {effort}' if effort else f'no {index} score'
    xv = x_of(model, x, mix=mix)
    if xv is None:
        return 'free (no list price)' if x == 'price' else f'no {x.replace("_", " ")} data'
    return score, xv


def point_dominates(a: tuple[float, float], b: tuple[float, float], *, x: XAxis) -> bool:
    """Whether point `a` is at least as good as `b` on score and `x`, and strictly better on one."""
    (sa, xa), (sb, xb) = a, b
    spec = X_AXIS_SPECS[x]
    return sa >= sb and spec.at_least_as_good(xa, xb) and (sa > sb or spec.strictly_better(xa, xb))


def dominates(
    a: ScoredModel,
    b: ScoredModel,
    *,
    index: Index = 'intelligence',
    effort: str | None = None,
    x: XAxis = 'price',
    mix: str | PriceMix = AGENTIC_MIX,
) -> bool:
    """Whether `a` is at least as good as `b` on both axes and strictly better on one.

    False when either model has no value on an axis. The defaults are the
    seating axes: intelligence at the default effort against the `agentic` price.
    """
    check_axes(index=index, effort=effort, x=x)
    pa = placement(a, index=index, effort=effort, x=x, mix=mix)
    pb = placement(b, index=index, effort=effort, x=x, mix=mix)
    return not isinstance(pa, str) and not isinstance(pb, str) and point_dominates(pa, pb, x=x)


def available_indices(models: Iterable[ScoredModel]) -> list[str]:
    """The indices at least one of `models` has a score on, in `INDICES` order. Intelligence is always there."""
    scored = {name for m in models for name in m.category_indices}
    return [i for i in INDICES if i == 'intelligence' or i in scored]


def available_efforts(models: Iterable[ScoredModel]) -> list[str]:
    """The reasoning efforts at least one of `models` has an intelligence score at, least effort first."""
    seen: set[str] = set()
    for m in models:
        seen.update(m.effort_indices)
        if not m.effort_indices and m.headline_effort is not None:
            seen.add(m.headline_effort)
    rank = {e: i for i, e in enumerate(_EFFORT_ORDER)}
    return sorted(seen, key=lambda e: (rank.get(e, len(_EFFORT_ORDER)), e))


# Below this index nothing is recommended anywhere: the tier is noise, and a
# cheap seat filled from it makes a pool look complete while lowering what the
# user gets. Set at 15.0 on the 2026-08-25 garden, where it sat under every
# accepted seat (Claude Haiku 4.5 at 23.7) and above the band it excluded
# (Llama-3.3-70B 9.4, the 4o generation 6.9 to 11.2, gpt-oss-20b 14.9).
# Lowered to 10.0 on 2026-11-23 when the garden's scores were rescaled
# downwards (Gemini 3.8 Flash 39.8 to 30.1, Mistral Large 4 38.4 to 26.1), so
# accepted seats such as azure/eu.gpt-5.6-luna (13.0) stay above it. User
# decision 2026-11-23.
MIN_SEAT_INDEX = 10.0

# A contributor listing (Meta's Muse Spark Contributor) is the same model as its
# standard listing at a fraction of the price, paid for by letting the vendor
# train on your prompts and responses. That price would win every comparison, so
# `evaluatorq.models.pareto` never places one, and `unseatable_reason` never seats one.
CONTRIBUTOR_SUFFIX = '-contributor'
CONTRIBUTOR_REASON = (
    'contributor listing: the discount is paid for by letting the vendor train on your prompts and responses, '
    'so its price is not comparable'
)

# The index is a benchmark aggregate, and a floor cannot catch a model whose
# benchmarks say more than its behaviour: gpt-oss-120b scores 23.8, a hair
# above Haiku 4.5's 23.7, and does not perform beside it. Families here are
# never seated at any score or price, with the verdict on record. Review
# verdict from PR #330 (2026-08-24).
NEVER_SEAT: dict[str, str] = {
    'gpt-oss': (
        'Benchmark-inflated relative to observed quality: scores beside Claude '
        'Haiku 4.5 on the index and does not deliver beside it. Not to be '
        'recommended at any price tier.'
    ),
    'particle/': (
        'Particle (particle.ai) hosts DeepSeek V4.1 Flash 1017 beside its own '
        'Particle-1 LoRA fine-tune of it, and does not say whether the hosted '
        'weights are stock or quantized. The workspace route bills $0.15/$1.30 '
        'per 1M, which matches none of the rates Particle publishes ($0.25/$1.00 '
        'peak, $0.125/$0.50 off-peak). DeepSeek serves the same model itself. '
        'User decision 2026-11-23; revisit if Particle documents its weights. '
        '(checked 2026-11-23: https://docs.particle.ai/models.md, '
        'https://docs.particle.ai/usage-billing.md)'
    ),
}


# Listing is not callability. `GET /v2/models` advertises these router IDs and
# `client.models.list()` returns them, so every listing-based freshness test passes,
# but an actual completion call 404s: the host serves a catalog that does not
# include the model the router ID names. Only a live probe can find this, which
# is why entries carry the date and the error they were found by.
UNROUTABLE: dict[str, str] = {
    'minimax/MiniMax-M2.7': (
        "Listed and priced, but a completion call returns 404 'The model "
        '"MiniMax-M2.7" is no longer available\' (probed 2026-10-26, '
        'archive/probe-cheap-aggregate-20261026T100004Z). Drop this entry when '
        'it answers again.'
    ),
    'wafer/MiniMax-M3': (
        'Listed by the models API and seated in two pools, but a completion call '
        "returns 404 'Model MiniMax-M3 is not available on this endpoint'. The "
        'wafer host serves DeepSeek-V4-Flash, GLM-5.2, Kimi-K2.6, Kimi-K3 and '
        'Qwen3.5-397B-A17B only (probed 2026-08-25). The same weights are '
        'callable as nvidia/minimaxai/minimax-m3, which prices at zero and so is '
        'excluded as free. minimax/MiniMax-M3 answers but is unlisted, unpriced and '
        'unscored, so it cannot be seated either. Verdict shape on that route over '
        'eight repeats (probe-candidates-20261026T101750Z): 8 of 8 bare parseable '
        'JSON, 40 to 48 completion tokens, but scores spread 1, 2 and 3 on one '
        'identical prompt. Drop this entry when either is fixed.'
    ),
}


# Old models with a newer version in the live catalogue, keyed by exact router
# ID. `unseatable_reason` refuses these. Name-derived successors are applied by
# `rank_cheapest_top` and `router_pools.build_pools`. This register carries only what
# `derived_successor` cannot find from the names (same stem and tier, higher
# version), such as a successor that changed tier word (glm-5.2 -> glm-5.3-flash)
# or an old model the derivation skips because its successor is not rankable. Models that
# `derived_successor` already finds (gpt-5.6-luna, haiku-4.5, gemini-3.5-flash-lite) are not
# repeated here.
# Every entry names its successor, the reason and where it was checked.
SUPERSEDED: dict[str, str] = {
    'moonshotai/kimi-k2.6': (
        'superseded by kimi-k3 (baseten/kimi-k3, nebius/moonshotai/Kimi-K3, 43.6 max); '
        'checked on the live catalogue 2026-10-26. K3 blends $6.00 on the 3:1 list blend, so it is not a '
        'cheap-tier successor, but the old model is not a seat either.'
    ),
    'zai/glm-5.2': (
        'superseded by zai/glm-5.3-flash (41.8 at max, $0.119 blended on the card, '
        '$0.2375 at actual Zai billing); live catalogue 2026-10-26.'
    ),
    'alibaba/qwen3.5-35b-a3b': (
        'superseded by qwen3.6-35b-a3b (greenpt/qwen3.6-35b-a3b rest, scaleway/qwen3.6-35b-a3b '
        'europe); live catalogue 2026-10-26.'
    ),
    'tensorix/deepseek/deepseek-chat-v3.1': (
        'superseded by the deepseek-v4 generation (baseten/deepseek-v4.1-flash, '
        'deepseek/deepseek-v4-pro); live catalogue 2026-10-26.'
    ),
    # Rankable once a headline measured at the default rung counts (2026-10-26).
    'anthropic/claude-opus-4-6': 'superseded by claude-opus-5 and claude-opus-5-5 on the same route.',
    'anthropic/claude-sonnet-4-6': 'superseded by claude-sonnet-5 on the same route.',
    # Recorded by hand when gpt-5.4-mini had no score at its default (none) and could not be derived.
    'openai/gpt-5-mini': 'superseded by openai/gpt-5.4-mini (listed, unscored at its default none); 2026-10-27.',
    'azure/gpt-5-mini': 'superseded by openai/gpt-5.4-mini (listed, unscored at its default none); 2026-10-27.',
}


# Host, region and serving-variant noise that makes one model look like several.
# `openai/gpt-5.6-terra`, `azure/global.gpt-5.6-terra` and `openai/eu.gpt-5.6-terra`
# are one model; a successor check that counts them separately reports work that
# does not exist.
_REGION_PREFIXES: tuple[str, ...] = ('eu.', 'us.', 'apac.', 'global.', 'au.', 'jp.')
# Bedrock in-region routes spell the AWS region out: `aws/us-east-1.openai.gpt-5.4`.
_AWS_REGION_PREFIX = re.compile(r'^[a-z]{2}(?:-[a-z]+)+-\d+\.')
# Vendor tokens `model_identity` strips when one leads a dotted model name, which
# is how Bedrock spells an id. A vendor whose name can open a legitimate model
# name (the way 'gpt-5.6-terra' opens with a version, not a vendor) would make
# `model_identity` truncate it, so this list is not the family list.
_VENDOR_TOKENS: frozenset[str] = frozenset({
    'openai',
    'anthropic',
    'google',
    'zhipu',
    'moonshot',
    'minimax',
    'deepseek',
    'alibaba',
    'meta',
    'mistral',
    'xai',
})


def model_identity(router_id: str) -> str:
    """The model behind a router ID, with host, region, vendor and version stripped.

    Two IDs sharing an identity are the same weights served twice, so seating one
    means the other needs no separate review. Bedrock is the awkward case:
    `aws/eu.anthropic.claude-haiku-4-5-20251001-v1:0` and
    `anthropic/claude-haiku-4-5-20251001` are one model, and eu-region seats the
    first while balanced-trio used to seat the second.
    In-region Bedrock routes (`aws/us-east-1.openai.gpt-5.4`) and host region
    tags (`@eu`) are stripped the same way.
    """
    name = _AWS_REGION_PREFIX.sub('', router_id.split('/')[-1].lower())
    for prefix in _REGION_PREFIXES:
        name = name.removeprefix(prefix)
    head, _, tail = name.partition('.')
    if tail and head in _VENDOR_TOKENS:
        name = tail
    # Bedrock version tags and host region tags (`munito/.../glm-5.3-flash@eu`).
    return re.sub(r'(-v\d+:\d+|@[a-z-]+)$', '', name)


def vendor_key(name: str | None) -> str:
    """One spelling per vendor, so `google-ai`, `Google` and `google` compare equal. Empty for no name."""
    return (name or '').lower().removesuffix('-ai').replace('-', '')


def model_vendor(model: ScoredModel) -> str:
    """The vendor a model is listed under: its developer, else its host."""
    return vendor_key(model.developer or model.provider)


def matches_vendor(model: ScoredModel, vendors: Iterable[str]) -> bool:
    """Whether the model's host or developer is one of `vendors`."""
    wanted = {vendor_key(v) for v in vendors} - {''}
    return bool(wanted & {vendor_key(model.provider), vendor_key(model.developer)})


def _hosted_by_developer(model: ScoredModel) -> bool:
    return bool(model.provider and model.developer) and vendor_key(model.provider) == vendor_key(model.developer)


def one_per_model(models: Iterable[ScoredModel]) -> list[ScoredModel]:
    """Keep one card per underlying model: the developer's own listing, else the cheapest host on the agentic price.

    Cards are grouped by the Artificial Analysis entry they are scored from,
    falling back to `model_identity` for a card without one, so the same weights
    on OpenAI, Azure and an EU region become one point.
    """
    groups: dict[str, list[ScoredModel]] = {}
    for model in models:
        groups.setdefault(model.aa_slug or model_identity(model.router_id), []).append(model)

    def preference(m: ScoredModel) -> tuple[bool, bool, float, str]:
        price = m.price if not m.free else math.inf
        return (not _hosted_by_developer(m), m.region is not None, price, m.router_id)

    return sorted((min(group, key=preference) for group in groups.values()), key=lambda m: m.router_id)


def _lineage(router_id: str) -> tuple[str, tuple[int, ...], str] | None:
    """(stem, version, tier) from a router ID: `gpt-5.6-luna` is ('gpt-', (5, 6), '-luna').

    Read off `model_identity`, so hosts, regions (including in-region Bedrock
    routes), dotted vendors and Bedrock suffixes are stripped, then build dates; dashed
    Claude versions (`haiku-5-5`) read as dotted. None where no version parses.
    """
    name = model_identity(router_id)
    name = re.sub(r'-?\d{8}$', '', name)
    name = re.sub(r'-\d{4}$', '', name)
    if name.startswith('claude'):
        name = re.sub(r'(?<=\d)-(?=\d)', '.', name)
    match = re.match(r'^([a-z][a-z0-9]*(?:-[a-z]+)*?)-?(\d+(?:\.\d+)*)((?:-[a-z0-9.]+)*)$', name)
    if not match:
        return None
    return match[1], tuple(int(part) for part in match[2].split('.')), match[3]


def derived_successor(router_id: str, garden: Mapping[str, ScoredModel]) -> str | None:
    """A seatable router ID in the garden with the same stem and tier and a higher version, if any.

    The successor must itself be comparable (priced, not free) and
    seatable (not disabled, NEVER_SEAT, UNROUTABLE, SUPERSEDED or under the floor),
    or a newer card nothing may be seated on would retire a model that still works.

    The highest version wins; ties go to the lowest router ID. Cross-tier
    successors (`glm-5.2` to `glm-5.3-flash`) are not derivable and live in
    SUPERSEDED.
    """
    mine = _lineage(router_id)
    if mine is None:
        return None
    newer = []
    for other, candidate in garden.items():
        theirs = _lineage(other)
        same_lineage = theirs is not None and theirs[0] == mine[0] and theirs[2] == mine[2]
        if same_lineage and theirs[1] > mine[1] and not candidate.free and seatable(candidate):
            newer.append((theirs[1], other))
    return min(newer, key=lambda pair: (tuple(-v for v in pair[0]), pair[1]))[1] if newer else None


# A card ranked on its headline (no effort parameter) can still publish a
# ladder, and if that ladder scores the headline's own rung differently the
# card is contradicting itself about the one number it is ranked on.
# `kimi-k2.6` read a headline of 44.2 taken at `none` beside a `none` rung of
# 34.6: one of the two is wrong and the card does not say which, so it holds no
# seat until the card is fixed. Cards with an effort parameter rank on the
# ladder rung directly and never on the headline, so this cannot affect them.
# `test_no_card_scores_its_own_rung_twice` fires on any new one.
def headline_contradicts_its_own_rung(model: ScoredModel) -> bool:
    """Whether a headline-ranked card publishes a different index for the rung its headline came from."""
    if model.effort_parameter:
        return False
    rung = model.headline_effort or 'none'
    return rung in model.effort_indices and not math.isclose(
        model.effort_indices[rung], model.intelligence_index, rel_tol=0.0, abs_tol=1e-6
    )


def _effort_ladder(v2: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """The card's `reasoning_efforts` rungs, keeping only well-formed ones.

    External data: a ladder that is not a mapping, or a rung that is not one,
    reads as absent rather than raising and taking the whole garden down.
    """
    ladder = v2.get('reasoning_efforts')
    if not isinstance(ladder, Mapping):
        return {}
    return {effort: entry for effort, entry in ladder.items() if isinstance(entry, Mapping)}


def _score(value: object) -> float | None:
    """A benchmark index as a float, or None unless it is a finite real number (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _scored_effort(v2: Mapping[str, Any]) -> str | None:
    """The effort the card's headline index was measured at, via its benchmark slug."""
    slug, index = v2.get('aa_slug'), v2.get('intelligence_index')
    return next(
        (
            e
            for e, entry in _effort_ladder(v2).items()
            if entry.get('aa_slug') == slug and entry.get('intelligence_index') == index
        ),
        None,
    )


def _rung_indices(card: Mapping[str, object], v2: Mapping[str, Any]) -> dict[str, float]:
    """Each rung's index, dropping (with a warning) any that is present but not a finite number."""
    indices: dict[str, float] = {}
    for effort, entry in _effort_ladder(v2).items():
        raw = entry.get('intelligence_index')
        if raw is None:
            continue
        score = _score(raw)
        if score is None:
            logger.warning(
                '{}/{}: ignoring effort rung {!r} with a non-numeric index {!r}',
                card.get('provider'),
                card.get('model_id'),
                effort,
                raw,
            )
            continue
        indices[effort] = score
    return indices


_AA_INDEX_PREFIX, _AA_INDEX_SUFFIX = 'artificial_analysis_', '_index'


def _category_indices(v2: Mapping[str, Any]) -> dict[str, float]:
    """The card's Artificial Analysis domain indices, without the headline intelligence index.

    External data: a non-mapping `aa_evaluations`, or a null or non-numeric
    entry, reads as absent. An index `Index` does not list (the catalogue
    defines coding and agentic but fills neither) is carried but never plotted.
    """
    evaluations = v2.get('aa_evaluations')
    if not isinstance(evaluations, Mapping):
        return {}
    indices: dict[str, float] = {}
    for key, raw in evaluations.items():
        if not (isinstance(key, str) and key.startswith(_AA_INDEX_PREFIX) and key.endswith(_AA_INDEX_SUFFIX)):
            continue
        name = key[len(_AA_INDEX_PREFIX) : -len(_AA_INDEX_SUFFIX)]
        score = _score(raw)
        if name and name != 'intelligence' and score is not None:
            indices[name] = score
    return indices


def _catalogue_effort(card: dict[str, object]) -> tuple[bool, str | None]:
    """Whether the card exposes a reasoningEffort parameter, and its default (None if not among the options).

    Read through the catalogue's own parsers, so `ModelInfo.default_reasoning_effort`
    and the rung a seat is ranked at come from one reading of the card.
    """
    if _reasoning_effort_config(card) is None:
        return False, None
    options = _parse_reasoning_efforts(card) or frozenset()
    default = _parse_default_reasoning_effort(card)
    return True, default if default in options else None


def scored_model_from_card(card: dict[str, object]) -> ScoredModel | None:
    """A ScoredModel from one `/v2/models` card, or None if it has no index or rates.

    Card rates are USD per 1k tokens; ScoredModel prices are per 1M.
    """
    metadata = _entry_metadata(card)
    autorouter = metadata.get('autorouter')
    v2 = (autorouter.get('v2') if isinstance(autorouter, dict) else None) or {}
    index = v2.get('intelligence_index') if isinstance(v2, dict) else None
    # The same rates `cost_of` bills with, time-of-day averaging included, so the chart and a run's cost agree.
    input_cost, output_cost, pricing = _card_rates(card)
    headline = _score(index)
    if headline is None or input_cost is None or output_cost is None:
        return None
    aa_pricing = v2.get('aa_pricing') if isinstance(v2, dict) else None
    aa_cache_read = (
        _finite_nonneg(aa_pricing.get('price_1m_cache_hit_tokens')) if isinstance(aa_pricing, dict) else None
    )
    effort_parameter, default_effort = _catalogue_effort(card)
    region = metadata.get('region')
    enabled, card_id = card.get('enabled'), card.get('id')
    display_name, developer, slug = card.get('display_name'), card.get('model_developer'), v2.get('aa_slug')
    return ScoredModel(
        router_id=f'{card["provider"]}/{card["model_id"]}',
        intelligence_index=headline,
        input_price=round(input_cost * 1000, 6),
        output_price=round(output_cost * 1000, 6),
        cache_read_price=None if pricing.cache_read is None else round(pricing.cache_read * 1000, 6),
        cache_write_price=None if pricing.cache_write is None else round(pricing.cache_write * 1000, 6),
        aa_cache_read_price=aa_cache_read,
        region=region if isinstance(region, str) else None,
        provider=str(card.get('provider')),
        headline_effort=_scored_effort(v2),
        effort_indices=_rung_indices(card, v2),
        effort_parameter=effort_parameter,
        default_effort=default_effort,
        enabled=enabled if isinstance(enabled, bool) else None,
        catalogue_id=card_id if isinstance(card_id, str) else None,
        display_name=display_name if isinstance(display_name, str) else None,
        developer=developer if isinstance(developer, str) else None,
        aa_slug=slug if isinstance(slug, str) else None,
        is_estimated=v2.get('aa_index_is_estimated') is True,
        category_indices=_category_indices(v2),
        output_tokens_per_second=_score(v2.get('aa_median_output_tokens_per_second')),
        time_to_first_token_seconds=_score(v2.get('aa_median_time_to_first_token_seconds')),
    )


def catalog_scope(cards: Iterable[Mapping[str, object]]) -> str:
    """'workspace' when the response carries disabled cards, else 'project'.

    A project-scoped key filters out everything the workspace has not enabled,
    so zero disabled cards is its signature, and the frontier then derives from
    what one workspace switched on rather than from the platform catalogue.
    """
    return 'workspace' if any(card.get('enabled') is False for card in cards) else 'project'


def garden_from_cards(cards: Iterable[dict[str, object]]) -> dict[str, ScoredModel]:
    """Every scored card, keyed by router ID. Unscored or unpriced cards are left out."""
    models = (scored_model_from_card(card) for card in cards if 'provider' in card and 'model_id' in card)
    return {m.router_id: m for m in models if m is not None}


_scope_warned: set[int] = set()


async def load_garden(client: AsyncOpenAI | None = None) -> dict[str, ScoredModel]:
    """The live model garden: every scored `/v2/models` card, keyed by router ID.

    Scores and prices come from one response, so they share a benchmark version.
    The cards are fetched and cached by `common.model_catalogue.model_cards`
    and parsed once per fetch; this only ranks them. The dict is a copy; its
    models are frozen, so no caller can change the cached garden. A
    project-scoped catalogue is used with a warning rather than refused, since
    it is the only key most callers hold; the live drift suite fails on it.

    Raises:
        MissingLLMCredentialsError: No Orq key or OAuth session is available.
        ModelCatalogueError: The catalogue fetch failed or was unreadable.
    """
    cards = await model_cards(client)
    if catalog_scope(cards) == 'project' and id(cards) not in _scope_warned:
        _scope_warned.add(id(cards))
        logger.warning(
            '/v2/models returned no disabled cards: this looks like a project-scoped key, so the '
            'garden holds only what this workspace enabled. Use a workspace-scoped ORQ_API_KEY for '
            'the full catalogue.'
        )
    return dict(derived_from_cards(cards, garden_from_cards))


def load_garden_sync() -> dict[str, ScoredModel]:
    """`load_garden` for synchronous callers, using the ambient ``ORQ_API_KEY``.

    Refuses inside a running event loop, where blocking on the fetch would stall
    the loop: async callers `await load_garden()` and pass the garden in.

    Raises:
        RuntimeError: Called from inside a running event loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(load_garden())
    raise RuntimeError('load_garden_sync() inside a running event loop: await load_garden() and pass the garden in')


def _created_ms(created: object) -> int | None:
    """A catalogue `created` stamp as epoch milliseconds; ISO strings, seconds and milliseconds all occur."""
    if isinstance(created, str):
        try:
            return int(datetime.fromisoformat(created.replace('Z', '+00:00')).timestamp() * 1000)
        except ValueError:
            return None
    if isinstance(created, (int, float)) and not isinstance(created, bool):
        return int(created if created > 1e11 else created * 1000)
    return None


async def public_listings(*, timeout_s: float = 60.0) -> dict[str, int | None]:
    """Router ID to first-listed epoch milliseconds, for every non-deprecated public card.

    `GET /v2/model-catalog` needs no key, so the roster and listing dates can be
    read by anyone and in CI. It carries no reasoning-effort ladder, so scores
    stay on the authenticated `/v2/models` path; this is the roster the
    successor and age checks date models by.

    Raises:
        RuntimeError: The catalogue reports more pages but returns none.
    """
    url = f'{orq_base_url()}/v2/model-catalog'
    listed: dict[str, int | None] = {}
    cursor: str | None = None
    async with httpx.AsyncClient(timeout=timeout_s) as http:
        while True:
            response = await http.get(url, params={'starting_after': cursor} if cursor else None)
            response.raise_for_status()
            page = response.json()
            data = [card for card in page.get('data') or [] if isinstance(card, dict)]
            listed.update({card['id']: _created_ms(card.get('created')) for card in data if not card.get('deprecated')})
            if not page.get('has_more'):
                return listed
            if not data:
                raise RuntimeError(
                    'model catalogue reports more pages but returned none; the roster would be truncated'
                )
            cursor = str(data[-1]['id'])


# The cheap-tier ceiling: `agentic` USD per 1M tokens, strictly under. It
# approximates the user's rule "input price under $1.00" on the axis the
# library ranks on; a card with no cache rate and a 1:5 input:output price
# clears it only under about $0.50 input. It was $2.00 on the 3:1 list blend;
# on the 2026-11-28 live catalogue $0.70 admits the same seatable cards minus two Qwen 27B
# listings (groq qwen3.6 at $0.84, cerebras qwen-3.8 at $1.04) whose family
# other cards already cover, and admits none the list ceiling refused.
MAX_BLEND = 0.70

# Hand-written cards for models the router can call but `/v2/models` does not
# list (for this key), so there is no live card to read their price or score
# from. Each value carries its own source and date. The live catalogue wins:
# an entry is used only while the router id is absent from the live garden, so
# once a card appears the entry is dead and should be deleted. Never add a
# value that has no source. None of them lists a cache rate yet (no source for
# one), so cache reads bill at the input rate: the agentic price overstates them
# and each point says so with `cache_read_source='input'`.
MANUAL_MODEL_CARDS: dict[str, dict[str, Any]] = {
    'anthropic/claude-haiku-5-5': {
        # Callable 2026-10-26 (chat completion 200); `aws/eu.anthropic.claude-haiku-5-5`
        # is the listed EU sibling and its card carries the same ladder.
        'input_price': 0.10,  # AA API data/llms/models, claude-haiku-5-5, 2026-10-26
        'output_price': 0.50,  # same
        'region': 'us',  # direct Anthropic route
        'effort_parameter': True,
        # Default effort read from the listed EU sibling's reasoningEffort parameter.
        'default_effort': 'medium',
        # AA API slugs claude-haiku-5-5-{low,medium,high,xhigh} and claude-haiku-5-5 (max),
        # 2026-10-26; identical to the EU sibling's live ladder, so v4.3.x coherent.
        'effort_indices': {'low': 29.5, 'medium': 34.5, 'high': 37.8, 'xhigh': 41.2, 'max': 43.4},
        'headline_effort': 'max',
        'intelligence_index': 43.4,
    },
    'openai/gpt-6.1-sol': {
        # Callable 2026-11-10 (chat completion 200); listed in the public
        # catalogue but absent from the project-scoped /v2/models.
        'input_price': 2.00,  # public /v2/model-catalog card, 2026-11-10
        'output_price': 10.00,  # same
        'region': 'us',
        'effort_parameter': True,
        # Ladder and default read from the listed EU sibling `openai/eu.gpt-6.1-sol`
        # (aa_slug gpt-6-1-sol-medium, aa_index_version v4.3), 2026-11-10.
        'default_effort': 'medium',
        'effort_indices': {'low': 42.1, 'medium': 47.8, 'high': 50.2, 'xhigh': 51.0, 'max': 51.8},
        'headline_effort': 'medium',
        'intelligence_index': 47.8,
    },
    'openai/gpt-6.1-terra': {
        # Callable 2026-11-10 (chat completion 200); listed in the public
        # catalogue but absent from the project-scoped /v2/models, and neither
        # it nor its EU sibling carries a v4.3 score.
        'input_price': 1.00,  # public /v2/model-catalog card, 2026-11-10
        'output_price': 5.00,  # same
        'region': 'us',
        'effort_parameter': True,
        # Inferred, not read: no Terra 6.1 card is visible to this key. Every
        # GPT-6 generation card that is (Sol, Luna, EU 6.1 Sol) defaults to medium.
        'default_effort': 'medium',
        'effort_indices': {},
        # AA v5.0.1 max (artificialanalysis.ai/models/gpt-6-1-terra, 2026-11-10).
        # No medium rung, so it ranks on this headline, which is a different
        # index version from the v4.3 garden.
        'headline_effort': 'max',
        'intelligence_index': 51.0,
    },
    'wafer/Kimi-K3.1-Pro': {
        # Live card absent from the unit fixture; retained as a dated fallback
        # for the reviewed Kimi K3.1 Pro route and rates, 2026-11-23.
        'input_price': 1.00,  # live catalogue card, 2026-11-23
        'output_price': 13.00,  # live catalogue card, 2026-11-23
        'region': 'us',
        'intelligence_index': 46.5,
    },
}


# Scores the live card lacks at its catalogue default effort, taken from the
# Artificial Analysis API. Accepted only where the AA-measured rung is the
# catalogue default; the live ladder wins whenever it has the rung. Fill
# nothing from another rung: DeepSeek flash and pro default to high or medium
# and AA measures only max and none, so they rank on their headline index.
AA_FILLS: dict[str, dict[str, Any]] = {
    'zai/glm-5.3-flash': {
        'effort': 'max',
        'index': 41.8,
        'source': (
            'AA API data/llms/models slug glm-5-3-flash, 2026-10-26, index v4.3 (the card names the same slug). '
            'The AA entry carries no rung label; the max rung was confirmed on the AA page by the user.'
        ),
    },
    'tencent/glm-5.3-flash': {
        'effort': 'max',
        'index': 41.8,
        'source': 'same AA entry as zai/glm-5.3-flash (host differs, weights are the same), 2026-10-26.',
    },
}


def with_aa_fills(garden: dict[str, ScoredModel]) -> dict[str, ScoredModel]:
    """The garden with AA_FILLS applied where the live ladder lacks the filled rung."""
    filled = {}
    for router_id, fill in AA_FILLS.items():
        model = garden.get(router_id)
        if model is not None and model.default_effort == fill['effort'] and fill['effort'] not in model.effort_indices:
            filled[router_id] = model.model_copy(
                update={'effort_indices': {**model.effort_indices, fill['effort']: fill['index']}}
            )
    return {**garden, **filled}


def with_manual_cards(garden: dict[str, ScoredModel]) -> dict[str, ScoredModel]:
    """The garden plus every hand-written MANUAL_MODEL_CARDS entry the live garden has no card for."""
    extra = {
        router_id: ScoredModel(router_id=router_id, provider=router_id.split('/')[0], **fields)
        for router_id, fields in MANUAL_MODEL_CARDS.items()
        if router_id not in garden
    }
    return {**garden, **extra}


def rank_cheapest_top(
    garden: dict[str, ScoredModel],
    family_of: Callable[[str], str],
    max_blend: float = MAX_BLEND,
) -> list[ScoredModel]:
    """The best cheap model of each family, strongest first: the cheap-aggregate derivation.

    Eligible: comparable (not free), seatable (not
    NEVER_SEAT, UNROUTABLE, SUPERSEDED or under the floor), enabled, not
    EU-pinned, without a newer eligible version of itself
    (`derived_successor` over the eligible set, so a successor that is itself EU-pinned or over the ceiling retires nothing), and an `agentic` price strictly under `max_blend`. Prices are the garden's own, so pass
    the live garden. One model per family (`family_of`), the highest default
    index in it; ties break to the lower price, then router_id. Seats are the
    first n entries and the reserve is the next, which is by construction a
    different family from every seat.
    """
    eligible = {
        router_id: m
        for router_id, m in garden.items()
        if not m.free and seatable(m) and m.enabled is not False and m.region != 'europe' and m.price < max_blend
    }
    best: dict[str, ScoredModel] = {}
    for model in sorted(eligible.values(), key=lambda m: (-(m.default_index or 0), m.price, m.router_id)):
        if derived_successor(model.router_id, eligible):
            continue
        try:
            family = family_of(model.router_id)
        except ValueError:
            logger.warning('{}: unknown lineage, left out of the cheap ranking', model.router_id)
            continue
        best.setdefault(family, model)
    return sorted(best.values(), key=lambda m: (-m.default_index, m.price, m.router_id))


def unseatable_reason(model: ScoredModel) -> str | None:
    """Why a model may not hold any recommended seat, pool or jury; None if it may."""
    if model.enabled is False:
        return 'disabled in the model catalogue'
    if model.free:
        return f'free (input {model.input_price}, output {model.output_price} per 1M)'
    if model.default_index < MIN_SEAT_INDEX:
        return f'index {model.default_index} is under the {MIN_SEAT_INDEX} floor'
    if model.is_contributor:
        return CONTRIBUTOR_REASON
    if headline_contradicts_its_own_rung(model):
        return 'card scores its own headline rung twice, differently'
    if model.router_id in UNROUTABLE:
        return f'unroutable: {UNROUTABLE[model.router_id]}'
    if model.router_id in SUPERSEDED:
        return f'superseded: {SUPERSEDED[model.router_id]}'
    family = next((f for f in NEVER_SEAT if f in model.router_id), None)
    return f'never seated: {NEVER_SEAT[family]}' if family else None


def seatable(model: ScoredModel) -> bool:
    """Whether a model may hold any recommended seat, pool or jury."""
    return unseatable_reason(model) is None


def pareto_frontier(models: Iterable[ScoredModel]) -> list[ScoredModel]:
    """Paid models nothing else beats on default-effort intelligence and agentic price, strongest first.

    This is the frontier preset seating uses. Everything off it is a worse deal
    than something else in the same garden, which is why a preset containing one
    is dead weight. Free cards have no price and are left out. For another index,
    effort, x axis or mix, use `evaluatorq.models.pareto`.
    """
    placed = [(m, p) for m in models if not isinstance(p := placement(m), str)]
    frontier = [(m, p) for m, p in placed if not any(point_dominates(q, p, x='price') for _, q in placed)]
    return [m for m, _ in sorted(frontier, key=lambda item: -item[1][0])]


def region_compatible(candidate: ScoredModel, incumbent: ScoredModel) -> bool:
    """Whether a candidate can stand in for an incumbent without moving regions.

    Without this guard the arithmetic gives bad advice. `azure/eu.gpt-5.6-luna`
    beats `openai/gpt-5.4-mini` on both axes, so raw dominance says swap, but
    balanced-trio is general-purpose and the swap would silently pin it to the
    EU. A region-pinned model may only replace another region-pinned one.
    """
    pinned = {'europe'}
    if incumbent.region in pinned:
        return candidate.region == incumbent.region
    return candidate.region not in pinned


MIN_INDEX_GAIN = 2.0
"""Index points a *different* model must gain before it counts as an upgrade.

The Artificial Analysis index is a benchmark aggregate, not a measurement with
an error bar, and sub-point gaps between neighbouring tiers are not signal. Left
ungated, the arithmetic proposes seating `gpt-5-mini` (index 30.9) over
`gpt-5.4-mini` (29.8) purely because it is cheaper, which trades a generation
and a knowledge cutoff for 1.1 points of benchmark noise. It likewise proposes
`gpt-5.4-nano` over `gpt-5.4-mini` on a 0.4 point gap, collapsing the tier
structure the preset chose deliberately.

The margin is deliberately asymmetric: a swap must clear it, keeping an
incumbent never does. A swap carries churn a retained seat does not - a new
knowledge cutoff, new failure modes, re-probing, a diff a customer sees - so
the burden of proof sits on the change. Defending an incumbent against the
arithmetic still requires a written reason at the call site (the strong-jury
OpenAI seat is the example), it just does not require an index margin.
"""


def in_family_upgrades(
    incumbent: ScoredModel,
    models: list[ScoredModel],
    family_of: Callable[[str], str],
    identity_of: Callable[[str], str] | None = None,
) -> list[ScoredModel]:
    """Same-lineage models that beat this seat on both axes without moving region.

    This, not the global frontier, is the seating rule for any preset that buys
    diversity. A jury seats three lineages on purpose: judged globally, 19 of 24
    seats look dominated, and "fixing" them would collapse the panel onto
    whichever vendor is cheapest that month, which is the correlated-error
    failure the jury exists to prevent. The lineage is a requirement, so the
    only honest question is whether a seat is the best buy *within* it.
    """
    try:
        family = family_of(incumbent.router_id)
    except ValueError:
        return []
    better = []
    for m in models:
        if m.router_id == incumbent.router_id:
            continue
        try:
            if family_of(m.router_id) != family:
                continue
        except ValueError:
            continue
        if not region_compatible(m, incumbent):
            continue
        if not seatable(m):
            # A card nothing may be seated on cannot be an upgrade to a seat.
            continue
        if not m.dominates(incumbent):
            continue
        m_index, incumbent_index = m.default_index, incumbent.default_index
        # Same weights served by another host is pure price arbitrage: there is
        # no quality question to answer, so no index margin is required.
        same_model = identity_of is not None and identity_of(m.router_id) == identity_of(incumbent.router_id)
        if same_model or m_index - incumbent_index >= MIN_INDEX_GAIN:
            better.append(m)
    return sorted(better, key=lambda m: -m.default_index)


# The tier rule was authored at 3.0 and later lowered to 2.75; both were
# judgements about how far apart price bands must sit before routing down is
# worth anything, not figures RES-1285 measured. A model at half the price of
# the seat above it already halves the cost of every ask routed down to it,
# which is worth considering, so a seat qualifies once it is 2x cheaper.
MIN_TIER_RATIO = 2.0


def derive_trio(
    frontier: list[ScoredModel],
    identity_of: Callable[[str], str],
) -> tuple[list[ScoredModel], bool]:
    """Pick a router pool from a constrained frontier, by the RES-1285 criteria.

    The four criteria, each traceable to what that benchmark measured:

    1. Every member on the frontier — when the band extremes are all
       Pareto-optimal, every selection the router can make is a good one.
    2. Exactly three members — the configuration measured clean, every model
       used and no dead weight. Three is also the only size trivially safe
       under positional banding: one model per band, so both routing profiles
       select the same model per band and no seat is unreachable.
    3. Adjacent price tiers at least `MIN_TIER_RATIO` apart, or the cost
       profile has nothing to win by routing down; the measured six-model pool
       failed partly because its tiers collapsed into each other.
    4. Maximise the weakest seat's intelligence subject to the above,
       tie-broken on total — the guard against the other measured failure
       mode, a mediocre model pushed into the easy band.

    Members must be distinct models, not the same weights under two hosts,
    which is what `identity_of` decides. Models that are not `comparable`
    (unranked at their default, or free) are never candidates. Returns (members, relaxed): when no
    trio satisfies the tier rule — single-vendor lineups may span only 5x end
    to end — the fallback takes the widest spread the constraint can actually
    reach and flags the pool, because a silent relaxation would let a caller
    read constrained pools as equivalent to open ones.
    """
    from itertools import combinations

    def distinct_trios():
        by_price = sorted((m for m in frontier if not m.free), key=lambda m: -m.price)
        for trio in combinations(by_price, 3):
            if len({identity_of(m.router_id) for m in trio}) == 3:
                yield trio

    best = None
    for trio in distinct_trios():
        prices = [m.price for m in trio]
        if prices[0] / prices[1] < MIN_TIER_RATIO or prices[1] / prices[2] < MIN_TIER_RATIO:
            continue
        rank = (min(m.default_index for m in trio), sum(m.default_index for m in trio))
        if best is None or rank > best[0]:
            best = (rank, trio)
    if best is not None:
        return list(best[1]), False

    widest = None
    for trio in distinct_trios():
        prices = [m.price for m in trio]
        rank = (min(prices[0] / prices[1], prices[1] / prices[2]), min(m.default_index for m in trio))
        if widest is None or rank > widest[0]:
            widest = (rank, trio)
    if widest is None:
        raise ValueError('fewer than three distinct models on the frontier')
    return list(widest[1]), True
