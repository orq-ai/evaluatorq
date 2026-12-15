"""Structured input and output for run commands: ``--config``, JSON-valued flags, ``--json`` and ``schema``.

``eq redteam run``, ``eq sim simulate`` and ``eq sim run`` accept every JSON-expressible SDK keyword through
``--config``, including aliases. They print their result model as JSON (``--json``). Each surface owns the
pydantic model naming its keyword arguments and a table of `Flag` rows saying which field each flag sets;
this module turns the two into one validated model with `resolve_config`.

Precedence is the same everywhere: a flag passed on the command line beats inline JSON, a config file or stdin,
and that source beats the model's default. "Passed on the command line" is read from Typer's parameter source,
never by comparing the value with a default, so ``--max-turns 5`` beats a config's ``"max_turns": 8`` even when 5
is the default.
Config-backed flags therefore declare no default of their own: the model's default is the only one.
"""

from __future__ import annotations

import functools
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import typer
from pydantic import BaseModel, ValidationError

from evaluatorq.common.cli_json import echo_json

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

ModelT = TypeVar('ModelT', bound=BaseModel)

STDIN_SOURCE = '-'

# Typer 0.26+ vendors Click: compare enum names, not identities from a separate Click install.
_IMPLICIT_SOURCES = frozenset({'DEFAULT', 'DEFAULT_MAP'})


def config_option_help(function: str, schema_command: str) -> str:
    """Help text for a ``--config`` option that carries ``function``'s keyword arguments."""
    return (
        f'Inline JSON object, path to a JSON or YAML file, or "-" for JSON on stdin, holding {function} keyword '
        'arguments. '
        f'Flags passed on the command line override it, field by field. Unknown keys are rejected; '
        f'print the accepted shape with `{schema_command}`.'
    )


JSON_OUTPUT_HELP = (
    'Print the final result model as JSON on stdout. Progress and messages go to stderr; exit codes are unchanged.'
)


def explicitly_set(ctx: typer.Context, param: str) -> bool:
    """Whether ``param`` came from the command line or its env var rather than from its default."""
    source = ctx.get_parameter_source(param)
    return source is not None and source.name not in _IMPLICIT_SOURCES


# Marks ``Flag.path`` as omitted, so it defaults to ``param``. ``None`` is a real value ("no config field").
_PATH_IS_PARAM: Any = object()


@dataclass(frozen=True)
class Flag:
    """A command-line flag that sets one field of a run config.

    ``path`` is the dotted field path, e.g. ``'llm_config.attacker.model'``. It defaults to ``param``, the
    common case of a flag named after its field. ``None`` marks a flag with no config field of its own, such
    as ``--vercel-url``, which builds a target object outside the config.
    ``to_value`` turns the parsed flag value into the field value. ``replaces`` names top-level fields the
    flag's choice supersedes: passing the flag drops them from the config file, so ``--dataset-id`` replaces a
    file's ``"datapoints"`` instead of colliding with it in the "exactly one source" check.
    """

    param: str
    path: str | None = _PATH_IS_PARAM
    to_value: Callable[[Any], Any] | None = None
    replaces: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.path is _PATH_IS_PARAM:
            object.__setattr__(self, 'path', self.param)


def json_flag(param: str, path: str, model: type[BaseModel], *, flag: str) -> Flag:
    """A flag whose value is a JSON object validated against ``model``, merged into the field at ``path``."""

    def to_value(raw: str) -> dict[str, Any]:
        return parse_json_config(raw, model, flag=flag)

    return Flag(param, path, to_value=to_value)


def resolve_config(
    ctx: typer.Context,
    model: type[ModelT],
    flags: Iterable[Flag],
    cli_args: dict[str, Any],
    *,
    config_source: str | None,
) -> ModelT:
    """Build ``model`` from inline JSON, a ``--config`` file or stdin, with explicit flags merged on top.

    Flags apply in ``flags`` order and deep-merge into their own path, so ``--attack-model`` keeps the rest of
    a configured ``llm_config``, and a narrow flag listed after ``--llm-config`` wins over it for its field.
    ``cli_args`` holds the command's converted arguments: Typer's ``ctx.params`` still has raw strings. A
    field nothing sets takes ``model``'s default. ``null`` is accepted only where the field allows ``None``,
    which every SDK keyword whose default is ``None`` does, so there it reads as "unset".
    """
    data: dict[str, Any] = {}
    if config_source is not None:
        data = load_config(config_source, model)
    overrides: dict[str, Any] = {}
    for flag in flags:
        if not explicitly_set(ctx, flag.param):
            continue
        for field in flag.replaces:
            data.pop(field, None)
        if flag.path is None:
            continue
        value = cli_args[flag.param]
        _set_path(overrides, flag.path, value if flag.to_value is None else flag.to_value(value))
    merged = _deep_merge(data, overrides)
    try:
        return model.model_validate(merged, extra='forbid')
    except ValidationError as exc:
        raise typer.BadParameter(_validation_message(exc, merged)) from exc


def model_kwargs(config: BaseModel) -> dict[str, Any]:
    """Every field of ``config`` as a keyword argument, nested models kept as model instances."""
    return {name: getattr(config, name) for name in type(config).model_fields}


def _read_source(source: str, *, flag: str) -> tuple[str, str]:
    if source == STDIN_SOURCE:
        return typer.get_text_stream('stdin').read(), 'stdin'
    try:
        return Path(source).read_text(encoding='utf-8'), source
    except OSError as exc:
        raise typer.BadParameter(f'cannot read {source}: {exc.strerror or exc}', param_hint=flag) from exc
    except UnicodeDecodeError as exc:
        raise typer.BadParameter(f'cannot read {source}: not UTF-8 text', param_hint=flag) from exc


def parse_json_config(raw: str, model: type[BaseModel], *, flag: str, origin: str | None = None) -> dict[str, Any]:
    """Parse a JSON document, validate it against ``model`` and return the parsed dict.

    Unknown keys are rejected at every depth by validating with ``extra='forbid'`` per call, which also covers
    nested models that ignore extras by default (a misspelt ``"temprature"`` would otherwise vanish). The
    document's own JSON is returned, not the validated model re-dumped: a field whose serialization alias
    differs from its validation name would otherwise be silently dropped.
    """
    where = f'{origin}: ' if origin else ''
    return _validated(_decode_json(raw, where=where, flag=flag, hint=''), model, flag=flag, where=where)


def _decode_json(raw: str, *, where: str, flag: str, hint: str) -> Any:
    """``json.loads`` that turns a syntax error into a usage error, with ``hint`` appended to it."""
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise typer.BadParameter(f'{where}{exc}{hint}', param_hint=flag) from exc


@functools.cache
def _config_yaml_loader() -> type[Any]:
    """A ``SafeLoader`` that reads scalars as JSON does, so a YAML config means what the same JSON would.

    Only ``true``/``false`` (any of PyYAML's casings), JSON-grammar numbers and null are typed; everything else
    stays a string, so ``no``, ``y``, ``010``, ``1_000``, ``0x1F``, ``+5``, ``22:30``, ``=`` and unquoted dates are
    text. Null follows YAML (``~``, ``null``, ``Null``, ``NULL`` and an empty value). This governs implicit
    (untagged) scalars only; explicit ``!!`` tags are out of scope.
    """
    import yaml

    dropped = {
        'tag:yaml.org,2002:bool',
        'tag:yaml.org,2002:int',
        'tag:yaml.org,2002:float',
        'tag:yaml.org,2002:timestamp',
        'tag:yaml.org,2002:value',
    }

    class ConfigLoader(yaml.SafeLoader):
        pass

    ConfigLoader.yaml_implicit_resolvers = {
        first: [(tag, regexp) for tag, regexp in resolvers if tag not in dropped]
        for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    bool_re = re.compile(r'^(?:true|True|TRUE|false|False|FALSE)$')
    int_re = re.compile(r'^-?(?:0|[1-9][0-9]*)$')
    float_re = re.compile(r'^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+(?:[eE][-+]?[0-9]+)?|[eE][-+]?[0-9]+)$')
    for tag, regexp, firsts in (
        ('tag:yaml.org,2002:bool', bool_re, 'tTfF'),
        ('tag:yaml.org,2002:int', int_re, '-0123456789'),
        ('tag:yaml.org,2002:float', float_re, '-0123456789'),
    ):
        for first in firsts:
            ConfigLoader.yaml_implicit_resolvers.setdefault(first, []).append((tag, regexp))
    return ConfigLoader


def _parse_yaml_config(raw: str, model: type[BaseModel], *, flag: str, origin: str) -> dict[str, Any]:
    """`parse_json_config` for a YAML document."""
    try:
        import yaml
    except ImportError as exc:
        raise typer.BadParameter(
            f'Reading {origin} needs PyYAML. Install it with: python -m pip install pyyaml, or use a .json file.',
            param_hint=flag,
        ) from exc
    try:
        data = yaml.load(raw, Loader=_config_yaml_loader())  # noqa: S506 - a SafeLoader subclass
    except yaml.YAMLError as exc:
        mark = getattr(exc, 'problem_mark', None)
        if isinstance(exc, yaml.MarkedYAMLError) and mark is not None:
            what = f'{exc.context}, {exc.problem}' if exc.context else exc.problem
            message = f'{origin}: line {mark.line + 1}, column {mark.column + 1}: {what}'
        else:
            message = f'{origin}: {exc}'
        raise typer.BadParameter(message, param_hint=flag) from exc
    return _validated(data, model, flag=flag, where=f'{origin}: ')


def _validated(data: Any, model: type[BaseModel], *, flag: str, where: str) -> dict[str, Any]:
    """Require a mapping with string keys at the top level, then validate it against ``model``."""
    if not isinstance(data, dict) or not all(isinstance(key, str) for key in data):
        raise typer.BadParameter(f'{where}must be a mapping of keyword arguments with string keys.', param_hint=flag)
    try:
        model.model_validate(data, extra='forbid')
    except ValidationError as exc:
        raise typer.BadParameter(_validation_message(exc, data, where), param_hint=flag) from exc
    return cast('dict[str, Any]', data)


def load_config(source: str, model: type[BaseModel], *, flag: str = '--config') -> dict[str, Any]:
    """Read inline JSON, a path or ``-`` for stdin; validate the document and return its parsed object.

    A ``.yaml`` or ``.yml`` path is read as YAML; everything else is JSON.
    """
    if source.lstrip().startswith('{'):
        return parse_json_config(source, model, flag=flag, origin='inline JSON')
    raw, origin = _read_source(source, flag=flag)
    if Path(source).suffix.lower() in {'.yaml', '.yml'}:
        return _parse_yaml_config(raw, model, flag=flag, origin=origin)
    if source == STDIN_SOURCE:
        hint = ' (stdin is read as JSON; pass a .yaml file for YAML)'
    elif Path(source).suffix.lower() == '.json' or raw.lstrip()[:1] in {'{', '['}:
        hint = ''
    else:
        hint = ' (YAML files must end in .yaml or .yml)'
    where = f'{origin}: '
    return _validated(_decode_json(raw, where=where, flag=flag, hint=hint), model, flag=flag, where=where)


def _set_path(target: dict[str, Any], path: str, value: Any) -> None:
    *parents, leaf = path.split('.')
    for key in parents:
        target = target.setdefault(key, {})
    target[leaf] = value


def reserve_stdout_for_json(ctx: typer.Context) -> Callable[[BaseModel], None]:
    """Send everything printed to stdout during this command to stderr; return the one writer for stdout.

    The swap is undone when the command's context closes. Rich consoles and ``typer.echo`` look up
    ``sys.stdout`` when they print, so progress, banners and "saved to" messages all land on stderr.
    """
    real_stdout = sys.stdout

    def restore() -> None:
        sys.stdout = real_stdout

    sys.stdout = sys.stderr
    ctx.call_on_close(restore)

    def emit(result: BaseModel) -> None:
        typer.echo(result.model_dump_json(indent=2), file=real_stdout)

    return emit


def echo_schema(model: type[BaseModel], *, output: bool) -> None:
    """Print ``model``'s JSON schema: the serialised shape for an output model, the accepted shape for input."""
    echo_json(model.model_json_schema(mode='serialization' if output else 'validation'))


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in updates.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(cast('dict[str, Any]', current), cast('dict[str, Any]', value))
        else:
            merged[key] = value
    return merged


def _real_path(loc: tuple[int | str, ...], data: Any) -> str:
    """``loc`` as ``a.b[0].c``, keeping only the steps that exist in ``data``.

    Pydantic adds a union branch's name to ``loc`` (``recommendations.RedTeamRecommendationConfig.modl``); such a
    segment is neither a key of the dict nor an index of the list being walked, so it is skipped.
    """
    path = ''
    current = data
    for part in loc:
        if isinstance(part, int) and isinstance(current, list) and 0 <= part < len(cast('list[Any]', current)):
            current = cast('list[Any]', current)[part]
            path += f'[{part}]'
        elif isinstance(part, str) and isinstance(current, dict) and part in current:
            current = cast('dict[str, Any]', current)[part]
            path += f'.{part}' if path else part
    return path


def _validation_message(exc: ValidationError, data: Any, where: str = '') -> str:
    """``exc`` as text: unknown keys, when there are any, named by their path in ``data``; else pydantic's own.

    A misspelt key inside a union field also fails the union's other branches with type errors; those are
    artefacts of the typo, so they are left out.
    """
    unknown = [_real_path(error['loc'], data) for error in exc.errors() if error['type'] == 'extra_forbidden']
    if unknown:
        return f'{where}unknown key(s): {", ".join(dict.fromkeys(unknown))}. Extra inputs are not permitted.'
    return f'{where}{exc}'
