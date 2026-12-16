"""Read a YAML document a user wrote, with scalars typed the way JSON would type them."""

from __future__ import annotations

import functools
import re
from typing import Any


class YamlTextError(ValueError):
    """The YAML could not be read; the message names the origin and, when known, the line and column."""


@functools.cache
def _json_like_loader() -> type[Any]:
    """A ``SafeLoader`` that reads scalars as JSON does, so a YAML file means what the same JSON would.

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

    class JsonLikeLoader(yaml.SafeLoader):
        pass

    JsonLikeLoader.yaml_implicit_resolvers = {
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
            JsonLikeLoader.yaml_implicit_resolvers.setdefault(first, []).append((tag, regexp))
    return JsonLikeLoader


def load_yaml(text: str, *, origin: str) -> Any:
    """Parse *text* as YAML with JSON-like scalars; raise `YamlTextError` naming *origin* on any failure."""
    try:
        import yaml
    except ImportError as exc:
        msg = f'Reading {origin} needs PyYAML. Install it with: python -m pip install pyyaml, or use a .json file.'
        raise YamlTextError(msg) from exc
    try:
        return yaml.load(text, Loader=_json_like_loader())  # noqa: S506 - a SafeLoader subclass
    except yaml.YAMLError as exc:
        mark = getattr(exc, 'problem_mark', None)
        if isinstance(exc, yaml.MarkedYAMLError) and mark is not None:
            what = f'{exc.context}, {exc.problem}' if exc.context else exc.problem
            msg = f'{origin}: line {mark.line + 1}, column {mark.column + 1}: {what}'
        else:
            msg = f'{origin}: {exc}'
        raise YamlTextError(msg) from exc
