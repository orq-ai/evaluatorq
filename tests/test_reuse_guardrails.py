"""Mechanical guardrails for the reuse table in CLAUDE.md.

Prose conventions get skipped; a failing test does not. Each rule below names the
canonical helper in its failure message. When one fires, route the call through
the helper — do not append your file to the allowlist. The allowlists are a
freeze on the sites that predate the rule and are expected to shrink.

Detection is AST-based, not regex: a docstring or comment mentioning a call is
not a call, and `x = client.chat.completions` followed by `x.create(...)` should
not be a way around the rule by accident.
"""

from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

SRC = Path(__file__).resolve().parents[1] / 'src' / 'evaluatorq'
REPO_ROOT = SRC.parents[1]

# Attribute suffixes that mean "an LLM API call happened here".
LLM_CALL_SUFFIXES = (
    'chat.completions.create',
    'chat.completions.parse',
    'responses.create',
    'responses.parse',
)
# Callables that construct an SDK client, by SDK.
OPENAI_CLIENT_NAMES = frozenset({'OpenAI', 'AsyncOpenAI', 'AzureOpenAI', 'AsyncAzureOpenAI'})
ORQ_CLIENT_NAMES = frozenset({'Orq', 'AsyncOrq'})
SPAN_NAMES = frozenset({'get_tracer', 'start_span', 'start_as_current_span'})


def _dotted(node: ast.expr) -> str:
    """Best-effort dotted name for a call target (``a.b.c`` -> ``'a.b.c'``)."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return '.'.join(reversed(parts))


def _calls(source: str) -> list[tuple[int, str]]:
    """Return ``(lineno, dotted_name)`` for every call in ``source``."""
    return [
        (node.lineno, _dotted(node.func))
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
    ]


_PYRIGHT_DIRECTIVE = re.compile(r'#\s*pyright\s*:')
_TYPE_IGNORE = re.compile(r'#\s*type\s*:\s*ignore(?:\b|\[)')
_TY_IGNORE = re.compile(r'#\s*ty:\s*ignore(?:\[([^]]*)\])?')
_PROTECTED_TY_RULES = frozenset({'unused-ignore-comment', 'ignore-comment-unknown-rule'})


def _config_array(config: str, table: str, key: str) -> list[str]:
    """Read a string array from one TOML table without a TOML dependency."""
    table_match = re.search(rf'(?ms)^\[{re.escape(table)}\]\n(.*?)(?=^\[|\Z)', config)
    assert table_match is not None, f'missing [{table}] table'
    array_match = re.search(rf'(?ms)^{re.escape(key)}\s*=\s*(\[.*?\])', table_match.group(1))
    assert array_match is not None, f'missing {key} array'
    value = ast.literal_eval(array_match.group(1))
    assert isinstance(value, list) and all(isinstance(item, str) for item in value)
    return value


def _is_excluded(relative: Path, patterns: list[str]) -> bool:
    """Return whether a repository-relative path matches a ty exclude."""
    relative_text = relative.as_posix()
    return any(
        relative_text == pattern or relative_text.startswith(pattern.rstrip('/') + '/') or relative.match(pattern)
        for pattern in patterns
    )


def _ty_checked_python_files() -> list[Path]:
    """Return Python files covered by ``tool.ty.src.include``.

    The guardrail follows the checker configuration instead of maintaining a
    second list that can drift when the checked surface changes.
    """
    config = (REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    includes = _config_array(config, 'tool.ty.src', 'include')
    excludes = _config_array(config, 'tool.ty.src', 'exclude')
    files: set[Path] = set()
    for pattern in includes:
        candidate = REPO_ROOT / pattern
        if candidate.is_dir():
            files.update(candidate.rglob('*.py'))
            files.update(candidate.rglob('*.pyi'))
        else:
            files.update(REPO_ROOT.glob(pattern))
    return sorted(path for path in files if not _is_excluded(path.relative_to(REPO_ROOT), excludes))


def _forbidden_type_suppressions(source: str) -> list[int]:
    """Return lines containing Pyright directives or forbidden ty ignores."""
    forbidden: list[int] = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        ty_match = _TY_IGNORE.search(token.string)
        selectors = (
            {selector.strip() for selector in ty_match.group(1).split(',')}
            if ty_match is not None and ty_match.group(1) is not None
            else set()
        )
        if (
            _PYRIGHT_DIRECTIVE.search(token.string)
            or _TYPE_IGNORE.search(token.string)
            or (ty_match is not None and ty_match.group(1) is None)
            or bool(selectors & _PROTECTED_TY_RULES)
        ):
            forbidden.append(token.start[0])
    return forbidden


def test_ty_suppression_detector_actually_fires() -> None:
    pyright = '# py' + 'right: ignore'
    assert _forbidden_type_suppressions(f'value = bad  {pyright}[reportArgumentType]') == [1]
    assert _forbidden_type_suppressions(f'value = bad  {pyright}') == [1]
    assert _forbidden_type_suppressions('# pyright: reportArgumentType=false') == [1]
    assert _forbidden_type_suppressions('# pyright: strict') == [1]
    assert _forbidden_type_suppressions('value = bad  # type: ignore') == [1]
    assert _forbidden_type_suppressions('value = bad  # type: ignore[arg-type]') == [1]
    assert _forbidden_type_suppressions('value = bad  # type: ignore[foreign-selector]') == [1]
    assert _forbidden_type_suppressions('value = bad  # ty:' + ' ignore') == [1]
    assert _forbidden_type_suppressions('value = bad  # ty: ignore[unused-ignore-comment]') == [1]
    assert _forbidden_type_suppressions('value = bad  # ty: ignore[ignore-comment-unknown-rule]') == [1]
    assert _forbidden_type_suppressions('value = bad  # ty: ignore[invalid-argument-type, unused-ignore-comment]') == [1]
    assert _forbidden_type_suppressions('value = bad  # ty: ignore[invalid-argument-type]') == []
    assert _forbidden_type_suppressions('value = "# pyright: ignore"') == []
    assert _forbidden_type_suppressions('value = "# pyright: reportArgumentType=false"') == []
    assert _forbidden_type_suppressions('value = "# ty: ignore"') == []
    assert _forbidden_type_suppressions('value = "# type: ignore[arg-type]"') == []
    assert _forbidden_type_suppressions('# prose mentions ty without an ignore directive') == []


def test_ty_checked_files_honor_configured_excludes() -> None:
    relative = {path.relative_to(REPO_ROOT).as_posix() for path in _ty_checked_python_files()}
    assert not any(path.startswith(('examples/', 'scripts/', '.venv/')) for path in relative)


def test_ty_checked_files_include_python_source_and_stub_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / 'package').mkdir()
    (tmp_path / 'package' / 'runtime.py').write_text('value = 1\n')
    (tmp_path / 'package' / 'surface.pyi').write_text('value: int\n')
    (tmp_path / 'pyproject.toml').write_text(
        '[tool.ty.src]\ninclude = ["package"]\nexclude = []\n'
    )
    monkeypatch.setattr(sys.modules[__name__], 'REPO_ROOT', tmp_path)

    assert {path.name for path in _ty_checked_python_files()} == {'runtime.py', 'surface.pyi'}


def test_guardrail_is_python_310_compatible() -> None:
    source = Path(__file__).read_text(encoding='utf-8')
    assert 'import toml' + 'lib' not in source


def test_ty_checked_files_have_no_forbidden_suppressions() -> None:
    hits = [
        f'{path.relative_to(REPO_ROOT)}:{lineno}'
        for path in _ty_checked_python_files()
        for lineno in _forbidden_type_suppressions(path.read_text(encoding='utf-8'))
    ]
    assert not hits, (
        'Forbidden type-checker directive in ty checked roots: '
        + ', '.join(hits)
        + '. Remove Pyright suppression comments and give every ty ignore an exact rule selector.'
    )


@cache
def _src_calls() -> tuple[tuple[str, int, str], ...]:
    """Every ``(relative_path, lineno, dotted_name)`` call in the package, parsed once."""
    return tuple(
        (path.relative_to(SRC).as_posix(), lineno, name)
        for path in sorted(SRC.rglob('*.py'))
        for lineno, name in _calls(path.read_text(encoding='utf-8'))
    )


def _hits(predicate: object, *, allow: frozenset[str] | set[str] | None = None) -> list[str]:
    """Return ``path:line`` for every call matching ``predicate`` outside ``allow``."""
    assert callable(predicate)
    allowed = allow or ()
    return [f'{rel}:{lineno}' for rel, lineno, name in _src_calls() if rel not in allowed and predicate(name)]


def _is_llm_call(name: str) -> bool:
    return any(name == suffix or name.endswith('.' + suffix) for suffix in LLM_CALL_SUFFIXES)


def _tail(name: str) -> str:
    return name.rsplit('.', 1)[-1]


# Call sites that predate common.llm_call. Shrink, never grow — the length
# assertion below exists so growing it is a deliberate, visible edit.
LLM_CALL_ALLOW = frozenset({
    'common/llm_call.py',  # canonical
    'openresponses/target.py',  # Responses API transport
    'redteam/backends/openai.py',  # backend transport
    'redteam/backends/orq.py',  # backend transport
    'redteam/adaptive/blackbox_classifier.py',
    'redteam/adaptive/tool_chaining.py',
    'simulation/generators/first_message_generator.py',
})


def test_llm_call_allowlist_does_not_grow() -> None:
    assert len(LLM_CALL_ALLOW) == 7, (
        'LLM_CALL_ALLOW changed size. Removing an entry (good) means lowering this '
        'number; adding one means a new direct call site slipped in — route it '
        'through evaluatorq.common.llm_call instead.'
    )


def test_llm_calls_go_through_the_shared_helper() -> None:
    extra = _hits(_is_llm_call, allow=LLM_CALL_ALLOW)
    assert not extra, (
        'Direct LLM API call outside the shared path: '
        + ', '.join(extra)
        + '. Use evaluatorq.common.llm_call.execute_chat_completion / execute_chat_parse '
        '(or common.structured_output for schema output) — they own span recording, '
        'trace-header injection, token usage and the reserved-key guard.'
    )


# The one module allowed to POST /decisions (or the deprecated /classify alias). Every other
# call site goes through `execute_classify`, which owns the bounded call, trace headers,
# span recording and usage extraction the same way the chat and Responses executors do.
_DECISIONS_POST_OWNER = 'common/llm_call.py'
_DECISIONS_POST_PATHS = ('/decisions', '/classify')


def _decisions_post_lines(source: str) -> list[int]:
    """Line numbers of ``<something>.post(...)`` calls to the decisions route or its deprecated ``/classify`` alias.

    Narrow on purpose: the package POSTs to plenty of non-LLM endpoints
    (`send_results.py`, `fetch_data.py`, `simulation/traces.py`), so the
    predicate is the endpoint, written as a literal or as ``DECISIONS_PATH``, not the method name.
    """
    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'post'
        and node.args
        and (
            isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value.startswith(_DECISIONS_POST_PATHS)
            or isinstance(node.args[0], ast.Name)
            and node.args[0].id == 'DECISIONS_PATH'
        )
    ]


def test_decisions_posts_go_through_execute_classify() -> None:
    hits = [
        f'{path.relative_to(SRC).as_posix()}:{lineno}'
        for path in sorted(SRC.rglob('*.py'))
        if path.relative_to(SRC).as_posix() != _DECISIONS_POST_OWNER
        for lineno in _decisions_post_lines(path.read_text(encoding='utf-8'))
    ]
    assert not hits, (
        'Direct POST to /decisions outside common/llm_call.py: '
        + ', '.join(hits)
        + '. Use evaluatorq.common.llm_call.execute_classify — it owns the bounded '
        'call, trace-header injection, span input/output recording and usage extraction.'
    )


def test_decisions_post_detector_actually_fires() -> None:
    """A guardrail nobody proved can fail is a guardrail that silently no-ops."""
    assert _decisions_post_lines("await client.post('/decisions', body=b)") == [1]
    assert _decisions_post_lines('await client.post("/decisions", body=b)') == [1]
    assert _decisions_post_lines("await client.post('/classify', body=b)") == [1]
    # Other endpoints are other people's business.
    assert _decisions_post_lines("await client.post('/v2/traces', json=b)") == []
    # A mention is not a call.
    assert _decisions_post_lines('"""Docstring mentions client.post(\'/decisions\')."""') == []
    assert _decisions_post_lines("# client.post('/decisions')") == []
    assert _decisions_post_lines("path = '/decisions'") == []
    assert _decisions_post_lines('await client.post(DECISIONS_PATH, body=b)') == [1]


def _orq_prefix_lines(source: str) -> list[int]:
    """Line numbers of ``x.startswith('orq:')`` / ``x.removeprefix('orq:')`` calls."""
    def is_orq_prefix(arg: ast.expr) -> bool:
        if isinstance(arg, ast.Tuple):
            return any(is_orq_prefix(element) for element in arg.elts)
        return isinstance(arg, ast.Constant) and arg.value == 'orq:'

    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {'startswith', 'removeprefix'}
        and node.args
        and is_orq_prefix(node.args[0])
    ]


# Sites that predate normalize_tool_records. trace_finder/orq_source.py shrinks away with
# RES-1756; the owasp bridge parses a dataset specifier ('orq:<dataset_id>'), not a tool record.
ORQ_PREFIX_ALLOW = frozenset({
    'openresponses/tool_records.py',  # canonical
    'trace_finder/orq_source.py',  # RES-1756
    'redteam/frameworks/owasp/evaluatorq_bridge.py',  # dataset specifier, unrelated
})


def test_orq_prefix_allowlist_does_not_grow() -> None:
    assert len(ORQ_PREFIX_ALLOW) == 3, (
        'ORQ_PREFIX_ALLOW changed size. Removing an entry (good) means lowering this number; '
        'adding one means a new hand-rolled orq: tool-record reader slipped in.'
    )


def test_orq_tool_records_are_read_through_tool_records() -> None:
    extra = [
        f'{path.relative_to(SRC).as_posix()}:{lineno}'
        for path in sorted(SRC.rglob('*.py'))
        if path.relative_to(SRC).as_posix() not in ORQ_PREFIX_ALLOW
        for lineno in _orq_prefix_lines(path.read_text(encoding='utf-8'))
    ]
    assert not extra, (
        "'orq:' prefix test outside openresponses/tool_records.py: "
        + ', '.join(extra)
        + '. Read function_call / orq:<tool> records with normalize_tool_records — it pairs the '
        'split records by call_id.'
    )


def test_orq_prefix_detector_actually_fires() -> None:
    assert _orq_prefix_lines("x.startswith('orq:')") == [1]
    assert _orq_prefix_lines("x.removeprefix('orq:')") == [1]
    assert _orq_prefix_lines("x.startswith(('orq:', 'a'))") == [1]
    assert _orq_prefix_lines("x.startswith('orq_')") == []
    assert _orq_prefix_lines("# x.startswith('orq:')") == []


def test_targets_are_called_only_through_call_target_with_retry() -> None:
    extra = _hits(
        lambda name: _tail(name) == 'respond',
        allow={'common/target_call.py'},
    )
    assert not extra, (
        'Target respond() called outside common/target_call.py: '
        + ', '.join(extra)
        + '. Use call_target_with_retry() — it hands the target a copy of the transcript without unpaired '
        'tool calls and orphan results, which providers reject.'
    )


def test_openai_clients_come_from_llm_client() -> None:
    extra = _hits(lambda name: _tail(name) in OPENAI_CLIENT_NAMES, allow={'common/llm_client.py'})
    assert not extra, (
        'OpenAI client constructed outside common/llm_client.py: '
        + ', '.join(extra)
        + '. Use resolve_llm_client() — it owns env-var precedence, base-URL '
        'resolution and max_retries.'
    )


def test_orq_clients_come_from_orq_client() -> None:
    extra = _hits(lambda name: _tail(name) in ORQ_CLIENT_NAMES, allow={'common/orq_client.py'})
    assert not extra, (
        'Orq SDK client constructed outside common/orq_client.py: '
        + ', '.join(extra)
        + '. Use resolve_orq_client() — it owns the lazy import, the install hint, '
        'the ORQ_API_KEY check and the ORQ_BASE_URL default.'
    )


def test_spans_are_opened_only_in_tracing_modules() -> None:
    extra = [
        hit
        for hit in _hits(lambda name: _tail(name) in SPAN_NAMES)
        if not (hit.startswith('tracing/') or Path(hit.split(':')[0]).name == 'tracing.py')
    ]
    assert not extra, (
        'Span created outside a tracing module: '
        + ', '.join(extra)
        + '. Use evaluatorq.common.tracing.with_llm_span, or add a thin wrapper in your '
        "surface's tracing.py that delegates to it — span naming stays one vocabulary."
    )


@pytest.mark.parametrize(
    ('source', 'predicate', 'expected'),
    [
        ('await client.chat.completions.create(**params)', _is_llm_call, True),
        ('client.beta.chat.completions.parse(**params)', _is_llm_call, True),
        ('await self._client.responses.create(**kwargs)', _is_llm_call, True),
        ('"""Prose about client.chat.completions.create."""', _is_llm_call, False),
        ('# client.chat.completions.create(...)', _is_llm_call, False),
        ('client = AsyncOpenAI(api_key=key)', lambda n: _tail(n) in OPENAI_CLIENT_NAMES, True),
        ('client = openai.AzureOpenAI(api_key=key)', lambda n: _tail(n) in OPENAI_CLIENT_NAMES, True),
        ('client = Orq(api_key=key)', lambda n: _tail(n) in ORQ_CLIENT_NAMES, True),
        ('with tracer.start_as_current_span("x"):\n    pass', lambda n: _tail(n) in SPAN_NAMES, True),
    ],
)
def test_detection_actually_fires(source: str, predicate: object, expected: bool) -> None:
    """A guardrail nobody proved can fail is a guardrail that silently no-ops."""
    assert callable(predicate)
    assert any(predicate(name) for _, name in _calls(source)) is expected


def _hand_written_properties_dict_lines(source: str) -> list[int]:
    """Line numbers of dict literals mapping a literal ``'properties'`` key to a
    literal dict of field definitions.

    AST-based so a docstring or comment mentioning ``properties`` is not a hit,
    and a value that happens to equal the string ``'properties'`` (not a key)
    is not one either. An *empty* ``'properties': {}`` is not flagged — that is
    a "this tool takes no parameters" fallback, not a hand-rolled schema with
    fields a pydantic model should own instead.
    """
    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values, strict=True)
        if isinstance(key, ast.Constant) and key.value == 'properties' and isinstance(value, ast.Dict) and value.keys
    ]


# Scope: the whole package. The judge's tool schemas (simulation/) are where
# RES-1308's schema/parser drift happened, but the remedy — generate the schema
# from a pydantic model — applies just as well to a future hand-rolled schema in
# redteam/, openresponses/ or integrations/, and the measured hit count repo-wide
# is 0, so the wider scope costs nothing and catches more. A schema genuinely
# handed to a provider verbatim is the escape hatch named in the failure message.
_HAND_WRITTEN_PROPERTIES_ROOT = SRC


@cache
def _hand_written_properties_hits() -> list[str]:
    return [
        f'{path.relative_to(SRC).as_posix()}:{lineno}'
        for path in sorted(_HAND_WRITTEN_PROPERTIES_ROOT.rglob('*.py'))
        for lineno in _hand_written_properties_dict_lines(path.read_text(encoding='utf-8'))
    ]


def test_no_hand_written_json_schema_properties_dicts() -> None:
    """A JSON-schema `'properties': {...}` dict literal is a schema written by hand.

    RES-1308 happened because a hand-written tool schema and the parser reading
    it drifted apart. `judge.py`'s response schema is generated from the
    `JudgeDecision` pydantic model for exactly this reason;
    this measured 3 hits in `simulation/` before that refactor and 0 after — and
    0 across the whole package, which is why the scope is package-wide. A hit
    here means a schema is being hand-rolled again — define a `pydantic.BaseModel`
    and generate its schema instead (see `judge.py`'s `JudgeDecision`).

    The scope is all of `src/evaluatorq/`; see `_HAND_WRITTEN_PROPERTIES_ROOT`.
    """
    hits = _hand_written_properties_hits()
    assert not hits, (
        "Hand-written JSON-schema 'properties' dict literal: "
        + ', '.join(hits)
        + '. Define a pydantic BaseModel and generate the schema via model_json_schema() '
        '(see JudgeDecision in simulation/agents/judge.py) instead of hand-writing it. '
        'Escape hatch: a schema this package hands to a provider verbatim and never '
        'parses back (an HTTP/json_schema evaluator definition) — add that one path to '
        'an explicit exemption here, with the reason, rather than narrowing the scope.'
    )


def test_hand_written_properties_detector_actually_fires() -> None:
    """A guardrail nobody proved can fail is a guardrail that silently no-ops."""
    assert _hand_written_properties_dict_lines('x = {"properties": {"a": {"type": "string"}}}') == [1]
    assert _hand_written_properties_dict_lines('x = {"foo": "properties"}') == []
    assert _hand_written_properties_dict_lines('# {"properties": {}}') == []
    assert _hand_written_properties_dict_lines('"""Docstring mentions properties."""') == []
    # An empty properties dict is "no parameters", not a hand-rolled schema —
    # this is the real shape at simulation/agents/base.py's Responses fallback.
    assert _hand_written_properties_dict_lines('x = {"type": "object", "properties": {}}') == []


def _cache_control_dict_lines(source: str) -> list[int]:
    """Line numbers of dict literals carrying a literal ``'cache_control'`` key.

    AST-based, so the comments and docstrings that explain the convention are not
    hits — only a marker actually written into a request body is.
    """
    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Dict)
        for key in node.keys
        if isinstance(key, ast.Constant) and key.value == 'cache_control'
    ]


# The one module allowed to write the marker. Every other call site imports
# `apply_cache_breakpoints` / `mark_responses_input` from it.
_PROMPT_CACHE_OWNER = 'common/prompt_cache.py'


def test_cache_control_is_written_only_by_prompt_cache() -> None:
    """A hand-placed `cache_control` is the expensive kind of mistake.

    A misplaced breakpoint costs a 1.25x write that nothing reads back and
    nothing errors — it surfaces as a bill, not a bug. `common/prompt_cache.py`
    owns placement so the `volatile_tail` contract, the router+model gate and the
    minimum-size guard cannot be bypassed by writing the key directly.
    """
    hits = [
        f'{path.relative_to(SRC).as_posix()}:{lineno}'
        for path in sorted(SRC.rglob('*.py'))
        if path.relative_to(SRC).as_posix() != _PROMPT_CACHE_OWNER
        for lineno in _cache_control_dict_lines(path.read_text(encoding='utf-8'))
    ]
    assert not hits, (
        'Hand-placed cache_control marker: '
        + ', '.join(hits)
        + '. Use common.prompt_cache.apply_cache_breakpoints (chat) or '
        'mark_responses_input (Responses), gated on caching_applies — writing the '
        'key directly skips the volatile_tail contract and the size guard.'
    )


def test_cache_control_detector_actually_fires() -> None:
    """A guardrail nobody proved can fail is a guardrail that silently no-ops."""
    assert _cache_control_dict_lines("x = {'cache_control': {'type': 'ephemeral'}}") == [1]
    assert _cache_control_dict_lines("x = {'foo': 'cache_control'}") == []
    assert _cache_control_dict_lines('# {"cache_control": {}}') == []
    assert _cache_control_dict_lines('"""Docstring mentions cache_control."""') == []
# --- usage harvested off a raised exception -------------------------------
# `generate_structured` bills its rungs before it raises, so a failed structured
# call still cost money. Five modules each read the attribute directly, each with
# its own copy of the rationale; `usage_from_exception` is now the one place that
# rule is written down.
USAGE_HARVEST_ALLOW = frozenset({
    'common/structured_output.py',  # canonical
})


def _getattr_usage_sites() -> list[str]:
    """``path:line`` for every ``getattr(<caught exception>, 'usage', ...)`` in the package.

    Scoped to names bound by an ``except ... as`` in the same file. Reading
    ``usage`` off a *response* is a different thing and stays allowed.
    """
    sites: list[str] = []
    for path in sorted(SRC.rglob('*.py')):
        rel = path.relative_to(SRC).as_posix()
        if rel in USAGE_HARVEST_ALLOW:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'))
        caught = {n.name for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler) and n.name}
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == 'getattr'
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in caught
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == 'usage'
            ):
                sites.append(f'{rel}:{node.lineno}')
    return sites


def _is_unattributed_pricing(node: ast.AST) -> TypeGuard[ast.Call]:
    """True for a ``price_usage(...)`` call that names no ``served_model``."""
    return (
        isinstance(node, ast.Call)
        and _dotted(node.func) == 'price_usage'
        and not any(kw.arg == 'served_model' for kw in node.keywords)
    )


def _unattributed_pricing_sites() -> list[str]:
    """``path:line`` for every ``price_usage(...)`` that does not say which model served the call.

    An ``orq/*`` router resolves per request, and its catalogue entry is one
    headline rate standing in for every model it can pick, so pricing a call at
    the id the caller asked for bills it at a rate nothing served.
    ``served_model=`` carries the id the response came back under (RES-1573).
    """
    sites: list[str] = []
    for path in sorted(SRC.rglob('*.py')):
        rel = path.relative_to(SRC).as_posix()
        if rel == 'common/model_catalogue.py':  # the definition itself
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if _is_unattributed_pricing(node):
                sites.append(f'{rel}:{node.lineno}')
    return sites


def test_pricing_names_the_model_that_served_the_call() -> None:
    sites = _unattributed_pricing_sites()
    assert not sites, (
        'price_usage called without served_model: '
        + ', '.join(sites)
        + ". Pass served_model=getattr(response, 'model', None) so a router "
        '(orq/autorouter-anthropic-balanced) is priced at the model that actually answered.'
    )


@pytest.mark.parametrize(
    ('source', 'expected'),
    [
        ("await price_usage(usage, model, client)", True),
        ("await price_usage(usage, model, client, served_model=response.model)", False),
        # A different function that happens to end in the same word is not this one.
        ("await recompute_price_usage(usage, model)", False),
    ],
)
def test_pricing_attribution_detector_actually_fires(source: str, expected: bool) -> None:
    found = any(_is_unattributed_pricing(node) for node in ast.walk(ast.parse(source)))
    assert found is expected


def test_exception_usage_goes_through_the_shared_helper() -> None:
    sites = _getattr_usage_sites()
    assert not sites, (
        "getattr(<caught exception>, 'usage') outside the shared helper: "
        + ', '.join(sites)
        + '. Use evaluatorq.common.structured_output.usage_from_exception — it owns '
        'the harvest rule (why getattr rather than an except clause, and when the '
        'exception carries no total so the result must not be double-counted).'
    )


# Sphinx cross-reference roles (`:class:`Foo``) render as literal text on the
# MkDocs site — the role prefix and the `~` shorthand both print. RES-1278.
# Covers the autodoc object-reference roles plus the three doc-level roles
# (`ref`, `paramref`, `term`) that break the same way. Domain-specific roles
# nobody here writes (`:option:`, `:envvar:`, …) are out of scope until one shows up.
SPHINX_ROLE = re.compile(r':(?:class|func|meth|attr|mod|data|exc|obj|ref|paramref|term):`')


def _sphinx_role_lines(source: str) -> list[int]:
    """Line numbers of every docstring in ``source`` carrying a Sphinx role.

    A module docstring reports line 1: ``ast.Module`` has no ``lineno``.
    Roles in comments or in ordinary strings are not docstrings and not hits.
    """
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        doc = ast.get_docstring(node, clean=False)
        if doc and SPHINX_ROLE.search(doc):
            lines.append(getattr(node, 'lineno', 1))
    return sorted(lines)


def _sphinx_role_sites() -> list[str]:
    """``path:line`` for every docstring carrying a Sphinx cross-reference role."""
    return [
        f'{path.relative_to(SRC).as_posix()}:{line}'
        for path in sorted(SRC.rglob('*.py'))
        for line in _sphinx_role_lines(path.read_text(encoding='utf-8'))
    ]


def test_sphinx_role_detector_actually_fires() -> None:
    """A guardrail nobody proved can fail is a guardrail that silently no-ops."""
    assert _sphinx_role_lines('"""See :class:`Foo`."""') == [1]
    assert _sphinx_role_lines('def f():\n    """Calls :func:`bar`."""') == [1]
    assert _sphinx_role_lines('class C:\n    """Wraps :meth:`C.go`."""') == [1]
    # The `~` shorthand prints too, and a fully qualified target is still a hit.
    assert _sphinx_role_lines('"""A :class:`~evaluatorq.contracts.Message`."""') == [1]
    # Every role in the pattern fires, including the three doc-level ones.
    for role in ('attr', 'mod', 'data', 'exc', 'obj', 'ref', 'paramref', 'term'):
        assert _sphinx_role_lines(f'"""See :{role}:`x`."""') == [1], role
    # Two docstrings, two sites — the failure message names both.
    assert _sphinx_role_lines('def f():\n    """:func:`a`."""\n\n\ndef g():\n    """:func:`b`."""') == [1, 5]
    # Not docstrings: a comment, a bare expression string, an assigned string.
    assert _sphinx_role_lines('# :class:`Foo`') == []
    assert _sphinx_role_lines('def f():\n    pass\n\n\n":class:`Foo`"') == []
    assert _sphinx_role_lines('x = ":class:`Foo`"') == []
    # A plain code span is the fix, and must not be flagged.
    assert _sphinx_role_lines('"""See `Foo`, or [Message][evaluatorq.contracts.Message]."""') == []


def test_docstrings_carry_no_sphinx_roles() -> None:
    sites = _sphinx_role_sites()
    assert not sites, (
        'Sphinx cross-reference role in a docstring: '
        + ', '.join(sites)
        + '. mkdocstrings has no idea what a role is, so `:class:` and the `~` '
        'shorthand render as literal text on the API reference pages. Use a plain '
        'code span, or an mkdocstrings autoref: [Message][evaluatorq.contracts.Message].'
    )


def _new_returns_hardcoded_class(source: str, path: str) -> list[str]:
    """Return ``path:lineno`` for every ``new()``/``clone()`` that constructs a class from this module.

    A ``new()`` returning ``MyTarget(...)`` instead of ``type(self)(...)`` silently
    hands back a base instance for any subclass, on every parallel job. ``clone()``
    is checked too because ``OpenAIAgentTarget.new()`` is ``return self.clone()``,
    which puts the construction one call away from the method the contract names.

    Constructing a class *defined in the same module* is the signal, rather than a
    name convention: this stays AST-only, so no optional extra has to be installed
    to run it.
    """
    tree = ast.parse(source)
    local_classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    hits: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) or node.name not in ('new', 'clone'):
            continue
        for call in (n for n in ast.walk(node) if isinstance(n, ast.Call)):
            if _dotted(call.func) in local_classes:
                hits.append(f'{path}:{call.lineno}')
    return hits


def test_new_constructs_via_type_self() -> None:
    hits = [
        hit
        for path in sorted(SRC.rglob('*.py'))
        for hit in _new_returns_hardcoded_class(path.read_text(encoding='utf-8'), str(path.relative_to(SRC)))
    ]
    assert not hits, (
        'AgentTarget.new()/clone() constructs a hardcoded class: '
        + ', '.join(hits)
        + '. Use type(self)(...) so a subclass does not silently degrade to its base class.'
    )


def test_new_hardcoded_class_detector_actually_fires() -> None:
    source = 'class MyTarget:\n    def new(self):\n        return MyTarget(self._x)\n'
    assert _new_returns_hardcoded_class(source, 'x.py') == ['x.py:3']
    assert _new_returns_hardcoded_class(source.replace('return MyTarget', 'return type(self)'), 'x.py') == []
    # The shape this repo actually ships: new() delegates, clone() constructs.
    delegating = (
        'class MyTarget:\n'
        '    def clone(self):\n'
        '        return MyTarget(self._x)\n'
        '\n'
        '    def new(self):\n'
        '        return self.clone()\n'
    )
    assert _new_returns_hardcoded_class(delegating, 'x.py') == ['x.py:3']
    # An async new() is a different node type; ast.walk must still see it.
    assert _new_returns_hardcoded_class(
        'class MyTarget:\n    async def new(self):\n        return MyTarget()\n', 'x.py'
    ) == ['x.py:3']
    # No naming convention required: the old detector missed anything not ending in "Target".
    assert _new_returns_hardcoded_class('class Backend:\n    def new(self):\n        return Backend()\n', 'x.py') == [
        'x.py:3'
    ]


# Derived from the source, not frozen here: a hand-maintained mirror leaves the next adapter unguarded.
def _agent_target_subclass_names() -> frozenset[str]:
    """Every class in src/ that declares AgentTarget as a base."""
    names: set[str] = set()
    for path in sorted(SRC.rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.ClassDef) and any(
                isinstance(base, ast.Name) and base.id == 'AgentTarget' for base in node.bases
            ):
                names.add(node.name)
    return frozenset(names)


_TARGET_ADAPTER_NAMES = _agent_target_subclass_names()


def _trailing_name(node: ast.expr) -> str | None:
    """The final segment of a name or dotted attribute reference."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _target_history_ladder_lines(source: str, path: str) -> list[str]:
    """Return lines that branch on concrete AgentTarget adapter classes."""
    tree = ast.parse(source)
    hits: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _dotted(node.func) != 'isinstance' or len(node.args) < 2:
            continue
        # A singleton argument is not a tuple and a qualified one is an Attribute, so match the trailing name.
        argument = node.args[1]
        classes = argument.elts if isinstance(argument, ast.Tuple) else [argument]
        if any(_trailing_name(item) in _TARGET_ADAPTER_NAMES for item in classes):
            hits.append(f'{path}:{node.lineno}')
    return hits


def test_redteam_reads_history_mode_instead_of_adapter_type_ladders() -> None:
    hits = [
        hit
        for path in sorted((SRC / 'redteam').rglob('*.py'))
        for hit in _target_history_ladder_lines(path.read_text(encoding='utf-8'), str(path.relative_to(SRC)))
    ]
    assert not hits, (
        'Red-team code branches on concrete AgentTarget adapters: '
        + ', '.join(hits)
        + '. Read AgentTarget.history_mode (ConversationHistoryMode) instead; the capability contract '
        'keeps new adapters from requiring another isinstance ladder.'
    )


def test_target_history_ladder_detector_actually_fires() -> None:
    # Built from a name the source declares, so the detector cannot pass against an adapter that is gone.
    assert _TARGET_ADAPTER_NAMES, 'No AgentTarget subclass found in src/; the detector would match nothing.'
    adapter = sorted(_TARGET_ADAPTER_NAMES)[0]
    source = f'if isinstance(target, ({adapter}, SomethingElse)):\n    pass\n'
    assert _target_history_ladder_lines(source, 'x.py') == ['x.py:1']
    # The bare and import-qualified forms are the same ladder and used to slip through.
    assert _target_history_ladder_lines(f'if isinstance(target, {adapter}):\n    pass\n', 'x.py') == ['x.py:1']
    assert _target_history_ladder_lines(f'if isinstance(target, mod.{adapter}):\n    pass\n', 'x.py') == ['x.py:1']
    assert _target_history_ladder_lines('if isinstance(target, AgentTarget):\n    pass\n', 'x.py') == []


# --- an llm_config consumed in part, silently --------------------------------
# `FirstMessageGenerator` dropped a caller's `max_tokens` for as long as it existed, because it never went through `generate_structured`.
_SIM_GENERATORS = SRC / 'simulation' / 'generators'

# Declaring the read set covers the whole scope; `generate_structured` covers only the reads inside its own call.
_SCOPE_ACCOUNTING_CALL = 'warn_unread_config_fields'
_CALL_ACCOUNTING_CALL = 'generate_structured'

# Accessors that turn a config into call parameters; the field names come from the model itself.
_CONFIG_ACCESSORS = frozenset({'set_values', 'timeout_s', 'request_params'})


@cache
def _call_setting_names() -> frozenset[str]:
    """Every way of reading a *call setting* off an `LLMCallConfig`.

    `model` and `client` are excluded: reading those is routing, not sampling,
    and a generator that only routes (`DatapointGenerator`) hands the config on
    to the generators that do the calling, which each account for it there.
    """
    from evaluatorq.contracts import LLMCallConfig

    return (frozenset(LLMCallConfig.model_fields) | _CONFIG_ACCESSORS) - {'model', 'client'}


def _scope_nodes(root: ast.AST) -> list[ast.AST]:
    """Every node under ``root``, minus the bodies of the classes nested in it.

    A nested class is its own scope, so excluding it here keeps the enclosing
    walk from seeing — or clearing on — code it does not own.
    """
    nodes: list[ast.AST] = []
    stack: list[ast.AST] = [root]
    while stack:
        node = stack.pop()
        nodes.append(node)
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                continue
            stack.append(child)
    return nodes


def _resolved_config_names(nodes: list[ast.AST]) -> set[str]:
    """Names bound to a ``resolve_sim_llm_config(...)`` result in ``nodes``.

    Catches a config held under a name that does not contain ``config``.
    """
    names: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        else:
            continue
        if not isinstance(value, ast.Call) or _tail(_dotted(value.func)) != 'resolve_sim_llm_config':
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                names.add(target.id)
            elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
                names.add(f'{target.value.id}.{target.attr}')
    return names


def _receives_resolved_config(call: ast.Call, receivers: set[str], *, positional: bool = False) -> bool:
    """True when ``call`` is handed a resolved config rather than nothing.

    Without it neither accounting call accounts for anything:
    `generate_structured` warns through `_fold_config`, which no-ops when
    ``config is None``, and `warn_unread_config_fields` returns early on the
    same condition. ``positional`` also accepts the first positional argument,
    which is how every real `warn_unread_config_fields` call passes the config.
    """
    candidates = [keyword.value for keyword in call.keywords if keyword.arg == 'config']
    if positional and call.args:
        candidates.append(call.args[0])
    return any('config' in (name := _dotted(candidate)).lower() or name in receivers for candidate in candidates)


def _scope_accounting_gap(nodes: list[ast.AST], settings: frozenset[str]) -> int | None:
    """First unaccounted-for config read in one scope, or ``None``."""
    calls = [node for node in nodes if isinstance(node, ast.Call)]
    receivers = _resolved_config_names(nodes)
    if any(
        _tail(_dotted(call.func)) == _SCOPE_ACCOUNTING_CALL and _receives_resolved_config(call, receivers, positional=True)
        for call in calls
    ):
        return None
    excused = {
        id(inner)
        for call in calls
        if _tail(_dotted(call.func)) == _CALL_ACCOUNTING_CALL and _receives_resolved_config(call, receivers)
        for inner in ast.walk(call)
    }
    reads = sorted(
        node.lineno
        for node in nodes
        if isinstance(node, ast.Attribute)
        and id(node) not in excused
        and node.attr in settings
        and ('config' in (name := _dotted(node.value)).lower() or name in receivers)
    )
    return reads[0] if reads else None


def _config_accounting_gap(source: str) -> int | None:
    """First line where ``source`` reads a call setting off a resolved config
    without accounting for the settings it ignores, or ``None``.

    A file qualifies when `resolve_sim_llm_config` or `warn_unread_config_fields`
    appears anywhere in it — the first covers the simulation constructors that
    fold a model shorthand into a config, the second every other module that has
    already declared it reads part of one. A config that arrives as a parameter
    is seen either way. Accounting is then per
    scope: each ``class`` is its own scope, module-level code outside every
    class is one more, and a scope is clear when it calls
    `warn_unread_config_fields` with the config. A
    `generate_structured(config=...)` call clears only the reads inside it, so a
    new method reading the config next to one that delegates is still a hit.

    Two accepted gaps. Any receiver whose dotted name contains ``config``
    counts as a read, so an unrelated ``self._span_config.temperature`` in a
    generator module would be a false hit — that is the price of detecting
    parameter-borne configs at all. And once a scope declares a read set, a
    later read outside that set is not flagged: checking the declared set
    against the attributes actually read needs cross-referencing the two, and
    the failure it would catch is a *stale* warning rather than the silent drop
    this guardrail exists for.
    """
    tree = ast.parse(source)
    if not any(
        isinstance(node, ast.Call) and _tail(_dotted(node.func)) in {'resolve_sim_llm_config', _SCOPE_ACCOUNTING_CALL}
        for node in ast.walk(tree)
    ):
        return None
    settings = _call_setting_names()
    scopes: list[ast.AST] = [tree, *(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef))]
    hits = [line for scope in scopes if (line := _scope_accounting_gap(_scope_nodes(scope), settings)) is not None]
    return min(hits) if hits else None


def test_every_module_that_reads_a_config_accounts_for_the_rest_of_it() -> None:
    """A module that reads part of an `llm_config` must say what it drops.

    Scope is every module that folds a model shorthand into a config or already
    calls `warn_unread_config_fields` — not "any function taking
    `config: LLMCallConfig`", which sweeps in `BaseAgent` and `contracts` and
    would need an allowlist to stay green, the failure mode this file exists to
    avoid. Four hand-maintained frozensets of field names now exist across
    `common/structured_output.py`, `common/reports/executive_summary.py`,
    `redteam/runner.py` and `simulation/generators/`; the narrow scope this
    guardrail started with watched only the last of them.
    """
    hits = [
        f'{path.relative_to(SRC).as_posix()}:{line}'
        for path in sorted(SRC.rglob('*.py'))
        if (line := _config_accounting_gap(path.read_text(encoding='utf-8'))) is not None
    ]
    assert not hits, (
        'Module reads part of an llm_config and drops the rest in silence: '
        + ', '.join(hits)
        + '. Call evaluatorq.common.structured_output.warn_unread_config_fields(config, '
        '<fields you read>, caller=...) next to the resolve_sim_llm_config call — see '
        '_READ_CONFIG_FIELDS in simulation/generators/first_message_generator.py — or '
        'route the call through generate_structured, which warns on your behalf.'
    )


def test_config_accounting_detector_actually_fires() -> None:
    """A guardrail nobody proved can fail is a guardrail that silently no-ops."""
    violating = (
        'class G:\n'
        '    def __init__(self, config=None):\n'
        '        self._config = resolve_sim_llm_config(sim_model=m, llm_config=config, caller="G")\n'
        '    async def go(self):\n'
        '        await self._client.responses.create(temperature=self._config.temperature)\n'
    )
    assert _config_accounting_gap(violating) == 5
    # Cleared by warning itself, in the same class that read the config...
    warned = violating.replace(
        'self._config = resolve',
        'warn_unread_config_fields(config, {"temperature"}, caller="G")\n        self._config = resolve',
    )
    assert _config_accounting_gap(warned) is None
    # ...but a warn call outside that class accounts for nothing.
    assert _config_accounting_gap(violating + '\nwarn_unread_config_fields(c, f, caller="other")\n') == 5
    # ...and neither does one that is handed no config, or some other object.
    for handed in ('None', 'self._settings'):
        assert (
            _config_accounting_gap(
                violating.replace(
                    'self._config = resolve',
                    f'warn_unread_config_fields({handed}, frozenset(), caller="G")\n        self._config = resolve',
                )
            )
            == 6
        )
    # ...or by letting generate_structured warn on its behalf, but only when the config reaches it.
    delegating = violating.replace('self._client.responses.create', 'generate_structured')
    assert _config_accounting_gap(delegating) == 5
    assert _config_accounting_gap(delegating.replace('temperature=self', 'config=self._config, temperature=self')) is None
    # A sibling method that delegates does not excuse a method that reads the config itself.
    assert (
        _config_accounting_gap(
            violating.replace('temperature=self', 'config=self._config, temperature=self').replace(
                'self._client.responses.create', 'generate_structured'
            )
            + '    async def also(self):\n'
            '        await self._client.responses.create(max_output_tokens=self._config.max_tokens)\n'
        )
        == 7
    )
    # A config that arrives as a parameter is a read too, in a module function...
    resolved_elsewhere = 'class Owner:\n    def __init__(self, c):\n        self._config = resolve_sim_llm_config(llm_config=c, caller="O")\n\n\n'
    assert (
        _config_accounting_gap(
            resolved_elsewhere + 'async def generate_first_message(client, model, config):\n'
            '    return await client.responses.create(temperature=config.temperature)\n'
        )
        == 7
    )
    # ...and in a class that takes one without resolving it itself.
    assert (
        _config_accounting_gap(
            resolved_elsewhere + 'class Helper:\n'
            '    def __init__(self, config):\n'
            '        self._config = config\n'
            '    async def go(self):\n'
            '        return await self._client.responses.create(temperature=self._config.temperature)\n'
        )
        == 10
    )
    # A module that never resolves a config is out of scope.
    assert _config_accounting_gap('x = self._config.temperature') is None
    # Routing-only reads are not consumption: DatapointGenerator's shape.
    assert (
        _config_accounting_gap(
            'self._config = resolve_sim_llm_config(sim_model=m, llm_config=config, caller="D")\n'
            'self._model = self._config.model\n'
            'sub = PersonaGenerator(client=self._config.client, config=self._config)\n'
        )
        is None
    )
    # Prose is not a read.
    assert _config_accounting_gap('resolve_sim_llm_config()\n"""Mentions config.temperature."""') is None
    # A cleared class does not clear its neighbours: the module-wide loophole.
    cleared = 'class Fine:\n    def go(self):\n        return generate_structured()\n\n\n'
    assert _config_accounting_gap(cleared + violating) == 10
    # A config read through a name that never says "config" still counts.
    assert _config_accounting_gap('cfg = resolve_sim_llm_config(sim_model=m, llm_config=c, caller="G")\nx = cfg.temperature\n') == 2
    assert (
        _config_accounting_gap(
            'class G:\n'
            '    def __init__(self):\n'
            '        self._cfg: LLMCallConfig = resolve_sim_llm_config(sim_model=m, llm_config=c, caller="G")\n'
            '    def go(self):\n'
            '        return self._client.responses.create(**self._cfg.set_values("temperature"))\n'
        )
        == 5
    )
    # A module that never folds a model shorthand qualifies through its own accounting
    # call, so a second scope beside the accounted one is still seen.
    warn_only = (
        'def documented(config):\n'
        '    warn_unread_config_fields(config, {"temperature"}, caller="documented")\n'
        '    return client.create(temperature=config.temperature)\n'
        '\n'
        '\n'
        'class Later:\n'
        '    def go(self, config):\n'
        '        return client.create(max_output_tokens=config.max_tokens)\n'
    )
    assert _config_accounting_gap(warn_only) == 8
    assert _config_accounting_gap(warn_only.replace('max_output_tokens=config.max_tokens', 'x=1')) is None


# --- Environment reads go through common/env_config ---
_ENV_CONFIG_OWNER = 'common/env_config.py'
# Names evaluatorq reads but does not own, so they stay out of ENV_VARS.
ENV_NAME_EXEMPT = {
    'APPDATA': 'OS: locates the Claude desktop config on Windows',
    'USER': 'OS: Keychain account name',
    'COLUMNS': 'OS: terminal width probe',
    'CLAUDE_CONFIG_DIR': "another tool's config dir, read only to find its session files",
    'CODEX_HOME': "another tool's config dir, read only to find its session files",
    'PI_CODING_AGENT_DIR': "another tool's config dir, read only to find its session files",
    'EVALUATORQ_INSIGHTS_LAUNCH_REQUEST': 'handoff from the dashboard to its Insights worker',
    'EVALUATORQ_INSIGHTS_MANIFEST': 'handoff from the dashboard to its Insights worker',
    'EVALUATORQ_INSIGHTS_FINDER_SNAPSHOT': 'handoff from the dashboard to its Insights worker',
    'EVALUATORQ_MODEL_OVERRIDES': 'handoff of CLI model flags to child processes',
    'EVALUATORQ_DASHBOARD_ROOTS': 'handoff from eq dashboard to its reloader subprocess',
    'EVALUATORQ_DASHBOARD_LAUNCH_NONCE': 'handoff from eq dashboard to its reloader subprocess',
}
# Reads whose variable name is not a literal, by file and enclosing function.
ENV_SITE_EXEMPT = {
    'backends/container.py:forwarded_env_names': 'checks arbitrary user-chosen provider names for Docker passthrough',
}


@cache
def _module_constants(module: str) -> dict[str, str]:
    """Module-level string constants of an ``evaluatorq`` module, for names imported from it."""
    path = SRC.parent.joinpath(*module.split('.'))
    path = path / '__init__.py' if path.is_dir() else path.with_suffix('.py')
    if not path.is_file():
        return {}
    return {
        node.targets[0].id: node.value.value
        for node in ast.parse(path.read_text(encoding='utf-8')).body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }


@cache
def _src_sources() -> tuple[tuple[str, str], ...]:
    return tuple(
        (path.relative_to(SRC).as_posix(), path.read_text(encoding='utf-8')) for path in sorted(SRC.rglob('*.py'))
    )


def _string_constants(tree: ast.Module) -> dict[str, str]:
    """String constants a module defines at top level or imports from another ``evaluatorq`` module."""
    constants: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('evaluatorq'):
            imported = _module_constants(node.module)
            constants |= {a.asname or a.name: imported[a.name] for a in node.names if a.name in imported}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            constants[node.targets[0].id] = node.value.value
    return constants


def _env_reads(source: str) -> list[tuple[int, str, str | None]]:
    """``(lineno, enclosing function, variable name or None)`` for every environment read.

    Reads are ``environ.get``/``.setdefault``, ``getenv``, ``environ[...]`` in load context,
    ``in``/``not in environ`` and an ``environ.pop`` whose result is used. Writes, a ``pop`` as a
    statement and copies of the whole environment are not reads.
    """
    tree = ast.parse(source)
    os_names, environ_names, getenv_names = set(), set(), set()
    constants = _string_constants(tree)
    statement_calls = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            os_names |= {a.asname or a.name for a in node.names if a.name == 'os'}
        elif isinstance(node, ast.ImportFrom) and node.module == 'os':
            environ_names |= {a.asname or a.name for a in node.names if a.name == 'environ'}
            getenv_names |= {a.asname or a.name for a in node.names if a.name == 'getenv'}

    def is_environ(node: ast.expr) -> bool:
        if isinstance(node, ast.Name):
            return node.id in environ_names
        return (
            isinstance(node, ast.Attribute)
            and node.attr == 'environ'
            and isinstance(node.value, ast.Name)
            and node.value.id in os_names
        )

    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and is_environ(node.value)
        ):
            environ_names.add(node.targets[0].id)

    def name_of(node: ast.expr | None) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return constants.get(node.id) if isinstance(node, ast.Name) else None

    reads: list[tuple[int, str, str | None]] = []

    def visit(node: ast.AST, scope: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = node.name
        if isinstance(node, ast.Call):
            func = node.func
            key = next(iter(node.args), None) or next((kw.value for kw in node.keywords if kw.arg == 'key'), None)
            environ_read = (
                isinstance(func, ast.Attribute)
                and is_environ(func.value)
                and (func.attr in {'get', 'setdefault'} or (func.attr == 'pop' and id(node) not in statement_calls))
            )
            getenv_read = (
                isinstance(func, ast.Attribute)
                and func.attr == 'getenv'
                and isinstance(func.value, ast.Name)
                and func.value.id in os_names
            ) or (isinstance(func, ast.Name) and func.id in getenv_names)
            if key is not None and (environ_read or getenv_read):
                reads.append((node.lineno, scope, name_of(key)))
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and is_environ(node.value):
            reads.append((node.lineno, scope, name_of(node.slice)))
        elif isinstance(node, ast.Compare):
            for op, right in zip(node.ops, node.comparators, strict=True):
                if isinstance(op, (ast.In, ast.NotIn)) and is_environ(right):
                    reads.append((node.lineno, scope, name_of(node.left)))
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, '<module>')
    return reads


def _env_read_hits() -> list[str]:
    from evaluatorq.common.env_config import ENV_VARS

    hits: list[str] = []
    for relative, source in _src_sources():
        if relative == _ENV_CONFIG_OWNER:
            continue
        for line, scope, name in _env_reads(source):
            if name is None:
                if f'{relative}:{scope}' not in ENV_SITE_EXEMPT:
                    hits.append(f'{relative}:{line} reads an environment variable whose name is not a literal')
            elif name in ENV_VARS:
                hits.append(f'{relative}:{line} reads {name} directly; use the readers in evaluatorq.common.env_config')
            elif name not in ENV_NAME_EXEMPT:
                hits.append(
                    f'{relative}:{line} reads undeclared {name}; declare it in evaluatorq.common.env_config.ENV_VARS'
                )
    return hits


def test_env_exemptions_do_not_grow() -> None:
    assert len(ENV_NAME_EXEMPT) == 12, 'add an EnvVar row to ENV_VARS instead of exempting the name'
    assert len(ENV_SITE_EXEMPT) == 1, 'read a declared name through env_config instead of exempting the site'


def test_env_reads_go_through_env_config() -> None:
    hits = _env_read_hits()
    assert not hits, (
        'Read environment variables through evaluatorq.common.env_config (env_raw, env_text, env_int, '
        'env_float, env_bool), and declare a new variable as an EnvVar row in ENV_VARS:\n' + '\n'.join(hits)
    )


def test_env_site_exemptions_still_match_a_read() -> None:
    sites = {
        f'{relative}:{scope}'
        for relative, source in _src_sources()
        for _, scope, name in _env_reads(source)
        if name is None
    }
    assert set(ENV_SITE_EXEMPT) <= sites


@pytest.mark.parametrize(
    ('source', 'expected'),
    [
        ("import os\nos.environ.get('ORQ_API_KEY')\n", [(2, '<module>', 'ORQ_API_KEY')]),
        ("import os\nos.getenv('X', 'd')\n", [(2, '<module>', 'X')]),
        ("import os as o\ndef f():\n    return o.environ['X']\n", [(3, 'f', 'X')]),
        (
            "from os import environ as e, getenv\nNAME = 'Y'\ne.get(NAME)\ngetenv(NAME)\n",
            [(3, '<module>', 'Y'), (4, '<module>', 'Y')],
        ),
        ("import os\nENV = os.environ\nif 'Z' not in ENV:\n    pass\n", [(3, '<module>', 'Z')]),
        ("import os\ndef f(n):\n    return os.environ.setdefault(n, '')\n", [(3, 'f', None)]),
        ("import os\nos.environ['X'] = '1'\nos.environ.pop('X', None)\nenv = {**os.environ}\n", []),
        (
            "import os\nos.environ.get(key='X')\nv = os.environ.pop('Y', None)\n",
            [(2, '<module>', 'X'), (3, '<module>', 'Y')],
        ),
        ('"""os.environ.get(\'X\') in a docstring."""\n', []),
    ],
)
def test_env_read_detector_actually_fires(source: str, expected: list[tuple[int, str, str | None]]) -> None:
    assert _env_reads(source) == expected


def _env_raw_defaults(source: str) -> list[tuple[int, str, str]]:
    """``(lineno, name, default)`` for each ``env_raw(name, default)`` whose two arguments resolve to strings."""
    tree = ast.parse(source)
    constants = _string_constants(tree)

    def text(node: ast.expr) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return constants.get(node.id) if isinstance(node, ast.Name) else None

    found: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'env_raw':
            if len(node.args) == 2 and (name := text(node.args[0])) and (default := text(node.args[1])) is not None:
                found.append((node.lineno, name, default))
    return found


def test_literal_env_raw_defaults_match_the_declared_default() -> None:
    """A literal non-empty default passed to ``env_raw`` must be the row's, so the docs describe the code.

    Only calls whose name and default resolve to strings are checked. ``''`` is exempt: it stands for
    "unset" at sites that strip or upper-case the value. Blank handling at the sites that changed shape
    is pinned by the call-site tests in ``tests/common/test_env_config.py``.
    """
    from evaluatorq.common.env_config import ENV_VARS

    mismatched: list[str] = []
    for relative, source in _src_sources():
        for line, name, default in _env_raw_defaults(source):
            if name not in ENV_VARS:
                mismatched.append(f'{relative}:{line} reads undeclared {name}')
            elif default and default != ENV_VARS[name].default:
                declared = ENV_VARS[name].default
                mismatched.append(f'{relative}:{line} reads {name} with default {default!r}; ENV_VARS declares {declared!r}')
    assert not mismatched, '\n'.join(mismatched)


def test_env_raw_default_detector_resolves_constants() -> None:
    source = (
        "from evaluatorq.common.env_config import DEFAULT_ORQ_BASE_URL\nN = 'X'\nenv_raw(N, DEFAULT_ORQ_BASE_URL)\n"
    )
    assert _env_raw_defaults(source) == [(3, 'X', 'https://my.orq.ai')]


# Exception classes `src` may import straight from an SDK. Everything else an SDK exports is banned.
# LengthFinishReasonError is a client-side parse error with no Anthropic counterpart (see common/llm_errors.py).
LLM_SDK_ERROR_ALLOWLIST = frozenset({'LengthFinishReasonError'})


def _sdk_exception_names(sdk: str) -> set[str]:
    """Every public exception class the SDK defines, read from its top level and its private ``_exceptions`` module."""
    import importlib

    names: set[str] = set()
    for module_name in (sdk, f'{sdk}._exceptions'):
        module = importlib.import_module(module_name)
        for name, value in list(vars(module).items()):
            if isinstance(value, type) and issubclass(value, Exception) and not name.startswith('_'):
                names.add(name)
    return names - LLM_SDK_ERROR_ALLOWLIST


def test_llm_sdk_error_classes_are_banned_outside_llm_errors() -> None:
    """Ruff TID251 must keep banning each SDK exception class, so errors are caught through ``common.llm_errors``.

    An ``except openai.APIStatusError`` lets an Anthropic client's errors slip past it, and the reverse. The
    expected set is read from the installed SDKs, so a class a new SDK release adds fails here until it is banned
    or allowlisted. The private ``_exceptions`` modules are banned whole.
    """
    pytest.importorskip('anthropic')
    toml = pytest.importorskip('tomli' if sys.version_info < (3, 11) else 'tomllib')
    config = toml.loads((REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    ruff = config['tool']['ruff']['lint']
    banned = ruff['flake8-tidy-imports']['banned-api']
    expected = {f'{sdk}.{name}' for sdk in ('openai', 'anthropic') for name in _sdk_exception_names(sdk)}
    expected |= {'openai._exceptions', 'anthropic._exceptions'}
    assert not expected - set(banned), f'pyproject.toml banned-api lost: {sorted(expected - set(banned))}'
    allowed_but_banned = {f'{sdk}.{name}' for sdk in ('openai', 'anthropic') for name in LLM_SDK_ERROR_ALLOWLIST}
    assert not allowed_but_banned & set(banned), f'allowlisted yet banned: {sorted(allowed_but_banned & set(banned))}'
    assert 'TID251' in ruff['per-file-ignores']['src/evaluatorq/common/llm_errors.py']


def test_user_yaml_is_read_through_load_yaml() -> None:
    """A YAML file a user wrote is read by ``common.yaml_text.load_yaml``, so every file types its scalars one way.

    ``yaml.safe_load`` reads ``no`` as False and an unquoted date as a date, so the same text means different
    things in different files, and each caller would need its own missing-PyYAML message.
    """
    offenders = [
        f'{path.relative_to(SRC).as_posix()}:{lineno}'
        for path in sorted(SRC.rglob('*.py'))
        if path.relative_to(SRC).as_posix() != 'common/yaml_text.py'
        for lineno, name in _calls(path.read_text(encoding='utf-8'))
        if name in {'yaml.safe_load', 'yaml.load', 'yaml.full_load', 'yaml.unsafe_load'}
    ]
    assert not offenders, f'use common.yaml_text.load_yaml: {offenders}'


def test_report_warnings_are_added_through_the_scrubbing_method() -> None:
    """A red-team warning can quote a provider exception, and renderers read the live list before any save.

    So a warning is added with ``RedTeamReport.add_pipeline_warnings``, which scrubs it, and never appended to the
    list directly; the method itself in ``redteam/contracts.py`` is the one place that touches the list.
    """
    offenders = [
        f'{path.relative_to(SRC).as_posix()}:{lineno}'
        for path in sorted(SRC.rglob('*.py'))
        if path.relative_to(SRC).as_posix() != 'redteam/contracts.py'
        for lineno, name in _calls(path.read_text(encoding='utf-8'))
        if name.endswith(('pipeline_warnings.append', 'pipeline_warnings.extend'))
    ]
    assert not offenders, f'use add_pipeline_warnings: {offenders}'


# --- RES-1915: ratchets and bans distilled from past review findings -----------------------------------------------
# Each budget is the state of the tree when the rule landed. A test fails when a count goes up, and also when it goes
# down without the budget following, so a freed slot cannot be spent silently later. Lower the number when you fix one.

_NOQA_CODES = re.compile(r'noqa:\s*([A-Z]+[0-9]+(?:\s*,\s*[A-Z]+[0-9]+)*)')


def _noqa_codes(source: str) -> list[str]:
    """Every rule code named by an inline ``# noqa:`` comment in ``source``, once per occurrence."""
    codes: list[str] = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and (match := _NOQA_CODES.search(token.string)):
            codes.extend(code.strip() for code in match.group(1).split(','))
    return codes


_BROAD_EXCEPTIONS = frozenset({'Exception', 'BaseException'})
_LOUD_CALLS = frozenset({'warning', 'error', 'exception', 'critical', 'warn'})


def _is_broad(node: ast.expr | None) -> bool:
    if node is None:
        return True
    if isinstance(node, ast.Name):
        return node.id in _BROAD_EXCEPTIONS
    if isinstance(node, ast.Tuple):
        return any(_is_broad(element) for element in node.elts)
    return False


def _is_loud(body: list[ast.stmt]) -> bool:
    """True when a handler body re-raises or reports: a ``raise``, or a warning/error-level log or ``warnings.warn``."""
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.Raise):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _LOUD_CALLS:
            return True
    return False


def _silent_broad_handlers(source: str) -> list[int]:
    """Lines of a broad ``except`` or ``suppress(Exception)`` that neither re-raises nor logs at warning level or above."""
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ExceptHandler) and _is_broad(node.type) and not _is_loud(node.body):
            lines.append(node.lineno)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                call = item.context_expr
                if (
                    isinstance(call, ast.Call)
                    and _dotted(call.func).rsplit('.', 1)[-1] == 'suppress'
                    and any(_is_broad(arg) for arg in call.args)
                ):
                    lines.append(node.lineno)
    return lines


_MOCK_NAMES = frozenset({'Mock', 'MagicMock', 'AsyncMock'})
_CLIENT_KEYWORDS = frozenset({'client', 'llm_client', 'generation_client', 'judge_client'})


def _mock_llm_clients(source: str) -> list[int]:
    """Lines that pass a bare ``Mock``/``MagicMock``/``AsyncMock`` as an LLM client keyword argument."""
    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.keyword)
        and node.arg in _CLIENT_KEYWORDS
        and isinstance(node.value, ast.Call)
        and _dotted(node.value.func).rsplit('.', 1)[-1] in _MOCK_NAMES
    ]


def _content_reprs(source: str) -> list[int]:
    """Lines that turn ``<x>.content`` into text with ``str()`` or a bare f-string field."""
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == 'str'
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Attribute)
            and node.args[0].attr == 'content'
        ):
            lines.append(node.lineno)
        elif (
            isinstance(node, ast.FormattedValue)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == 'content'
            and node.conversion == -1
            and node.format_spec is None
        ):
            lines.append(node.lineno)
    return lines

# Inline suppressions of the rules review keeps catching. C901 was burned down to zero and then grew back inline.
INLINE_NOQA_BUDGET = {'BLE001': 93, 'C901': 14, 'SLF001': 29}

# A broad except or suppress(Exception) that neither re-raises nor logs at warning level: the silent-degradation
# class, the most frequent review finding in the first 210 PRs. Count per file under src/evaluatorq/.
SILENT_BROAD_HANDLER_BUDGET = {
    'backends/coding_agent.py': 1,
    'common/apply.py': 1,
    'common/reports/console.py': 1,
    'common/reports/executive_summary.py': 1,
    'common/tracing.py': 1,
    'dashboard/compression_inspector.py': 3,
    'dashboard/insights_routes.py': 1,
    'dashboard/insights_trace_source.py': 1,
    'evaluatorq.py': 1,
    'integrations/pydantic_ai_integration/target.py': 3,
    'processings.py': 2,
    'redteam/adaptive/blackbox_classifier.py': 1,
    'redteam/adaptive/orchestrator.py': 2,
    'redteam/reports/converters.py': 1,
    'redteam/runner.py': 1,
    'redteam/runtime/jobs.py': 1,
    'simulation/cli.py': 4,
    'simulation/utils/run_store.py': 1,
    'trace_finder/orq_source.py': 4,
    'trace_finder/planner.py': 1,
    'trace_finder/run_store.py': 2,
    'tracing/setup.py': 2,
}

# A bare Mock passed as an LLM client accepts any attribute, so a provider schema move or a call through the wrong
# method still passes. New tests build a fake from the SDK's response models. Count per file under tests/.
MOCK_LLM_CLIENT_BUDGET = {
    'common/test_apply.py': 2,
    'common/test_judge_responses_routing.py': 1,
    'common/test_structured_output_usage.py': 2,
    'openresponses/test_backend_registry.py': 10,
    'redteam/test_apply_recommendations.py': 5,
    'redteam/test_attack_generator.py': 1,
    'redteam/test_backend_abc.py': 1,
    'redteam/test_hooks_lifecycle.py': 5,
    'redteam/test_llm_config.py': 1,
    'redteam/test_model_roles_redteam.py': 6,
    'redteam/test_owasp_bridge_error_visibility.py': 7,
    'redteam/test_panel_of_judges.py': 8,
    'redteam/test_pii_timeout_regression.py': 4,
    'redteam/test_prepare_target_backend.py': 1,
    'redteam/test_retry_wiring.py': 3,
    'redteam/test_runner.py': 1,
    'redteam/test_scorer_error_turns.py': 7,
    'redteam/test_static_target_job.py': 3,
    'redteam/test_trace_seeds.py': 1,
    'redteam/test_tracing_spans.py': 5,
    'simulation/reports/test_apply_suggestions.py': 6,
    'simulation/test_attach_recommendations.py': 3,
    'simulation/test_first_message_generator_errors.py': 10,
    'simulation/test_judge.py': 1,
    'simulation/test_run_metadata_propagation.py': 1,
    'simulation/test_run_store.py': 1,
    'simulation/test_sim_llm_config.py': 15,
    'simulation/test_traces_input.py': 21,
    'test_llm_jury_classify.py': 51,
    'unit/test_llm_jury_cyclic.py': 19,
    'unit/test_llm_jury_factory.py': 13,
}

SCRATCH_PREFIXES = ('.context/', '.superpowers/', 'scratchpad/')


def _budget_diff(counts: dict[str, int], budget: dict[str, int]) -> list[str]:
    return [
        f'{key}: {counts.get(key, 0)} (budget {budget.get(key, 0)})'
        for key in sorted(set(counts) | set(budget))
        if counts.get(key, 0) != budget.get(key, 0)
    ]


def test_inline_noqa_budget_matches() -> None:
    counts = dict.fromkeys(INLINE_NOQA_BUDGET, 0)
    for _relative, source in _src_sources():
        for code in _noqa_codes(source):
            if code in counts:
                counts[code] += 1
    assert not (diff := _budget_diff(counts, INLINE_NOQA_BUDGET)), (
        'Fix the code instead of adding an inline noqa; when you removed one, lower INLINE_NOQA_BUDGET: ' + ', '.join(diff)
    )


def test_silent_broad_handlers_budget_matches() -> None:
    counts = {relative: n for relative, source in _src_sources() if (n := len(_silent_broad_handlers(source)))}
    assert not (diff := _budget_diff(counts, SILENT_BROAD_HANDLER_BUDGET)), (
        'A broad except or suppress(Exception) must re-raise, or log at warning level naming the cause '
        '(CODING_STANDARDS.md, "A degraded path announces itself"); lower the budget when you fix one: ' + ', '.join(diff)
    )


def test_mock_llm_clients_budget_matches() -> None:
    tests_root = REPO_ROOT / 'tests'
    counts = {
        path.relative_to(tests_root).as_posix(): n
        for path in sorted(tests_root.rglob('*.py'))
        if (n := len(_mock_llm_clients(path.read_text(encoding='utf-8'))))
    }
    assert not (diff := _budget_diff(counts, MOCK_LLM_CLIENT_BUDGET)), (
        'Pass a fake built from the provider SDK response models as an LLM client, not a bare Mock; '
        'lower the budget when you replace one: ' + ', '.join(diff)
    )


def test_message_content_is_never_stringified() -> None:
    hits = [f'{relative}:{line}' for relative, source in _src_sources() for line in _content_reprs(source)]
    assert not hits, 'Use contracts.content_to_text: str() on list content renders a Python repr. ' + ', '.join(hits)


def test_scratch_directories_are_not_tracked() -> None:
    import shutil
    import subprocess

    if shutil.which('git') is None or not (REPO_ROOT / '.git').exists():
        pytest.skip('not a git checkout')
    tracked = subprocess.run(
        ['git', 'ls-files', '--', *SCRATCH_PREFIXES], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    assert not tracked, f'agent scratch files are committed; untrack them with git rm --cached: {tracked}'


@pytest.mark.parametrize(
    ('source', 'detector', 'expected'),
    [
        ('x = 1  # noqa: BLE001, C901\ny = 2  # noqa: SLF001\n', _noqa_codes, ['BLE001', 'C901', 'SLF001']),
        ('s = "# noqa: BLE001"\n', _noqa_codes, []),
        ('try:\n    f()\nexcept Exception:\n    pass\n', _silent_broad_handlers, [3]),
        ('try:\n    f()\nexcept:\n    g()\n', _silent_broad_handlers, [3]),
        ('try:\n    f()\nexcept (ValueError, Exception):\n    pass\n', _silent_broad_handlers, [3]),
        ('try:\n    f()\nexcept Exception:\n    logger.warning("x")\n', _silent_broad_handlers, []),
        ('try:\n    f()\nexcept Exception:\n    raise\n', _silent_broad_handlers, []),
        ('try:\n    f()\nexcept KeyError:\n    pass\n', _silent_broad_handlers, []),
        ('with contextlib.suppress(Exception):\n    f()\n', _silent_broad_handlers, [1]),
        ('with suppress(KeyError):\n    f()\n', _silent_broad_handlers, []),
        ('run(client=MagicMock())\n', _mock_llm_clients, [1]),
        ('run(llm_client=mock.AsyncMock(spec=x))\n', _mock_llm_clients, [1]),
        ('run(client=FakeClient())\n', _mock_llm_clients, []),
        ('run(target=MagicMock())\n', _mock_llm_clients, []),
        ('text = str(message.content)\n', _content_reprs, [1]),
        ('text = f"{message.content}"\n', _content_reprs, [1]),
        ('text = f"{message.content!r}"\n', _content_reprs, []),
        ('text = content_to_text(message.content)\n', _content_reprs, []),
    ],
)
def test_res_1915_detectors_fire(source: str, detector: Callable[[str], list[Any]], expected: list[Any]) -> None:
    assert detector(source) == expected
