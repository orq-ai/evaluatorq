import hashlib
import json
import logging
import os
import re
import socket
import sys
import threading
import traceback
import typing
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

from evaluatorq.common import model_catalogue as _model_catalogue
from evaluatorq.common.judge import reset_responses_rejectors
from evaluatorq.common.llm_call import reset_reasoning_rejectors
from evaluatorq.common.llm_client import LLM_CREDENTIAL_KEYS
from evaluatorq.common.model_catalogue import clear_model_overrides, reset_catalogue_cache
from evaluatorq.common.model_roles import ROLE_ENV, set_cli_models
# CrewAI starts import-time Scarf tracking unless telemetry is disabled.
os.environ['CREWAI_DISABLE_TELEMETRY'] = 'true'

# Hypothesis profiles for the property tests. `fast` (the default, used locally and on PR CI) runs a small,
# derandomized example set so a run is reproducible and cheap; it writes no example database, so a failure
# seen once is not silently replayed elsewhere. `ci-deep` explores far more random examples for a scheduled
# run: `HYPOTHESIS_PROFILE=ci-deep uv run pytest -m 'not integration' -k properties`.
settings.register_profile(
    'fast',
    max_examples=60,
    derandomize=True,
    database=None,
    deadline=None,  # wall-clock deadlines flake on a loaded CI runner; pytest-timeout bounds a hang
    suppress_health_check=[HealthCheck.too_slow],
    print_blob=True,
)
settings.register_profile('ci-deep', parent=settings.get_profile('fast'), max_examples=1000, derandomize=False)
settings.load_profile(os.environ.get('HYPOTHESIS_PROFILE', 'fast'))


REPLAY_PLACEHOLDER_KEY = "replay-placeholder-key"
"""The ORQ_API_KEY a cassette replay runs with; a real key is only read when recording."""

# Request headers VCR drops before a cassette is written: credentials and
# identity, so no recording can hold a key, and client-version and trace headers,
# which only add churn on every SDK upgrade.
_VCR_FILTERED_REQUEST_HEADERS = [
    "authorization",
    "api-key",
    "x-api-key",
    "cookie",
    "openai-organization",
    "openai-project",
    "x-stainless-arch",
    "x-stainless-os",
    "x-stainless-runtime-version",
    "x-stainless-package-version",
    "x-stainless-lang",
    "x-stainless-runtime",
    "x-stainless-async",
    "x-stainless-retry-count",
    "x-stainless-read-timeout",
    "user-agent",
    "traceparent",
    "tracestate",
]

# Response headers a cassette keeps. Everything else (cookies, request and trace
# ids that point into the recording workspace, rate-limit counters) is dropped.
_VCR_KEPT_RESPONSE_HEADERS = {"content-type"}

# Request-body keys that legitimately differ between the recording and a replay:
# run-scoped metadata and the conversation thread id are generated per run.
_VOLATILE_BODY_KEYS = ("metadata", "thread")


def _is_recording(request: pytest.FixtureRequest) -> bool:
    """True when a ``vcr``-marked test runs with a record mode that talks to the real API."""
    if not request.node.get_closest_marker("vcr"):
        return False
    return request.config.getoption("--record-mode", default="none") not in (None, "none")


# Response-body fields that identify the recording account or point into its
# workspace. They are replaced with fixed stand-ins of the same shape, so the
# parsing code that reads them stays covered by the replay.
_SCRUBBED_RESPONSE_FIELDS = {
    "safety_identifier": "scrubbed-safety-identifier",
    "telemetry": {"trace_id": "0" * 32, "span_id": "0" * 16},
}


def _scrub_response(response: dict[str, typing.Any]) -> dict[str, typing.Any]:
    response["headers"] = {
        name: value for name, value in response["headers"].items() if name.lower() in _VCR_KEPT_RESPONSE_HEADERS
    }
    body = response.get("body", {}).get("string")
    if body:
        text = body.decode("utf-8") if isinstance(body, bytes) else body
        try:
            parsed = json.loads(text)
        except ValueError:
            return response
        if isinstance(parsed, dict):
            for key, stand_in in _SCRUBBED_RESPONSE_FIELDS.items():
                if parsed.get(key) is not None:
                    parsed[key] = stand_in
            scrubbed = json.dumps(parsed)
            # VCR also runs this hook on playback, where the body is bytes again.
            response["body"]["string"] = scrubbed.encode("utf-8") if isinstance(body, bytes) else scrubbed
    return response


def _comparable_body(body: bytes | str | None) -> object:
    if not body:
        return None
    text = body.decode("utf-8") if isinstance(body, bytes) else body
    try:
        parsed = json.loads(text)
    except ValueError:
        return text
    if isinstance(parsed, dict):
        for key in _VOLATILE_BODY_KEYS:
            parsed.pop(key, None)
    return parsed


def _json_body_matcher(r1, r2) -> None:
    """Match a replayed request to a recorded one on its JSON body, minus run-scoped keys.

    The default VCR matchers stop at the URL, so a request whose shape changed
    would still replay the old answer. Matching the body is what makes a replay
    fail when the code under test starts sending something different.
    """
    left, right = _comparable_body(r1.body), _comparable_body(r2.body)
    assert left == right, f"request body differs from the recording:\n{left!r}\n!=\n{right!r}"


def pytest_configure(config):
    # Checked here, before any test runs: ``rewrite`` deletes a cassette when its
    # test starts, and without a key the new recording would hold a 401 that every
    # replay then checks the code against.
    if config.getoption("--record-mode", default="none") not in (None, "none") and not os.environ.get("ORQ_API_KEY"):
        raise pytest.UsageError("Recording cassettes needs a real ORQ_API_KEY in the environment.")


def pytest_recording_configure(config, vcr):
    vcr.register_matcher("json_body", _json_body_matcher)


@pytest.fixture(scope="module")
def vcr_config():
    """Shared VCR settings for every ``@pytest.mark.vcr`` test.

    Cassettes replay with ``--record-mode=none`` (the default), so CI needs no
    key and no network. Re-record with ``--record-mode=rewrite`` and a real
    ``ORQ_API_KEY``; see CONTRIBUTING.md.
    """
    return {
        "filter_headers": _VCR_FILTERED_REQUEST_HEADERS,
        "before_record_response": _scrub_response,
        "decode_compressed_response": True,
        "match_on": ["method", "scheme", "host", "port", "path", "query", "json_body"],
    }


class LeakedNetworkCall(AssertionError):
    """A unit test tried to open a connection to a real host."""


def _is_loopback(address: object) -> bool:
    """True for localhost targets, which tests legitimately use for fake servers."""
    if not isinstance(address, tuple) or not address:
        return False
    host = str(address[0])
    return host in {"127.0.0.1", "::1", "localhost", "0.0.0.0"}


@pytest.fixture(autouse=True)
def _restore_environ():
    """Undo every environment change a test makes, including ones code under test makes directly.

    `eq dashboard` exports its roots for the reload worker and `.env` loading sets variables
    without a monkeypatch, so without this a variable from one test reached whichever test the
    worker ran next.
    """
    saved = dict(os.environ)
    yield
    for name in set(os.environ) - set(saved):
        del os.environ[name]
    for name, value in saved.items():
        if os.environ.get(name) != value:
            os.environ[name] = value


def _loguru_to_current_stderr(message) -> None:
    sys.stderr.write(message)  # looked up per message, so capsys and capfd see it


def _reset_loguru() -> None:
    """Put Loguru back to one known sink: everything at DEBUG and above to whatever `sys.stderr` is now."""
    from loguru import logger as loguru_logger

    loguru_logger.remove()
    loguru_logger.add(_loguru_to_current_stderr, level="DEBUG")
    loguru_logger.enable("evaluatorq")


@pytest.fixture(autouse=True)
def _restore_logging_config():
    """Start and end every test with the same logging setup, so a CLI test cannot change what a later test sees.

    The CLIs set the `evaluatorq` stdlib logger's level and handlers, call `logger.remove()` on
    Loguru (dropping every sink, the default one included), and the red-team progress display
    disables `evaluatorq` in Loguru while it runs. Left in place, a `-q` CLI test silenced every
    WARNING a later test asserted on. Loguru cannot list its sinks, so it is reset to a fixed
    baseline rather than restored; stdlib loggers created during the test go back to defaults.
    """
    logging.getLogger("evaluatorq")  # the CLIs configure it; make sure it is in the snapshot even before first use

    def evaluatorq_loggers() -> dict[str, logging.Logger]:
        return {
            name: item
            for name, item in list(logging.Logger.manager.loggerDict.items())
            if isinstance(item, logging.Logger) and (name == "evaluatorq" or name.startswith("evaluatorq."))
        }

    before = evaluatorq_loggers()
    saved = [
        (item, item.level, list(item.handlers), item.propagate, item.disabled)
        for item in [logging.getLogger(), *before.values()]
    ]
    _reset_loguru()
    yield
    for item, level, handlers, propagate, disabled in saved:
        item.setLevel(level)
        item.handlers[:] = handlers
        item.propagate = propagate
        item.disabled = disabled
    for name, item in evaluatorq_loggers().items():
        if name not in before:
            item.setLevel(logging.NOTSET)
            item.handlers.clear()
            item.propagate = True
            item.disabled = False
    _reset_loguru()


@pytest.fixture(autouse=True)
def _pin_umask():
    """Run every test under umask 022, so the modes of files a test creates do not depend on the developer's shell.

    Insights rejects group-writable storage, so under a umask 002 shell the tests that build their
    own folders failed. A test of umask behaviour requests `group_writable_umask` instead.
    """
    if os.name == "nt":
        yield
        return
    previous = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(previous)


@pytest.fixture
def group_writable_umask():
    """Run the test under umask 002, the default on many Linux desktops."""
    if os.name == "nt":
        pytest.skip("POSIX permission bits do not control access on Windows")
    previous = os.umask(0o002)
    try:
        yield
    finally:
        os.umask(previous)


@pytest.fixture(autouse=True)
def _reset_cli_model_flags(monkeypatch, tmp_path):
    """Keep the global --fast-model/--model-override state, and a developer's own model env and settings, out of tests.

    Tests that exercise one of these set it after this fixture runs, so theirs wins.
    """
    for name in (*ROLE_ENV.values(), "EVALUATORQ_COMPILER_MODEL", "EVALUATORQ_APPLY_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("EVALUATORQ_MODEL_OVERRIDES", raising=False)
    monkeypatch.setenv("EVALUATORQ_DASHBOARD_SETTINGS", str(tmp_path / "dashboard-settings.json"))
    monkeypatch.setenv("EVALUATORQ_USER_SETTINGS", str(tmp_path / "user-settings.json"))
    set_cli_models()
    yield
    set_cli_models()


@pytest.fixture(autouse=True)
def _isolate_local_session_roots(tmp_path, monkeypatch):
    """Point every local-session root at an absent directory under the test's tmp_path, so no test reads real sessions.

    Nothing is created here: `tmp_path_factory.mktemp` per test rescans every earlier numbered directory, which made
    the whole suite time out on Windows runners.
    """
    base = tmp_path / "session-roots"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(base / "claude"))
    monkeypatch.setenv("CODEX_HOME", str(base / "codex"))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(base / "omp-agent"))
    monkeypatch.setattr("evaluatorq.local_sessions.roots.claude_desktop_dir", lambda: base / "claude-desktop")


@pytest.fixture
def claude_projects() -> Path:
    """Create and return the isolated Claude Code projects root, so a test can write sessions into it."""
    path = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects"
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture
def codex_home() -> Path:
    """Create and return the isolated Codex home, so a test can write sessions into it."""
    path = Path(os.environ["CODEX_HOME"])
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture(autouse=True)
def _hide_ambient_credentials(request, monkeypatch):
    """Unset real API keys so unit tests cannot reach a live service.

    Several code paths gate purely on "is a key set" — ``evaluate()`` uploads its
    results whenever ``ORQ_API_KEY`` exists, for instance — so on a developer
    machine with a real key exported, plain unit tests were POSTing to the
    platform. Tests that need a key set one explicitly via ``monkeypatch.setenv``,
    which still wins because this runs first.
    """
    if request.node.get_closest_marker("integration") or _is_recording(request):
        yield
        return
    for var in LLM_CREDENTIAL_KEYS:
        monkeypatch.delenv(var, raising=False)
    # The Anthropic SDK also reads these itself. A Claude Code shell exports all
    # three (a gateway URL, a bearer token and routing headers), which sent the
    # wire tests' requests somewhere other than the mocked endpoint.
    for var in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "ANTHROPIC_CUSTOM_HEADERS"):
        monkeypatch.delenv(var, raising=False)
    if request.node.get_closest_marker("vcr"):
        # Replaying a cassette: the client still needs a key to build, and the
        # cassette was recorded against the default host, so a developer's
        # ORQ_BASE_URL must not redirect the request away from it.
        monkeypatch.setenv("ORQ_API_KEY", REPLAY_PLACEHOLDER_KEY)
        monkeypatch.delenv("ORQ_BASE_URL", raising=False)
    yield


@pytest.fixture(autouse=True)
def _block_outbound_network(request, monkeypatch):
    """Fail any non-integration test that opens a connection to a real host.

    Unit tests were reaching the live Orq router with whatever ORQ_API_KEY the
    developer had exported — 127 requests per suite run, showing up as real
    (billed, 404-ing) traces in the workspace. Mocks are the fix; this fixture
    is what stops a new one from slipping in silently.

    Loopback is allowed so tests may still spin up a local fake server. Mark a
    test ``@pytest.mark.allow_network`` to opt out.

    The patch is process-wide for the duration of one test, so a connection from
    a thread an EARLIER test left running is attributed to whichever test happens
    to be executing — the report then names an innocent test (a pure-string SVG
    helper, in the case that prompted this) and reproduces on neither a rerun of
    that test nor of the file. Each leak therefore records its thread and the
    stack that reached the socket, and the failure prints them: the culprit is
    identifiable from one CI log instead of a bisect.
    """
    if (
        request.node.get_closest_marker("allow_network")
        or request.node.get_closest_marker("integration")
        or _is_recording(request)
    ):
        yield
        return

    real_connect = socket.socket.connect
    leaked: list[str] = []

    def guarded_connect(self, address, *args, **kwargs):
        if _is_loopback(address):
            return real_connect(self, address, *args, **kwargs)
        # Recorded as well as raised: the calling code is usually wrapped in a
        # broad ``except Exception``, which swallows this and lets the test pass
        # green while the connection attempt really happened. The teardown
        # assertion below is what actually surfaces it.
        thread = threading.current_thread()
        origin = "".join(traceback.format_stack()[:-1][-6:])
        leaked.append(f"{address!r} from thread {thread.name!r}\n{origin}")
        raise LeakedNetworkCall(
            f"Test opened a network connection to {address!r}. Unit tests must not "
            f"call real services — mock the client. Use @pytest.mark.allow_network "
            f"only if the connection is genuinely required."
        )

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect)
    yield
    if leaked:
        raise LeakedNetworkCall(
            f"Test attempted {len(leaked)} outbound connection(s) to real hosts. Mock the "
            f"client so the suite never touches a live service. If the stack below is not "
            f"this test's own code, an earlier test leaked a background thread — fix that "
            f"test, not this one.\n\n" + "\n".join(leaked)
        )


@pytest.fixture(autouse=True)
def _reset_reasoning_rejectors():
    """The per-model rejection memo is process-lifetime; isolate each test."""
    reset_reasoning_rejectors()
    reset_responses_rejectors()



class _OfflineCatalogues(dict[typing.Any, typing.Any]):
    """A catalogue cache that reports every host as already-fetched-and-empty."""

    def get(self, key, default=None):
        return super().get(key, {})


class _OfflineEncoding:
    """Stands in for the tiktoken encoding: one token per word or punctuation mark, with no download."""

    def encode(self, text: str, *, disallowed_special=()) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", text)


@pytest.fixture(autouse=True)
def _offline_tokenizer(request, monkeypatch):
    """Give the dashboard token counter a local encoding, so no test downloads the tiktoken vocabulary.

    The first ``tiktoken.get_encoding`` call fetches a 3.6 MB file from OpenAI; on a fresh CI runner the network
    guard above blocks it. The fake keeps counting on the exact path; the fallback test patches ``_encoding``
    to ``None`` itself.
    """
    if request.node.get_closest_marker("integration"):
        yield
        return
    from evaluatorq.dashboard import token_count

    token_count._count.cache_clear()
    monkeypatch.setattr(token_count, "_encoding", lambda: _OfflineEncoding())
    yield
    token_count._count.cache_clear()


@pytest.fixture(autouse=True)
def _offline_model_catalogue(request, monkeypatch):
    """Make the model catalogue a cache hit for every host, so no test fetches it.

    ``price_usage`` now sits on every chat-completion path and lazily GETs
    ``/v2/models``. With a credential in the environment that is a live, billed
    request — the network guard above catches it, but only after the call has
    gone out. Reporting every host as cached means the fetch is never attempted,
    while leaving ``_load_catalogue`` itself real so its own tests can exercise
    it (they swap this cache back for a plain dict).
    """
    from evaluatorq.common import model_catalogue, model_frontier

    reset_catalogue_cache()
    model_frontier.reset_public_cards()
    # `reset_catalogue_cache` deliberately spares `register_model` overrides —
    # they are caller intent, not cached state. That makes them process-lifetime
    # here, so a test that registers one silently repriced every later test in
    # the same process. Clear them alongside the cache: inside the suite there is
    # no caller intent worth carrying across tests.
    clear_model_overrides()
    if not request.node.get_closest_marker("integration"):
        monkeypatch.setattr(model_catalogue, "_catalogues", _OfflineCatalogues())
    yield
    reset_catalogue_cache()
    clear_model_overrides()


@pytest.fixture
def fake_catalogue(
    monkeypatch: pytest.MonkeyPatch,
) -> typing.Callable[[typing.Mapping[str, _model_catalogue.ModelInfo]], None]:
    """Factory: ``fake_catalogue({'gpt-5-mini': ModelInfo(...)})`` serves that table as the live catalogue.

    Replaces ``_load_catalogue`` for the test and clears the catalogue cache before it (and, via the
    suite-wide autouse fixture, after it), so a table installed mid-test is never shadowed by a
    cached one. Call it again to swap the table.
    """

    def install(table: typing.Mapping[str, _model_catalogue.ModelInfo]) -> None:
        async def fake_load(client: object = None) -> typing.Mapping[str, _model_catalogue.ModelInfo]:  # noqa: ARG001
            return table

        monkeypatch.setattr(_model_catalogue, '_load_catalogue', fake_load)
        reset_catalogue_cache()

    return install


def _run_store_path(base: Path, nodeid: str) -> Path:
    """Return a lazy, filesystem-safe run-store path unique to one test node."""
    node_digest = hashlib.sha256(nodeid.encode()).hexdigest()
    return base / "evaluatorq-run-stores" / node_digest


@pytest.fixture(autouse=True)
def _isolate_run_stores(tmp_path_factory, request, monkeypatch):
    """Point each test at a lazy run store below pytest's session temp root."""
    path = _run_store_path(tmp_path_factory.getbasetemp(), request.node.nodeid)
    monkeypatch.setenv("EVALUATORQ_DIR", str(path))


@pytest.fixture(autouse=True)
def _disable_real_span_export(monkeypatch):
    """Keep the suite from installing a live OTLP exporter.

    ``init_tracing_if_needed()`` installs a real BatchSpanProcessor whenever
    ORQ_API_KEY is set, and it latches for the process — so on a developer
    machine with a real key the first test that reaches it wins, and every span
    the rest of the suite produces is queued for export to my.orq.ai and flushed
    at interpreter shutdown (a 401, or worse, a successful upload of test spans).
    Which test gets there first depends on file order, which is why this shows
    up in some batches and not others. Tests that exercise setup itself opt back
    in by deleting this var.
    """
    monkeypatch.setenv("ORQ_DISABLE_TRACING", "1")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    yield


@pytest.fixture(autouse=True)
def _clear_span_max_text_chars_cache():
    """Clear lru_cache between tests so EVALUATORQ_SPAN_MAX_TEXT_CHARS env changes propagate."""
    from evaluatorq.common.tracing import _default_span_max_text_chars
    _default_span_max_text_chars.cache_clear()
    yield
    _default_span_max_text_chars.cache_clear()


class _LoguruPropagateHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        logging.getLogger(record.name).handle(record)


@pytest.fixture(autouse=True)
def _propagate_loguru_to_stdlib(request, _restore_logging_config):
    """Bridge Loguru only when caplog is in the test's fixture dependency closure.

    Requests `_restore_logging_config` so its Loguru reset runs first and does not remove this sink.
    """
    if "caplog" not in request.fixturenames:
        yield
        return

    from loguru import logger

    handler_id = logger.add(_LoguruPropagateHandler(), format="{message}", level="DEBUG")
    yield
    try:
        logger.remove(handler_id)
    except ValueError:
        pass  # cli.py calls logger.remove() globally; handler may already be gone


@pytest.fixture(autouse=True)
def _reset_unread_config_warnings():
    """`warn_unread_config_fields` warns once per (caller, fields) per process, so without
    this the second test to expect the same warning sees an empty caplog."""
    from evaluatorq.common.structured_output import _WARNED_UNREAD

    _WARNED_UNREAD.clear()
    yield
    _WARNED_UNREAD.clear()
