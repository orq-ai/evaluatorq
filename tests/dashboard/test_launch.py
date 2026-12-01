"""Tests for evaluatorq.dashboard.launch (FastHTML launcher + loguru bridge)."""

from __future__ import annotations

import logging
import os
import socket
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import typer.core
from typer.main import get_command
from typer.testing import CliRunner


# ---------------------------------------------------------------------------
# ensure_fasthtml
# ---------------------------------------------------------------------------


def test_ensure_fasthtml_exits_with_hint_when_fasthtml_missing() -> None:
    """ensure_fasthtml() raises typer.Exit(1) + prints install hint when fasthtml import fails."""
    import typer

    # Mask fasthtml so the import inside ensure_fasthtml raises ImportError.
    with patch.dict(sys.modules, {'fasthtml': None}):
        from evaluatorq.dashboard.launch import ensure_fasthtml

        with pytest.raises(typer.Exit) as exc:
            ensure_fasthtml()

    assert exc.value.exit_code == 1


def test_ensure_fasthtml_exits_with_hint_when_uvicorn_missing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """ensure_fasthtml() raises typer.Exit(1) when uvicorn is absent."""
    import typer

    with patch.dict(sys.modules, {'uvicorn': None}):
        from evaluatorq.dashboard.launch import ensure_fasthtml

        with pytest.raises(typer.Exit) as exc:
            ensure_fasthtml()

    assert exc.value.exit_code == 1
    # The hint should mention the dashboard extra.
    err = capsys.readouterr().err
    assert 'evaluatorq[dashboard]' in err


# ---------------------------------------------------------------------------
# _InterceptHandler
# ---------------------------------------------------------------------------


def test_intercept_handler_forwards_record_without_raising() -> None:
    """_InterceptHandler.emit() should not raise for a standard log record."""
    from evaluatorq.dashboard.launch import _InterceptHandler

    handler = _InterceptHandler()
    record = logging.LogRecord(
        name='uvicorn',
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='test message',
        args=(),
        exc_info=None,
    )

    # ``logger`` is bound at module level via ``from loguru import logger``;
    # patch the binding in evaluatorq.dashboard.launch to avoid real I/O.
    with patch('evaluatorq.dashboard.launch.logger') as mock_logger:
        mock_logger.level.return_value.name = 'INFO'
        mock_logger.opt.return_value.log = MagicMock()
        handler.emit(record)
        # Verify opt() was called (with depth + exception keyword args).
        assert mock_logger.opt.called


def test_intercept_handler_uses_numeric_fallback_for_unknown_level() -> None:
    """_InterceptHandler.emit() uses the numeric level when the name is unregistered."""
    from evaluatorq.dashboard.launch import _InterceptHandler

    handler = _InterceptHandler()
    record = logging.LogRecord(
        name='test',
        level=42,
        pathname=__file__,
        lineno=1,
        msg='custom numeric level',
        args=(),
        exc_info=None,
    )
    record.levelname = 'CUSTOM_UNKNOWN'

    with patch('evaluatorq.dashboard.launch.logger') as mock_logger:
        mock_logger.level.side_effect = ValueError('unknown level')
        mock_logger.opt.return_value.log = MagicMock()
        handler.emit(record)
        # opt().log() should have been called with the numeric level 42.
        call_args = mock_logger.opt.return_value.log.call_args
        assert call_args.args[0] == 42


# ---------------------------------------------------------------------------
# _install_log_bridge — default level
# ---------------------------------------------------------------------------


def test_log_bridge_defaults_to_info(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bridge installs at INFO by default so third-party DEBUG stays silent."""
    from evaluatorq.dashboard import launch

    monkeypatch.delenv('EVALUATORQ_LOG_LEVEL', raising=False)
    with (
        patch('evaluatorq.dashboard.launch.logging.basicConfig') as mock_cfg,
        patch('evaluatorq.dashboard.launch.logger'),
    ):
        launch._install_log_bridge()

    assert mock_cfg.call_args.kwargs['level'] == logging.INFO


def test_log_bridge_respects_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """EVALUATORQ_LOG_LEVEL=DEBUG re-enables debug capture."""
    from evaluatorq.dashboard import launch

    monkeypatch.setenv('EVALUATORQ_LOG_LEVEL', 'debug')
    with (
        patch('evaluatorq.dashboard.launch.logging.basicConfig') as mock_cfg,
        patch('evaluatorq.dashboard.launch.logger'),
    ):
        launch._install_log_bridge()

    assert mock_cfg.call_args.kwargs['level'] == 'DEBUG'


def test_log_bridge_writes_the_console_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stalled terminal must not block log writes, and with them every request."""
    from evaluatorq.dashboard import launch

    monkeypatch.delenv('EVALUATORQ_LOG_LEVEL', raising=False)
    with (
        patch('evaluatorq.dashboard.launch.logging.basicConfig'),
        patch('evaluatorq.dashboard.launch.logger') as mock_logger,
    ):
        launch._install_log_bridge()

    mock_logger.remove.assert_called_once_with()
    assert isinstance(mock_logger.add.call_args.args[0], launch._DroppingConsoleSink)
    assert mock_logger.add.call_args.kwargs['level'] == logging.INFO


def test_log_bridge_reuses_stalled_console_writer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated setup must not start another writer when the first console write is stuck."""
    import io
    import threading

    from evaluatorq.dashboard import launch

    stalled = threading.Event()
    resume = threading.Event()

    class StalledStream(io.TextIOBase):
        def write(self, text: str) -> int:
            stalled.set()
            resume.wait(timeout=5)
            return len(text)

    monkeypatch.setattr(launch, '_console_bridge', None)
    monkeypatch.delenv('EVALUATORQ_LOG_LEVEL', raising=False)
    stream = StalledStream()
    with (
        patch.object(launch.sys, 'stderr', stream),
        patch('evaluatorq.dashboard.launch.logging.basicConfig'),
        patch('evaluatorq.dashboard.launch.logger') as mock_logger,
    ):
        launch._install_log_bridge()
        sink = mock_logger.add.call_args.args[0]
        try:
            sink.write('blocked\n')
            assert stalled.wait(timeout=2)
            launch._install_log_bridge()
            mock_logger.remove.assert_called_once_with()
            mock_logger.add.assert_called_once()
            assert launch._console_bridge is not None
            assert launch._console_bridge.sink is sink
        finally:
            resume.set()
            sink.stop()


def test_console_sink_drops_lines_instead_of_blocking_when_the_console_stalls() -> None:
    """Log calls return at once while the console stalls; the drop count is reported once it resumes."""
    import io
    import threading

    from evaluatorq.dashboard import launch

    stalled = threading.Event()
    resume = threading.Event()
    written = io.StringIO()

    class StalledStream(io.TextIOBase):
        def write(self, text: str) -> int:
            stalled.set()
            resume.wait(timeout=5)
            return written.write(text)

        def flush(self) -> None:
            return None

    sink = launch._DroppingConsoleSink(StalledStream(), maxsize=2)
    try:
        sink('first\n')
        assert stalled.wait(timeout=2), 'the drain thread never reached the console'
        finished = threading.Event()

        def log_more() -> None:
            for n in range(5):
                sink(f'line {n}\n')
            finished.set()

        threading.Thread(target=log_more, daemon=True).start()
        assert finished.wait(timeout=2), 'logging blocked on a stalled console'
        resume.set()
        deadline = threading.Event()
        for _ in range(50):
            if 'dropped' in written.getvalue() and written.getvalue().count('line ') == 2:
                break
            deadline.wait(0.05)
        output = written.getvalue()
        assert output.startswith('first\n')
        assert '... dropped 3 log lines while the console was not draining\n' in output
        assert output.count('line ') == 2
    finally:
        resume.set()
        sink.stop()


def test_console_sink_flushes_queued_lines_when_removed() -> None:
    import io

    from loguru import logger

    from evaluatorq.dashboard import launch

    stream = io.StringIO()
    sink = launch._DroppingConsoleSink(stream)
    handler_id = logger.add(sink, colorize=False)
    try:
        for index in range(100):
            logger.info('queued line {}', index)
    finally:
        logger.remove(handler_id)

    assert not sink._thread.is_alive()
    assert stream.getvalue().count('queued line ') == 100


def test_console_sink_disables_itself_when_output_pipe_breaks() -> None:
    import io
    import threading

    from evaluatorq.dashboard import launch

    failed = threading.Event()

    class BrokenStream(io.TextIOBase):
        def write(self, text: str) -> int:
            failed.set()
            raise BrokenPipeError('reader exited')

        def flush(self) -> None:
            return None

    sink = launch._DroppingConsoleSink(BrokenStream())
    sink.write('first\n')
    assert failed.wait(timeout=2)
    sink._thread.join(timeout=2)
    assert not sink._thread.is_alive()
    assert sink._stop_requested.is_set()
    sink.write('ignored after stream failure\n')
    assert sink._queue.empty()


@pytest.mark.parametrize(
    ('override', 'expected'),
    [(None, logging.WARNING), ('DEBUG', logging.NOTSET)],
)
def test_log_bridge_quiets_httpx_only_at_the_default_level(
    monkeypatch: pytest.MonkeyPatch, override: str | None, expected: int
) -> None:
    """httpx logs one INFO line per Orq call; a run makes hundreds, so the default level drops them."""
    from evaluatorq.dashboard import launch

    if override is None:
        monkeypatch.delenv('EVALUATORQ_LOG_LEVEL', raising=False)
    else:
        monkeypatch.setenv('EVALUATORQ_LOG_LEVEL', override)
    httpx_logger = logging.getLogger('httpx')
    monkeypatch.setattr(httpx_logger, 'level', logging.NOTSET)
    with patch('evaluatorq.dashboard.launch.logging.basicConfig'), patch('evaluatorq.dashboard.launch.logger'):
        launch._install_log_bridge()

    assert httpx_logger.level == expected


def test_log_bridge_restores_httpx_after_a_debug_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from evaluatorq.dashboard import launch

    httpx_logger = logging.getLogger('httpx')
    monkeypatch.setattr(httpx_logger, 'level', logging.NOTSET)
    monkeypatch.delenv('EVALUATORQ_LOG_LEVEL', raising=False)
    with patch('evaluatorq.dashboard.launch.logging.basicConfig'), patch('evaluatorq.dashboard.launch.logger'):
        launch._install_log_bridge()
        assert httpx_logger.level == logging.WARNING
        monkeypatch.setenv('EVALUATORQ_LOG_LEVEL', 'DEBUG')
        launch._install_log_bridge()
    assert httpx_logger.level == logging.NOTSET


# ---------------------------------------------------------------------------
# CLI help smoke-test
# ---------------------------------------------------------------------------


def test_eq_dashboard_help() -> None:
    """eq dashboard --help names all three stores scanned with no path."""
    from evaluatorq.cli import app

    runner = CliRunner()
    result = runner.invoke(app, ['dashboard', '--help'])
    assert result.exit_code == 0
    command = get_command(app)
    assert isinstance(command, typer.core.TyperGroup)
    help_text = command.commands['dashboard'].help
    assert help_text is not None
    for store in ('.evaluatorq/runs/', '.evaluatorq/sim-runs/', '.evaluatorq/pairwise-runs/'):
        assert store in help_text
    assert any('--no-browser' in param.opts for param in command.commands['dashboard'].params)


@pytest.mark.parametrize(('extra_args', 'expected_open'), [([], True), (['--no-browser'], False)])
def test_dashboard_browser_flag_reaches_launcher(extra_args: list[str], expected_open: bool) -> None:
    from evaluatorq.cli import app

    with patch('evaluatorq.dashboard.launch.serve') as mock_serve:
        result = CliRunner().invoke(app, ['dashboard', *extra_args])

    assert result.exit_code == 0, result.output
    assert mock_serve.call_args.kwargs['open_browser'] is expected_open


@pytest.mark.parametrize('flag', ['--port', '-p'])
def test_dashboard_port_flag_reaches_launcher(flag: str) -> None:
    from evaluatorq.cli import app

    # The probe is patched out: this test is about the flag, and a real bind fails on a machine
    # where something already holds the port.
    with (
        patch('evaluatorq.dashboard.launch.serve') as mock_serve,
        patch('evaluatorq.dashboard.launch.resolve_port', side_effect=lambda _host, *, port: port) as mock_resolve,
    ):
        result = CliRunner().invoke(app, ['dashboard', flag, '8125', '--no-browser'])

    assert result.exit_code == 0, result.output
    assert mock_resolve.call_args.kwargs['port'] == 8125
    assert mock_serve.call_args.kwargs['port'] == 8125


# ---------------------------------------------------------------------------
# which port the dashboard starts on
# ---------------------------------------------------------------------------


@pytest.fixture
def taken_port() -> Iterator[int]:
    """A port on 127.0.0.1 that something is listening on for the length of the test."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen(1)
        yield listener.getsockname()[1]


def test_no_port_asked_for_moves_past_a_taken_default(taken_port: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from evaluatorq.dashboard import launch

    monkeypatch.setattr(launch, 'DEFAULT_PORT', taken_port)

    port = launch.resolve_port('127.0.0.1', port=None)

    assert taken_port < port < taken_port + launch._PORT_TRIES
    assert launch._port_is_free('127.0.0.1', port=port)


def test_no_port_asked_for_keeps_a_free_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from evaluatorq.dashboard import launch

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(('127.0.0.1', 0))
        free = probe.getsockname()[1]
    monkeypatch.setattr(launch, 'DEFAULT_PORT', free)

    assert launch.resolve_port('127.0.0.1', port=None) == free


def test_a_port_that_was_asked_for_is_never_moved(taken_port: int) -> None:
    from evaluatorq.dashboard import launch

    with pytest.raises(launch.PortInUseError, match=f'Port {taken_port} on 127.0.0.1 is already in use'):
        launch.resolve_port('127.0.0.1', port=taken_port)


def test_no_free_port_in_range_says_so(taken_port: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from evaluatorq.dashboard import launch

    monkeypatch.setattr(launch, 'DEFAULT_PORT', taken_port)
    monkeypatch.setattr(launch, '_PORT_TRIES', 1)

    with pytest.raises(launch.PortInUseError, match=f'No free port from {taken_port} to {taken_port}'):
        launch.resolve_port('127.0.0.1', port=None)


def test_eq_dashboard_starts_on_the_next_port_and_prints_it(
    taken_port: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from evaluatorq.cli import app
    from evaluatorq.dashboard import launch

    monkeypatch.setattr(launch, 'DEFAULT_PORT', taken_port)
    report = tmp_path / 'report.json'
    report.write_text('{}')

    with patch('evaluatorq.dashboard.launch.serve') as mock_serve:
        result = CliRunner().invoke(app, ['dashboard', str(report), '--no-browser'])

    assert result.exit_code == 0, result.output
    port = mock_serve.call_args.kwargs['port']
    assert port != taken_port
    assert f'Dashboard: http://127.0.0.1:{port}/' in result.output
    assert f'Direct report URL: http://127.0.0.1:{port}/r/' in result.output


def test_eq_dashboard_prints_an_address_to_open_for_a_wildcard_host(taken_port: int) -> None:
    from evaluatorq.cli import app

    with (
        patch('evaluatorq.dashboard.launch.serve'),
        patch('evaluatorq.dashboard.launch.resolve_port', return_value=8081),
    ):
        result = CliRunner().invoke(app, ['dashboard', '--host', '0.0.0.0', '--no-browser'])

    assert result.exit_code == 0, result.output
    assert 'Dashboard: http://127.0.0.1:8081/' in result.output


@pytest.mark.parametrize(
    ('host', 'expected'),
    [
        ('127.0.0.1', 'http://127.0.0.1:8081/'),
        ('0.0.0.0', 'http://127.0.0.1:8081/'),
        ('::', 'http://[::1]:8081/'),
        ('::1', 'http://[::1]:8081/'),
    ],
)
def test_the_printed_address_is_one_a_browser_can_open(host: str, expected: str) -> None:
    from evaluatorq.dashboard.launch import dashboard_url

    assert dashboard_url(host, port=8081) == expected


def test_a_bind_failure_that_is_not_a_taken_port_is_not_reported_as_one() -> None:
    from evaluatorq.dashboard import launch

    # 192.0.2.1 is reserved for documentation, so this machine does not have it.
    # The message differs per platform, so only the kind of error is checked.
    with pytest.raises(OSError) as failed:  # noqa: PT011
        launch.resolve_port('192.0.2.1', port=8081)
    assert not isinstance(failed.value, launch.PortInUseError)
    assert failed.value.errno not in launch._TAKEN_ERRNOS


def test_eq_dashboard_reports_a_host_it_cannot_bind() -> None:
    from evaluatorq.cli import app

    with patch('evaluatorq.dashboard.launch.serve') as mock_serve:
        result = CliRunner().invoke(app, ['dashboard', '--host', '192.0.2.1', '--no-browser'])

    assert result.exit_code == 1
    assert 'Cannot start the dashboard on 192.0.2.1' in result.output
    assert 'already in use' not in result.output
    mock_serve.assert_not_called()


@pytest.mark.parametrize('port', ['0', '65536', '-1'])
def test_eq_dashboard_rejects_a_port_outside_the_valid_range(port: str) -> None:
    from evaluatorq.cli import app

    with patch('evaluatorq.dashboard.launch.serve') as mock_serve:
        result = CliRunner().invoke(app, ['dashboard', '--port', port, '--no-browser'])

    assert result.exit_code == 2, result.output
    mock_serve.assert_not_called()


def test_eq_dashboard_stops_when_the_port_asked_for_is_taken(taken_port: int) -> None:
    from evaluatorq.cli import app

    with patch('evaluatorq.dashboard.launch.serve') as mock_serve:
        result = CliRunner().invoke(app, ['dashboard', '--port', str(taken_port), '--no-browser'])

    assert result.exit_code == 1
    assert f'Port {taken_port} on 127.0.0.1 is already in use' in result.output
    mock_serve.assert_not_called()


# ---------------------------------------------------------------------------
# serve() wiring (uvicorn.run patched — do NOT actually start a server)
# ---------------------------------------------------------------------------


def test_serve_calls_uvicorn_run(tmp_path: Path) -> None:
    """serve() calls uvicorn.run with the FastHTML app and correct host/port.

    ``build_app`` is a lazy import inside ``serve()`` so we patch it at its
    source (``evaluatorq.dashboard.app.build_app``) rather than on the
    ``launch`` module, which avoids importing fasthtml at test-collection time.
    """
    import uvicorn

    from evaluatorq.dashboard.launch import serve

    fake_asgi_app = MagicMock()

    with (
        patch('evaluatorq.dashboard.launch.ensure_fasthtml'),
        patch('dotenv.load_dotenv'),
        patch('evaluatorq.dashboard.launch.logging.basicConfig'),
        patch('evaluatorq.dashboard.launch._open_browser_when_ready') as mock_browser,
        patch('evaluatorq.dashboard.launch.socket.create_connection', side_effect=ConnectionRefusedError),
        patch.object(uvicorn, 'run') as mock_run,
        patch('evaluatorq.dashboard.app.build_app', return_value=fake_asgi_app),
    ):
        serve([tmp_path], host='0.0.0.0', port=9999)

    assert mock_run.called
    call_kwargs = mock_run.call_args
    assert call_kwargs.kwargs.get('host') == '0.0.0.0'
    assert call_kwargs.kwargs.get('port') == 9999
    assert call_kwargs.kwargs.get('log_config') is None, 'uvicorn must log through the loguru bridge'
    mock_browser.assert_called_once()


def test_serve_loads_local_env_without_overriding_shell(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The dashboard reads its local .env while preserving explicitly exported values."""
    import uvicorn

    from evaluatorq.dashboard.launch import serve

    (tmp_path / '.env').write_text('ORQ_WORKSPACE=orq-research\nORQ_BASE_URL=https://wrong.example\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('ORQ_WORKSPACE', raising=False)
    monkeypatch.setenv('ORQ_BASE_URL', 'https://my.orq.ai')
    with (
        patch('evaluatorq.dashboard.launch.ensure_fasthtml'),
        patch('evaluatorq.dashboard.launch._install_log_bridge'),
        patch('evaluatorq.dashboard.launch._open_browser_when_ready'),
        patch('evaluatorq.dashboard.launch.socket.create_connection', side_effect=ConnectionRefusedError),
        patch.object(uvicorn, 'run'),
    ):
        serve(None)

    assert os.environ['ORQ_WORKSPACE'] == 'orq-research'
    assert os.environ['ORQ_BASE_URL'] == 'https://my.orq.ai'


def test_reload_worker_reads_local_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An already running reloader picks up the workspace slug in a new worker."""
    from evaluatorq.dashboard.launch import build_app_from_env

    (tmp_path / '.env').write_text('ORQ_WORKSPACE=orq-research\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('ORQ_WORKSPACE', raising=False)
    app = MagicMock()
    with (
        patch('evaluatorq.dashboard.launch._install_log_bridge'),
        patch('evaluatorq.dashboard.app.build_app', return_value=app) as build,
    ):
        assert build_app_from_env() is app

    assert os.environ['ORQ_WORKSPACE'] == 'orq-research'
    build.assert_called_once_with(None)


def test_reload_worker_registers_browser_readiness_route(monkeypatch: pytest.MonkeyPatch) -> None:
    """The browser readiness route registers when the reload worker starts."""
    from starlette.testclient import TestClient

    from evaluatorq.dashboard.launch import build_app_from_env

    monkeypatch.setenv('EVALUATORQ_DASHBOARD_LAUNCH_NONCE', 'test-nonce')
    with patch('evaluatorq.dashboard.launch._install_log_bridge'):
        app = build_app_from_env()

    response = TestClient(app).get('/_dashboard-ready')
    assert response.status_code == 200
    assert response.text == 'test-nonce'


def test_browser_opens_after_dashboard_listener_is_ready() -> None:
    """A failed connection is retried before the browser opens once."""
    import threading

    from evaluatorq.dashboard.launch import _open_browser_when_ready

    connection = MagicMock()
    with (
        patch(
            'evaluatorq.dashboard.launch.socket.create_connection', side_effect=[ConnectionRefusedError, connection]
        ) as connect,
        patch('evaluatorq.dashboard.launch.webbrowser.open', return_value=True) as open_browser,
    ):
        _open_browser_when_ready('0.0.0.0', 8125, threading.Event())

    assert connect.call_count == 2
    open_browser.assert_called_once_with('http://127.0.0.1:8125/')


def test_browser_waits_for_this_dashboard_instance() -> None:
    import threading

    from evaluatorq.dashboard.launch import _open_browser_when_ready

    wrong = MagicMock()
    wrong.read.return_value = b'other-instance'
    wrong.__enter__.return_value = wrong
    ready = MagicMock()
    ready.read.return_value = b'our-instance'
    ready.__enter__.return_value = ready
    with (
        patch('evaluatorq.dashboard.launch.urlopen', side_effect=[wrong, ready]) as probe,
        patch('evaluatorq.dashboard.launch.webbrowser.open', return_value=True) as open_browser,
    ):
        _open_browser_when_ready('127.0.0.1', 8125, threading.Event(), 'our-instance')

    assert probe.call_count == 2
    open_browser.assert_called_once_with('http://127.0.0.1:8125/')


def test_browser_launch_error_is_reported_without_thread_traceback() -> None:
    import threading
    import webbrowser

    from evaluatorq.dashboard.launch import _open_browser_when_ready

    with (
        patch('evaluatorq.dashboard.launch.socket.create_connection', return_value=MagicMock()),
        patch('evaluatorq.dashboard.launch.webbrowser.open', side_effect=webbrowser.Error('no browser')),
        patch('evaluatorq.dashboard.launch.logger.warning') as warning,
    ):
        _open_browser_when_ready('127.0.0.1', 8125, threading.Event())

    warning.assert_called_once()


def test_serve_does_not_open_existing_port(tmp_path: Path) -> None:
    """A port already occupied by another process must not open its page."""
    import uvicorn

    from evaluatorq.dashboard.launch import serve

    with (
        patch('evaluatorq.dashboard.launch.ensure_fasthtml'),
        patch('dotenv.load_dotenv'),
        patch('evaluatorq.dashboard.launch._install_log_bridge'),
        patch('evaluatorq.dashboard.launch.socket.create_connection', return_value=MagicMock()),
        patch('evaluatorq.dashboard.launch._open_browser_when_ready') as open_browser,
        patch.object(uvicorn, 'run'),
    ):
        serve([tmp_path], port=8125)

    open_browser.assert_not_called()


def test_serve_no_browser_skips_probe_and_browser_thread(tmp_path: Path) -> None:
    import uvicorn

    from evaluatorq.dashboard.launch import serve

    with (
        patch('evaluatorq.dashboard.launch.ensure_fasthtml'),
        patch('evaluatorq.dashboard.launch._load_local_env'),
        patch('evaluatorq.dashboard.launch._install_log_bridge'),
        patch('evaluatorq.dashboard.launch.socket.create_connection') as connect,
        patch('evaluatorq.dashboard.launch._open_browser_when_ready') as open_browser,
        patch.object(uvicorn, 'run') as run,
    ):
        serve([tmp_path], port=8125, open_browser=False)

    connect.assert_not_called()
    open_browser.assert_not_called()
    assert run.call_args.kwargs['port'] == 8125
    assert 'EVALUATORQ_DASHBOARD_LAUNCH_NONCE' not in os.environ


def test_eq_dashboard_accepts_multiple_paths(tmp_path: Path) -> None:
    """Multiple directory arguments are merged into one combined roots list."""
    from evaluatorq.cli import app

    a = tmp_path / 'repo-a'
    b = tmp_path / 'repo-b'
    a.mkdir()
    b.mkdir()

    runner = CliRunner()
    with patch('evaluatorq.dashboard.launch.serve') as mock_serve:
        result = runner.invoke(app, ['dashboard', str(a), str(b)])
    assert result.exit_code == 0
    roots = mock_serve.call_args.args[0]
    assert a in roots
    assert b in roots
    assert a / '.evaluatorq' / 'runs' in roots
    assert b / '.evaluatorq' / 'sim-runs' in roots
    assert a / 'pairwise-runs' in roots
    assert b / '.evaluatorq' / 'pairwise-runs' in roots


def test_eq_dashboard_rejects_nonexistent_path(tmp_path: Path) -> None:
    """A typo'd path must error, not silently become a parent root with a
    confident Direct-report URL for a file that does not exist."""
    from evaluatorq.cli import app

    runner = CliRunner()
    with patch('evaluatorq.dashboard.launch.serve') as mock_serve:
        result = runner.invoke(app, ['dashboard', str(tmp_path / 'no-such-dir')])
    assert result.exit_code != 0
    assert 'does not exist' in result.output
    mock_serve.assert_not_called()
