from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

import pytest

from evaluatorq.common import run_store_dir
from evaluatorq.common.run_store_dir import get_store_dir, write_unique_json


def test_env_var_override_is_used_verbatim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALUATORQ_DIR", str(tmp_path / "store"))
    assert get_store_dir("runs") == tmp_path / "store" / "runs"


def test_falls_back_to_cwd_when_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EVALUATORQ_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    assert get_store_dir("sim-runs") == tmp_path / ".evaluatorq" / "sim-runs"


def test_empty_env_var_treated_as_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALUATORQ_DIR", "")
    monkeypatch.chdir(tmp_path)
    assert get_store_dir("runs") == tmp_path / ".evaluatorq" / "runs"


posix_only = pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@posix_only
def test_store_write_is_owner_only_under_a_permissive_umask(tmp_path: Path) -> None:
    runs_dir = tmp_path / "store" / "sim-runs"
    previous = os.umask(0o002)
    try:
        path = write_unique_json(runs_dir, base="run", payload="{}")
    finally:
        os.umask(previous)
    assert _mode(runs_dir) == 0o700
    assert _mode(path) == 0o600


@posix_only
def test_existing_store_folder_is_tightened(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(mode=0o755)
    runs_dir.chmod(0o755)
    write_unique_json(runs_dir, base="run", payload="{}")
    assert _mode(runs_dir) == 0o700


@posix_only
def test_a_user_chosen_folder_keeps_its_permissions(tmp_path: Path) -> None:
    out = tmp_path / "exports"
    out.mkdir()
    out.chmod(0o755)
    path = write_unique_json(out, base="run", payload="{}", private_directory=False)
    assert _mode(out) == 0o755
    assert _mode(path) == 0o600


@posix_only
def test_a_symlinked_store_folder_is_refused(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "runs"
    link.symlink_to(real)
    with pytest.raises(OSError, match="symlink"):
        write_unique_json(link, base="run", payload="{}")
    assert list(real.iterdir()) == []


def test_a_name_clash_gets_a_numbered_file_and_keeps_the_first(tmp_path: Path) -> None:
    first = write_unique_json(tmp_path, base="run", payload='{"n": 1}')
    second = write_unique_json(tmp_path, base="run", payload='{"n": 2}')
    assert (first.name, second.name) == ("run.json", "run_001.json")
    assert first.read_text(encoding="utf-8") == '{"n": 1}'
    assert second.read_text(encoding="utf-8") == '{"n": 2}'


def test_an_interrupted_write_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_fdopen = os.fdopen

    def fdopen_then_interrupt(fd: int, *args: Any, **kwargs: Any) -> Any:
        fh = original_fdopen(fd, *args, **kwargs)

        def interrupted(_data: str) -> int:
            raise KeyboardInterrupt

        fh.write = interrupted
        return fh

    monkeypatch.setattr(run_store_dir.os, "fdopen", fdopen_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        write_unique_json(tmp_path, base="run", payload="{}")
    assert list(tmp_path.glob("*.json")) == []
