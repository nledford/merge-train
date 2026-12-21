"""The busy-check wait's process reads on this machine's own processes: a
process this test starts, in a folder this test made, and stops by its PID."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from merge_train import train


@pytest.fixture
def sleeper(tmp_path: Path) -> Iterator[subprocess.Popen]:
    folder = tmp_path / "repo" / ".worktrees" / "feat-a"
    folder.mkdir(parents=True)
    proc = subprocess.Popen(("sleep", "60"), cwd=folder, stdin=subprocess.DEVNULL)
    try:
        yield proc
    finally:
        proc.kill()
        proc.wait()


def test_process_cwd_reads_a_running_processs_folder(sleeper: subprocess.Popen, tmp_path: Path) -> None:
    assert train.process_cwd(sleeper.pid) == (tmp_path / "repo" / ".worktrees" / "feat-a").resolve()


def test_process_cwd_of_an_ended_process_is_unknown(sleeper: subprocess.Popen) -> None:
    sleeper.kill()
    sleeper.wait()
    assert train.process_cwd(sleeper.pid) is None


def test_busy_processes_finds_a_running_match_with_its_folder(
    sleeper: subprocess.Popen, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train, "BUSY", "^sleep 60$")
    found = [p for p in train.busy_processes() if p.pid == sleeper.pid]
    assert found == [
        train.BusyProcess(sleeper.pid, "sleep 60", (tmp_path / "repo" / ".worktrees" / "feat-a").resolve())
    ]
