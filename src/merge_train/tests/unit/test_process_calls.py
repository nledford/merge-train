"""How the train runs git, pgrep and its configured commands: the exact
arguments, folder and keyword arguments, since the train runs unattended
(no terminal to prompt on, output captured as text, failures read rather
than raised) and in a checkout of the configured project, never wherever
the shell happens to be."""

import dataclasses
import subprocess
from pathlib import Path

import pytest

from merge_train import train
from merge_train.train import Built, GitHubBatch, Member


class Recorder:
    """subprocess.run, recording each call and answering from `codes` in turn (0 when they run out)."""

    def __init__(self, *codes: int, out: str = "") -> None:
        self.codes, self.out = list(codes), out
        self.calls: list[tuple[tuple[str, ...], dict]] = []

    def __call__(self, args, **kwargs) -> subprocess.CompletedProcess:
        self.calls.append((tuple(args), kwargs))
        return subprocess.CompletedProcess(args, self.codes.pop(0) if self.codes else 0, self.out, "")


def test_git_runs_in_the_checkout_unattended_and_reads_its_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = Recorder(0, 1)
    monkeypatch.setattr(train.subprocess, "run", recorder)
    train.git("status", "--short")
    assert train.git("merge-base", "--is-ancestor", "a", "b", cwd=Path("/wt"), check=False).returncode == 1
    unattended = {"capture_output": True, "text": True, "stdin": subprocess.DEVNULL, "check": False}
    assert recorder.calls == [
        (("git", "status", "--short"), {"cwd": train.ROOT, **unattended}),
        (("git", "merge-base", "--is-ancestor", "a", "b"), {"cwd": Path("/wt"), **unattended}),
    ]


def test_wait_idle_polls_pgrep_for_the_busy_pattern_until_nothing_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder, slept = Recorder(0, 0, 1), []
    monkeypatch.setattr(train.subprocess, "run", recorder)
    monkeypatch.setattr(train.time, "sleep", slept.append)
    monkeypatch.setattr(train, "BUSY", "just (test|verify)")
    train.wait_idle()
    call = (("pgrep", "-f", "just (test|verify)"), {"capture_output": True, "check": False})
    assert (recorder.calls, slept) == ([call, call, call], [30, 30])


def test_wait_idle_with_no_busy_pattern_runs_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = Recorder(0)
    monkeypatch.setattr(train.subprocess, "run", recorder)
    monkeypatch.setattr(train, "BUSY", "")
    train.wait_idle()
    assert recorder.calls == []


def test_target_env_points_the_configured_variable_at_the_worktrees_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "CONFIG", dataclasses.replace(train.CONFIG, target_env="BUILD_DIR"))
    monkeypatch.delenv("BUILD_DIR", raising=False)
    train.target_env(Path("/wt/a"))
    assert train.os.environ["BUILD_DIR"] == "/wt/a/target"


def test_changed_lanes_runs_the_command_on_base_and_head_in_the_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = 'printf "base=%s\\nhead=%s\\nwhere=%s\\n" "$1" "$2" "$(pwd -P)"'
    monkeypatch.setattr(train, "CONFIG", dataclasses.replace(train.CONFIG, changed_paths=("sh", "-c", script, "sh")))
    assert train.changed_lanes(tmp_path, "b1", "h1") == {"base": "b1", "head": "h1", "where": str(tmp_path.resolve())}


def test_changed_lanes_with_no_command_reports_no_lanes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "CONFIG", dataclasses.replace(train.CONFIG, changed_paths=()))
    assert train.changed_lanes(Path("/nonexistent"), "b", "h") == {}


@pytest.mark.parametrize(
    ("lanes", "docs", "ran"),
    [
        ("docs-only=true", (("just", "docs"),), "docs"),
        ("docs-only=false", (("just", "docs"),), "quick"),
        ("other=true", (("just", "docs"),), "quick"),
        ("docs-only=true", (), "quick"),
    ],
)
def test_a_batch_runs_the_docs_gates_only_on_a_docs_only_change(
    monkeypatch: pytest.MonkeyPatch, lanes: str, docs: tuple, ran: str
) -> None:
    config = dataclasses.replace(train.CONFIG, changed_paths=("lanes",), target_env="BUILD_DIR")
    monkeypatch.setattr(train, "CONFIG", config)
    monkeypatch.setattr(train, "DOCS_CHECKS", docs)
    monkeypatch.setattr(train, "BATCH_WT", Path("/wt/batch"))
    monkeypatch.delenv("BUILD_DIR", raising=False)
    asked: list[tuple] = []
    monkeypatch.setattr(train, "run", lambda *args, cwd=None: asked.append((args, cwd)) or lanes)
    monkeypatch.setattr(train, "docs_checks", lambda wt, label: asked.append(("docs", wt, label)))
    monkeypatch.setattr(train, "quick_ci", lambda wt, label: asked.append(("quick", wt, label)))
    members = [Member(3, "", "h3", "a"), Member(5, "", "h5", "b")]
    ops, built = GitHubBatch(dry_run=False), Built("base1", (("c", "t"),))
    ops.local_checks(built, members, ops.tree_lanes(built))
    assert asked == [
        (("lanes", "base1", "HEAD"), Path("/wt/batch")),
        (ran, Path("/wt/batch"), "batch-3-5"),
    ]
    assert train.os.environ["BUILD_DIR"] == "/wt/batch/target"


def test_main_head_reads_the_base_branch_on_origin_from_the_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[tuple] = []
    monkeypatch.setattr(train, "run", lambda *args, cwd=None: asked.append((args, cwd)) or "abc\trefs/heads/main")
    assert GitHubBatch(dry_run=False).main_head() == "abc"
    assert asked == [(("git", "ls-remote", "origin", f"refs/heads/{train.MAIN}"), train.ROOT)]
