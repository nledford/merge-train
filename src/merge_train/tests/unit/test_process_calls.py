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


def test_git_runs_in_the_checkout_unless_told_another_folder_and_reads_its_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[tuple[str, ...], Path | None]] = []
    codes = [0, 1]

    def git_call(args: tuple[str, ...], cwd: Path | None) -> subprocess.CompletedProcess:
        calls.append((args, cwd))
        return subprocess.CompletedProcess(args, codes.pop(0), "", "")

    monkeypatch.setattr(train, "git_call", git_call)
    train.git("status", "--short")
    assert train.git("merge-base", "--is-ancestor", "a", "b", cwd=Path("/wt"), check=False).returncode == 1
    assert calls == [
        (("git", "status", "--short"), train.ROOT),
        (("git", "merge-base", "--is-ancestor", "a", "b"), Path("/wt")),
    ]


class Answers:
    """subprocess.run, recording each call and answering each with the next
    of `outputs` (exit 0), or raising it when it is an exception."""

    def __init__(self, *outputs: str | Exception) -> None:
        self.outputs = list(outputs)
        self.calls: list[tuple[tuple[str, ...], dict]] = []

    def __call__(self, args, **kwargs) -> subprocess.CompletedProcess:
        self.calls.append((tuple(args), kwargs))
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return subprocess.CompletedProcess(args, 0, output, "")


READ = {"capture_output": True, "text": True, "stdin": subprocess.DEVNULL, "check": False}


def test_busy_processes_lists_each_match_with_its_command_and_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = Answers("12\n34\n56\n", "just lint\n", "", "cargo mutants --in-place\n")
    monkeypatch.setattr(train.subprocess, "run", answers)
    monkeypatch.setattr(train, "BUSY", "just (test|lint)|cargo mutants")
    monkeypatch.setattr(train, "process_cwd", lambda pid: Path(f"/wt/{pid}") if pid == 12 else None)
    # 34 ended between pgrep's listing and ps's: it isn't listed.
    assert train.busy_processes() == [
        train.BusyProcess(12, "just lint", Path("/wt/12")),
        train.BusyProcess(56, "cargo mutants --in-place", None),
    ]
    assert answers.calls == [
        (("pgrep", "-f", "just (test|lint)|cargo mutants"), READ),
        (("ps", "-o", "command=", "-p", "12"), READ),
        (("ps", "-o", "command=", "-p", "34"), READ),
        (("ps", "-o", "command=", "-p", "56"), READ),
    ]


def test_busy_processes_skips_a_line_that_isnt_a_pid_and_shortens_a_long_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    long = "just test " + "x" * 300
    monkeypatch.setattr(train.subprocess, "run", Answers("pgrep: warning\n7\n", long))
    monkeypatch.setattr(train, "BUSY", "just test")
    monkeypatch.setattr(train, "process_cwd", lambda _: None)
    assert train.busy_processes() == [train.BusyProcess(7, long[:200], None)]


def test_busy_processes_with_no_match_lists_none(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = Answers("")
    monkeypatch.setattr(train.subprocess, "run", answers)
    monkeypatch.setattr(train, "BUSY", "just test")
    assert train.busy_processes() == []
    assert len(answers.calls) == 1


def test_process_cwd_on_macos_reads_lsofs_name_field(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = Answers("p42\nfcwd\nn/Users/me/repo/.worktrees/a b\n")
    monkeypatch.setattr(train.subprocess, "run", answers)
    monkeypatch.setattr(train.sys, "platform", "darwin")
    assert train.process_cwd(42) == Path("/Users/me/repo/.worktrees/a b")
    # -b and -w: lsof never blocks on a hung mount's stat, nor warns about it;
    # the timeout bounds the rest.
    lsof = ("lsof", "-b", "-w", "-a", "-d", "cwd", "-p", "42", "-Fn")
    assert answers.calls == [(lsof, {**READ, "timeout": 10})]


@pytest.mark.parametrize(
    "answer",
    ["", "p42\nfcwd\n", FileNotFoundError("lsof"), subprocess.TimeoutExpired("lsof", 10)],
    ids=["gone", "no name", "no lsof", "lsof hung"],
)
def test_process_cwd_on_macos_is_unknown_when_lsof_names_no_folder(
    monkeypatch: pytest.MonkeyPatch, answer: str | Exception
) -> None:
    monkeypatch.setattr(train.subprocess, "run", Answers(answer))
    monkeypatch.setattr(train.sys, "platform", "darwin")
    assert train.process_cwd(42) is None


def test_process_cwd_on_linux_reads_proc(monkeypatch: pytest.MonkeyPatch) -> None:
    read: list[str] = []
    monkeypatch.setattr(train.sys, "platform", "linux")
    monkeypatch.setattr(train.os, "readlink", lambda path: read.append(path) or "/home/me/repo")
    assert train.process_cwd(42) == Path("/home/me/repo")
    assert read == ["/proc/42/cwd"]


def test_process_cwd_on_linux_is_unknown_when_proc_cant_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(path: str) -> str:
        raise PermissionError(path)

    monkeypatch.setattr(train.sys, "platform", "linux")
    monkeypatch.setattr(train.os, "readlink", denied)
    assert train.process_cwd(42) is None


def test_in_repository_is_the_checkout_and_the_worktrees_folder_by_real_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, worktrees = tmp_path / "repo", tmp_path / "worktrees"
    (root / "crates").mkdir(parents=True)
    (worktrees / "feat-a").mkdir(parents=True)
    (tmp_path / "repo-other").mkdir()
    (tmp_path / "link").symlink_to(root)
    monkeypatch.setattr(train, "ROOT", root)
    monkeypatch.setattr(train, "WORKTREES", worktrees)
    assert train.in_repository(root)
    assert train.in_repository(root / "crates")
    assert train.in_repository(worktrees / "feat-a")
    assert train.in_repository(tmp_path / "link" / "crates")
    assert not train.in_repository(tmp_path / "repo-other")
    assert not train.in_repository(tmp_path)


def test_in_repository_counts_a_folder_removed_from_the_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Linux's /proc names a removed working folder as `<path> (deleted)`:
    the process still runs in the checkout."""
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(train, "ROOT", root)
    monkeypatch.setattr(train, "WORKTREES", tmp_path / "no-worktrees-yet")
    assert train.in_repository(root / "crates (deleted)")
    assert not train.in_repository(tmp_path / "gone")


def test_in_repository_matches_a_checkout_configured_in_another_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "Repo"
    (root / "crates").mkdir(parents=True)
    if not (tmp_path / "repo").exists():
        pytest.skip("a case-sensitive file system: another case names another folder")
    monkeypatch.setattr(train, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(train, "WORKTREES", tmp_path / "repo" / ".worktrees")
    assert train.in_repository(root / "crates")
    assert not train.in_repository(tmp_path)


class Tree:
    """`ps -o ppid= -p <pid>` over a fake process tree: each pid's parent."""

    def __init__(self, parents: dict[int, int]) -> None:
        self.parents = parents
        self.asked: list[int] = []

    def __call__(self, args, **kwargs) -> subprocess.CompletedProcess:
        assert (tuple(args[:4]), kwargs) == (("ps", "-o", "ppid=", "-p"), READ)
        pid = int(args[-1])
        self.asked.append(pid)
        parent = self.parents.get(pid)
        return subprocess.CompletedProcess(args, 0, "" if parent is None else f"  {parent}\n", "")


def test_lineage_is_the_train_and_its_ancestors_up_to_init(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1 init -> 2 a session leader -> 300 `bash -c 'just quick-ci && merge-train run …'` -> 4000 the train
    tree = Tree({4000: 300, 300: 2, 2: 1, 1: 0, 999: 300})
    monkeypatch.setattr(train.subprocess, "run", tree)
    monkeypatch.setattr(train.os, "getpid", lambda: 4000)
    assert train.lineage() == {4000, 300, 2}
    assert tree.asked == [4000, 300, 2]


def test_lineage_ends_where_ps_names_no_parent_or_a_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train.os, "getpid", lambda: 4000)
    monkeypatch.setattr(train.subprocess, "run", Tree({4000: 300}))
    assert train.lineage() == {4000, 300}
    looped = Tree({4000: 300, 300: 4000})
    monkeypatch.setattr(train.subprocess, "run", looped)
    assert train.lineage() == {4000, 300}
    assert looped.asked == [4000, 300]


@pytest.mark.parametrize(
    ("seconds", "said"),
    [(0, "less than a minute"), (59.9, "less than a minute"), (60, "1 min"), (119, "1 min"), (120, "2 min")],
)
def test_whole_minutes(seconds: float, said: str) -> None:
    assert train.whole_minutes(seconds) == said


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
