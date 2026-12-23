"""`merge-train.toml`: the project the train serves, read and checked once at start.

The file is found at `$TRAIN_CONFIG`, else `<TRAIN_STATE_DIR>/merge-train.toml`,
else `./merge-train.toml`. `examples/merge-train.toml` documents every key.
Defaults are neutral; a project names its repository, its checkout and its
local gate, and everything else it needs. Unknown keys are refused, so a typo
never silently falls back to a default.
"""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

FILE_NAME = "merge-train.toml"
# GitHub's own limits for an owner and a repository name.
GITHUB_NAME = re.compile(r"[A-Za-z0-9._-]{1,100}")
# Regular-expression syntax Python has and POSIX ERE (pgrep's) lacks: escapes
# like \d, groups like (?:, and lazy quantifiers.
PYTHON_ONLY_RE = re.compile(r"\\[dDwWsSbBAZ]|\(\?|[*+?}]\?")


class ConfigError(Exception):
    """The configuration is missing or invalid; the message names the file and the key."""


@dataclass(frozen=True)
class Feeders:
    """The CI jobs a required check needs: `needs` gate it, and `shards` gate it
    and excuse its failure when GitHub never started one of them."""

    needs: tuple[str, ...] = ()
    shards: tuple[str, ...] = ()


@dataclass(frozen=True)
class Config:
    source: Path
    owner: str
    name: str
    base_branch: str
    root: Path
    worktrees: Path
    state_dir: Path
    slot_limit: int
    parked_label: str
    behavior_label: str
    coderabbit: str
    second_model: str
    second_cap: str
    second_brief: Path | None
    workflow: str
    workflow_file: str
    required_checks: frozenset[str]
    red_first_check: str
    pr_only_checks: frozenset[str]
    other_workflow_checks: frozenset[str]
    feeders: Mapping[str, Feeders]
    proof_steps: Mapping[str, tuple[str, ...]]
    ignored_job_prefixes: tuple[str, ...]
    dispatch_only_job_prefixes: tuple[str, ...]
    job_lanes: tuple[tuple[str, str], ...]
    quick_gate: tuple[str, ...]
    docs_gates: tuple[tuple[str, ...], ...]
    changed_paths: tuple[str, ...]
    title_check: tuple[str, ...]
    busy: str
    target_env: str

    @property
    def repo(self) -> str:
        """`owner/name`, as gh's `--repo` takes it."""
        return f"{self.owner}/{self.name}"


def find(env: Mapping[str, str], cwd: Path) -> Path:
    """The file to read: `$TRAIN_CONFIG`, else the state dir's, else the working directory's."""
    if env.get("TRAIN_CONFIG"):
        return Path(env["TRAIN_CONFIG"]).expanduser()
    if env.get("TRAIN_STATE_DIR"):
        candidate = Path(env["TRAIN_STATE_DIR"]).expanduser() / FILE_NAME
        if candidate.is_file():
            return candidate
        # Not the working directory's file: that one may be another project's,
        # and it would then share this state dir.
        raise ConfigError(f"no {FILE_NAME} at {candidate} (TRAIN_STATE_DIR is set): put one there or set TRAIN_CONFIG")
    return cwd / FILE_NAME


def load(env: Mapping[str, str] | None = None, cwd: Path | None = None) -> Config:
    """The configuration, found by `find`, parsed and checked."""
    env = os.environ if env is None else env
    path = find(env, Path.cwd() if cwd is None else cwd)
    try:
        # The codec's name in any spelling is the same codec.
        data = tomllib.loads(path.read_text(encoding="utf-8"))  # pragma: no mutate
    except FileNotFoundError:
        raise ConfigError(
            f"no {FILE_NAME} at {path}: set TRAIN_CONFIG, put one in $TRAIN_STATE_DIR, "
            "or run from a folder holding one (see examples/merge-train.toml)"
        ) from None
    except (OSError, UnicodeDecodeError) as error:
        raise ConfigError(f"{path}: can't read it: {error}") from None
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path}: not valid TOML: {error}") from None
    loaded = parse(data, path, env)
    if not loaded.root.is_dir():
        raise ConfigError(f"{path}: [paths] root {loaded.root} doesn't exist")
    return loaded


class _Section:
    """One table of the file, read key by key; `done` refuses the keys left."""

    def __init__(self, source: Path, data: Mapping[str, object], name: str) -> None:
        self.source, self.name = source, name
        table = data.get(name, {})
        if not isinstance(table, dict):
            raise self.error(f"[{name}] must be a table")
        self.table: dict[str, object] = dict(table)

    def error(self, text: str) -> ConfigError:
        return ConfigError(f"{self.source}: {text}")

    def where(self, key: str) -> str:
        return f"[{self.name}] {key}"

    def take(self, key: str, default: object) -> object:
        return self.table.pop(key, default)

    def text(self, key: str, default: str | None = None, *, empty: bool = False) -> str:
        value = self.take(key, default)
        if value is None:
            raise self.error(f"{self.where(key)} is required")
        if not isinstance(value, str) or (not empty and not value.strip()):
            raise self.error(f"{self.where(key)} must be a{'' if empty else ' non-empty'} string")
        return value

    def number(self, key: str, default: int, minimum: int) -> int:
        value = self.take(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise self.error(f"{self.where(key)} must be a whole number of at least {minimum}")
        return value

    def texts(self, key: str, *, required: bool = False, repeats: bool = False) -> tuple[str, ...]:
        """The key's list of non-empty strings; empty when absent unless `required`."""
        value = self.take(key, None if required else [])
        if value is None:
            raise self.error(f"{self.where(key)} is required")
        return self.check_texts(key, value, required=required, repeats=repeats)

    def command(self, key: str, *, required: bool = False) -> tuple[str, ...]:
        """A command's arguments, which may repeat one (`--with a --with b`)."""
        return self.texts(key, required=required, repeats=True)

    def check_texts(self, key: str, value: object, *, required: bool = False, repeats: bool = False) -> tuple[str, ...]:
        """`value`, read for `key`, as a list of non-empty strings: names
        (checks, prefixes) may not repeat one unless `repeats` (a command's
        arguments), and a `required` list names at least one."""
        if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
            raise self.error(f"{self.where(key)} must be a list of non-empty strings")
        if not repeats and len(set(value)) != len(value):
            raise self.error(f"{self.where(key)} lists a value twice")
        if required and not value:
            raise self.error(f"{self.where(key)} must name at least one argument")
        return tuple(value)

    def done(self) -> None:
        if self.table:
            raise self.error(f"[{self.name}] has unknown keys: {', '.join(sorted(self.table))}")


def _path(base: Path, text: str) -> Path:
    path = Path(text).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _path_from_root(root: Path, text: str) -> Path:
    """Resolve a configured path lexically, preserving symlink aliases in root."""
    path = Path(text).expanduser()
    return path if path.is_absolute() else Path(os.path.abspath(root / path))


def parse(data: Mapping[str, object], source: Path, env: Mapping[str, str]) -> Config:
    """Check `data` (a parsed `merge-train.toml`) and build the configuration.
    Relative paths resolve against the file's folder for `root`, and against
    `root` for the rest; `$TRAIN_STATE_DIR` overrides `paths.state_dir`."""
    sections = {"repository", "paths", "slots", "labels", "reviewers", "ci", "gates"}
    unknown = sorted(set(data) - sections)
    if unknown:
        raise ConfigError(f"{source}: unknown tables: {', '.join(unknown)}")

    repository = _Section(source, data, "repository")
    owner, name = repository.text("owner"), repository.text("name")
    for key, value in (("owner", owner), ("name", name)):
        if not GITHUB_NAME.fullmatch(value) or set(value) == {"."}:
            raise repository.error(f"{repository.where(key)} {value!r} isn't a GitHub owner or repository name")
    base_branch = repository.text("base_branch", "main")
    if any(c.isspace() for c in base_branch) or base_branch.startswith("-") or ".." in base_branch:
        raise repository.error(f"{repository.where('base_branch')} {base_branch!r} isn't a branch name")
    repository.done()

    paths = _Section(source, data, "paths")
    root = _path(source.parent, paths.text("root"))
    worktrees = _path_from_root(root, paths.text("worktrees", ".worktrees"))
    state_dir = _path_from_root(root, paths.text("state_dir", str(worktrees / "merge-train")))
    paths.done()
    if env.get("TRAIN_STATE_DIR"):
        state_dir = Path(env["TRAIN_STATE_DIR"]).expanduser().resolve()

    slots = _Section(source, data, "slots")
    slot_limit = slots.number("limit", 4, 1)
    slots.done()

    labels = _Section(source, data, "labels")
    parked_label, behavior_label = labels.text("parked", "parked"), labels.text("behavior", "behavior")
    labels.done()

    reviewers = _Section(source, data, "reviewers")
    coderabbit = reviewers.text("coderabbit", "coderabbitai")
    second_model = reviewers.text("second_model", "", empty=True)
    second_cap = reviewers.text("second_cap", "", empty=True)
    if second_cap and not re.fullmatch(r"\d{1,4}(\.\d{1,2})?", second_cap):
        raise reviewers.error(f'[reviewers] second_cap must be an amount like "1.50", not {second_cap!r}')
    brief = reviewers.text("second_brief", "", empty=True)
    second_brief = _path(source.parent, brief) if brief else None
    reviewers.done()

    ci = _Section(source, data, "ci")
    workflow, workflow_file = ci.text("workflow", "CI"), ci.text("workflow_file", "ci.yml")
    required = frozenset(ci.texts("required"))
    red_first = ci.text("red_first", "", empty=True)
    pr_only = frozenset(ci.texts("pr_only"))
    other = frozenset(ci.texts("other_workflow_checks"))
    ignored = ci.texts("ignored_job_prefixes")
    dispatch_only = ci.texts("dispatch_only_job_prefixes")
    feeders = _feeders(ci, ci.take("feeders", {}))
    proof_steps = _proof_steps(ci, ci.take("proof_steps", {}))
    lanes = ci.take("lanes", {})
    if not isinstance(lanes, dict) or not all(k and isinstance(v, str) and v.strip() for k, v in lanes.items()):
        raise ci.error("[ci.lanes] must map job-name prefixes to lane names")
    ci.done()
    for what, names in (
        ("red_first", {red_first} - {""}),
        ("pr_only", pr_only),
        ("other_workflow_checks", other),
        ("feeders", set(feeders)),
        ("proof_steps", set(proof_steps)),
    ):
        stray = sorted(names - required)
        if stray:
            raise ci.error(f"[ci] {what} names checks not in [ci] required: {', '.join(stray)}")
    never_in_ci = sorted(set(proof_steps) & other)
    if never_in_ci:
        raise ci.error(f"[ci] proof_steps names checks another workflow reports: {', '.join(never_in_ci)}")

    gates = _Section(source, data, "gates")
    quick = gates.command("quick", required=True)
    docs = gates.take("docs", [])
    if not isinstance(docs, list):
        raise gates.error("[gates] docs must be a list of commands")
    docs_gates = tuple(gates.check_texts("docs", item, required=True, repeats=True) for item in docs)
    changed_paths = gates.command("changed_paths")
    title = gates.command("title")
    busy = gates.text("busy", "", empty=True)
    # pgrep reads it as a POSIX extended regular expression; Python-only
    # syntax would make it match nothing, so the train would never wait.
    python_only = PYTHON_ONLY_RE.search(busy)
    if python_only:
        raise gates.error(f"[gates] busy uses {python_only.group()!r}, which isn't POSIX ERE (pgrep's syntax)")
    try:
        re.compile(busy)
    except re.error as error:
        raise gates.error(f"[gates] busy isn't a regular expression: {error}") from None
    target_env = gates.text("target_env", "", empty=True)
    if target_env and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", target_env):
        raise gates.error(f"[gates] target_env {target_env!r} isn't an environment variable name")
    gates.done()

    return Config(
        source=source,
        owner=owner,
        name=name,
        base_branch=base_branch,
        root=root,
        worktrees=worktrees,
        state_dir=state_dir,
        slot_limit=slot_limit,
        parked_label=parked_label,
        behavior_label=behavior_label,
        coderabbit=coderabbit,
        second_model=second_model,
        second_cap=second_cap,
        second_brief=second_brief,
        workflow=workflow,
        workflow_file=workflow_file,
        required_checks=required,
        red_first_check=red_first,
        pr_only_checks=pr_only,
        other_workflow_checks=other,
        feeders=MappingProxyType(feeders),
        proof_steps=MappingProxyType(proof_steps),
        ignored_job_prefixes=ignored,
        dispatch_only_job_prefixes=dispatch_only,
        job_lanes=tuple(lanes.items()),
        quick_gate=quick,
        docs_gates=docs_gates,
        changed_paths=changed_paths,
        title_check=title,
        busy=busy,
        target_env=target_env,
    )


def _proof_steps(ci: _Section, raw: object) -> dict[str, tuple[str, ...]]:
    """The steps each required check must have run for a pull request's own
    run of it to stand in for main's; none named (or no entry): never."""
    if not isinstance(raw, dict):
        raise ci.error("[ci.proof_steps] must be a table of required checks")
    return {check: ci.check_texts(f"proof_steps.{check!r}", steps) for check, steps in raw.items()}


def _feeders(ci: _Section, raw: object) -> dict[str, Feeders]:
    if not isinstance(raw, dict):
        raise ci.error("[ci.feeders] must be a table of required checks")
    found = {}
    for check, table in raw.items():
        if not isinstance(table, dict) or set(table) - {"needs", "shards"}:
            raise ci.error(f"[ci.feeders.{check!r}] takes only `needs` and `shards`")
        found[check] = Feeders(
            ci.check_texts(f"feeders.{check!r}.needs", table.get("needs", [])),
            ci.check_texts(f"feeders.{check!r}.shards", table.get("shards", [])),
        )
    return found
