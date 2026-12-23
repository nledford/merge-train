"""merge-train.toml: where it is found, what it holds, and the errors a bad one gives."""

import tomllib
from pathlib import Path

import pytest

from merge_train import config
from merge_train.config import ConfigError, Feeders

EXAMPLE = Path(__file__).resolve().parents[4] / "examples" / "merge-train.toml"
MINIMAL = """
[repository]
owner = "acme"
name = "widgets"

[paths]
root = "/srv/widgets"

[gates]
quick = ["just", "verify"]
"""


def write(folder: Path, text: str, name: str = "merge-train.toml") -> Path:
    path = folder / name
    path.write_text(text)
    return path


def load(tmp_path: Path, text: str, **env: str) -> config.Config:
    """Parse `text` as a file in `tmp_path`; the root need not exist (`config.load` checks that)."""
    path = write(tmp_path, text)
    return config.parse(tomllib.loads(text), path, env)


def test_the_shipped_example_loads() -> None:
    if not EXAMPLE.is_file():
        pytest.skip(f"no source checkout here ({EXAMPLE} is only in the repository, not the wheel)")
    loaded = config.parse(tomllib.loads(EXAMPLE.read_text()), EXAMPLE, {})
    assert loaded.repo == "your-account/your-project"
    assert loaded.feeders["Tests"] == Feeders(("Changed paths",), ("Tests (shard ",))
    assert loaded.quick_gate == ("just", "verify")
    assert loaded.proof_steps == {"Lint": ("Run just lint",), "Tests": ("Run every shard passed",)}


def test_a_minimal_file_takes_the_neutral_defaults(tmp_path: Path) -> None:
    loaded = load(tmp_path, MINIMAL)
    assert loaded.repo == "acme/widgets"
    assert loaded.base_branch == "main"
    assert loaded.root == Path("/srv/widgets")
    assert loaded.worktrees == Path("/srv/widgets/.worktrees")
    assert loaded.state_dir == Path("/srv/widgets/.worktrees/merge-train")
    assert (loaded.slot_limit, loaded.parked_label, loaded.behavior_label) == (4, "parked", "behavior")
    assert loaded.required_checks == frozenset()
    assert (loaded.changed_paths, loaded.title_check, loaded.busy, loaded.target_env) == ((), (), "", "")


def test_relative_paths_resolve_against_the_file_then_the_root(tmp_path: Path) -> None:
    text = MINIMAL.replace('root = "/srv/widgets"', 'root = "checkout"\nworktrees = "wt"\nstate_dir = "../state"')
    loaded = load(tmp_path, text)
    assert loaded.root == (tmp_path / "checkout").resolve()
    assert loaded.worktrees == (tmp_path / "checkout" / "wt").resolve()
    assert loaded.state_dir == (tmp_path / "state").resolve()


def test_the_state_dir_variable_overrides_the_file(tmp_path: Path) -> None:
    assert load(tmp_path, MINIMAL, TRAIN_STATE_DIR=str(tmp_path / "s")).state_dir == (tmp_path / "s").resolve()


def test_train_config_wins_over_the_state_dir_and_the_working_directory(tmp_path: Path) -> None:
    state, cwd = tmp_path / "state", tmp_path / "cwd"
    state.mkdir(), cwd.mkdir()
    chosen = write(tmp_path, MINIMAL, "chosen.toml")
    write(state, MINIMAL)
    write(cwd, MINIMAL)
    assert config.find({"TRAIN_CONFIG": str(chosen), "TRAIN_STATE_DIR": str(state)}, cwd) == chosen
    assert config.find({"TRAIN_STATE_DIR": str(state)}, cwd) == state / "merge-train.toml"
    assert config.find({}, cwd) == cwd / "merge-train.toml"


def test_no_file_names_every_place_looked(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="no merge-train.toml at .*TRAIN_CONFIG.*TRAIN_STATE_DIR"):
        config.load({}, tmp_path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param(("[gates]", "[gate]"), r"unknown tables: gate", id="unknown table"),
        pytest.param(
            ('name = "widgets"', 'name = "widgets"\nbranch = "x"'), r"\[repository\] has unknown keys: branch"
        ),
        pytest.param(('owner = "acme"', ""), r"\[repository\] owner is required", id="missing owner"),
        pytest.param(('owner = "acme"', 'owner = "a b"'), r"isn't a GitHub owner", id="bad owner"),
        pytest.param(('root = "/srv/widgets"', ""), r"\[paths\] root is required", id="missing root"),
        pytest.param(('quick = ["just", "verify"]', "quick = []"), r"\[gates\] quick must name", id="empty gate"),
        pytest.param(('quick = ["just", "verify"]', 'quick = "just verify"'), r"must be a list", id="gate string"),
        pytest.param(
            ("[gates]", "[slots]\nlimit = 0\n[gates]"), r"\[slots\] limit must be a whole number of at least 1"
        ),
        pytest.param(("[gates]", "[slots]\nlimit = true\n[gates]"), r"\[slots\] limit must be a whole number"),
        pytest.param(("[gates]", "[labels]\nparked = ''\n[gates]"), r"\[labels\] parked must be a non-empty string"),
        pytest.param(("[gates]", "[ci]\nrequired = ['A', 'A']\n[gates]"), r"\[ci\] required lists a value twice"),
        pytest.param(
            ("[gates]", "[ci]\nred_first = 'R'\n[gates]"), r"red_first names checks not in \[ci\] required: R"
        ),
        pytest.param(("[gates]", "[ci.feeders.X]\nneeds = ['a']\n[gates]"), r"feeders names checks not in"),
        pytest.param(
            ("[gates]", "[ci]\nother_workflow_checks = ['T']\n[gates]"), r"other_workflow_checks names checks not in"
        ),
        pytest.param(("[gates]", "[ci.feeders.X]\nneeds = 'a'\n[gates]"), r"must be a list"),
        pytest.param(("[gates]", "[ci.feeders.X]\nafter = ['a']\n[gates]"), r"takes only `needs` and `shards`"),
        pytest.param(("[gates]", "[ci.lanes]\nUI = 3\n[gates]"), r"\[ci.lanes\] must map"),
        pytest.param(('quick = ["just", "verify"]', 'quick = ["x"]\nbusy = "("'), r"busy isn't a regular expression"),
        pytest.param(('quick = ["just", "verify"]', 'quick = ["x"]\ntarget_env = "A B"'), r"isn't an environment"),
        pytest.param(('quick = ["just", "verify"]', 'quick = ["x"]\ndocs = [[]]'), r"\[gates\] docs must name"),
        pytest.param(('name = "widgets"', 'name = "widgets"\nbase_branch = "-x"'), r"isn't a branch name"),
        pytest.param(('name = "widgets"', 'name = "widgets"\nbase_branch = "main..x"'), r"isn't a branch name"),
        pytest.param(('owner = "acme"', 'owner = ".."'), r"isn't a GitHub owner", id="dots owner"),
        pytest.param(('name = "widgets"', 'name = "."'), r"isn't a GitHub owner or repository name", id="dot name"),
        pytest.param(("[gates]", "[ci.lanes]\n'' = 'ui'\n[gates]"), r"\[ci.lanes\] must map", id="empty lane key"),
        pytest.param(
            ('quick = ["just", "verify"]', 'quick = ["x"]\nbusy = "just \\\\d"'), r"busy uses .* POSIX", id="busy \\d"
        ),
        pytest.param(
            ('quick = ["just", "verify"]', 'quick = ["x"]\nbusy = "(?:just)"'), r"busy uses .* POSIX", id="busy (?:"
        ),
    ],
)
def test_a_bad_file_is_refused_naming_the_key(tmp_path: Path, change: tuple[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message) as refused:
        load(tmp_path, MINIMAL.replace(*change, 1))
    assert str(tmp_path) in str(refused.value)


def test_invalid_toml_is_refused_with_its_position(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"not valid TOML: .*line 1"):
        config.load({"TRAIN_CONFIG": str(write(tmp_path, "[repository\n"))}, tmp_path)


def test_feeders_keep_needs_and_shards_apart(tmp_path: Path) -> None:
    text = MINIMAL + "\n[ci]\nrequired = ['UI']\n[ci.feeders.UI]\nneeds = ['Paths']\nshards = ['UI (shard ']\n"
    assert load(tmp_path, text).feeders == {"UI": Feeders(("Paths",), ("UI (shard ",))}


def test_the_second_review_takes_its_model_cap_and_brief_from_the_file(tmp_path: Path) -> None:
    text = MINIMAL + '\n[reviewers]\nsecond_model = "provider/model"\nsecond_cap = "2.00"\nsecond_brief = "brief.md"\n'
    loaded = load(tmp_path, text)
    assert (loaded.second_model, loaded.second_cap) == ("provider/model", "2.00")
    assert loaded.second_brief == (tmp_path / "brief.md").resolve()
    assert (load(tmp_path, MINIMAL).second_model, load(tmp_path, MINIMAL).second_brief) == ("", None)


def test_a_second_review_cap_that_isnt_an_amount_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"\[reviewers\] second_cap must be an amount"):
        load(tmp_path, MINIMAL + '\n[reviewers]\nsecond_cap = "a lot"\n')


def test_the_state_dir_variable_with_no_file_there_is_refused_naming_both_places(tmp_path: Path) -> None:
    """A state dir with no file there never falls back to the working
    directory's file: that would share one project's state with another's."""
    write(tmp_path, MINIMAL)
    with pytest.raises(ConfigError, match=r"no merge-train.toml at .*empty/merge-train.toml.*TRAIN_CONFIG"):
        config.find({"TRAIN_STATE_DIR": str(tmp_path / "empty")}, tmp_path)


def test_a_command_may_repeat_an_argument(tmp_path: Path) -> None:
    argv = '["uv", "run", "--with", "a", "--with", "b", "pytest"]'
    text = MINIMAL.replace(
        'quick = ["just", "verify"]',
        f"quick = {argv}\ndocs = [{argv}]\nchanged_paths = {argv}\ntitle = {argv}",
    )
    loaded = load(tmp_path, text)
    expected = ("uv", "run", "--with", "a", "--with", "b", "pytest")
    assert (loaded.quick_gate, loaded.docs_gates, loaded.changed_paths, loaded.title_check) == (
        expected,
        (expected,),
        expected,
        expected,
    )


def test_load_reads_from_the_folder_it_is_given_not_the_process_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "given").mkdir()
    (tmp_path / "process").mkdir()
    write(tmp_path / "given", MINIMAL.replace('root = "/srv/widgets"', f'root = "{tmp_path}"'))
    monkeypatch.chdir(tmp_path / "process")
    assert config.load({}, tmp_path / "given").source == tmp_path / "given" / "merge-train.toml"


def test_a_root_that_doesnt_exist_is_refused_at_load(tmp_path: Path) -> None:
    text = MINIMAL.replace('root = "/srv/widgets"', f'root = "{tmp_path / "missing"}"')
    with pytest.raises(ConfigError, match=r"\[paths\] root .*missing.* doesn't exist"):
        config.load({"TRAIN_CONFIG": str(write(tmp_path, text))}, tmp_path)
    assert config.load({"TRAIN_CONFIG": str(write(tmp_path, text.replace("missing", "")))}, tmp_path).root == tmp_path


FULL = """
[repository]
owner = "acme"
name = "widgets"
base_branch = "trunk"

[paths]
root = "/srv/widgets"
worktrees = "/srv/wt"
state_dir = "/srv/state"

[slots]
limit = 2

[labels]
parked = "on-hold"
behavior = "behaviour"

[reviewers]
coderabbit = "rabbit"
second_model = "provider/model"
second_cap = "3"
second_brief = "/srv/brief.md"

[ci]
workflow = "Checks"
workflow_file = "checks.yml"
required = ["Lint", "Tests", "Title", "Red", "Mutants"]
red_first = "Red"
pr_only = ["Mutants"]
other_workflow_checks = ["Title", "Red"]
ignored_job_prefixes = ["Nightly"]
dispatch_only_job_prefixes = ["Full"]

[ci.feeders."Tests"]
needs = ["Paths"]
shards = ["Tests (shard "]

[ci.feeders."Mutants"]
shards = ["Mutants (shard "]

[ci.proof_steps]
"Tests" = ["Run just test", "Run just doc"]
"Lint" = []

[ci.lanes]
"UI" = "ui"

[gates]
quick = ["just", "quick"]
docs = [["just", "docs"], ["just", "links"]]
changed_paths = ["sh", "lanes.sh"]
title = ["just", "title"]
busy = "just (quick|test)"
target_env = "cargo_target"
"""


def test_every_key_reaches_the_configuration(tmp_path: Path) -> None:
    assert load(tmp_path, FULL) == config.Config(
        source=tmp_path / "merge-train.toml",
        owner="acme",
        name="widgets",
        base_branch="trunk",
        root=Path("/srv/widgets"),
        worktrees=Path("/srv/wt"),
        state_dir=Path("/srv/state"),
        slot_limit=2,
        parked_label="on-hold",
        behavior_label="behaviour",
        coderabbit="rabbit",
        second_model="provider/model",
        second_cap="3",
        second_brief=Path("/srv/brief.md"),
        workflow="Checks",
        workflow_file="checks.yml",
        required_checks=frozenset({"Lint", "Tests", "Title", "Red", "Mutants"}),
        red_first_check="Red",
        pr_only_checks=frozenset({"Mutants"}),
        other_workflow_checks=frozenset({"Title", "Red"}),
        feeders={"Tests": Feeders(("Paths",), ("Tests (shard ",)), "Mutants": Feeders((), ("Mutants (shard ",))},
        proof_steps={"Tests": ("Run just test", "Run just doc"), "Lint": ()},
        ignored_job_prefixes=("Nightly",),
        dispatch_only_job_prefixes=("Full",),
        job_lanes=(("UI", "ui"),),
        quick_gate=("just", "quick"),
        docs_gates=(("just", "docs"), ("just", "links")),
        changed_paths=("sh", "lanes.sh"),
        title_check=("just", "title"),
        busy="just (quick|test)",
        target_env="cargo_target",
    )


def test_absent_keys_take_the_neutral_defaults(tmp_path: Path) -> None:
    assert load(tmp_path, MINIMAL) == config.Config(
        source=tmp_path / "merge-train.toml",
        owner="acme",
        name="widgets",
        base_branch="main",
        root=Path("/srv/widgets"),
        worktrees=Path("/srv/widgets/.worktrees"),
        state_dir=Path("/srv/widgets/.worktrees/merge-train"),
        slot_limit=4,
        parked_label="parked",
        behavior_label="behavior",
        coderabbit="coderabbitai",
        second_model="",
        second_cap="",
        second_brief=None,
        workflow="CI",
        workflow_file="ci.yml",
        required_checks=frozenset(),
        red_first_check="",
        pr_only_checks=frozenset(),
        other_workflow_checks=frozenset(),
        feeders={},
        proof_steps={},
        ignored_job_prefixes=(),
        dispatch_only_job_prefixes=(),
        job_lanes=(),
        quick_gate=("just", "verify"),
        docs_gates=(),
        changed_paths=(),
        title_check=(),
        busy="",
        target_env="",
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("[gates]", "[a]\n[b]\n[gates]"), "unknown tables: a, b"),
        (('name = "widgets"', 'name = "widgets"\nx = 1\ny = 2'), "[repository] has unknown keys: x, y"),
        (('[repository]\nowner = "acme"\nname = "widgets"\n', "repository = 3\n"), "[repository] must be a table"),
        (('owner = "acme"', 'owner = "a b"'), "[repository] owner 'a b' isn't a GitHub owner or repository name"),
        (('name = "widgets"', 'name = "."'), "[repository] name '.' isn't a GitHub owner or repository name"),
        (
            ('name = "widgets"', 'name = "w"\nbase_branch = "a..b"'),
            "[repository] base_branch 'a..b' isn't a branch name",
        ),
        (('owner = "acme"', ""), "[repository] owner is required"),
        (("[gates]", "[labels]\nparked = ' '\n[gates]"), "[labels] parked must be a non-empty string"),
        (("[gates]", "[ci]\nred_first = 3\n[gates]"), "[ci] red_first must be a string"),
        (("[gates]", "[slots]\nlimit = 0\n[gates]"), "[slots] limit must be a whole number of at least 1"),
        (('quick = ["just", "verify"]', ""), "[gates] quick is required"),
        (('quick = ["just", "verify"]', "quick = []"), "[gates] quick must name at least one argument"),
        (('quick = ["just", "verify"]', 'quick = ["", "x"]'), "[gates] quick must be a list of non-empty strings"),
        (("[gates]", "[ci]\nrequired = ['A', 'A']\n[gates]"), "[ci] required lists a value twice"),
        (("[gates]", "[ci]\npr_only = ['B', 'A']\n[gates]"), "[ci] pr_only names checks not in [ci] required: A, B"),
        (("[gates]", "[ci]\nfeeders = 3\n[gates]"), "[ci.feeders] must be a table of required checks"),
        (
            ("[gates]", "[ci]\nrequired = ['X']\n[ci.feeders.X]\nneeds = 'a'\n[gates]"),
            "[ci] feeders.'X'.needs must be a list of non-empty strings",
        ),
        (
            ("[gates]", "[ci]\nrequired = ['X']\n[ci.feeders.X]\nshards = 'a'\n[gates]"),
            "[ci] feeders.'X'.shards must be a list of non-empty strings",
        ),
        (
            ("[gates]", "[ci]\nrequired = ['X']\n[ci.feeders.X]\nnext = ['a']\n[gates]"),
            "[ci.feeders.'X'] takes only `needs` and `shards`",
        ),
        (("[gates]", "[ci]\nproof_steps = 3\n[gates]"), "[ci.proof_steps] must be a table of required checks"),
        (
            ("[gates]", "[ci]\nrequired = ['X']\n[ci.proof_steps]\nX = 'a'\n[gates]"),
            "[ci] proof_steps.'X' must be a list of non-empty strings",
        ),
        (
            ("[gates]", "[ci]\nrequired = ['X']\n[ci.proof_steps]\nY = ['a']\n[gates]"),
            "[ci] proof_steps names checks not in [ci] required: Y",
        ),
        (
            (
                "[gates]",
                "[ci]\nrequired=['X','W']\nother_workflow_checks=['X','W']\nproof_steps={X=['a'],W=['a']}\n[gates]",
            ),
            "[ci] proof_steps names checks another workflow reports: W, X",
        ),
        (("[gates]", "[ci.lanes]\nUI = ''\n[gates]"), "[ci.lanes] must map job-name prefixes to lane names"),
        (('quick = ["just", "verify"]', 'quick = ["x"]\ndocs = "x"'), "[gates] docs must be a list of commands"),
        (('quick = ["just", "verify"]', 'quick = ["x"]\ndocs = [[]]'), "[gates] docs must name at least one argument"),
        (
            ('quick = ["just", "verify"]', 'quick = ["x"]\nbusy = "a\\\\d"'),
            "[gates] busy uses '\\\\d', which isn't POSIX ERE (pgrep's syntax)",
        ),
        (
            ('quick = ["just", "verify"]', 'quick = ["x"]\ntarget_env = "1A"'),
            "[gates] target_env '1A' isn't an environment variable name",
        ),
        (
            ("[gates]", "[reviewers]\nsecond_cap = '1.505'\n[gates]"),
            "[reviewers] second_cap must be an amount like \"1.50\", not '1.505'",
        ),
    ],
)
def test_each_refusal_says_exactly_what_is_wrong(tmp_path: Path, change: tuple[str, str], message: str) -> None:
    with pytest.raises(ConfigError) as refused:
        load(tmp_path, MINIMAL.replace(*change, 1))
    assert str(refused.value) == f"{tmp_path / 'merge-train.toml'}: {message}"


def test_feeders_with_no_needs_or_no_shards_take_none(tmp_path: Path) -> None:
    text = MINIMAL + "\n[ci]\nrequired = ['A', 'B']\n[ci.feeders.A]\nneeds = ['x']\n[ci.feeders.B]\nshards = ['y']\n"
    assert load(tmp_path, text).feeders == {"A": Feeders(("x",), ()), "B": Feeders((), ("y",))}


def test_upper_and_lower_case_target_env_names_are_accepted(tmp_path: Path) -> None:
    for name in ("CARGO_TARGET_DIR", "build_dir", "_X9"):
        text = MINIMAL.replace('quick = ["just", "verify"]', f'quick = ["x"]\ntarget_env = "{name}"')
        assert load(tmp_path, text).target_env == name


def test_an_absolute_root_is_kept_as_written(tmp_path: Path) -> None:
    """Not resolved through a symlink: the worktrees and state paths derive from it as the user wrote it."""
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    text = MINIMAL.replace('root = "/srv/widgets"', f'root = "{tmp_path / "link"}"')
    loaded = load(tmp_path, text)
    assert loaded.root == tmp_path / "link"
    assert loaded.worktrees == tmp_path / "link" / ".worktrees"
    assert loaded.state_dir == tmp_path / "link" / ".worktrees" / "merge-train"


def test_a_relative_root_resolves_against_a_symlinked_config_folder(tmp_path: Path) -> None:
    real = tmp_path / "real"
    checkout = real / "checkout"
    checkout.mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(real)
    write(real, MINIMAL.replace('root = "/srv/widgets"', 'root = "checkout"'))
    loaded = config.load({"TRAIN_CONFIG": str(link / "merge-train.toml")}, tmp_path)
    assert loaded.root == checkout
    assert loaded.worktrees == checkout / ".worktrees"
    assert loaded.state_dir == checkout / ".worktrees" / "merge-train"


def test_absolute_worktrees_and_state_paths_are_kept_as_written(tmp_path: Path) -> None:
    text = MINIMAL.replace(
        'root = "/srv/widgets"',
        'root = "/srv/widgets"\nworktrees = "/srv/../worktrees"\nstate_dir = "/srv/../state"',
    )
    loaded = load(tmp_path, text)
    assert loaded.worktrees == Path("/srv/../worktrees")
    assert loaded.state_dir == Path("/srv/../state")


def test_load_reads_the_working_directorys_file_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(tmp_path, MINIMAL.replace('root = "/srv/widgets"', f'root = "{tmp_path}"'))
    monkeypatch.chdir(tmp_path)
    assert config.load({}).repo == "acme/widgets"


def test_the_missing_file_message_names_every_way_to_give_one(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as refused:
        config.load({}, tmp_path)
    assert str(refused.value) == (
        f"no merge-train.toml at {tmp_path / 'merge-train.toml'}: set TRAIN_CONFIG, put one in $TRAIN_STATE_DIR, "
        "or run from a folder holding one (see examples/merge-train.toml)"
    )


def test_an_unreadable_file_is_refused_naming_it(tmp_path: Path) -> None:
    (tmp_path / "dir.toml").mkdir()
    with pytest.raises(ConfigError, match=r"dir.toml: can't read it: "):
        config.load({"TRAIN_CONFIG": str(tmp_path / "dir.toml")}, tmp_path)
