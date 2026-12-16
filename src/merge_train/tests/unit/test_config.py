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


def test_a_gate_may_repeat_an_argument(tmp_path: Path) -> None:
    text = MINIMAL.replace(
        'quick = ["just", "verify"]', 'quick = ["uv", "run", "--with", "a", "--with", "b", "pytest"]'
    )
    assert load(tmp_path, text).quick_gate == ("uv", "run", "--with", "a", "--with", "b", "pytest")


def test_a_root_that_doesnt_exist_is_refused_at_load(tmp_path: Path) -> None:
    text = MINIMAL.replace('root = "/srv/widgets"', f'root = "{tmp_path / "missing"}"')
    with pytest.raises(ConfigError, match=r"\[paths\] root .*missing.* doesn't exist"):
        config.load({"TRAIN_CONFIG": str(write(tmp_path, text))}, tmp_path)
    assert config.load({"TRAIN_CONFIG": str(write(tmp_path, text.replace("missing", "")))}, tmp_path).root == tmp_path
