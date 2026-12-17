"""The suite never reaches GitHub: a `gh` call no test fakes fails at once."""

import os
from pathlib import Path

import pytest

from merge_train import train
from merge_train.train import Stop


def test_an_unfaked_gh_call_fails_with_the_stubs_message() -> None:
    # `--version` needs no network: the real gh answers it, so only the stub fails it.
    with pytest.raises(Stop, match="gh is blocked in the merge_train tests"):
        train.run("gh", "--version")


def test_gh_reads_no_credentials_and_names_no_real_repository() -> None:
    config_dir = Path(os.environ.get("GH_CONFIG_DIR", "/nonexistent"))
    assert config_dir.is_dir()
    assert not any(config_dir.iterdir())
    assert train.gh_env()["GH_REPO"] == "example/example"
