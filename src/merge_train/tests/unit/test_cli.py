"""The command line: how each subcommand reaches its code."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from merge_train import cli


def test_the_second_review_gets_its_settings_from_the_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "merge-train.toml").write_text(
        '[repository]\nowner = "acme"\nname = "widgets"\n[paths]\nroot = "/srv/w"\nstate_dir = "/srv/state"\n'
        '[reviewers]\nsecond_model = "provider/model"\nsecond_cap = "2.00"\nsecond_brief = "brief.md"\n'
        '[gates]\nquick = ["true"]\n'
    )
    monkeypatch.setenv("TRAIN_CONFIG", str(tmp_path / "merge-train.toml"))
    seen: list[dict[str, str]] = []
    monkeypatch.setattr(
        cli.subprocess, "run", lambda args, env, check: seen.append(env) or SimpleNamespace(returncode=0)
    )
    assert cli.COMMANDS["second-review"](["wt", "base", "ctx"]) == 0
    assert {k: seen[0].get(k) for k in ("TRAIN_SECOND_MODEL", "TRAIN_SECOND_CAP", "TRAIN_SECOND_BRIEF")} == {
        "TRAIN_SECOND_MODEL": "provider/model",
        "TRAIN_SECOND_CAP": "2.00",
        "TRAIN_SECOND_BRIEF": str((tmp_path / "brief.md").resolve()),
    }
