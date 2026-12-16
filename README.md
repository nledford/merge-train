# merge-train

Lands [Ladderback](https://github.com/nledford/Ladderback) pull requests one at a time, or in batches of up to three verified together, with the guards described in `merge-train run --help`. It is the maintainer's local tooling, moved out of Ladderback's scratch folder.

## Install

```sh
uv tool install git+https://github.com/nledford/merge-train
```

Python 3.15 or later; no runtime dependencies. It shells out to `git`, `gh`, `just`, `uvx`, and, for reviews, `coderabbit`, `omp`, `jq` and `flock`.

## Configuration

|Variable|Default|Meaning|
|---|---|---|
|`TRAIN_ROOT`|`/Users/nledford/Projects/rust/ladderback`|The Ladderback checkout; worktrees are under `$TRAIN_ROOT/.worktrees`|
|`TRAIN_STATE_DIR`|`$TRAIN_ROOT/.worktrees/scratch`|State: `heavy.lock`, `state/` (train log, `seen-reviews.json`, `batch.lock`, `receipts/`, `coderabbit.lock`), `verify/`, `bundles/`, quick-ci logs|

## Commands

Each subcommand takes exactly the arguments its old script took.

|Command|Was|Does|
|---|---|---|
|`merge-train run [--coderabbit] [--fixes-main] WORKTREE...`|`train.py …`|Lands each worktree's PR in turn|
|`merge-train run --batch [--dry-run] PR [PR [PR]]`|`train.py --batch …`|Lands up to three PRs as one tested batch|
|`merge-train run --test`|`train.py --test`|The train's decision tests, against the installed package|
|`merge-train open-pr --worktree W --body-file F …`|`open_pr.py …`|Opens a worktree's PR within the open-PR slots|
|`merge-train verify WORKTREE …`|`verify.py …`|Runs the local checks on a worktree under the heavy-check lock|
|`merge-train cr-wait wait` / `limited FILE`|`cr_wait.py …`|Waits for a free CodeRabbit review; tells a rate-limited one|
|`merge-train review WORKTREE CONTEXT [BASE]`|`review.sh …`|CodeRabbit's review and, with `SECOND_REVIEW=1`, the second review|
|`merge-train second-review WORKTREE BASE CONTEXT [MODEL] [CAP]`|`second-review.sh …`|The second adversarial review through Otari|

`python -m merge_train …` works the same way.

## Development

```sh
uv run pytest
uv run ruff check && uv run ruff format --check
uv run ty check
uv build
```
