# merge-train

Lands a GitHub repository's pull requests one at a time, or in batches of up to three verified together, with guards learned from real incidents:

- the PR number comes from the branch, never typed;
- the branch is rebased onto the base branch and passes the project's local gate before it is pushed, with a lease on GitHub's head;
- each PR waits for CI on the main commit it was tested on, and a red main stops the train; only the ruleset's required checks count, and one that main hasn't finished isn't waited for when the merged PR's own CI passed it on the same files ([below](#checks-the-merged-pull-request-already-passed));
- a required job GitHub never started is rerun (for want of a runner, after a growing wait, up to a cap);
- a merge is pinned to the tested head, and main's tree must equal the tested tree after it;
- at most a configured number of open PRs count (parked ones don't), and reviews and failed checks are said once.

A batch squashes its PRs onto main in a worktree, runs the local gate and a dispatched CI run on the combined tree, then merges each PR pinned to its tested head; main moving meanwhile rebuilds and retests, and a red batch retests one PR alone. Each batch leaves a JSON receipt. Run `merge-train run --batch --dry-run PR...` during the soak period: it performs the local build only and writes an audit receipt without pushing, dispatching, or merging.

## Install

```sh
uv tool install git+https://github.com/nledford/merge-train
```

Python 3.15 or later; no runtime dependencies. It shells out to `git`, `gh` (logged in), `uvx`, your project's gate commands, and, for reviews, `coderabbit`, `omp`, `jq` and `flock`.

## Configuration

merge-train reads `merge-train.toml` from `$TRAIN_CONFIG`, else `$TRAIN_STATE_DIR/merge-train.toml`, else `./merge-train.toml`. [`examples/merge-train.toml`](examples/merge-train.toml) documents every key; a minimal file names the repository, the checkout and the local gate:

```toml
[repository]
owner = "your-account"
name = "your-project"

[paths]
root = "/path/to/your-project"

[ci]
required = ["Lint", "Tests", "Pull request title"]

[gates]
quick = ["just", "verify"]
```

The file is checked once at start: an unknown key, a wrong type or a check named outside `[ci] required` stops it with the file and the key. `$TRAIN_STATE_DIR` overrides `[paths] state_dir`, which holds `heavy.lock`, `state/` (the train log, `seen-reviews.json`, `train.lock`, `receipts/`, `coderabbit.lock`), `verify/`, `bundles/` and the gate's logs.

### Checks the merged pull request already passed

After a merge, main's CI runs again what the pull request's own CI ran. `[ci.proof_steps]` names, per required check, the steps that must have run and passed for the pull request's run to stand in for main's:

```toml
[ci.proof_steps]
"Tests" = ["Run just test", "Contract tests"]
```

A check with no entry, or an empty list, is always waited for, so without the table the train waits for every check. With it, the next PR doesn't wait for a check main hasn't finished (queued, running, or never started) on commit C when all of this is proven:

- C is the merge commit of one pull request into the base branch, from the repository itself, and has one parent;
- the pull request's head contains that parent and has the same tree as C, and no other pull request ever had its branch;
- the newest `pull_request` run of the CI workflow on that head was made at least 10 minutes after the pull request's base branch last changed;
- in that run the check's job succeeded, every step named here ran and succeeded in it, every job in its `[ci.feeders]` entry succeeded (a skipped one didn't), and all of them finished within the 24 hours before the merge;
- main's own CI passed the commit before C, so the train never goes past two unfinished commits in a row.

Anything else, a failed read or an unexpected answer included, isn't proof: the train waits as before, and says once which fact is missing. Every step the job can skip must be in the table, whether an `if:`, a matrix leg or a changed path decides it: the train doesn't notice that a step left out was skipped on the pull request. Nor does it compare the runner: a job that runs on another machine or image for a pull request than on main still counts when its named steps ran. Copy each name as GitHub shows it in the run: a step's `name:`, else `Run ` and the first line of its `run:`. A step that uses an action in the same repository has no stable name (GitHub adds the commit), so give it one. A name that no longer matches makes the train wait.

A failure on main still stops the train, proven or not. The train goes on reading main's CI on a commit it went past until it passes: before it arms or makes a merge, where a read that keeps failing for 15 minutes stops it, and every 90 seconds while a PR is armed. A run that ends any way but green stops the train, turns off the auto-merge it armed and holds the PR; a canceled run or a timeout counts too, unless a newer push run of the same commit exists. A run that never ends has no deadline of its own, but the PR after the next one then waits for main's own CI. The cost is that one more PR can land before a failure on main shows.

The log names each check the train didn't wait for and the run that proves it, and `state/receipts/<time>-<commit>-proven-<PR>.json` records both. While the train runs, it still reruns a job GitHub never started, and stops when its reruns are used up. When it ends with a commit it went past unfinished, it names it: from then on, only a workflow of the project's own, or a person, reruns such a job. A batch waits for main's own CI before it builds its combined tree, whose run, not a `pull_request` one, proves nothing; a member it lands on its own goes as any single PR does.

## Commands

|Command|Does|
|---|---|
|`merge-train run [--coderabbit] [--fixes-main] WORKTREE...`|Lands each worktree's PR in turn|
|`merge-train run --batch [--dry-run] PR [PR [PR]]`|Lands up to three PRs as one tested batch|
|`merge-train run --test`|The shipped tests (unit, integration and features) against the installed package; needs no configuration|
|`merge-train admit PR`|Admits one PR for a hand merge after the train's checks: posts `merge-train/admitted` on its head and leaves a receipt|
|`merge-train open-pr --worktree W --body-file F …`|Opens a worktree's PR as a draft, within the open-PR slots|
|`merge-train verify WORKTREE …`|Runs the local checks on a worktree under the heavy-check lock (its steps are a Rust workspace's recipes for now)|
|`merge-train cr-wait wait` / `limited FILE`|Waits for a free CodeRabbit review; tells a rate-limited one|
|`merge-train review WORKTREE CONTEXT [BASE]`|CodeRabbit's local review and, with `SECOND_REVIEW=1`, the second review|
|`merge-train second-review WORKTREE BASE CONTEXT [MODEL] [CAP]`|A second adversarial review by another model, through `omp`|

The receipt's `comparison` has one row per PR, in the order asked for: what the serial train does (`land-singly`) and the runner time of the PR's own pull-request CI runs on its head (`serial_runner_seconds`), against the batch's plan (`batch`, `merge-directly`, `land-singly`, or `pending` for a PR the train never reached) and `why` it lands outside the batch. A dry run records the same plan. Each attempt records its own combined tree's changed-path lanes; a dispatched attempt also records required versus non-gating checks and `runner_seconds`, the wall-clock time its jobs ran (not billed minutes), read once the run has ended, with its per-PR share. A runner time GitHub couldn't report is `null`, never 0, and `runner_seconds_complete: false` marks a figure that is a lower bound (a run or job still going, or more jobs or runs than one page). Keep one receipt per queue during the soak and compare the batch decisions with the serial train before removing `--dry-run`.

One train runs at a time per state dir. Every `merge-train run`, including a batch and a dry run, holds `state/train.lock` from its start to its end, CI waits included. A second train refuses before it touches any PR, branch or checkout. It names the running train's command, pid and start time on stderr, not in the running train's `train.log`, and exits 3. The lock goes with the holder's process, so a train that was killed or crashed never leaves it held. The lock lives in the state dir, so trains with different state dirs (`$TRAIN_STATE_DIR`, or configurations whose `state_dir` differs) don't block each other, even for the same repository. During an upgrade, a train from an install older than the lock and a train from a newer one don't see each other's locks, so upgrade only while no train runs. To add a PR while a train runs, wait for that train to end, then start the next one; [merge-train#18](https://github.com/nledford/merge-train/issues/18) tracks adding to a running train.

A merge a train armed outlives the train, so two more checks guard it. A train that leaves its merge wait without a merge turns off the auto-merge it armed and says `#N: auto-merge turned off`. That covers a stop on failed checks, findings, a closed PR or the 2 h deadline, an error, Ctrl-C and SIGTERM. If GitHub refuses, it says a `WARNING` line naming the PR and the command to turn it off. A train killed with SIGKILL can't clean up, so every train, once it holds the lock, reads the open PRs and refuses with exit 3 while any PR into the base branch has auto-merge on, naming each by number and title. A PR armed into another base, such as a release branch, merges there by design and doesn't block a train. The check runs once, as the train starts, and reads the newest 200 open PRs: a merge a person arms while a train runs is seen by the next train, and an armed PR older than the newest 200 isn't seen. Killing a train therefore never leaves an armed PR silently: the next train refuses and names it. Let the PR merge, or turn its auto-merge off with `gh pr merge <number> --disable-auto`, then start the train.

The train posts a `merge-train/admitted` commit status on each PR's exact head, with the `gh` token it already uses: `pending` while the PR is queued (`queued, 2nd`) or in a batch (`in batch <receipt>`), `success` just before the train arms or makes its merge (`admitted for merge`), and `failure` with the reason when the train holds it (`held: is parked`). A status belongs to its commit, so a push after admission leaves the new head without one. `merge-train admit PR` makes the same checks as a batch, a stack aside, for a one-off hand merge, posts the status, and writes `state/receipts/<time>-admit-<PR>.json`; it exits 1 when it holds the PR or GitHub didn't take the status. For now the status runs in shadow mode: no ruleset requires it, so a post GitHub refuses twice is said (`couldn't post merge-train/admitted …`) and never stops a train. A dry run posts nothing.

A worktree whose branch has no open PR stops the train, unless its PR merged before the train reached it. When the branch's most recent PR merged into main and the worktree holds no commit that PR's merged head lacks (the train fetches that head first), the train skips the worktree: it says `#N merged outside the train; skipping NAME`, cleans the worktree up as after its own merge and goes on to the next one. If the merged head carries the train's own `merge-train/admitted` success (an earlier train armed it, then died), the train first makes the tree check it makes after its own merges and stops on a difference. A cleanup deletes the branch on GitHub only while its tip is still the merged head, so a commit pushed after the merge keeps it. A PR closed without merging, merged into another branch, followed by local commits, or whose merged head can't be fetched still stops the train, as does a worktree on a detached HEAD. In a batch's receipt, a member skipped this way is recorded as skipped, not landed.

GitHub merges an armed PR onto whatever main is when its checks finish, without testing it again, so a merge outside the train while a PR is armed would land that PR on a tree nothing tested. The admitted status, once required, refuses most such merges; an admin can still bypass it, so the train protects an armed PR itself. While a PR is armed it reads main's tip every minute (with git, no API call). When main moves to a commit the train didn't merge, it turns the PR's auto-merge off and reads the PR again to confirm it off before any push: a turn-off that fails or isn't confirmed stops the train, which never merges then. With the merge confirmed off, it posts `failure` on the old head, says the outside merge (the commit, its PR, who merged it), records it in `state/receipts/<time>-<commit>-outside-<PR>.json`, then lands the PR once more on the new main: rebase, the local gate, push with a lease, main's CI, and the merge armed on the new head, which gets `pending`, then `success`. A move the train sees just before it arms the merge, or before a stacked PR's merge is asked, lands the PR again the same way; a new tip that is the PR's own squash goes straight to the tree check. A second outside move or a rebase conflict stops the train; a PR GitHub merged before the turn-off stops it at the tree check, which names the outside merge. A PR a batch merges directly is merged only if main's tip, read again just before the merge, hasn't moved; otherwise the single-PR train lands it. So add a PR to the running train, or the next one, rather than merging it by hand.

`open-pr` (which pushes only its own branch), `verify` and the reviews take no train lock: none of them rebases a PR, arms a merge or merges, so they run beside a train. `admit` takes the lock, so a hand merge isn't admitted while a train runs.

Every progress line starts with the command's name (`train: `); `train: STOP` means it stopped and the rest didn't run. `python -m merge_train …` works the same way.

## Development

Every workflow is a [`just`](https://just.systems) recipe, and CI runs the same ones; `just` lists them.

|Recipe|Does|
|---|---|
|`just setup`|Installs the locked dev tools and the git hooks in `.githooks/`|
|`just fmt`, `just fmt-check`|Formats the code; checks it is formatted|
|`just lint`, `just lint-workflows`|ruff's lints and formatting check, and ty's type check; actionlint on the workflows|
|`just test-unit`, `test-integration`, `test-features`|The decisions with a fake GitHub; real git in throwaway repositories; the rules as Given/When/Then scenarios (pytest-bdd)|
|`just test`|All three suites|
|`just mutants [base]`, `just mutants-full`|mutmut on the lines changed since `base` (default `origin/main`), against `mutants-baseline.txt`; on everything|
|`just mutants-baseline`|mutmut on every mutant `mutants-baseline.txt` lists: fails when one is caught now or no longer exists (weekly in CI)|
|`just mutants-rekey`|Renames the baseline's entries to the current mutmut names, matched by each entry's fingerprint|
|`just red-first [base]`|Checks a behavior branch's first commit is a `test:` commit whose tests fail, and every later behavior commit follows a red `test:` commit|
|`just check-pr-title TITLE`|Checks a title is a Conventional Commit|
|`just verify`|`fmt-check`, `lint`, `test` and `build`: run before a push|
|`just build`, `just install`|Builds the wheel and sdist into `dist/`; installs the wheel as the `merge-train` tool|

How to contribute (test first, commits, pull requests) is in [AGENTS.md](AGENTS.md), written for people and agents alike.

## License

[Apache-2.0](LICENSE). Copyright 2026 Nathaniel Ledford.
