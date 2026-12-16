#!/usr/bin/env bash
# The two outside reviews of a branch, side by side: CodeRabbit's local review
# (decision 190) and the second adversarial review (second-review.sh, Otari).
# The Claude adversarial review is a subagent the lead spawns beside this run;
# all three reports are checked against the code before one fix brief.
# usage: review.sh <worktree-path> <context-file> [base-sha]
#   base defaults to the merge base with origin/<base branch>.
#   Reports land beside the context file: <ctx>.coderabbit.txt and <ctx>.second-review.md.
#   CodeRabbit starts once an included review is free (cr_wait.py), so a run may wait.
set -uo pipefail
# `merge-train review` sets both from merge-train.toml.
state=${TRAIN_STATE_DIR:?review: TRAIN_STATE_DIR unset; run it as merge-train review}
main=${TRAIN_BASE_BRANCH:-main}
wt=$(cd "$1" && pwd) ctx=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
base=${3:-$(git -C "$wt" merge-base HEAD "origin/$main")}
[ -s "$ctx" ] || { echo "review: context file $ctx is empty or missing" >&2; exit 2; }
if [ -n "$(git -C "$wt" status --porcelain)" ]; then
  echo "review: $wt has uncommitted changes; commit them first so both reviewers see the same head" >&2; exit 2
fi
head=$(git -C "$wt" rev-parse --short HEAD)
cr="${ctx%.md}.coderabbit.txt"
# Decision 190's command, with the base pinned to the branch's own merge base.
# CodeRabbit allows a few reviews per rolling hour, so a run starts only when
# `coderabbit usage` has one left (cr_wait.py). The lock keeps two review.sh runs
# from both seeing the last one: it's held while waiting and for a minute after a
# start, until the review counts against the hour. A run refused for the rate
# limit anyway is retried, at most three times.
coderabbit_review() {
  local attempt status
  for attempt in 1 2 3; do
    exec 9>"$state/state/coderabbit.lock"
    flock 9
    merge-train cr-wait wait
    (cd "$wt" && exec 9>&- && timeout 1800 coderabbit review --agent --deep --gate major --base-commit "$base" \
      -c AGENTS.md < /dev/null > "$cr" 2>&1) &
    local pid=$!
    sleep 60
    flock -u 9; exec 9>&-
    wait "$pid"; status=$?
    merge-train cr-wait limited "$cr" || break
    echo "review: CodeRabbit refused for its rate limit (attempt $attempt of 3)"
  done
  echo "review: CodeRabbit exit $status (2 = a major or critical finding) -> $cr"
}
coderabbit_review &
cr_pid=$!
# The Otari plan ran out on 2026-12-13: the second review runs only when
# SECOND_REVIEW=1 is set, after the maintainer says the plan has credit again.
if [ "${SECOND_REVIEW:-0}" = 1 ]; then
  merge-train second-review "$wt" "$base" "$ctx"; echo "review: second review -> ${ctx%.md}.second-review.md"
else
  echo "review: second review skipped (Otari plan used up; SECOND_REVIEW=1 runs it)"
fi
wait "$cr_pid"
echo "review: both done for $head; check each finding against the code"
