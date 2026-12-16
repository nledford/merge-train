#!/usr/bin/env bash
# Second adversarial review by a model from another family, through omp. Its
# findings are evidence to check against the code; its verdict never decides
# a merge alone.
# usage: second-review.sh <worktree-path> <base-sha> <context-file> [model] [cap-usd]
#   context-file: a few paragraphs naming the issue, decision, invariants and
#   what the change claims. The report lands beside it as second-review.md.
#   `merge-train second-review` sets the defaults from merge-train.toml's
#   [reviewers]: second_model, second_cap, and second_brief, a file holding
#   what the reviewer should know about the project (its rules, its
#   invariants), put at the top of the brief.
set -uo pipefail
# A cap bounds a review that wanders: a large diff can fill the context and
# spend the cap with no report, so the brief below budgets the tool calls.
wt=$(cd "$1" && pwd) base=$2 ctx=$(cd "$(dirname "$3")" && pwd)/$(basename "$3")
model=${4:-${TRAIN_SECOND_MODEL:-}} cap=${5:-${TRAIN_SECOND_CAP:-}}
[ -n "$model" ] || { echo "second-review: no model; pass one or set [reviewers] second_model" >&2; exit 2; }
[ -n "$cap" ] || { echo "second-review: no cap; pass one or set [reviewers] second_cap" >&2; exit 2; }
project=""
if [ -n "${TRAIN_SECOND_BRIEF:-}" ]; then
  project=$(cat "$TRAIN_SECOND_BRIEF") || { echo "second-review: can't read $TRAIN_SECOND_BRIEF" >&2; exit 2; }
fi
# The change is the branch's own commits: from where it left the base, never
# the base's tip, or a branch behind main shows main's newer work as its own
# (2026-12-09: four reviews of #2142 and #2145-#2147 reviewed #2139's code).
base=$(git -C "$wt" merge-base "$base" HEAD)
out="${ctx%.md}.second-review"
clone=$(mktemp -d /tmp/second-review.XXXXXX)
# A read-only throwaway clone: the reviewer can't touch the worktree or main checkout.
git clone -q --no-hardlinks --shared "$wt" "$clone" && git -C "$clone" checkout -q --detach "$(git -C "$wt" rev-parse HEAD)"
brief="You are an independent correctness reviewer. Find correctness defects in this change: logic errors, races, broken invariants, missing tests. Do not confirm that it works.

$project

The repository is the current directory, checked out at the change's head. The change is \`git log $base..HEAD\` and \`git diff $base..HEAD\`. AGENTS.md, if present, holds the project's rules.

Rules: read only. Do not edit files, build, or run tests. Use git, read, grep and glob.

Budget: about 25 tool calls in all. Start from the diff, and follow only what the diff touches; don't survey the codebase. After 20 tool calls, stop investigating and write the report with what you have, marking unfinished leads as unconfirmed. A report cut off by the budget is worth nothing.

Report:
- Each finding with a severity (high, medium, low), a file:line, and concrete evidence: a failing input, a sequence of events, or a counterexample. Mark anything you could not confirm as unconfirmed.
- No praise and no summary of what the change does.
- End with a verdict: merge or hold.

## The change

$(cat "$ctx")

## Files changed

$(git -C "$clone" diff --stat=120 "$base"..HEAD)"
start=$(date +%s)
# Lean harness: skills, rules and extensions cost ~5K uncached tokens on the
# first turn and ride along cached on every later one; the reviewer needs none
# of them. AGENTS.md (the context files) stays: it holds the rules it reviews against.
(cd "$clone" && timeout 1500 omp -p --mode json --model "$model" --thinking high \
  --no-session --no-tools --tools read,grep,glob,bash --no-skills --no-rules --no-extensions \
  --max-cost "$cap" --max-time 20m \
  "$brief" < /dev/null > "$out.jsonl" 2> "$out.err")
rc=$?
jq -r 'select(.type=="message_end" and .message.role=="assistant") | .message.content[]? | select(.type=="text") | .text' "$out.jsonl" | grep -v '^\.$' | tail -c 60000 > "$out.md"
jq -s --arg m "$model" --argjson rc "$rc" --argjson s "$(( $(date +%s) - start ))" \
  '[ .[] | select(.type=="message_end" and .message.role=="assistant") | .message.usage ] as $u
   | { model:$m, exit:$rc, seconds:$s, turns:($u|length), cost:([$u[].cost.total]|add) }' "$out.jsonl"
rm -rf "$clone"
