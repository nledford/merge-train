#!/usr/bin/env bash
# Second adversarial review by a non-Claude model through Otari (maintainer's
# $10/month plan, approved 2026-12-06). Its findings are evidence to check
# against the code; its verdict never decides a merge alone.
# usage: second-review.sh <worktree-path> <base-sha> <context-file> [model] [cap-usd]
#   context-file: a few paragraphs naming the issue, decision, invariants and
#   what the change claims. The report lands beside it as second-review.md.
set -uo pipefail
# Cap: $1.50. A 24-file diff reached 130K tokens of context by turn 18 and
# spent $0.89 with no report (#2064, 2026-12-06); about $0.035 a turn from there.
wt=$(cd "$1" && pwd) base=$2 ctx=$(cd "$(dirname "$3")" && pwd)/$(basename "$3") model=${4:-otari/moonshotai/kimi-k3.1-pro} cap=${5:-1.50}
# The change is the branch's own commits: from where it left the base, never
# the base's tip, or a branch behind main shows main's newer work as its own
# (2026-12-09: four reviews of #2142 and #2145-#2147 reviewed #2139's code).
base=$(git -C "$wt" merge-base "$base" HEAD)
out="${ctx%.md}.second-review"
clone=$(mktemp -d /tmp/lb-second.XXXXXX)
# A read-only throwaway clone: the reviewer can't touch the worktree or main checkout.
git clone -q --no-hardlinks --shared "$wt" "$clone" && git -C "$clone" checkout -q --detach "$(git -C "$wt" rev-parse HEAD)"
brief="You are an independent correctness reviewer for a backup tool. Find correctness defects in this change: logic errors, races, broken invariants, missing tests. Do not confirm that it works.

Repository: Ladderback, a self-hosted backup manager for rustic, in Rust (the current directory, checked out at the change's head). The change is \`git log $base..HEAD\` and \`git diff $base..HEAD\`. AGENTS.md and docs/design/ are the rules; section 0 of docs/design/README.md lists the invariants I1-I10 and A1-A6.

Rules: read only. Do not edit files, build, or run tests or cargo. Use git, read, grep and glob.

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
