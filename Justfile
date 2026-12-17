# merge-train's workflows. CI runs these same recipes (.github/workflows/), so
# a recipe that passes here passes there. `just` lists them.

# Arguments reach recipes as "$1" and "$@", never pasted into the shell text:
# a PR title or a branch name is untrusted input.
set positional-arguments
set shell := ["bash", "-euo", "pipefail", "-c"]

tests := "src/merge_train/tests"
script_tests := "scripts/tests"

# Lists the recipes.
default:
    @just --list

# Installs the locked dev tools and points git at the versioned hooks in
# .githooks/ (lint before a commit, the title check on its message, the tests
# before a push), so a mistake shows before CI does.
setup:
    uv sync --locked
    git config core.hooksPath .githooks

# Formats the code and applies ruff's safe fixes, rewriting files in place.
fmt:
    uv run ruff format .
    uv run ruff check --fix .

# Fails when a file isn't formatted, without touching it: CI's formatting gate.
fmt-check:
    uv run ruff format --check .

# The static checks: ruff's lints, its formatting check and ty's type check.
lint:
    uv run ruff check .
    uv run ruff format --check .
    uv run ty check

# Lints the GitHub workflows with actionlint (settings in
# .github/actionlint.yaml): expressions, job references, runner labels and
# the shell in each `run:`. Needs actionlint on PATH.
lint-workflows:
    actionlint

# The unit tests: the train's decisions with the fake GitHub, no git, no
# network. Arguments go to pytest (`-k slots`).
test-unit *args:
    uv run pytest {{ tests }}/unit {{ script_tests }} "$@"

# The integration tests: real git in throwaway repositories (a bare origin and
# its clones) driving the train's git paths against the fake GitHub. With
# them the tests marked `isolation`, which run the whole suite again against
# a configuration whose root is a real checkout and require it untouched:
# MERGE_TRAIN_ISOLATION=1 opts in (the conftest skips them otherwise), so
# `test-integration` and `test` run them, as CI does through these recipes,
# and the shipped `merge-train run --test` and mutmut's runs, which don't set
# it, skip them and stay as fast as the suite alone.
test-integration *args:
    MERGE_TRAIN_ISOLATION=1 uv run pytest {{ tests }}/integration "$@"

# The feature scenarios: the train's rules in Given/When/Then (pytest-bdd),
# stepped through the fake GitHub.
test-features *args:
    uv run pytest {{ tests }}/features "$@"

# All three suites in one pytest run, for one summary line, with the
# `isolation` tests (see test-integration).
test *args:
    MERGE_TRAIN_ISOLATION=1 uv run pytest {{ tests }}/unit {{ script_tests }} {{ tests }}/integration {{ tests }}/features "$@"

# Mutation testing on the lines changed since `base`'s merge base (CI's gate
# on a pull request). Fails when a mutant survives or no test reaches it,
# unless mutants-baseline.txt lists it; fails too when a listed one is caught
# now, or the baseline gained an entry, so the list only shrinks.
# Further arguments go to `mutmut run` (`--max-children 4`). The baseline comes
# from CI's Linux run: on macOS's case-insensitive file system a few mutants
# (`GIT` for `git`, `head` for `HEAD`) survive and show as "not in the baseline";
# CI's result is the one that counts.
mutants base="origin/main" *args:
    uv run python scripts/mutation_gate.py "$@"

# Mutation testing on the whole package, against the same baseline: slow,
# and informational, since older code has survivors the baseline doesn't list.
mutants-full *args:
    uv run python scripts/mutation_gate.py --full "$@"

# Mutation testing on every mutant mutants-baseline.txt lists, across the
# whole package: fails when a listed one is caught now (remove its entry) or
# no longer exists, so the baseline only shrinks even where no pull request
# changes a line. The weekly `Mutation baseline` workflow runs it. Further
# arguments go to `mutmut run` (`--max-children 4`).
mutants-baseline *args:
    uv run python scripts/mutation_gate.py --baseline "$@"

# Rewrites mutants-baseline.txt's names to the working tree's mutmut names,
# matched by each entry's fingerprint: an edit to a function renumbers its
# mutants, and the gate prints the entries it reads as `renamed`. Order,
# fingerprints and reasons stay; an entry matching no mutant is printed.
mutants-rekey:
    uv run python scripts/mutation_gate.py --rekey

# Sets each mutants-baseline.txt entry's fingerprint from the mutant its name
# means at git revision `rev` (the working tree without one), where the names
# are valid: how the baseline got its fingerprints, and the repair for an
# entry listed without one. Prints the entries left ambiguous.
mutants-fingerprint *rev:
    uv run python scripts/mutation_gate.py --fingerprint-baseline "$@"

# Checks that a behavior branch's first commit after `base` is a `test:`
# commit whose tests fail at run time, and that every later `feat:`/`fix:`
# commit changing src/merge_train/ (outside its tests) comes right after a red
# `test:` commit, bar those in red-first-exempt.txt (scripts/red_first.py says how).
red-first base="origin/main":
    uv run python scripts/red_first.py "$@"

# Checks a pull request title (or commit subject) is a Conventional Commit:
# it becomes the squash commit's subject. CI's `Pull request title` job.
check-pr-title title:
    uv run --no-project python scripts/check_pr_title.py "$1"

# Everything CI checks but mutation testing and red-first: run before a push.
verify: fmt-check lint lint-workflows test build

# Builds the wheel and the sdist into dist/, replacing any older build.
build:
    rm -rf dist
    uv build

# Builds, then installs the wheel as the `merge-train` tool, replacing the
# installed one: a train running from the old install keeps its code until it
# exits, but the next command runs the new one.
install: build
    uv tool install --force dist/*.whl
