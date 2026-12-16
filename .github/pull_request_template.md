<!-- Title: a Conventional Commit (feat:, fix:, docs: …); it becomes the squash commit's subject. Check it with `just check-pr-title "<title>"`. -->

<!-- One of: "Closes #N" when this finishes the issue, "Part of #N" when it is one slice of it. -->
Closes #

## What changes and why

<!-- What the train does differently now, then why. -->

## How it was tested

- [ ] A change of behavior starts with a `test:` commit whose tests fail, with its scenario in `src/merge_train/tests/features/` when it is a rule of the train (AGENTS.md, "How to work"), and `just red-first` reports no GREEN line.
- [ ] `just verify` passes.
- [ ] `just mutants` reports no surviving mutant in the changed code.

<!-- The other checks run and their results. -->

<!-- Delete each optional section below that doesn't apply. -->

## Review

<!-- The findings of the adversarial review (and any other), each fixed (with its test) or rejected with the reason. -->

## Exclusions

<!-- A new `# pragma: no mutate`: which mutant, and why no behavior can tell it apart. -->

## Known limits

<!-- A case left out on purpose, and the issue that tracks it. -->
