Feature: A worktree whose PR merged outside the train
  A worktree's branch with no open PR may have had its PR merged by hand
  while the train landed others. When the branch's most recent PR merged to
  main and the worktree holds nothing that PR's merged head lacks, the train
  says so, cleans the worktree up as after its own merge and goes on to the
  next one. Anything else needs a person: the train stops, as it always did
  for a branch with no open PR (#90).

  Scenario: A worktree whose PR merged by hand is skipped, and the next one lands
    Given worktree "a"'s PR #7 merged to main by hand
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train said "#7 merged outside the train; skipping a"
    And worktree "a" and its branch are gone
    And PR #8 merged, and the train finished

  Scenario: A worktree holding a commit its merged PR lacks stops the train
    Given worktree "a"'s PR #7 merged to main by hand
    And worktree "a" holds a commit made after the merge
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train stopped with "a: #7 merged outside the train, but a holds commits it lacks"
    And worktree "a" and its branch are kept
    And PR #8 is still open

  Scenario: A worktree whose PR merged into another branch stops the train
    Given worktree "a"'s PR #7 merged into the branch "release" by hand
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train stopped with "a: #7 merged outside the train, but a holds commits it lacks"
    And worktree "a" and its branch are kept
    And PR #8 is still open

  Scenario: A worktree whose PR closed without merging stops the train
    Given worktree "a"'s PR #7 closed without merging
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train stopped with "a: no open PR for feat/a; #7 is closed"
    And worktree "a" and its branch are kept
    And PR #8 is still open

  Scenario: A worktree with no PR at all stops the train
    Given worktree "a" has no PR
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train stopped with "a: no open PR for feat/a"
    And worktree "a" and its branch are kept
    And PR #8 is still open

  Scenario: A failed read of the branch's last PR is read again, never taken as none
    Given worktree "a"'s PR #7 merged to main by hand
    And GitHub fails the first read of the branch's last PR
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train said "couldn't read the last PR for feat/a; retrying"
    And the train said "#7 merged outside the train; skipping a"
    And PR #8 merged, and the train finished

  Scenario: A read of the branch's last PR that keeps failing stops the train, naming the read
    Given worktree "a"'s PR #7 merged to main by hand
    And GitHub fails every read of the branch's last PR
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train stopped with "couldn't read the last PR for feat/a for 15 min; nothing was pushed or armed"
    And worktree "a" and its branch are kept
    And PR #8 is still open

  Scenario: The branch's most recent PR decides, not an older one
    Given worktree "a"'s PR #7 merged to main by hand
    And the branch of worktree "a" had an earlier PR #6, closed without merging
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train said "#7 merged outside the train; skipping a"
    And PR #8 merged, and the train finished

  Scenario: A skipped worktree with uncommitted changes is kept, and the train goes on
    Given worktree "a"'s PR #7 merged to main by hand
    And worktree "a" has an uncommitted change
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train said "#7 cleanup skipped: a has uncommitted changes"
    And worktree "a" and its branch are kept
    And PR #8 merged, and the train finished
