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
    And the train said "#7 cleaned up: bundle feat_a.bundle, worktree, branch here and on GitHub"
    And worktree "a" and its branch are gone
    And feat/a is gone from GitHub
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
    Then the train stopped with "a: #7 merged into release, not main"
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

  Scenario: A commit pushed to the branch after the merge survives on GitHub
    Given worktree "a"'s PR #7 merged to main by hand
    And someone pushes a commit to feat/a on GitHub after the merge
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train said "#7 merged outside the train; skipping a"
    And the train kept feat/a on GitHub, with the commit pushed after the merge
    And PR #8 merged, and the train finished

  Scenario: A merged head this checkout never fetched is fetched, then judged
    Given worktree "b"'s PR #8 is open
    And worktree "a"'s PR #7 merged to main by hand after GitHub updated its branch
    When a train runs "a b" to the end
    Then the train said "#7 merged outside the train; skipping a"
    And worktree "a" and its branch are gone
    And PR #8 merged, and the train finished

  Scenario: A merged head GitHub doesn't serve stops the train, saying it couldn't tell
    Given worktree "a"'s PR #7 merged to main by hand
    And GitHub names a merged head of PR #7 that no one can fetch
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train stopped with "a: couldn't tell whether a holds commits #7 lacks: fffffffff is unknown here"
    And worktree "a" and its branch are kept
    And PR #8 is still open

  Scenario: A merged PR GitHub gives no head for stops the train
    Given worktree "a"'s PR #7 merged to main by hand
    And GitHub gives no head for PR #7
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train stopped with "a: #7 merged, but GitHub gave no head for it"
    And worktree "a" and its branch are kept
    And PR #8 is still open

  Scenario: A PR an earlier train admitted, merged with the tested tree, is checked and skipped
    Given worktree "a"'s PR #7, admitted by an earlier train, merged with its tested tree
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train said "#7 merged; main holds the tested tree"
    And the train said "skipping a: #7 merged after an earlier train armed it"
    And the train never said "#7 merged outside the train; skipping a"
    And the train said "#7 cleaned up: bundle feat_a.bundle, worktree, branch here and on GitHub"
    And worktree "a" and its branch are gone
    And feat/a is gone from GitHub
    And PR #8 merged, and the train finished

  Scenario: A PR an earlier train admitted, merged with a tree nobody tested, stops the train
    Given worktree "a"'s PR #7, admitted by an earlier train, merged with a change nobody tested
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train stopped with "#7 merged, but main's tree differs from the tested one; check before the next"
    And worktree "a" and its branch are kept
    And feat/a is still on GitHub
    And PR #8 is still open

  Scenario: A PR an earlier train admitted, merged with no merge commit GitHub names, stops the train
    Given worktree "a"'s PR #7, admitted by an earlier train, merged with its tested tree
    And GitHub names no merge commit for PR #7
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train stopped with "#7 merged, but GitHub names no merge commit for it; check before the next"
    And worktree "a" and its branch are kept
    And PR #8 is still open

  Scenario: A failed read of the merged head's statuses is read again
    Given worktree "a"'s PR #7, admitted by an earlier train, merged with its tested tree
    And GitHub fails the first read of the merged head's statuses
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train said "couldn't read the admitted status of #7; retrying"
    And the train said "skipping a: #7 merged after an earlier train armed it"
    And PR #8 merged, and the train finished

  Scenario: A read of the merged head's statuses that keeps failing stops the train
    Given worktree "a"'s PR #7 merged to main by hand
    And GitHub fails every read of the merged head's statuses
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train stopped with "couldn't read the admitted status of #7 for 15 min; nothing was pushed or armed"
    And worktree "a" and its branch are kept
    And PR #8 is still open

  Scenario: A worktree on a detached HEAD stops the train before any read of its PR
    Given worktree "a"'s PR #7 is open
    And worktree "a" is on a detached HEAD
    And worktree "b"'s PR #8 is open
    When a train runs "a b" to the end
    Then the train stopped with "a: no branch checked out (a detached HEAD)"
    And GitHub was never asked for the PRs of a branch but "feat/b"
    And PR #8 is still open
