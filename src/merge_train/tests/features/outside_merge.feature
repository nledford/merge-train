Feature: A merge outside the train while a PR is armed
  GitHub merges an armed PR onto whatever main is when its checks finish,
  without testing it again ("require branches to be up to date" stays off
  while batching exists). The required `merge-train/admitted` status refuses
  most merges outside the train; an admin can still bypass it. So while a PR
  is armed the train watches main: when main moves to a commit the train
  didn't merge, it turns the PR's merge off and confirms it is off before
  any push, records the outside merge, and lands the PR once more on the new
  main. A merge it decided to make directly is made only on the main it
  checked.

  Scenario: Main moves while a PR is armed
    Given PR #7 is armed while its checks still run
    And someone merges PR #9 to main by hand while PR #7 is armed
    When the train lands PR #7
    Then PR #7's auto-merge was turned off and confirmed off before anything was pushed
    And PR #7 merged on top of PR #9's commit, with main holding the tested tree
    And the outside merge of PR #9 is recorded in a receipt

  Scenario: A turn-off GitHub doesn't confirm stops the train
    Given PR #7 is armed while its checks still run
    And someone merges PR #9 to main by hand while PR #7 is armed
    And GitHub refuses to turn PR #7's auto-merge off
    When the train lands PR #7
    Then the train stops with "turning its auto-merge off failed"
    And PR #7 is neither merged nor pushed

  Scenario: Main moves a second time
    Given PR #7 is armed while its checks still run
    And someone merges a PR to main by hand each time PR #7 is armed
    When the train lands PR #7
    Then the train stops with "main moved outside the train again"
    And PR #7 is open with its auto-merge off

  Scenario: Main moves just before a direct merge
    Given PR #4 contains main's tip and its required checks passed
    And main moves just before PR #4's direct merge
    When PR #4 lands outside a batch
    Then PR #4 lands on its own
    And nothing is merged
