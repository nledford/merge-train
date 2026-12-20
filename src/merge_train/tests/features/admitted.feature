Feature: The admitted status
  The train posts a `merge-train/admitted` commit status on each PR's exact
  head: pending while it is queued or in a batch, success once the train
  admits it for merge, and failure, with the reason, when the train holds it.
  A push after admission leaves the new head without it. A ruleset can then
  require it, so a merge outside the train is refused by GitHub itself: on
  2026-12-15 two PRs merged by hand while the train was stopped, skipping a
  rule only the train enforced. In shadow mode no ruleset requires it yet, so
  a post GitHub refuses is said and never stops a train.

  Scenario: A green batch admits each PR just before its merge
    Given a batch of PRs #1 and #2
    And the combined run passes
    When the batch lands, posting the admitted status
    Then PRs #1 and #2 were pending in the batch, then admitted in turn

  Scenario: A red batch holds the PR it didn't merge
    Given a batch of PRs #1 and #2
    And the combined run fails
    And PR #1 passes alone
    When the batch lands, posting the admitted status
    Then PR #1 is admitted
    And PR #2 is held with "#2 fails, alone or with #1"

  Scenario: A hand merge is admitted after the train's checks, with a receipt
    Given PR #7 is open and ready
    When someone admits PR #7 for a hand merge
    Then PR #7's head is admitted for a hand merge
    And the admission of PR #7 is recorded in a receipt

  Scenario: A PR the checks refuse isn't admitted for a hand merge
    Given PR #7 is open and parked
    When someone admits PR #7 for a hand merge
    Then PR #7's head is held with "held: is parked"
    And the refusal of PR #7 is recorded in a receipt
