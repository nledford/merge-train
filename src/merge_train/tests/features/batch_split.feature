Feature: A batch splits when it fails
  A batch's combined tree is tested once. When it fails or doesn't build,
  its PRs are told apart, never merged together untested.

  Scenario: A red batch retests one PR alone and lands it when it passes
    Given a batch of PRs #1 and #2
    And the combined run fails
    And PR #1 passes alone
    When the batch lands
    Then PR #1 is merged
    And the train stops with "#2 fails, alone or with #1"

  Scenario: A red batch whose retested PR fails alone merges nothing
    Given a batch of PRs #1 and #2
    And the combined run fails
    And PR #1 fails alone
    When the batch lands
    Then nothing is merged
    And the train stops with "#1 fails alone"

  Scenario: A PR that doesn't build on the others lands on its own
    Given a batch of PRs #1, #2 and #3
    And PR #3 conflicts with the PRs before it
    And the combined run passes
    When the batch lands
    Then PRs #1 and #2 are merged
    And PR #3 lands on its own
