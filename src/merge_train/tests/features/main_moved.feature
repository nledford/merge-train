Feature: Main moving during a batch
  Only the tree CI tested is merged: main moving while the combined run runs
  rebuilds and retests the batch before any merge, and main moving between
  two merges stops the batch there.

  Scenario: Main moves while the combined run runs
    Given a batch of PRs #1 and #2
    And main moves during the first combined run
    And every combined run passes
    When the batch lands
    Then the batch was built twice, the second time on the new main
    And PRs #1 and #2 are merged

  Scenario: Main keeps moving
    Given a batch of PRs #1 and #2
    And main moves during every combined run
    And every combined run passes
    When the batch lands
    Then the train stops with "no mergeable green run"
    And nothing is merged

  Scenario: Main moves between two merges
    Given a batch of PRs #1 and #2
    And the combined run passes
    And someone pushes to main right after PR #1 merges
    When the batch lands
    Then PR #1 is merged
    And the train stops with "main moved to"
    And PR #2 is left for the next batch
