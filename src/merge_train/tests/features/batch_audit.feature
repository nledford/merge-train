Feature: Batch dry-run audit
  A dry-run records the choices and lane evidence needed to compare batching
  with the serial train before live merges are enabled.

  Scenario: Dry-run records the serial baseline and combined lanes
    Given a dry-run batch of PRs #1 and #2
    When the dry-run batch runs
    Then the dry-run receipt compares batch decisions with serial decisions
    And the dry-run receipt records the combined CI lanes

  Scenario: A local gate failure keeps its lane evidence
    Given a dry-run batch of PRs #1 and #2
    And the local batch gate fails
    When the dry-run batch runs
    Then the dry-run receipt records the combined CI lanes
    And the local gate failure is recorded without a CI event
