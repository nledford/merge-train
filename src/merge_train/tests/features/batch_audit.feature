Feature: Batch dry-run audit
  A dry-run records the choices and lane evidence needed to compare batching
  with the serial train before live merges are enabled.

  Scenario: Dry-run compares each PR's plan with the serial train
    Given a dry-run of PRs #1, #2 and #3, where #1 conflicts with main
    When the dry-run batch runs
    Then the comparison lists PRs #1, #2 and #3 in the order asked for
    And the serial train would land each one singly, at its own CI's runner time
    And #2 and #3 are planned as a batch
    And #1 is planned to land singly because it conflicts with main

  Scenario: Dry-run records the combined lanes
    Given a dry-run batch of PRs #1 and #2
    When the dry-run batch runs
    Then the dry-run receipt records the combined CI lanes

  Scenario: A local gate failure keeps its lane evidence
    Given a dry-run batch of PRs #1 and #2
    And the local batch gate fails
    When the dry-run batch runs
    Then the dry-run receipt records the combined CI lanes
    And the local gate failure is recorded without a CI event
