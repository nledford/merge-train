Feature: One PR at a time
  Each PR waits for CI on the main commit it was tested on before it merges,
  so the next PR never builds on a red main. Only the required checks count.

  Scenario: The next PR waits for main's CI and goes on once it passes
    Given main's CI on the tested commit passes after 10 minutes
    When PR #12 waits for main's CI
    Then the train says once that PR #12 waits for main's CI
    And the wait ends after at least 10 minutes

  Scenario: A red main stops the train before the PR builds on it
    Given main's CI on the tested commit failed in the required check "Check (ubuntu-latest)"
    When PR #12 waits for main's CI
    Then the train stops with "main's CI failed on"

  Scenario: An optional job failing on main doesn't hold the train
    Given main's CI on the tested commit failed only in the optional job "Service managers (launchd)"
    When PR #12 waits for main's CI
    Then the wait ends
    And the train says "optional job failed on main's"
