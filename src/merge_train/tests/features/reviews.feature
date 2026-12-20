Feature: Unread reviews
  The train says each review and each failed required check on any open PR
  once, parked PRs too, and a PR with a review it hasn't said can't join a
  batch: someone has to read it first.

  Scenario: A review on a parked PR is said once
    Given PR #7 is open and parked
    And "reviewer" requested changes on PR #7
    When the train watches the open PRs twice
    Then it says "unread review on #7 by reviewer (CHANGES_REQUESTED)" once

  Scenario: A failed required check is said and a failed optional one isn't
    Given PR #5 is open
    And its required check "Check (ubuntu-latest)" failed
    And its optional check "Service managers (launchd)" failed
    When the train watches the open PRs twice
    Then it says "#5 check failed: Check (ubuntu-latest)" once
    And it says nothing about "Service managers (launchd)"

  Scenario: A required check that failed and then passed on a newer run isn't said
    Given PR #5 is open
    And its required check "Check (ubuntu-latest)" failed and then passed on a newer run
    When the train watches the open PRs twice
    Then it says nothing about "Check (ubuntu-latest)"

  Scenario: A required check that passed and then failed on a newer run is said
    Given PR #5 is open
    And its required check "Check (ubuntu-latest)" passed and then failed on a newer run
    When the train watches the open PRs twice
    Then it says "#5 check failed: Check (ubuntu-latest)" once

  Scenario: A PR with an unread review can't join a batch
    Given PR #1 is open and ready
    And "reviewer" commented on PR #1
    When PR #1 is checked for a batch
    Then it is refused with "unread review by reviewer"

  Scenario: A required commit status that failed and then passed on a newer entry isn't said
    Given PR #5 is open
    And its required commit status "Pull request title" failed and then passed on a newer entry
    When the train watches the open PRs twice
    Then it says nothing about "Pull request title"

  Scenario: A ready PR whose required check failed and then passed on a newer run can join a batch
    Given PR #1 is open and ready
    And its required check "Check (ubuntu-latest)" failed and then passed on a newer run
    When PR #1 is checked for a batch
    Then it fits

  Scenario: A ready PR whose required check passed and then failed on a newer run can't join a batch
    Given PR #1 is open and ready
    And its required check "Check (ubuntu-latest)" passed and then failed on a newer run
    When PR #1 is checked for a batch
    Then it is refused with "required check 'Check (ubuntu-latest)' is fail"

  Scenario: A ready PR whose required check has no run yet can't join a batch
    Given PR #1 is open and ready
    And its required check "Check (ubuntu-latest)" has no run yet
    When PR #1 is checked for a batch
    Then it is refused with "required check 'Check (ubuntu-latest)' is missing"

  Scenario: A ready PR whose required check is still queued can't join a batch
    Given PR #1 is open and ready
    And its required check "Check (ubuntu-latest)" is queued
    When PR #1 is checked for a batch
    Then it is refused with "required check 'Check (ubuntu-latest)' is pending"

  Scenario Outline: A ready PR whose required check ended <conclusion> can join a batch
    Given PR #1 is open and ready
    And its required check "Check (ubuntu-latest)" ended <conclusion>
    When PR #1 is checked for a batch
    Then it fits

    Examples:
      | conclusion |
      | SKIPPED    |
      | NEUTRAL    |

  Scenario: A failed read of a PR's checks before a batch is read again, and the answer decides
    Given PR #1 is open and ready
    And its required check "Check (ubuntu-latest)" passed and then failed on a newer run
    And GitHub fails the first read of PR #1
    When PR #1 is checked for a batch
    Then it is refused with "required check 'Check (ubuntu-latest)' is fail"
    And the train says "couldn't read #1's required check states; retrying"

  Scenario: A read of a PR's checks before a batch that keeps failing stops the train, naming the read
    Given PR #1 is open and ready
    And GitHub fails every read of PR #1
    When PR #1 is checked for a batch
    Then the train stops with "couldn't read #1's required check states"

  Scenario: A PR's checks cut short at a page aren't read as its answer
    Given PR #1 is open and ready
    And GitHub's answer of PR #1's checks holds more than one page
    When PR #1 is checked for a batch
    Then the train stops with "couldn't read #1's required check states"

  Scenario: A PR's checks of a commit other than its head aren't read as its answer
    Given PR #1 is open and ready
    And GitHub's answer of PR #1's checks is of another commit
    When PR #1 is checked for a batch
    Then the train stops with "couldn't read #1's required check states"

  Scenario: A commit status named like a required check doesn't stand in for its run
    Given PR #1 is open and ready
    And its required check "Check (ubuntu-latest)" failed and a commit status of that name passed
    When PR #1 is checked for a batch
    Then it is refused with "required check 'Check (ubuntu-latest)' is fail"

  Scenario: A ready PR whose reviews were all said can join a batch
    Given PR #1 is open and ready
    And "reviewer" commented on PR #1
    When the train watches the open PRs twice
    And PR #1 is checked for a batch
    Then it fits
