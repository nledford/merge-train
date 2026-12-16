Feature: Open-PR slots
  At most the slot limit's open PRs count, every one but a parked PR, and at
  most one parked group is open, so the review queue stays short.

  Background:
    Given the slot limit is 4

  Scenario: A PR beyond the limit is refused, naming the PRs in the way
    Given 4 counted PRs are open
    When a new counted PR is opened
    Then it is refused with "slots full (4 of 4): #1 PR 1; #2 PR 2; #3 PR 3; #4 PR 4"

  Scenario: A parked PR takes no slot
    Given 3 counted PRs are open
    And PR #7 is open and parked
    When a new counted PR is opened
    Then it fits

  Scenario: A second parked group is refused
    Given PR #7 is open and parked
    When a new parked PR is opened that stacks on nothing
    Then it is refused with "a parked group is already open: #7"

  Scenario: A parked PR the train takes stays parked when no slot is free
    Given 4 counted PRs are open
    And PR #7 is open and parked
    When the train takes PR #7
    Then the train stops with "slots full (4 of 4)"
    And PR #7 is still parked

  Scenario: A parked PR the train takes loses its label when a slot is free
    Given 3 counted PRs are open
    And PR #7 is open and parked
    When the train takes PR #7
    Then PR #7 is no longer parked
