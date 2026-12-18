Feature: One train at a time
  Every train, single or batch, dry run included, holds the train lock from
  its start to its end, through every wait for CI. A second train refuses at
  once, naming the one running, and does nothing else: on 2026-12-18 a second
  train rebased and merged a PR while the first had another PR's merge armed.

  Scenario Outline: A second train refuses while another runs
    Given a train runs "<first>"
    When a second train starts "<second>" while the first lands
    Then the second train refuses, naming the first train's process, command and start time
    And the second train did nothing
    And the first train goes on

    Examples:
      | first                 | second                |
      | q-a                   | q-b                   |
      | --batch 1 2           | q-b                   |
      | q-a                   | --batch 3 4           |
      | --batch 1 2           | --batch --dry-run 3 4 |
      | --batch --dry-run 1 2 | q-b                   |
