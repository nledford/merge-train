Feature: One train at a time
  Every train, single or batch, dry run included, holds the train lock from
  its start to its end, through every wait for CI. A second train refuses at
  once, naming the one running, on stderr alone (the train log is the running
  train's), and touches no PR, branch or checkout: on 2026-12-18 a second
  train rebased and merged a PR while the first had another PR's merge armed.

  Scenario Outline: A second train refuses while another runs
    Given a train runs "<first>"
    When a second train starts "<second>" while the first lands its last PR
    Then the second train refuses, naming the first train's process, command and start time
    And the second train touched nothing and wrote nothing to the train's log
    And the first train goes on, through "<work>"

    Examples:
      | first                 | second                | work               |
      | q-a                   | q-b                   | land q-a           |
      | q-a q-b               | q-c                   | land q-a, land q-b |
      | --batch 1 2           | q-b                   | batch              |
      | q-a                   | --batch 3 4           | land q-a           |
      | --batch 1 2           | --batch --dry-run 3 4 | batch              |
      | --batch --dry-run 1 2 | q-b                   | batch              |

  Scenario Outline: A train refuses while a PR's merge is armed
    A merge a train armed outlives it: a train killed with SIGKILL can't turn
    it off, and it would merge beside the next train's, on a base neither
    tested. So a train starts only when no open PR into main has auto-merge on.

    Given PR #5 "feat: an armed change" into main has auto-merge on
    When a train runs "<train>" alone
    Then the train refuses, naming PR #5 "feat: an armed change"
    And the train read the open PRs and touched nothing

    Examples:
      | train                 |
      | q-a                   |
      | --batch 1 2           |
      | --batch --dry-run 1 2 |

  Scenario Outline: An armed merge into another base doesn't hold a train back
    A PR into another base (a release branch) merges by arming its
    auto-merge, by design; it never lands on main beside the train's merges.

    Given PR #6 "fix: a backport" into release/0.9 has auto-merge on
    When a train runs "<train>" alone
    Then the train goes on, through "<work>"

    Examples:
      | train       | work     |
      | q-a         | land q-a |
      | --batch 1 2 | batch    |
