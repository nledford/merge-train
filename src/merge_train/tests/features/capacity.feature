Feature: Runner capacity
  A required job GitHub canceled for want of a runner is rerun after a
  growing wait, up to a cap, before the train stops naming the capacity. A
  job GitHub never started for another reason is rerun once.

  Scenario: A job GitHub had no runner for is rerun after a wait
    Given main's CI canceled the macOS check once for want of a runner
    When PR #12 waits for main's CI
    Then main's run was rerun once, after at least 5 minutes
    And the wait ends

  Scenario: No runner past the cap stops the train naming the capacity
    Given main's CI keeps canceling the macOS check for want of a runner
    When PR #12 waits for main's CI
    Then the train stops with "5 capacity reruns"
    And main's run was rerun 5 times, each after a longer wait

  Scenario: A job never started for another reason is rerun once, then stops the train
    Given GitHub never starts the macOS check, with no capacity notice
    When PR #12 waits for main's CI
    Then main's run was rerun once, at once
    And the train stops with "rerun it by hand"

  Scenario: A canceled job whose notes don't say no runner took it isn't rerun
    GitHub's notice of long macOS queues comes with any macOS job; only the
    failure "not acquired by Runner" says GitHub never started the job.

    Given main's CI canceled the macOS check once, noting only GitHub's long macOS queues
    When PR #12 waits for main's CI
    Then main's run was never rerun
    And the train stops with "main's CI on aaaaaaaaa hasn't finished after 90 min"
