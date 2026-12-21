Feature: Busy checks
  Before a local gate the train waits while a heavy check (the configured
  `busy` pattern) runs in its own repository: the configured checkout or its
  worktrees. It says what it waits for when the wait starts, again every 10
  minutes while it lasts, and when it ends; a heavy check of another
  repository doesn't hold it.

  Scenario: A busy check in another repository doesn't hold the train
    Given "just mutants" runs as pid 4242 in another repository for 30 minutes
    When the train waits for busy checks
    Then the train waited 0 minutes
    And it says nothing about "waiting"

  Scenario: A busy check in a worktree holds the train until it ends, and the train says so
    Given "just lint" runs as pid 4242 in a worktree of the repository for 25 minutes
    When the train waits for busy checks
    Then it says "waiting for a busy check in this repository to end: just lint (pid 4242)" once
    And it says "still waiting after 10 min for just lint (pid 4242)" once
    And it says "still waiting after 20 min for just lint (pid 4242)" once
    And it says "no busy check left after 25 min; going on" once
    And the train waited 25 minutes

  Scenario: A busy check in the checkout itself holds the train
    Given "just test" runs as pid 4242 in the repository's checkout for 210 seconds
    When the train waits for busy checks
    Then it says "waiting for a busy check in this repository to end: just test (pid 4242)" once
    And it says "no busy check left after 3 min; going on" once
    And the train waited 210 seconds

  Scenario: A wait under a minute says so
    Given "just test" runs as pid 4242 in the repository's checkout for 20 seconds
    When the train waits for busy checks
    Then it says "no busy check left after less than a minute; going on" once
    And the train waited 30 seconds

  Scenario: The train's own ancestors don't hold it
    A wrapper that runs a check and then the train, in the checkout, matches
    the busy pattern for as long as the train runs.

    Given "bash -c just quick-ci && merge-train run" runs as pid 4242, the train's own parent, in the repository's checkout for 30 minutes
    And "just quick-ci" runs as pid 99, the train's own grandparent, in the repository's checkout for 30 minutes
    And "just lint" runs as pid 5151 in a worktree of the repository for 2 minutes
    When the train waits for busy checks
    Then it says "waiting for a busy check in this repository to end: just lint (pid 5151)" once
    And the train waited 2 minutes

  Scenario: Busy checks running together are each named
    Given "just lint" runs as pid 4242 in a worktree of the repository for 5 minutes
    And "just test" runs as pid 5151 in the repository's checkout for 2 minutes
    When the train waits for busy checks
    Then it says "waiting for a busy check in this repository to end: just lint (pid 4242), just test (pid 5151)" once
    And the train waited 5 minutes

  Scenario: A busy check whose folder can't be read is said once per wait, and doesn't hold the train
    A process whose working folder the train can't read (it ended, or another
    user owns it) isn't counted: counting it could hold the train for hours
    with no way to tell where the check runs.

    Given "just test" runs as pid 4242 in a folder the train can't read for 30 minutes
    And "just lint" runs as pid 5151 in a worktree of the repository for 2 minutes
    When the train waits for busy checks
    Then it says "can't read the working folder of pid 4242 (just test), so the train doesn't wait for it" once
    And the train waited 2 minutes

  Scenario: A wait past the cap says the check may have hung
    Given "just mutants" runs as pid 4242 in the repository's checkout for 130 minutes
    When the train waits for busy checks
    Then it says "still waiting after 110 min for just mutants (pid 4242)" once
    And it says "still waiting after 120 min for just mutants (pid 4242), past the 2 h a check takes: stop it if it hung" once
    And it says "no busy check left after 130 min; going on" once
    And the train waited 130 minutes
