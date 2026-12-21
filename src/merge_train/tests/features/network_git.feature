Feature: A git call to GitHub that gives no answer is unknown
  A fetch, a read of a branch's head or a push can hang on the network. Each
  gives up after the train's time limit, and the train never waits on it
  forever. A push that gave no answer may still have reached GitHub, so the
  train reads GitHub's head before going on, and never pushes blind. Before
  #72 only gh calls had a time limit.

  Scenario: A push that gives no answer and never reached GitHub stops the train with nothing marked ready
    Given PR #7 is behind main
    And git's push of PR #7's branch hangs before it reaches GitHub
    When the train lands PR #7
    Then the train stops with "#7: GitHub's head isn't the tested head"
    And the landing train said "#7: `git push -q` gave no answer in 0.5 s; reading GitHub's head"
    And PR #7 is neither merged nor pushed
    And PR #7 was never marked ready

  Scenario: A push that reached GitHub and then gave no answer lands the PR
    Given PR #7 is behind main
    And git's push of PR #7's branch hangs after it reaches GitHub
    When the train lands PR #7
    Then the landing train said "#7: `git push -q` gave no answer in 0.5 s; reading GitHub's head"
    And PR #7 merged, with main holding the tested tree

  Scenario: A push that bypassed a rule and then gave no answer stops the train with nothing marked ready
    Given PR #7 is behind main
    And git's push of PR #7's branch bypasses a rule, then hangs
    When the train lands PR #7
    Then the train stops with "#7: the push bypassed a rule, then gave no answer; not marking ready"
    And PR #7 was never marked ready

  Scenario: A fetch after the merge that gives no answer says the PR merged unchecked
    Given PR #7 is behind main
    And git's fetches hang once PR #7 has merged
    When the train lands PR #7
    Then the train stops with "#7 merged, but main couldn't be read to check it: `git fetch -q` gave no answer in 0.5 s"
