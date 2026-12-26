"""The oracle: an upper bound on performance, not a real agent.

It reads the hidden expected rewards, which no agent may do. That is why it is
a separate function and does not have select_arm() or update().
"""


def oracle_arms(environment):
    """Return the arm with the highest expected reward for every question."""
    return environment.expected_reward.argmax(axis=1)
