"""Agents decide which arm to use for each question."""


class RandomAgent:
    """Picks any arm with equal chance and never learns.

    This is the baseline to beat: an agent that cannot beat it learned nothing.
    """

    def __init__(self, n_arms, rng):
        self.n_arms = n_arms
        self.rng = rng

    def select_arm(self, context):
        return int(self.rng.integers(self.n_arms))

    def update(self, context, arm, reward):
        pass  # A random agent ignores what happened.
