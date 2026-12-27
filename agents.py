"""Agents decide which arm to use for each question."""

import numpy as np


class Agent:
    """The interface every agent shares."""

    # Set to True for the test phase: the agent then stops exploring.
    frozen = False

    def select_arm(self, context):
        """Return the number of the arm to use."""
        raise NotImplementedError

    def update(self, context, arm, reward):
        """Learn from the reward of the chosen arm. By default, learn nothing."""


class RandomAgent(Agent):
    """Picks any arm with equal chance and never learns.

    This is the baseline to beat: an agent that cannot beat it learned nothing.
    """

    def __init__(self, n_arms, rng):
        self.n_arms = n_arms
        self.rng = rng

    def select_arm(self, context):
        return int(self.rng.integers(self.n_arms))


class BestFixedArmAgent(Agent):
    """Always uses the single arm that did best on the training questions.

    training_rewards has one row per training question and one column per arm.
    This agent sees the reward of every arm in training, while the learning
    agents see only the arm they chose. That makes it a tough baseline.
    """

    def __init__(self, training_rewards):
        self.arm = int(np.argmax(training_rewards.mean(axis=0)))

    def select_arm(self, context):
        return self.arm


class EpsilonGreedyAgent(Agent):
    """Usually picks the arm with the best average so far, sometimes a random one.

    It ignores the context, so it can only look for one good arm overall.
    """

    def __init__(self, n_arms, epsilon, rng):
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.rng = rng
        self.counts = np.zeros(n_arms)  # how often each arm was chosen
        self.values = np.zeros(n_arms)  # average reward of each arm so far

    def select_arm(self, context):
        if not self.frozen and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_arms))  # explore
        return int(np.argmax(self.values))              # exploit

    def update(self, context, arm, reward):
        """Update the count and the average reward of the chosen arm.

        Maths, where N is the count and Q is the average reward of this arm:

            N_new = N_old + 1
            Q_new = Q_old + (reward - Q_old) / N_new

        In words: move the old average a little towards the new reward. The more
        rewards the arm has already had, the smaller the move.

        Hint: you need two lines, one for self.counts[arm] and one for
        self.values[arm]. Think about which must come first.
        """
        # TODO: replace the next line with your code.
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]
        
        # raise NotImplementedError("EpsilonGreedyAgent.update is still a TODO")
