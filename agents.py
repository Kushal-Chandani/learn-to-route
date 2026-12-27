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


class LinearAgent(Agent):
    """Shared part of LinUCB and Thompson sampling.

    For each arm, it assumes: expected reward = weights @ context.
    So each arm has its own small linear regression, stored as:

        A[arm]: a matrix recording which contexts this arm has been tried on
        b[arm]: a vector of those contexts, each multiplied by its reward

    The estimated weights are inverse(A) @ b. The inverse of A also tells us how
    unsure we are: it shrinks as the arm gathers more data.
    """

    def __init__(self, n_arms, n_features, ridge):
        self.n_arms = n_arms
        # Start A as a small multiple of the identity matrix, so that it can be
        # inverted before there is any data. This is the "ridge" in ridge regression.
        self.A = np.array([ridge * np.eye(n_features) for _ in range(n_arms)])
        self.b = np.zeros((n_arms, n_features))

    def estimate(self, arm):
        """Return the arm's estimated weights and the inverse of its A matrix."""
        A_inverse = np.linalg.inv(self.A[arm])
        weights = A_inverse @ self.b[arm]
        return weights, A_inverse

    def update(self, context, arm, reward):
        """Add one observation to the chosen arm's regression.

        Maths, where x is the context (a vector of 5 numbers):

            A_new = A_old + x x^T       (x x^T is a 5 by 5 matrix)
            b_new = b_old + reward * x  (a vector of 5 numbers)

        Hint: you need two lines, one for self.A[arm] and one for self.b[arm].
        For x x^T, use np.outer(context, context). Writing context @ context
        would give a single number instead of a matrix.
        """
        self.A[arm] += np.outer(context, context)
        self.b[arm] += reward * context


class LinUCBAgent(LinearAgent):
    """Picks the arm with the highest optimistic guess of its reward.

    UCB means "upper confidence bound": the estimated reward plus a bonus for
    being unsure. An arm can win by looking good or by being poorly understood.
    """

    def __init__(self, n_arms, n_features, ridge, alpha):
        super().__init__(n_arms, n_features, ridge)
        self.alpha = alpha  # size of the bonus: larger means more exploring

    def select_arm(self, context):
        scores = [self.score(context, arm) for arm in range(self.n_arms)]
        return int(np.argmax(scores))

    def score(self, context, arm):
        """Return the estimated reward plus the uncertainty bonus.

        Maths, where x is the context:

            score = weights^T x  +  alpha * sqrt(x^T A_inverse x)
                    (estimate)      (bonus)

        Hint: for 1-D numpy arrays, @ handles the transposes for you.
        weights @ context is one number, and so is
        context @ A_inverse @ context.
        """
        weights, A_inverse = self.estimate(arm)
        alpha = 0 if self.frozen else self.alpha  # no bonus during testing

        estimate = weights @ context
        bonus = alpha * np.sqrt(context @ A_inverse @ context)
        return estimate + bonus


class ThompsonAgent(LinearAgent):
    """Picks the arm that looks best under one random but plausible guess.

    For each arm it draws weights from a normal distribution centred on the
    estimate. An arm with little data has a wide distribution, so it sometimes
    draws a high value and gets tried.
    """

    def __init__(self, n_arms, n_features, ridge, spread, rng):
        super().__init__(n_arms, n_features, ridge)
        self.spread = spread  # width of the draws: larger means more exploring
        self.rng = rng

    def select_arm(self, context):
        scores = []
        for arm in range(self.n_arms):
            weights, A_inverse = self.estimate(arm)
            if not self.frozen:
                weights = self.rng.multivariate_normal(
                    mean=weights, cov=self.spread**2 * A_inverse, method="cholesky"
                )
            scores.append(weights @ context)
        return int(np.argmax(scores))
