"""Tests for the agents that use the context: LinUCB and Thompson sampling."""

import numpy as np
import pytest

from agents import LinUCBAgent, ThompsonAgent


def make_linucb(alpha=1.0, n_arms=2):
    return LinUCBAgent(n_arms, n_features=2, ridge=1.0, alpha=alpha)


def make_thompson(n_arms=2):
    return ThompsonAgent(
        n_arms, n_features=2, ridge=1.0, spread=0.5, rng=np.random.default_rng(0)
    )


def test_estimate_before_any_data():
    weights, A_inverse = make_linucb().estimate(arm=0)
    assert np.allclose(weights, 0)
    assert np.allclose(A_inverse, np.eye(2))


def test_thompson_explores_unless_frozen():
    agent = make_thompson()
    agent.b[1] = [0.1, 0.0]  # arm 1 looks slightly better
    context = np.array([1.0, 0.0])
    assert {agent.select_arm(context) for _ in range(100)} == {0, 1}

    agent.frozen = True
    assert {agent.select_arm(context) for _ in range(100)} == {1}


# LinearAgent.update()

def test_update_adds_the_observation():
    agent = make_linucb()
    agent.update(np.array([1.0, 2.0]), arm=1, reward=0.5)
    # A starts as the identity matrix, and x x^T is [[1, 2], [2, 4]].
    assert np.allclose(agent.A[1], [[2, 2], [2, 5]])
    assert np.allclose(agent.b[1], [0.5, 1.0])


def test_update_leaves_other_arms_alone():
    agent = make_linucb()
    agent.update(np.array([1.0, 2.0]), arm=1, reward=0.5)
    assert np.allclose(agent.A[0], np.eye(2))
    assert np.allclose(agent.b[0], 0)


def test_update_recovers_the_true_weights():
    rng = np.random.default_rng(0)
    true_weights = np.array([0.3, 0.6])
    agent = make_linucb()
    for _ in range(2000):
        context = np.array([1.0, rng.random()])
        agent.update(context, arm=0, reward=true_weights @ context)
    weights, _ = agent.estimate(arm=0)
    assert np.allclose(weights, true_weights, atol=0.02)


# LinUCBAgent.score()

def test_score_is_estimate_plus_bonus():
    agent = make_linucb(alpha=2.0)
    agent.A[0] = np.diag([4.0, 1.0])
    agent.b[0] = [2.0, 0.0]
    # weights = [0.5, 0], so the estimate is 0.5.
    # x^T A_inverse x = 1/4, so the bonus is 2 * sqrt(1/4) = 1.
    score = agent.score(np.array([1.0, 0.0]), arm=0)
    assert np.isscalar(score)
    assert score == pytest.approx(1.5)


def test_score_has_no_bonus_when_frozen():
    agent = make_linucb(alpha=2.0)
    agent.b[0] = [0.5, 0.0]
    agent.frozen = True
    assert agent.score(np.array([1.0, 0.0]), arm=0) == pytest.approx(0.5)


# Learning from start to finish

@pytest.mark.parametrize("make_agent", [make_linucb, make_thompson])
def test_learns_that_the_best_arm_depends_on_the_context(make_agent):
    # Arm 0 is best for the first kind of question, arm 1 for the second.
    contexts = np.array([[1.0, 0.0], [0.0, 1.0]])
    success_probability = np.array([[0.8, 0.2], [0.2, 0.8]])

    agent = make_agent()
    rng = np.random.default_rng(1)
    for _ in range(1000):
        kind = rng.integers(2)
        arm = agent.select_arm(contexts[kind])
        reward = float(rng.random() < success_probability[kind, arm])
        agent.update(contexts[kind], arm, reward)

    agent.frozen = True
    assert agent.select_arm(contexts[0]) == 0
    assert agent.select_arm(contexts[1]) == 1
