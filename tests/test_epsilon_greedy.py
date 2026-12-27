"""The tests marked TODO fail until you write EpsilonGreedyAgent.update()."""

import numpy as np
import pytest

from agents import EpsilonGreedyAgent


def make_agent(epsilon=0.1, n_arms=3):
    return EpsilonGreedyAgent(n_arms, epsilon, np.random.default_rng(0))


def test_exploits_the_best_average_when_epsilon_is_zero():
    agent = make_agent(epsilon=0)
    agent.values = np.array([0.2, 0.9, 0.5])
    assert all(agent.select_arm(None) == 1 for _ in range(50))


def test_tries_every_arm_when_epsilon_is_one():
    agent = make_agent(epsilon=1)
    assert {agent.select_arm(None) for _ in range(100)} == {0, 1, 2}


def test_does_not_explore_when_frozen():
    agent = make_agent(epsilon=1)
    agent.values = np.array([0.2, 0.9, 0.5])
    agent.frozen = True
    assert all(agent.select_arm(None) == 1 for _ in range(50))


# TODO tests: these check your update() method.

def test_update_first_reward_becomes_the_average():
    agent = make_agent()
    agent.update(None, arm=1, reward=0.8)
    assert agent.counts[1] == 1
    assert agent.values[1] == pytest.approx(0.8)


def test_update_keeps_the_average_of_all_rewards():
    agent = make_agent()
    for reward in [1.0, 0.0, 0.5, 0.9]:
        agent.update(None, arm=2, reward=reward)
    assert agent.counts[2] == 4
    assert agent.values[2] == pytest.approx(0.6)


def test_update_leaves_other_arms_alone():
    agent = make_agent()
    agent.update(None, arm=1, reward=0.8)
    assert agent.counts[[0, 2]].tolist() == [0, 0]
    assert agent.values[[0, 2]].tolist() == [0, 0]


def test_update_lets_the_agent_find_the_best_arm():
    success_probability = [0.2, 0.5, 0.8]
    agent = make_agent(epsilon=0.1)
    world_rng = np.random.default_rng(1)
    for _ in range(3000):
        arm = agent.select_arm(None)
        reward = float(world_rng.random() < success_probability[arm])
        agent.update(None, arm, reward)
    assert np.argmax(agent.values) == 2
    assert np.argmax(agent.counts) == 2
