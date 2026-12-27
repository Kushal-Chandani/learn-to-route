import numpy as np

from agents import Agent, BestFixedArmAgent
from experiment import split_questions
from runner import evaluate_agent
from simulator import make_simulated_environment
from statistics_tools import mean_and_ci


def test_split_uses_every_question_once():
    train_ids, test_ids = split_questions(100, 0.7, np.random.default_rng(0))
    assert len(train_ids) == 70
    assert sorted([*train_ids, *test_ids]) == list(range(100))


def test_best_fixed_arm_uses_average_training_reward():
    training_rewards = np.array([[1.0, 0.6], [0.0, 0.6]])  # averages: 0.5 and 0.6
    assert BestFixedArmAgent(training_rewards).select_arm(None) == 1


def test_agents_are_frozen_and_never_updated_during_testing():
    class NoLearningAllowed(Agent):
        def select_arm(self, context):
            assert self.frozen
            return 0

        def update(self, context, arm, reward):
            raise AssertionError("update() was called during testing")

    environment = make_simulated_environment(10, 0.3, np.random.default_rng(0))
    log = evaluate_agent(environment, NoLearningAllowed(), np.arange(10))
    assert len(log) == 10


def test_mean_and_ci():
    mean, ci = mean_and_ci([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert np.isclose(ci, 2.093 * 1 / np.sqrt(3))
