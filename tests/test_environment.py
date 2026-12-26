import numpy as np
import pytest

from arms import N_ARMS
from environment import compute_reward
from questions import CATEGORIES
from simulator import SUCCESS_PROBABILITY, make_simulated_environment


def make_environment(n_questions=200, cost_weight=0.3, seed=0):
    return make_simulated_environment(n_questions, cost_weight, np.random.default_rng(seed))


def test_reward_formula():
    assert compute_reward(correct=1, cost=0.5, cost_weight=0.3) == pytest.approx(0.85)
    assert compute_reward(correct=0, cost=0.5, cost_weight=0.3) == pytest.approx(-0.15)
    assert compute_reward(correct=1, cost=0.5, cost_weight=0.0) == 1


def test_step_returns_only_the_chosen_arms_reward():
    environment = make_environment()
    reward = environment.step(question_id=5, arm=2)
    expected = environment.correct[5, 2] - 0.3 * environment.cost[5, 2]
    assert np.isscalar(reward)
    assert reward == pytest.approx(expected)


def test_costs_are_between_zero_and_one():
    cost = make_environment().cost
    assert cost.min() >= 0
    assert cost.max() <= 1


def test_same_seed_gives_the_same_world():
    first, second = make_environment(seed=7), make_environment(seed=7)
    assert first.questions.equals(second.questions)
    assert np.array_equal(first.correct, second.correct)


def test_each_category_has_a_different_best_arm():
    environment = make_environment()
    best_arms = environment.expected_reward.argmax(axis=1)
    best_per_category = {
        category: set(best_arms[environment.questions["category"] == category])
        for category in CATEGORIES
    }
    assert all(len(arms) == 1 for arms in best_per_category.values())
    assert set.union(*best_per_category.values()) == set(range(N_ARMS))


def test_coin_flips_match_the_hidden_probabilities():
    environment = make_environment(n_questions=20_000)
    for category in CATEGORIES:
        rows = environment.questions["category"] == category
        observed = environment.correct[rows].mean(axis=0)
        assert np.allclose(observed, SUCCESS_PROBABILITY[category], atol=0.04)
