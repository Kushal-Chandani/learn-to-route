import numpy as np

from agents import RandomAgent
from arms import N_ARMS
from runner import train_agent, run_oracle
from simulator import make_simulated_environment


class RecordingAgent:
    """Always picks arm 1 and remembers everything it is shown."""

    def __init__(self):
        self.updates = []

    def select_arm(self, context):
        return 1

    def update(self, context, arm, reward):
        self.updates.append((context, arm, reward))


def make_environment(n_questions=1000):
    return make_simulated_environment(n_questions, 0.3, np.random.default_rng(0))


def test_random_agent_uses_all_arms_about_equally():
    agent = RandomAgent(N_ARMS, np.random.default_rng(0))
    arms = [agent.select_arm(context=None) for _ in range(4000)]
    share = np.bincount(arms, minlength=N_ARMS) / len(arms)
    assert np.allclose(share, 1 / N_ARMS, atol=0.03)


def test_agent_is_updated_with_the_reward_of_its_own_arm():
    environment = make_environment(n_questions=10)
    agent = RecordingAgent()
    question_ids = np.array([3, 0, 7])
    train_agent(environment, agent, question_ids)

    assert len(agent.updates) == 3
    for question_id, (context, arm, reward) in zip(question_ids, agent.updates):
        assert np.array_equal(context, environment.contexts[question_id])
        assert arm == 1
        assert reward == environment.reward[question_id, 1]


def test_oracle_has_zero_regret_and_beats_random():
    environment = make_environment()
    question_ids = np.arange(len(environment))
    random_agent = RandomAgent(N_ARMS, np.random.default_rng(1))
    random_log = train_agent(environment, random_agent, question_ids)
    oracle_log = run_oracle(environment, question_ids)

    assert np.allclose(oracle_log["regret"], 0)
    assert (random_log["regret"] >= 0).all()
    assert random_log["regret"].sum() > 0
    assert oracle_log["reward"].mean() > random_log["reward"].mean()
