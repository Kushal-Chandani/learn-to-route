"""Train and test every agent several times, with different shuffles."""

import numpy as np

from agents import (
    BestFixedArmAgent,
    EpsilonGreedyAgent,
    LinUCBAgent,
    RandomAgent,
    ThompsonAgent,
)
from arms import N_ARMS
from features import N_FEATURES
from runner import evaluate_agent, run_oracle, train_agent


def split_questions(n_questions, train_share, rng):
    """Shuffle the question numbers, then cut them into training and test sets."""
    question_ids = rng.permutation(n_questions)
    n_train = round(n_questions * train_share)
    return question_ids[:n_train], question_ids[n_train:]


def make_agents(environment, train_ids, config, run):
    """Create fresh agents. Each random one gets its own random stream."""
    seed = config["seed"]
    return {
        "random": RandomAgent(N_ARMS, np.random.default_rng([seed, 2, run])),
        "best fixed arm": BestFixedArmAgent(environment.reward[train_ids]),
        "epsilon-greedy": EpsilonGreedyAgent(
            N_ARMS, config["epsilon"], np.random.default_rng([seed, 3, run])
        ),
        "LinUCB": LinUCBAgent(
            N_ARMS, N_FEATURES, config["ridge"], config["linucb_alpha"]
        ),
        "Thompson sampling": ThompsonAgent(
            N_ARMS, N_FEATURES, config["ridge"], config["thompson_spread"],
            np.random.default_rng([seed, 4, run]),
        ),
    }


def run_experiment(environment, config):
    """Return two dictionaries, for training and testing: agent name -> list of logs.

    Each list has one log per run. An agent with an unfinished TODO is left out.
    """
    train_logs, test_logs = {}, {}

    for run in range(config["n_runs"]):
        split_rng = np.random.default_rng([config["seed"], 1, run])
        train_ids, test_ids = split_questions(
            len(environment), config["train_share"], split_rng
        )

        for name, agent in make_agents(environment, train_ids, config, run).items():
            try:
                train_log = train_agent(environment, agent, train_ids)
            except NotImplementedError as error:
                if run == 0:
                    print(f"Skipping {name}: {error}")
                continue
            train_logs.setdefault(name, []).append(train_log)
            test_logs.setdefault(name, []).append(
                evaluate_agent(environment, agent, test_ids)
            )

        train_logs.setdefault("oracle", []).append(run_oracle(environment, train_ids))
        test_logs.setdefault("oracle", []).append(run_oracle(environment, test_ids))

    return train_logs, test_logs
