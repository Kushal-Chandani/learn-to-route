"""Run the experiments: python run.py"""

import tomllib

import numpy as np
import pandas as pd

from agents import RandomAgent
from arms import ARM_NAMES, N_ARMS
from runner import run_agent, run_oracle
from simulator import make_simulated_environment


def summarise(log):
    return {
        "accuracy": log["correct"].mean(),
        "average cost": log["cost"].mean(),
        "average reward": log["reward"].mean(),
        "total regret": log["regret"].sum(),
    }


def main():
    with open("config.toml", "rb") as file:
        config = tomllib.load(file)
    seed = config["seed"]

    # Two separate random streams, so the agent's choices are unrelated to the
    # coin flips that decide which answers are correct.
    world_rng = np.random.default_rng([seed, 0])
    agent_rng = np.random.default_rng([seed, 1])

    environment = make_simulated_environment(
        config["n_questions"], config["cost_weight"], world_rng
    )
    question_ids = np.arange(len(environment))

    random_log = run_agent(environment, RandomAgent(N_ARMS, agent_rng), question_ids)
    oracle_log = run_oracle(environment, question_ids)

    print(f"{len(environment)} simulated questions, cost_weight = {config['cost_weight']}")

    print("\nHidden expected reward of each arm (agents never see this):")
    expected = pd.DataFrame(environment.expected_reward, columns=ARM_NAMES)
    print(expected.groupby(environment.questions["category"]).mean().round(3).to_string())

    print("\nResults:")
    results = pd.DataFrame({"random": summarise(random_log), "oracle": summarise(oracle_log)})
    print(results.T.round(3).to_string())


if __name__ == "__main__":
    main()
