"""Run the experiments: python run.py"""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import run_experiment
from plots import plot_cumulative_regret
from simulator import make_simulated_environment
from statistics_tools import mean_and_ci

RESULTS_FOLDER = Path("results")


def summarise(logs):
    """Describe one agent's runs as text: mean and 95% interval of each measure."""
    summary = {}
    for column in ["correct", "cost", "reward", "regret"]:
        mean, ci = mean_and_ci([log[column].mean() for log in logs])
        summary[column] = f"{mean:.3f} +/- {ci:.3f}"
    return summary


def main():
    with open("config.toml", "rb") as file:
        config = tomllib.load(file)
    RESULTS_FOLDER.mkdir(exist_ok=True)

    world_rng = np.random.default_rng([config["seed"], 0])
    environment = make_simulated_environment(
        config["n_questions"], config["cost_weight"], world_rng
    )
    train_logs, test_logs = run_experiment(environment, config)

    print(f"\nAverage per TEST question, {config['n_runs']} runs, "
          f"cost_weight = {config['cost_weight']}:")
    table = pd.DataFrame({name: summarise(logs) for name, logs in test_logs.items()}).T
    print(table.to_string())

    plot_path = RESULTS_FOLDER / "cumulative_regret.png"
    plot_cumulative_regret(train_logs, plot_path)
    print(f"\nSaved {plot_path}")


if __name__ == "__main__":
    main()
