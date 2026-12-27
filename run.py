"""Run all experiments: python run.py"""

import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import plots
from experiment import run_experiment
from simulator import make_simulated_environment
from tables import arm_shares, compare_with_best_fixed_arm, summary_table

RESULTS_FOLDER = Path("results")
CONTEXTUAL_AGENTS = ["LinUCB", "Thompson sampling"]


def run_cost_weight(config, cost_weight):
    """Run every agent at one cost weight.

    The world uses the same seed every time, so each cost weight is tested on
    the same questions with the same coin flips.
    """
    world_rng = np.random.default_rng([config["seed"], 0])
    environment = make_simulated_environment(config["n_questions"], cost_weight, world_rng)
    return run_experiment(environment, config)


def print_results(cost_weight, summary, comparison):
    print(f"\n=== cost_weight = {cost_weight}: average per TEST question ===")
    text = pd.DataFrame({
        measure: [f"{mean:.3f} +/- {ci:.3f}"
                  for mean, ci in zip(summary[measure], summary[measure + "_ci"])]
        for measure in ["accuracy", "cost", "reward", "regret"]
    }, index=summary.index)
    print(text.to_string())
    for name, row in comparison.iterrows():
        print(f"{name}: {row['verdict']} "
              f"(change in regret: {-row['gain']:+.3f} +/- {row['gain_ci']:.3f})")


def main():
    with open("config.toml", "rb") as file:
        config = tomllib.load(file)
    RESULTS_FOLDER.mkdir(exist_ok=True)

    main_weight = config["cost_weight"]
    all_weights = sorted({main_weight, *config["cost_weights_to_test"]})

    summaries, comparisons, shares = {}, {}, {}
    # The cost weights are independent, so run them at the same time.
    with ProcessPoolExecutor(max_workers=min(4, len(all_weights))) as pool:
        all_logs = list(pool.map(run_cost_weight, [config] * len(all_weights), all_weights))

    for cost_weight, (train_logs, test_logs) in zip(all_weights, all_logs):
        summaries[cost_weight] = summary_table(test_logs)
        comparisons[cost_weight] = compare_with_best_fixed_arm(test_logs, CONTEXTUAL_AGENTS)
        shares[cost_weight] = pd.concat(
            {name: arm_shares(logs) for name, logs in test_logs.items()}
        )
        print_results(cost_weight, summaries[cost_weight], comparisons[cost_weight])

        if cost_weight == main_weight:
            plots.plot_cumulative_regret(
                train_logs, cost_weight, RESULTS_FOLDER / "cumulative_regret.png"
            )

    plots.plot_average_reward(summaries, RESULTS_FOLDER / "average_reward.png")
    plots.plot_accuracy_versus_cost(summaries, RESULTS_FOLDER / "accuracy_vs_cost.png")
    plots.plot_arm_shares(shares[main_weight], main_weight, RESULTS_FOLDER / "arm_choices.png")

    # The same numbers as tables, covering every cost weight.
    for filename, tables, index_names in [
        ("summary.csv", summaries, ["cost_weight", "agent"]),
        ("comparison.csv", comparisons, ["cost_weight", "agent"]),
        ("arm_choices.csv", shares, ["cost_weight", "agent", "category"]),
    ]:
        pd.concat(tables, names=index_names).to_csv(RESULTS_FOLDER / filename)

    print(f"\nSaved plots and tables in {RESULTS_FOLDER}/")


if __name__ == "__main__":
    main()
