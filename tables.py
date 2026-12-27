"""Turn the logs of many runs into summary tables."""

import pandas as pd

from arms import ARM_NAMES
from questions import CATEGORIES
from statistics_tools import mean_and_ci

MEASURES = {"correct": "accuracy", "cost": "cost", "reward": "reward", "regret": "regret"}


def summary_table(test_logs):
    """Return one row per agent: the mean and 95% interval of each measure."""
    rows = {}
    for name, logs in test_logs.items():
        rows[name] = {}
        for column, measure in MEASURES.items():
            mean, ci = mean_and_ci([log[column].mean() for log in logs])
            rows[name][measure] = mean
            rows[name][measure + "_ci"] = ci
    return pd.DataFrame(rows).T


def compare_with_best_fixed_arm(test_logs, agent_names):
    """Check whether each agent has lower test regret than the best fixed arm.

    Both agents face the same questions in each run, so we take the difference
    run by run and then ask whether its 95% interval is clear of zero.
    """
    fixed_regret = [log["regret"].mean() for log in test_logs["best fixed arm"]]
    rows = {}
    for name in agent_names:
        if name not in test_logs:
            continue
        agent_regret = [log["regret"].mean() for log in test_logs[name]]
        gains = [fixed - agent for fixed, agent in zip(fixed_regret, agent_regret)]
        gain, ci = mean_and_ci(gains)

        if gain - ci > 0:
            verdict = "beats best fixed arm"
        elif gain + ci < 0:
            verdict = "WORSE than best fixed arm"
        else:
            verdict = "no clear difference"
        rows[name] = {"gain": gain, "gain_ci": ci, "verdict": verdict}
    return pd.DataFrame(rows).T


def arm_shares(logs):
    """Return how often each arm was chosen: one row per category, adding up to 1."""
    all_runs = pd.concat(logs)
    shares = pd.crosstab(all_runs["category"], all_runs["arm"], normalize="index")
    shares = shares.reindex(index=CATEGORIES, columns=range(len(ARM_NAMES)), fill_value=0)
    shares.columns = ARM_NAMES
    return shares
