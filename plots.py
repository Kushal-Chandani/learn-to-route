"""Charts of the results."""

import matplotlib

matplotlib.use("Agg")  # draw straight to a file, without opening a window
import matplotlib.pyplot as plt
import numpy as np

from statistics_tools import mean_and_ci

# Each agent keeps the same colour in every chart.
COLOURS = {
    "random": "#8a8a8a",
    "best fixed arm": "#257de0",
    "epsilon-greedy": "#f47230",
    "LinUCB": "#00b894",
    "Thompson sampling": "#f2a600",
}


def plot_cumulative_regret(train_logs, path):
    """Plot total regret so far against questions seen, averaged over runs."""
    figure, axes = plt.subplots(figsize=(8, 5))

    for name, colour in COLOURS.items():
        if name not in train_logs:
            continue
        curves = [log["regret"].cumsum().to_numpy() for log in train_logs[name]]
        mean, ci = mean_and_ci(curves)
        questions_seen = np.arange(1, len(mean) + 1)
        axes.plot(questions_seen, mean, color=colour, linewidth=2,
                  label=f"{name} (ends at {mean[-1]:.0f})")
        axes.fill_between(questions_seen, mean - ci, mean + ci,
                          color=colour, alpha=0.2, linewidth=0)

    n_runs = len(train_logs["oracle"])
    axes.set_title("Cumulative regret during training (lower is better)", loc="left")
    axes.set_xlabel(f"Questions seen (mean of {n_runs} runs, shading = 95% interval)")
    axes.set_ylabel("Total regret so far (oracle = 0)")
    axes.set_xlim(left=0)
    axes.set_ylim(bottom=0)
    axes.grid(color="#e6e6e6", linewidth=1)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False, loc="upper left")

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
