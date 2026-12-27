"""Charts of the results."""

import matplotlib

matplotlib.use("Agg")  # draw straight to a file, without opening a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from statistics_tools import mean_and_ci

# Each agent keeps the same colour in every chart.
COLOURS = {
    "random": "#8a8a8a",
    "best fixed arm": "#257de0",
    "epsilon-greedy": "#f47230",
    "LinUCB": "#00b894",
    "Thompson sampling": "#f2a600",
}
ORACLE_COLOUR = "#666666"
GRID_COLOUR = "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#0e3d7e"])


def tidy(axes):
    """Apply the same light styling to every chart."""
    axes.grid(color=GRID_COLOUR, linewidth=1)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)


def save(figure, path):
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_cumulative_regret(train_logs, cost_weight, path):
    """Plot total regret so far against questions seen, averaged over runs."""
    figure, axes = plt.subplots(figsize=(8, 5), layout="constrained")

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
    axes.set_title(f"Cumulative regret during training, cost_weight = {cost_weight} "
                   "(lower is better)", loc="left")
    axes.set_xlabel(f"Questions seen (mean of {n_runs} runs, shading = 95% interval)")
    axes.set_ylabel("Total regret so far (oracle = 0)")
    axes.set_xlim(left=0)
    axes.set_ylim(bottom=0)
    tidy(axes)
    axes.legend(frameon=False, loc="upper left")
    save(figure, path)


def plot_average_reward(summaries, path):
    """Plot each agent's average test reward, with one panel per cost weight."""
    figure, panels = plt.subplots(
        1, len(summaries), figsize=(3.2 * len(summaries), 3.6),
        sharey=True, sharex=True, layout="constrained",
    )
    for axes, (cost_weight, summary) in zip(np.atleast_1d(panels), summaries.items()):
        for row, name in enumerate(summary.index):
            mean, ci = summary.loc[name, ["reward", "reward_ci"]]
            axes.errorbar(mean, row, xerr=ci, fmt="o", markersize=8, linewidth=2,
                          color=COLOURS.get(name, ORACLE_COLOUR))
            axes.annotate(f"{mean:.3f}", (mean, row), xytext=(0, 8),
                          textcoords="offset points", ha="center", fontsize=9)
        axes.set_yticks(range(len(summary)), summary.index)
        axes.set_title(f"cost_weight = {cost_weight}", loc="left", fontsize=11)
        tidy(axes)
    axes.margins(x=0.15)
    axes.set_ylim(len(summary) - 0.5, -0.7)  # first agent at the top
    figure.suptitle("Average reward on test questions (higher is better)")
    figure.supxlabel("Average reward (line = 95% interval, hidden where it is narrower than the dot)", fontsize=10)
    save(figure, path)


def plot_accuracy_versus_cost(summaries, path):
    """Show how each agent trades accuracy for cost as cost_weight changes.

    Each agent gets its own panel, with the oracle repeated for comparison.
    """
    names = [name for name in COLOURS if name in summaries[min(summaries)].index]
    names.remove("random")  # shown as a cross in every panel instead
    figure, panels = plt.subplots(
        1, len(names), figsize=(3.4 * len(names), 4),
        sharex=True, sharey=True, layout="constrained",
    )

    def points(name, column):
        return [summary.loc[name, column] for summary in summaries.values()]

    for axes, name in zip(np.atleast_1d(panels), names):
        axes.plot(points("oracle", "cost"), points("oracle", "accuracy"), "o--",
                  color=ORACLE_COLOUR, linewidth=1.5, markersize=5, label="oracle")
        axes.plot(points("random", "cost")[0], points("random", "accuracy")[0], "x",
                  color=COLOURS["random"], markersize=8, markeredgewidth=2, label="random")
        axes.plot(points(name, "cost"), points(name, "accuracy"), "o-",
                  color=COLOURS[name], linewidth=2, markersize=8, label=name)

        # Cost weights that land on the same point share one label, such as "0, 0.1".
        labels = {}
        for cost_weight, x, y in zip(summaries, points(name, "cost"), points(name, "accuracy")):
            labels.setdefault((round(x, 2), round(y, 3)), []).append(f"{cost_weight:g}")
        # Put labels below and above in turn, so that close points stay readable.
        for number, (point, weights) in enumerate(labels.items()):
            axes.annotate(", ".join(weights), point, ha="center", fontsize=9,
                          xytext=(0, -18 if number % 2 == 0 else 10),
                          textcoords="offset points")

        axes.set_title(name, loc="left", fontsize=11)
        axes.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1),
                    ncols=3, fontsize=8, columnspacing=1, handletextpad=0.4)
        axes.margins(0.15)
        tidy(axes)
    figure.suptitle("Accuracy versus cost on test questions (top left is best; "
                    "numbers show cost_weight)")
    figure.supxlabel("Average normalised cost", fontsize=10)
    figure.supylabel("Accuracy", fontsize=10)
    save(figure, path)


def plot_arm_shares(shares, cost_weight, path):
    """Show how often each agent chose each arm, per question category."""
    names = shares.index.get_level_values(0).unique()
    n_columns = 3
    n_rows = int(np.ceil(len(names) / n_columns))
    figure, panels = plt.subplots(
        n_rows, n_columns, figsize=(11, 3.2 * n_rows),
        sharex=True, sharey=True, squeeze=False, layout="constrained",
    )
    for axes in panels.flat[len(names):]:
        axes.set_visible(False)

    for axes, name in zip(panels.flat, names):
        table = shares.loc[name]
        axes.imshow(table, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for row in range(table.shape[0]):
            for column in range(table.shape[1]):
                share = table.iloc[row, column]
                axes.text(column, row, f"{share:.0%}", ha="center", va="center",
                          color="white" if share > 0.68 else "#191919")
        axes.set_xticks(range(table.shape[1]),
                        [arm.replace(" + ", "\n+ ") for arm in table.columns])
        axes.set_yticks(range(table.shape[0]),
                        [category.replace("_", " ") for category in table.index])
        axes.tick_params(length=0)
        axes.spines[:].set_visible(False)
        axes.set_title(name, loc="left", fontsize=11)
    figure.get_layout_engine().set(wspace=0.05, hspace=0.05)
    figure.suptitle("How often each arm is chosen on test questions, "
                    f"cost_weight = {cost_weight} (rows add up to 100%)")
    save(figure, path)
