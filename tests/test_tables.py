import numpy as np
import pandas as pd

from simulator import make_simulated_environment
from tables import arm_shares, compare_with_best_fixed_arm


def make_logs(regret_per_run):
    return [pd.DataFrame({"regret": [regret]}) for regret in regret_per_run]


def test_comparison_gives_honest_verdicts():
    test_logs = {
        "best fixed arm": make_logs([0.20, 0.21, 0.19]),
        "better": make_logs([0.10, 0.11, 0.09]),
        "worse": make_logs([0.30, 0.31, 0.29]),
        "unclear": make_logs([0.10, 0.31, 0.19]),
    }
    comparison = compare_with_best_fixed_arm(test_logs, ["better", "worse", "unclear"])
    assert comparison["verdict"].tolist() == [
        "beats best fixed arm", "WORSE than best fixed arm", "no clear difference"
    ]


def test_arm_shares_include_arms_that_were_never_chosen():
    log = pd.DataFrame({"category": ["text", "text", "factual"], "arm": [0, 2, 2]})
    shares = arm_shares([log])
    assert shares.loc["text"].tolist() == [0.5, 0, 0.5, 0]
    assert shares.loc["factual"].tolist() == [0, 0, 1, 0]


def test_every_cost_weight_uses_the_same_world():
    cheap, dear = [
        make_simulated_environment(50, weight, np.random.default_rng([0, 0]))
        for weight in (0.0, 1.0)
    ]
    assert cheap.questions.equals(dear.questions)
    assert np.array_equal(cheap.correct, dear.correct)
