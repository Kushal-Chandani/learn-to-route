"""Averages and confidence intervals across runs."""

import numpy as np

# Multiplier for a 95% interval from the t distribution with 20 runs.
T_VALUE = 2.093


def mean_and_ci(values):
    """Return the mean over runs (rows) and the half-width of its 95% interval."""
    values = np.asarray(values)
    standard_error = values.std(axis=0, ddof=1) / np.sqrt(len(values))
    return values.mean(axis=0), T_VALUE * standard_error
