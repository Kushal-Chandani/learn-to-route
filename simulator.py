"""The hidden truth of the simulated world. Agents must never read this file's tables.

The numbers are invented. They were chosen so that, at the default cost_weight
of 0.3, a different arm is best in each category.
"""

import numpy as np

from environment import Environment
from features import build_contexts
from questions import generate_questions

# Chance of a correct answer. Column order matches ARMS:
#                 short+small  steps+small  short+large  steps+large
SUCCESS_PROBABILITY = {
    "arithmetic":   [0.55,        0.90,        0.70,        0.95],
    "word_problem": [0.25,        0.50,        0.45,        0.95],
    "factual":      [0.50,        0.50,        0.90,        0.92],
    "text":         [0.90,        0.80,        0.92,        0.93],
}

# Cost in made-up units. Large models and step-by-step answers cost more.
RAW_COST = {
    "arithmetic":   [0.8,         3.0,         5.0,         16.0],
    "word_problem": [1.0,         5.0,         6.0,         20.0],
    "factual":      [0.8,         4.0,         5.0,         18.0],
    "text":         [0.8,         4.0,         5.0,         17.0],
}

MAX_RAW_COST = max(max(costs) for costs in RAW_COST.values())


def make_simulated_environment(n_questions, cost_weight, rng):
    """Generate questions and decide what every arm would do on each one."""
    questions = generate_questions(n_questions, rng)

    # Look up the row of numbers for each question's category.
    # Both tables have the shape (number of questions, number of arms).
    probability = np.array([SUCCESS_PROBABILITY[c] for c in questions["category"]])
    raw_cost = np.array([RAW_COST[c] for c in questions["category"]])

    # Flip every weighted coin now, so that all agents face the same luck.
    correct = (rng.random(probability.shape) < probability).astype(float)

    return Environment(
        questions=questions,
        contexts=build_contexts(questions["text"]),
        correct=correct,
        expected_correct=probability,
        cost=raw_cost / MAX_RAW_COST,
        cost_weight=cost_weight,
    )
