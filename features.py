"""Turn question text into numbers. These numbers are the agent's "context".

These functions accept only the question text, so the category label and the
correct answer cannot leak to an agent.
"""

import re

import numpy as np

FEATURE_NAMES = ["bias", "length", "digits", "maths_symbols", "question_words"]
N_FEATURES = len(FEATURE_NAMES)

MATHS_SYMBOLS = "+-*/="
QUESTION_WORDS = {"what", "which", "who", "when", "where", "why", "how"}


def extract_features(text):
    """Return one feature vector.

    Each count is divided by a fixed number to keep it roughly between 0 and 1.
    Features of a similar size are easier for linear agents to learn from.
    """
    words = re.findall(r"[a-z]+", text.lower())

    n_digits = sum(character.isdigit() for character in text)
    n_symbols = sum(character in MATHS_SYMBOLS for character in text)
    n_question_words = sum(word in QUESTION_WORDS for word in words)

    return np.array([
        1.0,                 # bias: always 1, lets a linear model learn a baseline
        len(text) / 100,
        n_digits / 10,
        n_symbols / 2,
        n_question_words,
    ])


def build_contexts(texts):
    """Return a matrix with one row per question and one column per feature."""
    return np.array([extract_features(text) for text in texts])
