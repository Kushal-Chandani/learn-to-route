import numpy as np

from features import FEATURE_NAMES, build_contexts, extract_features


def test_features_of_a_known_question():
    text = "What is 12 + 34?"
    features = dict(zip(FEATURE_NAMES, extract_features(text)))

    assert features["bias"] == 1.0
    assert np.isclose(features["length"], 16 / 100)
    assert np.isclose(features["digits"], 4 / 10)
    assert np.isclose(features["maths_symbols"], 1 / 2)
    assert features["question_words"] == 1


def test_question_words_must_be_whole_words():
    features = dict(zip(FEATURE_NAMES, extract_features("Show the whole thing")))
    assert features["question_words"] == 0


def test_one_row_per_question():
    assert build_contexts(["one", "two", "three"]).shape == (3, len(FEATURE_NAMES))
