"""Build the environment from cached LLM answers. Makes no LLM calls."""

import numpy as np
import pandas as pd

from arms import N_ARMS
from checking import is_correct
from environment import Environment
from features import build_contexts
from llm import build_request, find_missing, load_cache, request_key
from real_questions import load_questions


def real_data_is_ready(llm_config):
    """Return True if every arm has a cached answer for every question."""
    return not find_missing(load_questions(), llm_config, load_cache())


def make_real_environment(cost_weight, llm_config, questions=None, cache=None):
    """Put the cached results into the same tables that the simulator makes."""
    questions = questions or load_questions()
    cache = cache or load_cache()

    correct = np.zeros((len(questions), N_ARMS))
    dollars = np.zeros((len(questions), N_ARMS))
    for row, question in enumerate(questions):
        for arm in range(N_ARMS):
            request = build_request(question, arm, llm_config)
            record = cache[request_key(request, llm_config)]
            # Check the saved reply again, so that improving the checker
            # never requires new calls.
            correct[row, arm] = is_correct(
                record["reply"], question["answer"], question["answer_type"]
            )
            dollars[row, arm] = record["cost"]

    # Scale so that the most expensive single call costs 1.
    # If every call is free, as with a local model, all costs stay 0.
    cost = dollars / dollars.max() if dollars.max() > 0 else dollars

    return Environment(
        questions=pd.DataFrame(questions),
        contexts=build_contexts([question["text"] for question in questions]),
        correct=correct,
        # We have one cached answer per arm, not a known chance of success, so
        # that answer is used instead. The oracle therefore picks the arm with
        # the highest cached reward.
        expected_correct=correct,
        cost=cost,
        cost_weight=cost_weight,
    )
