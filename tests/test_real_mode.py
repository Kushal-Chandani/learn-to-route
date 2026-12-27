"""Tests for real mode. They use a fake client, so they never call an LLM."""

import json
import tomllib
from collections import Counter
from types import SimpleNamespace

import numpy as np

from arms import N_ARMS
from llm import build_request, collect, estimate_cost, find_missing, load_cache, request_key
from real_environment import make_real_environment
from real_questions import build_questions, load_questions

with open("config.toml", "rb") as file:
    LLM_CONFIG = tomllib.load(file)["llm"]


class FakeClient:
    """Stands in for the OpenAI client and always replies "Answer: A"."""

    def __init__(self, fail=False):
        self.n_calls = 0
        self.fail = fail
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.n_calls += 1
        if self.fail:
            raise ConnectionError("no network")
        choice = SimpleNamespace(
            message=SimpleNamespace(content="Answer: A"), finish_reason="stop"
        )
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=10)
        return SimpleNamespace(choices=[choice], usage=usage)


def test_question_set():
    questions = load_questions()
    assert questions == build_questions()  # the saved file is up to date
    assert len({question["text"] for question in questions}) == 200
    assert set(Counter(question["category"] for question in questions).values()) == {50}


def test_arithmetic_answers_are_right():
    for question in load_questions():
        if question["category"] == "arithmetic":
            sum_text = question["text"].removeprefix("What is ").removeprefix("Calculate ")
            assert eval(sum_text.rstrip("?.")) == int(question["answer"])


def test_requests_never_contain_the_answer_or_category():
    question = {"text": "What is 2 + 2?", "answer": "SECRET", "category": "HIDDEN"}
    request = json.dumps(build_request(question, 0, LLM_CONFIG))
    assert "SECRET" not in request and "HIDDEN" not in request


def test_every_arm_has_its_own_cache_key():
    question = load_questions()[0]
    keys = {request_key(build_request(question, arm, LLM_CONFIG), LLM_CONFIG)
            for arm in range(N_ARMS)}
    assert len(keys) == N_ARMS


def test_collect_then_build_environment_without_repeating_calls(tmp_path):
    path = tmp_path / "cache.jsonl"
    questions = load_questions()[:8]
    client = FakeClient()

    missing = find_missing(questions, LLM_CONFIG, load_cache(path))
    likely, highest = estimate_cost(missing, LLM_CONFIG)
    assert len(missing) == 8 * N_ARMS
    assert 0 < likely < highest

    assert collect(client, missing, LLM_CONFIG, path) == (32, 0)
    assert client.n_calls == 32
    cache = load_cache(path)
    assert find_missing(questions, LLM_CONFIG, cache) == []

    environment = make_real_environment(0.3, LLM_CONFIG, questions, cache)
    right = np.array([question["answer"] == "A" for question in questions])
    assert np.array_equal(environment.correct[:, 0], right)
    assert environment.cost.max() == 1
    price_ratio = (LLM_CONFIG["models"]["small"]["input_price"]
                   / LLM_CONFIG["models"]["large"]["input_price"])
    assert np.allclose(environment.cost[:, 0], price_ratio)


def test_collect_stops_after_too_many_errors(tmp_path):
    client = FakeClient(fail=True)
    missing = find_missing(load_questions()[:50], LLM_CONFIG, {})
    n_saved, n_errors = collect(client, missing, LLM_CONFIG, tmp_path / "cache.jsonl")
    assert n_saved == 0
    assert n_errors >= 5
    assert load_cache(tmp_path / "cache.jsonl") == {}
