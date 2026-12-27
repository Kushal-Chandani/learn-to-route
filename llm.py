"""Ask real LLMs the questions, and cache every reply on disk.

Works with any endpoint that follows the OpenAI chat format, including Ollama.
run.py never makes calls: the experiments read only the cache.
"""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from arms import ARMS
from checking import extract_answer, is_correct

CACHE_PATH = Path("data/llm_cache.jsonl")
MAX_ERRORS = 5  # give up after this many failed calls

FINISH = ("Finish with one line in the form 'Answer: <answer>'. "
          "For multiple choice, the answer is just the letter.")
PROMPTS = {
    "short": f"Do not explain or show any working. {FINISH}",
    "steps": f"Work through the question step by step. {FINISH}",
}

# Rough guesses, used only for the cost estimate shown before any call is made.
EXPECTED_OUTPUT_TOKENS = {"short": 15, "steps": 300}


def build_request(question, arm, llm_config):
    """Return the model, messages and options for one question and arm."""
    model = llm_config["models"][ARMS[arm]["model"]]
    return {
        "model": model["name"],
        "messages": [
            {"role": "system", "content": PROMPTS[ARMS[arm]["prompt"]]},
            {"role": "user", "content": question["text"]},
        ],
        llm_config["max_tokens_option"]: llm_config["max_output_tokens"],
        **model["options"],
    }


def request_key(request, llm_config):
    """Return an id for a request. Changing the model, prompt or options changes it."""
    text = json.dumps([llm_config["base_url"], request], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def call_cost(input_tokens, output_tokens, model):
    """Return the price of one call in dollars. Prices are per million tokens."""
    return (input_tokens * model["input_price"] + output_tokens * model["output_price"]) / 1e6


def load_cache(path=CACHE_PATH):
    """Return the cached results as a dictionary: request key -> record."""
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {record["key"]: record for record in records}


def find_missing(questions, llm_config, cache):
    """List the (question, arm) pairs that still need a call."""
    return [
        (question, arm)
        for question in questions
        for arm in range(len(ARMS))
        if request_key(build_request(question, arm, llm_config), llm_config) not in cache
    ]


def estimate_cost(missing, llm_config):
    """Return the likely and the highest possible cost of the missing calls."""
    likely, highest = 0, 0
    for question, arm in missing:
        request = build_request(question, arm, llm_config)
        model = llm_config["models"][ARMS[arm]["model"]]
        characters = sum(len(message["content"]) for message in request["messages"])
        input_tokens = characters / 3 + 10  # a slightly high estimate
        likely += call_cost(input_tokens, EXPECTED_OUTPUT_TOKENS[ARMS[arm]["prompt"]], model)
        highest += call_cost(input_tokens, llm_config["max_output_tokens"], model)
    return likely, highest


def ask(client, question, arm, llm_config):
    """Make one real call and return the record to cache."""
    request = build_request(question, arm, llm_config)
    response = client.chat.completions.create(**request)
    reply = response.choices[0].message.content or ""
    usage = response.usage
    model = llm_config["models"][ARMS[arm]["model"]]
    return {
        "key": request_key(request, llm_config),
        "question": question["text"],
        "arm": ARMS[arm]["name"],
        "model": request["model"],
        "reply": reply,
        "answer": extract_answer(reply),
        "correct": is_correct(reply, question["answer"], question["answer_type"]),
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "cost": call_cost(usage.prompt_tokens, usage.completion_tokens, model),
        "finish_reason": response.choices[0].finish_reason,
    }


def collect(client, missing, llm_config, path=CACHE_PATH):
    """Make the missing calls, saving each reply as soon as it arrives.

    If the program stops halfway, the saved replies are kept: running it again
    makes only the calls that are still missing.
    """
    path.parent.mkdir(exist_ok=True)
    n_saved, n_errors = 0, 0

    with ThreadPoolExecutor(llm_config["parallel_calls"]) as pool:
        futures = [pool.submit(ask, client, question, arm, llm_config)
                   for question, arm in missing]

        with path.open("a", encoding="utf-8") as file:
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                try:
                    record = future.result()
                except Exception as error:  # a network or API problem with one call
                    n_errors += 1
                    print(f"Call failed: {error}")
                    if n_errors == MAX_ERRORS:
                        print("Too many errors, stopping.")
                        for waiting in futures:
                            waiting.cancel()
                    continue

                file.write(json.dumps(record) + "\n")
                file.flush()
                n_saved += 1
                if n_saved % 50 == 0:
                    print(f"{n_saved} of {len(missing)} calls done")

    return n_saved, n_errors
