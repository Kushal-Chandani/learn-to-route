"""Collect the real LLM answers: python collect.py

Shows the number of calls and the estimated cost, then asks before calling.

    python collect.py --estimate    show the estimate and stop
    python collect.py --limit 4     use only the first 4 questions (a cheap trial)
"""

import argparse
import os
import sys
import tomllib

from dotenv import load_dotenv
from openai import OpenAI

from llm import collect, estimate_cost, find_missing, load_cache
from real_questions import load_questions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--estimate", action="store_true")
    parser.add_argument("--limit", type=int)
    arguments = parser.parse_args()

    with open("config.toml", "rb") as file:
        llm_config = tomllib.load(file)["llm"]

    questions = load_questions()[:arguments.limit]
    missing = find_missing(questions, llm_config, load_cache())
    likely, highest = estimate_cost(missing, llm_config)

    print(f"Endpoint: {llm_config['base_url']}")
    for size, model in llm_config["models"].items():
        print(f"{size} model: {model['name']}")
    print(f"Calls to make: {len(missing)} (calls already in the cache are skipped)")
    print(f"Estimated cost: ${likely:.3f} (about ${highest:.2f} if every reply hit the limit)")
    if arguments.estimate or not missing:
        return

    load_dotenv()  # copies the settings in .env into the environment variables
    api_key = os.environ.get(llm_config["api_key_variable"], "").strip()
    if not api_key:
        sys.exit(f"Please set {llm_config['api_key_variable']} in the .env file first.")

    if input("Make these calls now? Type yes to continue: ").strip().lower() != "yes":
        print("Stopped. No calls were made.")
        return

    client = OpenAI(base_url=llm_config["base_url"], api_key=api_key, max_retries=5)
    n_saved, n_errors = collect(client, missing, llm_config)
    print(f"Saved {n_saved} replies, {n_errors} errors.")
    if n_saved < len(missing):
        print("Run this command again to make the calls that are still missing.")


if __name__ == "__main__":
    main()
