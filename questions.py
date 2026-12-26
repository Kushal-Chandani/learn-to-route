"""Generate simulated questions in four categories.

The category is kept for the simulator and for reporting. It is never shown to
an agent. There are no answers here, because the simulator decides correctness
with a weighted coin flip (see simulator.py).
"""

import pandas as pd

CATEGORIES = ["arithmetic", "word_problem", "factual", "text"]

NAMES = ["Asha", "Ben", "Chen", "Dina", "Omar", "Priya"]
ITEMS = ["apples", "books", "marbles", "pencils", "stickers"]
WORDS = ["garden", "planet", "silver", "window", "bridge", "market", "yellow"]

# Each entry is (question, answer options).
FACTS = [
    ("Which planet is the largest in the solar system?", ["Jupiter", "Mars", "Venus"]),
    ("What is the capital of Japan?", ["Tokyo", "Kyoto", "Osaka"]),
    ("Who wrote Romeo and Juliet?", ["Shakespeare", "Dickens", "Austen"]),
    ("Which gas do plants absorb from the air?", ["Carbon dioxide", "Oxygen", "Helium"]),
    ("Where is the Great Barrier Reef?", ["Australia", "Brazil", "Egypt"]),
    ("When did the Second World War end?", ["1945", "1918", "1963"]),
    ("How many bones does an adult human have?", ["206", "150", "312"]),
]


def make_arithmetic(rng):
    a, b, c = rng.integers(10, 1000, size=3)
    templates = [
        f"What is {a} + {b}?",
        f"Calculate {a} * {b} - {c}.",
        f"Work out {a} - {b} + {c}.",
    ]
    return rng.choice(templates)


def make_word_problem(rng):
    name, friend = rng.choice(NAMES, size=2, replace=False)
    item = rng.choice(ITEMS)
    a, b, c = rng.integers(2, 60, size=3)
    templates = [
        f"{name} has {a} boxes with {b} {item} in each box. {name} gives {c} {item} "
        f"to {friend}. How many {item} does {name} have left?",
        f"A shop sells {item} in packs of {a}. {name} buys {b} packs and {friend} "
        f"buys {c} packs. How many {item} do they have altogether?",
    ]
    return rng.choice(templates)


def make_factual(rng):
    question, options = FACTS[rng.integers(len(FACTS))]
    first, second, third = rng.permutation(options)
    return f"{question} A) {first} B) {second} C) {third}"


def make_text(rng):
    first, second, third = rng.choice(WORDS, size=3, replace=False)
    templates = [
        f"Reverse the word '{first}'.",
        f"Write this in capital letters: {first} {second} {third}.",
        f"Sort these words alphabetically: {first}, {second}, {third}.",
        f"What is the last letter of the word '{first}'?",
    ]
    return rng.choice(templates)


QUESTION_MAKERS = {
    "arithmetic": make_arithmetic,
    "word_problem": make_word_problem,
    "factual": make_factual,
    "text": make_text,
}


def generate_questions(n_questions, rng):
    """Return a table with one row per question and columns: text, category."""
    rows = []
    for _ in range(n_questions):
        category = str(rng.choice(CATEGORIES))
        text = str(QUESTION_MAKERS[category](rng))
        rows.append({"text": text, "category": category})
    return pd.DataFrame(rows)
