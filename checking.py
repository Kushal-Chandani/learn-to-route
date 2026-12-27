"""Find the final answer in an LLM's reply and check whether it is right."""

import re


def extract_answer(reply):
    """Return the text after the last "Answer:", or the last line if there is none."""
    reply = reply.replace("*", "").replace("`", "").strip()
    found = re.findall(r"answer\s*:\s*(.+)", reply, flags=re.IGNORECASE)
    if found:
        return found[-1].strip()
    return reply.splitlines()[-1].strip() if reply else ""


def is_correct(reply, right_answer, answer_type):
    """Return True if the final answer in the reply matches the right answer."""
    answer = extract_answer(reply)

    if answer_type == "number":
        numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", answer.replace("\u2212", "-"))
        # Use the last number, so that "12 + 3 = 15" counts as 15.
        return bool(numbers) and float(numbers[-1].replace(",", "")) == float(right_answer)

    if answer_type == "choice":
        letter = re.match(r"\W*([A-D])\b", answer.upper())
        return bool(letter) and letter.group(1) == right_answer

    # Text: ignore capitals, spaces and punctuation.
    return simplify(answer) == simplify(right_answer)


def simplify(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())
