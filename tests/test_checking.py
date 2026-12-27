import pytest

from checking import is_correct


@pytest.mark.parametrize("reply, answer, answer_type, expected", [
    ("Answer: 42", "42", "number", True),
    ("**Answer:** 1,234.", "1234", "number", True),
    ("12 + 3 is 15.\nAnswer: 12 + 3 = 15", "15", "number", True),
    ("Answer: $574.00", "574", "number", True),
    ("Answer: \u22125", "-5", "number", True),
    ("Answer: 41", "42", "number", False),
    ("Answer: I do not know", "42", "number", False),
    ("Answer: 3\nWait, that is wrong.\nAnswer: 4", "4", "number", True),
    ("Answer: B", "B", "choice", True),
    ("Answer: (b) Tungsten", "B", "choice", True),
    ("Answer: C", "B", "choice", False),
    ("Answer: Bishkek", "B", "choice", False),
    ("Answer: 'Tnaruatser'", "tnaruatser", "text", True),
    ("Answer: apple, banana", "apple, banana", "text", True),
    ("Answer: banana, apple", "apple, banana", "text", False),
    ("42", "42", "number", True),
    ("", "42", "number", False),
])
def test_is_correct(reply, answer, answer_type, expected):
    assert is_correct(reply, answer, answer_type) == expected
