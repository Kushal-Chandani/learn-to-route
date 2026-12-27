"""The 200 questions for real LLMs, each with an answer that code can check.

Run "python real_questions.py" to rebuild data/real_questions.json. Answers to
arithmetic, word problems and text questions are computed here, so they are
always right. The factual questions and answers were written by hand.
"""

import json
from pathlib import Path

import numpy as np

QUESTIONS_PATH = Path("data/real_questions.json")
QUESTIONS_PER_CATEGORY = 50

WORDS = [
    "umbrella", "notebook", "elephant", "mountain", "hospital", "triangle",
    "calendar", "keyboard", "sandwich", "language", "butterfly", "chocolate",
    "adventure", "telescope", "pineapple", "crocodile", "dangerous", "wonderful",
    "basketball", "strawberry", "television", "university", "restaurant",
    "photograph", "helicopter", "refrigerator", "neighbourhood", "communication",
]

# (question, right answer, three wrong answers)
FACTS = [
    ("What is the capital of Burkina Faso?", "Ouagadougou", "Bamako", "Niamey", "Lome"),
    ("What is the capital of Kyrgyzstan?", "Bishkek", "Dushanbe", "Tashkent", "Ashgabat"),
    ("What is the capital of Kazakhstan?", "Astana", "Almaty", "Tashkent", "Bishkek"),
    ("What is the capital of Australia?", "Canberra", "Sydney", "Melbourne", "Perth"),
    ("Which element has atomic number 74?", "Tungsten", "Tantalum", "Rhenium", "Osmium"),
    ("Which element has the symbol Sb?", "Antimony", "Tin", "Strontium", "Selenium"),
    ("Which metal is liquid at room temperature?", "Mercury", "Lead", "Zinc", "Tin"),
    ("In which year was the Peace of Westphalia signed?", "1648", "1618", "1715", "1555"),
    ("In which year did the Berlin Wall fall?", "1989", "1987", "1991", "1985"),
    ("In which year did the Suez Canal open?", "1869", "1859", "1879", "1889"),
    ("In which year was the Battle of Hastings?", "1066", "1087", "1215", "1042"),
    ("Which dynasty first unified imperial China?", "Qin", "Han", "Tang", "Ming"),
    ("Who painted The Garden of Earthly Delights?", "Hieronymus Bosch", "Pieter Bruegel", "Jan van Eyck", "Albrecht Durer"),
    ("Who wrote The Master and Margarita?", "Mikhail Bulgakov", "Boris Pasternak", "Leo Tolstoy", "Ivan Turgenev"),
    ("Who wrote One Hundred Years of Solitude?", "Gabriel Garcia Marquez", "Jorge Luis Borges", "Isabel Allende", "Pablo Neruda"),
    ("Who wrote Things Fall Apart?", "Chinua Achebe", "Wole Soyinka", "Ngugi wa Thiong'o", "Ben Okri"),
    ("Who wrote the Critique of Pure Reason?", "Immanuel Kant", "Georg Hegel", "David Hume", "Gottfried Leibniz"),
    ("Who composed The Rite of Spring?", "Igor Stravinsky", "Sergei Prokofiev", "Dmitri Shostakovich", "Sergei Rachmaninoff"),
    ("Who composed the opera Aida?", "Giuseppe Verdi", "Giacomo Puccini", "Gioachino Rossini", "Georges Bizet"),
    ("How many symphonies did Beethoven complete?", "9", "7", "41", "5"),
    ("Who discovered penicillin?", "Alexander Fleming", "Louis Pasteur", "Robert Koch", "Edward Jenner"),
    ("Who was the first woman to win a Nobel Prize?", "Marie Curie", "Lise Meitner", "Dorothy Hodgkin", "Jane Addams"),
    ("Which programming language did Guido van Rossum create?", "Python", "Ruby", "Perl", "Java"),
    ("Which river flows through Baghdad?", "Tigris", "Euphrates", "Jordan", "Karun"),
    ("What is the second longest river in Africa?", "Congo", "Niger", "Zambezi", "Orange"),
    ("What is the deepest lake in the world?", "Lake Baikal", "Lake Tanganyika", "Caspian Sea", "Lake Superior"),
    ("Which country has the most natural lakes?", "Canada", "Russia", "Finland", "United States"),
    ("What is the highest mountain in Africa?", "Kilimanjaro", "Mount Kenya", "Mount Stanley", "Ras Dashen"),
    ("What is the highest mountain in South America?", "Aconcagua", "Huascaran", "Chimborazo", "Ojos del Salado"),
    ("Which strait separates Spain and Morocco?", "Gibraltar", "Hormuz", "Malacca", "Bosphorus"),
    ("Which strait separates Asia and North America?", "Bering Strait", "Cook Strait", "Bass Strait", "Davis Strait"),
    ("What is the largest moon of Saturn?", "Titan", "Rhea", "Iapetus", "Enceladus"),
    ("Which planet does the moon Triton orbit?", "Neptune", "Uranus", "Saturn", "Jupiter"),
    ("Which planet has the shortest day?", "Jupiter", "Saturn", "Neptune", "Earth"),
    ("What is the most abundant gas in Earth's atmosphere?", "Nitrogen", "Oxygen", "Argon", "Carbon dioxide"),
    ("What is the third most abundant gas in dry air?", "Argon", "Carbon dioxide", "Neon", "Helium"),
    ("Which mineral has a hardness of 9 on the Mohs scale?", "Corundum", "Topaz", "Quartz", "Diamond"),
    ("Which mineral has a hardness of 10 on the Mohs scale?", "Diamond", "Corundum", "Topaz", "Quartz"),
    ("What is the SI unit of magnetic flux?", "Weber", "Tesla", "Henry", "Farad"),
    ("What is the SI unit of inductance?", "Henry", "Farad", "Weber", "Siemens"),
    ("What is the longest bone in the human body?", "Femur", "Tibia", "Humerus", "Fibula"),
    ("What is the smallest bone in the human body?", "Stapes", "Incus", "Malleus", "Patella"),
    ("Which organ produces insulin?", "Pancreas", "Liver", "Kidney", "Spleen"),
    ("Which enzyme in saliva breaks down starch?", "Amylase", "Pepsin", "Lipase", "Trypsin"),
    ("Which vitamin prevents scurvy?", "Vitamin C", "Vitamin D", "Vitamin A", "Vitamin K"),
    ("Which vitamin deficiency causes beriberi?", "Vitamin B1", "Vitamin B12", "Vitamin C", "Vitamin E"),
    ("How many chambers does a fish's heart have?", "2", "3", "4", "1"),
    ("What is the currency of Hungary?", "Forint", "Zloty", "Koruna", "Leu"),
    ("What is the currency of Vietnam?", "Dong", "Baht", "Kip", "Riel"),
    ("What is the official language of Brazil?", "Portuguese", "Spanish", "French", "English"),
]


# Each function returns (question text, answer). "kind" is 0 to 4, so every
# category has five kinds of question, from easier to harder.

def make_arithmetic(rng, kind):
    a, b, c, d = (int(n) for n in rng.integers(12, 100, size=4))
    big_a, big_b = (int(n) for n in rng.integers(100, 1000, size=2))
    return [
        (f"What is {big_a} + {big_b}?", big_a + big_b),
        (f"What is {a} * {b}?", a * b),
        (f"What is {a} * {b} - {big_a}?", a * b - big_a),
        (f"What is {big_a} * {big_b}?", big_a * big_b),
        (f"Calculate {big_a} * {a} + {big_b} * {b}.", big_a * a + big_b * b),
    ][kind]


def make_word_problem(rng, kind):
    a, b, c = (int(n) for n in rng.integers(3, 20, size=3))
    price = int(rng.integers(2, 10)) * 10
    percent = int(rng.integers(1, 5)) * 10
    return [
        (f"A baker makes {a * 10} rolls in the morning and {b * 10} in the afternoon, then "
         f"sells {c * 3} of them. How many rolls are left?", a * 10 + b * 10 - c * 3),
        (f"A school orders {a} boxes of pens with {b * 4} pens in each box and shares them "
         f"equally between {b} classes. How many pens does each class get?", a * 4),
        (f"A coat costs {price * 10} dollars. It is reduced by {percent} percent, and then a "
         f"{c} dollar delivery fee is added. How many dollars is the total?",
         price * 10 * (100 - percent) // 100 + c),
        (f"Mia is {a} years older than Leo. In {b} years, their ages will add up to "
         f"{a + 2 * c + 2 * b}. How old is Leo now?", c),
        (f"Pump A fills {a} litres per minute and pump B fills {b} litres per minute. Pump A "
         f"runs alone for {c} minutes, then both pumps run together until the tank holds "
         f"{a * c + (a + b) * 12} litres. How many minutes does pump A run in total?", c + 12),
    ][kind]


def make_text(rng, kind):
    words = [str(word) for word in rng.choice(WORDS, size=5, replace=False)]
    word = words[0]
    letter = str(rng.choice(sorted(set(word))))
    position = int(rng.integers(4, len(word) + 1))
    return [
        (f"What is letter number {position} of the word '{word}'?", word[position - 1]),
        (f"How many times does the letter '{letter}' appear in the word '{word}'?",
         word.count(letter)),
        (f"Sort these words alphabetically: {', '.join(words)}.", ", ".join(sorted(words))),
        (f"Reverse the letters of the word '{word}'.", word[::-1]),
        (f"Join the last letter of each of these words, in order: {', '.join(words)}.",
         "".join(w[-1] for w in words)),
    ][kind]


def make_factual(rng, index):
    question, *options = FACTS[index]
    order = rng.permutation(4)
    listed = " ".join(f"{letter}) {options[i]}" for letter, i in zip("ABCD", order))
    return f"{question} {listed}", "ABCD"[list(order).index(0)]


def make_question(rng, category, index):
    if category == "factual":
        return make_factual(rng, index)
    makers = {"arithmetic": make_arithmetic, "word_problem": make_word_problem, "text": make_text}
    return makers[category](rng, kind=index % 5)


def answer_type(category, answer):
    if category == "factual":
        return "choice"
    return "number" if isinstance(answer, int) else "text"


def build_questions(seed=0):
    """Return the questions as a list of dictionaries, with categories taking turns."""
    rng = np.random.default_rng(seed)
    questions, seen = [], set()
    for index in range(QUESTIONS_PER_CATEGORY):
        for category in ["arithmetic", "word_problem", "factual", "text"]:
            text, answer = make_question(rng, category, index)
            while text in seen:  # never ask the same question twice
                text, answer = make_question(rng, category, index)
            seen.add(text)
            questions.append({
                "text": text,
                "category": category,
                "answer": str(answer),
                "answer_type": answer_type(category, answer),
            })
    return questions


def load_questions():
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    QUESTIONS_PATH.parent.mkdir(exist_ok=True)
    QUESTIONS_PATH.write_text(json.dumps(build_questions(), indent=1), encoding="utf-8")
    print(f"Saved {QUESTIONS_PATH}")
