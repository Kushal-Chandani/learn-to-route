"""The world an agent interacts with."""


def compute_reward(correct, cost, cost_weight):
    """Reward for being right, minus a penalty for spending. Cost must be 0 to 1."""
    return correct - cost_weight * cost


class Environment:
    """Holds the result of every arm on every question.

    An agent may only see get_context() and the reward returned by step().
    The full tables are for the oracle and for measuring results afterwards.
    Each table has one row per question and one column per arm.
    """

    def __init__(self, questions, contexts, correct, expected_correct, cost, cost_weight):
        self.questions = questions
        self.contexts = contexts
        self.correct = correct
        self.cost = cost
        self.reward = compute_reward(correct, cost, cost_weight)
        self.expected_reward = compute_reward(expected_correct, cost, cost_weight)

    def __len__(self):
        return len(self.questions)

    def get_context(self, question_id):
        return self.contexts[question_id]

    def step(self, question_id, arm):
        """Return the reward of the chosen arm only."""
        return self.reward[question_id, arm]
