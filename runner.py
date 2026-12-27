"""Run agents in the environment and record what happened."""

import pandas as pd

from oracle import oracle_arms


def train_agent(environment, agent, question_ids):
    """Let the agent answer questions one at a time, learning as it goes."""
    chosen_arms = []
    for question_id in question_ids:
        context = environment.get_context(question_id)
        arm = agent.select_arm(context)
        reward = environment.step(question_id, arm)
        agent.update(context, arm, reward)
        chosen_arms.append(arm)
    return build_log(environment, question_ids, chosen_arms)


def evaluate_agent(environment, agent, question_ids):
    """Let the agent answer questions without learning or exploring."""
    agent.frozen = True
    chosen_arms = [
        agent.select_arm(environment.get_context(question_id))
        for question_id in question_ids
    ]
    return build_log(environment, question_ids, chosen_arms)


def run_oracle(environment, question_ids):
    """Record the results of always choosing the best expected arm."""
    return build_log(environment, question_ids, oracle_arms(environment)[question_ids])


def build_log(environment, question_ids, chosen_arms):
    """Return a table with one row per decision. Agents never see this table."""
    # Regret: how much expected reward was lost by not choosing the best arm.
    best_expected = environment.expected_reward[question_ids].max(axis=1)
    chosen_expected = environment.expected_reward[question_ids, chosen_arms]

    return pd.DataFrame({
        "question_id": question_ids,
        "category": environment.questions["category"].to_numpy()[question_ids],
        "arm": chosen_arms,
        "correct": environment.correct[question_ids, chosen_arms],
        "cost": environment.cost[question_ids, chosen_arms],
        "reward": environment.reward[question_ids, chosen_arms],
        "regret": best_expected - chosen_expected,
    })
