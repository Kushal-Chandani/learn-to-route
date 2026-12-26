"""The actions the agent can take. In bandit language, each action is an "arm"."""

# An arm is identified by its position in this list: 0, 1, 2 or 3.
ARMS = [
    {"name": "short + small", "prompt": "short", "model": "small"},
    {"name": "steps + small", "prompt": "steps", "model": "small"},
    {"name": "short + large", "prompt": "short", "model": "large"},
    {"name": "steps + large", "prompt": "steps", "model": "large"},
]

ARM_NAMES = [arm["name"] for arm in ARMS]
N_ARMS = len(ARMS)
