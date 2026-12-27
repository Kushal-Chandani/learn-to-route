# learn-to-route

Reinforcement learning for choosing prompts and models that get answers right without overspending.

Large language models answer more questions correctly than small ones, but they cost more. The same is true of step-by-step prompts compared with short ones. This project trains a **contextual bandit** to look at each question and choose the prompt and model that offer the best balance of accuracy and cost.

> **Status: in progress.** The agents and all simulated experiments are complete. The real LLM experiments are not built yet. See the [roadmap](#roadmap).

## Research question

**Does choosing a prompt and model for each question beat always using the single best combination?**

## Method

### Problem setup

Each question is one independent decision.

| Element | Definition |
|---|---|
| **Context** | Five numbers computed from the question text: a bias term, length, digit count, maths symbols and question words |
| **Actions** | Four arms: 2 prompts (short answer, step by step) × 2 models (small, large) |
| **Reward** | `correct - cost_weight × normalised_cost`, where `correct` is 0 or 1 and cost is scaled to 0-1 |
| **Feedback** | The agent sees only the reward of the arm it chose |

Agents never see the question's category or the correct answer.

### Agents

All agents are implemented from scratch with NumPy and share one interface: `select_arm(context)` and `update(context, arm, reward)`.

| Agent | Uses context | Status | Description |
|---|---|---|---|
| Random | No | Done | Picks any arm with equal probability |
| Best fixed arm | No | Done | Always uses the arm with the highest average training reward |
| Epsilon-greedy | No | Done | Usually uses the best arm so far, and sometimes explores |
| LinUCB | Yes | Done | Adds an uncertainty bonus to a linear reward estimate |
| Linear Thompson sampling | Yes | Done | Samples from a distribution over linear reward models |

An **oracle** that reads the simulator's hidden probabilities provides an upper bound. It is not a competing agent.

The best fixed arm is a deliberately strong baseline: it is chosen using the training rewards of every arm, while learning agents see only the arms they try.

### Simulated environment

The simulator generates questions in four categories: arithmetic, word problems, factual multiple choice and text manipulation. Each category and arm pair has a hidden success probability and cost. At the default `cost_weight` of 0.3, a different arm is best in each category.

### Evaluation

- Each run shuffles the 2,000 questions, then uses 70% for training and 30% for testing.
- Learning and exploration are switched off during testing.
- Results are means over 20 runs with 95% confidence intervals.
- Every experiment is repeated at cost weights of 0, 0.1, 0.3 and 1.0, using the same questions and outcomes.
- Agents are compared with the best fixed arm run by run. A difference is reported only when its 95% confidence interval excludes zero.
- **Regret** is the expected reward lost by not choosing the best arm for a question.

## Results so far

All results are from simulated data.

**Routing beats the best fixed arm when cost matters, and is slightly worse when it does not.**

### Regret by cost weight

Average regret per test question (lower is better):

| `cost_weight` | Best fixed arm | LinUCB | Thompson sampling | Contextual agents vs best fixed arm |
|---|---|---|---|---|
| 0 | 0.000 ± 0.000 | 0.004 ± 0.002 | 0.003 ± 0.001 | Slightly worse |
| 0.1 | 0.028 ± 0.000 | 0.011 ± 0.003 | 0.010 ± 0.003 | Better |
| 0.3 | 0.138 ± 0.002 | 0.023 ± 0.008 | 0.018 ± 0.006 | Better |
| 1.0 | 0.119 ± 0.002 | 0.033 ± 0.006 | 0.036 ± 0.006 | Better |

When cost is ignored, steps + large is the best arm in every category, so there is nothing to gain from routing. The contextual agents still sometimes choose a different arm, which costs them a little.

![Average test reward of each agent at four cost weights](results/average_reward.png)

### Default cost weight (0.3)

Average per test question:

| Agent | Accuracy | Normalised cost | Reward | Regret |
|---|---|---|---|---|
| Random | 0.732 ± 0.008 | 0.348 ± 0.006 | 0.628 ± 0.008 | 0.180 ± 0.003 |
| Best fixed arm | 0.808 ± 0.043 | 0.480 ± 0.143 | 0.664 ± 0.004 | 0.138 ± 0.002 |
| Epsilon-greedy | 0.860 ± 0.043 | 0.636 ± 0.147 | 0.669 ± 0.004 | 0.137 ± 0.002 |
| LinUCB | 0.913 ± 0.006 | 0.430 ± 0.024 | 0.784 ± 0.009 | 0.023 ± 0.008 |
| Thompson sampling | 0.914 ± 0.004 | 0.422 ± 0.022 | 0.788 ± 0.008 | 0.018 ± 0.006 |
| Oracle (upper bound) | 0.913 ± 0.005 | 0.349 ± 0.005 | 0.808 ± 0.005 | 0.000 |

- LinUCB and Thompson sampling cut the best fixed arm's regret by more than 80%. Their own results are too close to separate.
- Both match the oracle's accuracy but spend more, so most of the remaining gap is cost.
- Epsilon-greedy, which ignores the question, only performs about as well as the best fixed arm.
- The accuracy and cost of the best fixed arm and epsilon-greedy vary between runs because two arms, short + large and steps + large, earn almost the same average reward.

![Cumulative regret during training for all five agents](results/cumulative_regret.png)

### Accuracy versus cost

LinUCB and Thompson sampling stay close to the oracle's trade-off between accuracy and cost. Agents that ignore the question fall well below it, except at the most expensive end.

![Accuracy against cost for each agent as the cost weight changes](results/accuracy_vs_cost.png)

### Which arms are chosen

The contextual agents learn to match arms to categories without ever seeing the category. Their weakest category is text manipulation, where they often choose short + large although short + small earns slightly more.

![Share of test questions given to each arm, by agent and category](results/arm_choices.png)

Results for every cost weight are in `summary.csv`, `comparison.csv` and `arm_choices.csv` in the [results](results) folder.

## Getting started

Requires Python 3.11 or later.

```bash
git clone https://github.com/Kushal-Chandani/learn-to-route.git
cd learn-to-route
pip install -r requirements.txt
```

Run all experiments, which prints the results and saves the plots and tables to `results/`:

```bash
python run.py
```

Run the tests:

```bash
python -m pytest
```

### Configuration

Settings are in `config.toml`:

| Setting | Default | Meaning |
|---|---|---|
| `seed` | 0 | Makes the random numbers repeatable |
| `n_questions` | 2000 | Number of simulated questions |
| `cost_weight` | 0.3 | How strongly cost reduces the reward (used for the main plots) |
| `cost_weights_to_test` | [0.0, 0.1, 0.3, 1.0] | Cost weights compared in the experiments |
| `n_runs` | 20 | Number of repeated runs, each with a new shuffle |
| `train_share` | 0.7 | Share of questions used for training |
| `epsilon` | 0.1 | How often epsilon-greedy tries a random arm |
| `ridge` | 1.0 | Pulls the linear agents' early estimates towards zero |
| `linucb_alpha` | 1.0 | Size of LinUCB's uncertainty bonus |
| `thompson_spread` | 0.5 | How widely Thompson sampling's random guesses vary |

The agent settings are initial choices and have not been tuned.

The confidence interval multiplier in `statistics_tools.py` is set for 20 runs, so update it if you change `n_runs`.

## Project structure

```
learn-to-route/
├── run.py                Runs all experiments
├── config.toml           Experiment settings
├── arms.py               The four prompt and model combinations
├── questions.py          Generates simulated questions
├── features.py           Turns question text into context features
├── simulator.py          Hidden success probabilities and costs
├── environment.py        Computes and returns rewards
├── agents.py             All five agents
├── oracle.py             Upper bound
├── runner.py             Training and testing loops
├── experiment.py         Repeated runs and data splits
├── statistics_tools.py   Means and confidence intervals
├── tables.py             Summary tables and comparisons
├── plots.py              Charts
├── results/              Saved charts and tables
└── tests/                Automated tests
```

## Limitations

- **The data is simulated.** Success probabilities and costs were invented so that routing can help. These results test the algorithms, not the value of routing with real LLMs.
- **Difficulty is simplified.** An arm's chance of success depends only on the category, so all questions in a category are equally hard.
- **The runs share one set of questions.** Confidence intervals reflect different shuffles and agent randomness, not a new set of questions.
- **Agent settings are untuned.** Different exploration settings could change the results, including which contextual agent does better.

## Roadmap

- [x] Simulated environment, random agent and oracle
- [x] Best fixed arm and epsilon-greedy
- [x] LinUCB and linear Thompson sampling
- [x] Full experiments across cost weights of 0, 0.1, 0.3 and 1.0
- [ ] Real LLM experiments on about 200 questions, with cached responses and support for OpenAI-compatible endpoints

## License

Released under the [MIT License](LICENSE).
