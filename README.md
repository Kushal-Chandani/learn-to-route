# learn-to-route

Reinforcement learning for choosing prompts and models that get answers right without overspending.

Large language models usually answer more questions correctly than small ones, but they cost more. The same is true of step-by-step prompts compared with short ones. This project trains a **contextual bandit** to look at each question and choose the prompt and model that offer the best balance of accuracy and cost. It is tested in a simulator and on 800 real LLM responses.

New to reinforcement learning? The [appendix](appendix.md) explains every key term in plain language.

## Research question

**Does choosing a prompt and model for each question beat always using the single best combination?**

## Key findings

- **In the simulator, yes, when cost matters.** Contextual agents cut the best fixed arm's regret by more than 80% at the default cost weight. When cost is ignored, they do slightly worse.
- **On real LLMs, no.** Neither contextual agent beat the best fixed arm at any cost weight tested. The small model with a step-by-step prompt answered 99% of questions correctly at less than a tenth of the large model's step-by-step cost, so there was almost nothing to gain from routing.
- **Routing helps only when different questions need different arms.** The simulator was designed that way. The real questions turned out not to be.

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

| Agent | Uses context | Description |
|---|---|---|
| Random | No | Picks any arm with equal probability |
| Best fixed arm | No | Always uses the arm with the highest average training reward |
| Epsilon-greedy | No | Usually uses the best arm so far, and sometimes explores |
| LinUCB | Yes | Adds an uncertainty bonus to a linear reward estimate |
| Linear Thompson sampling | Yes | Samples from a distribution over linear reward models |

An **oracle** provides an upper bound and is not a competing agent. In the simulator it picks the arm with the highest expected reward, and on real data the arm with the highest cached reward.

The best fixed arm is a deliberately strong baseline: it is chosen using the training rewards of every arm, while learning agents see only the arms they try.

### Data

Both datasets cover four categories: arithmetic, word problems, factual multiple choice and text manipulation.

| | Simulated | Real |
|---|---|---|
| Questions | 2,000 generated | 200 with automatically checkable answers |
| Correctness | Drawn from hidden success probabilities | Checked against the right answer |
| Cost | Invented | Token usage × list price |
| Small model | - | `gpt-6-luna` |
| Large model | - | `gpt-6.1-terra` |

In the simulator, a different arm is best in each category at the default cost weight. For real data, every arm answered every question once, with the models' hidden reasoning switched off so that the prompt controls how much working is done. The 800 responses cost $0.08 in total and are cached in `data/llm_cache.jsonl`.

### Evaluation

- Each run shuffles the questions, then uses 70% for training and 30% for testing.
- Learning and exploration are switched off during testing.
- Results are means over 20 runs with 95% confidence intervals.
- Every experiment is repeated at cost weights of 0, 0.1, 0.3 and 1.0, using the same questions and outcomes.
- Agents are compared with the best fixed arm run by run. A difference is reported only when its 95% confidence interval excludes zero.
- **Regret** is the reward lost by not choosing the best arm for a question. It uses expected reward in the simulator and cached reward on real data.

## Results: real LLMs

### Accuracy and cost of each arm

All 200 questions:

| Category | Short + small | Steps + small | Short + large | Steps + large |
|---|---|---|---|---|
| Arithmetic | 80% | 100% | 94% | 100% |
| Word problems | 88% | 100% | 100% | 100% |
| Factual | 98% | 100% | 100% | 100% |
| Text manipulation | 78% | 96% | 92% | 100% |
| **Average cost per call** | $0.000011 | $0.000023 | $0.000101 | $0.000249 |

For these questions, asking the small model to work step by step was better value than paying for the large model.

### Regret by cost weight

Average regret per test question (lower is better). Verdicts compare each agent with the best fixed arm.

| `cost_weight` | Best fixed arm | LinUCB | Thompson sampling |
|---|---|---|---|
| 0 | 0.002 ± 0.003 | 0.012 ± 0.011 (no clear difference) | 0.019 ± 0.010 (worse) |
| 0.1 | 0.011 ± 0.005 | 0.023 ± 0.008 (worse) | 0.030 ± 0.010 (worse) |
| 0.3 | 0.014 ± 0.005 | 0.016 ± 0.005 (no clear difference) | 0.034 ± 0.013 (worse) |
| 1.0 | 0.024 ± 0.005 | 0.034 ± 0.009 (worse) | 0.041 ± 0.011 (worse) |

With one arm close to ideal everywhere and only 140 training questions, the contextual agents paid the cost of exploring without a benefit to recover it.

![Average test reward of each agent on real data at four cost weights](results/real/average_reward.png)

![Cumulative regret during training on real data](results/real/cumulative_regret.png)

More plots and tables are in [results/real](results/real).

## Results: simulator

### Regret by cost weight

Average regret per test question (lower is better):

| `cost_weight` | Best fixed arm | LinUCB | Thompson sampling | Contextual agents vs best fixed arm |
|---|---|---|---|---|
| 0 | 0.000 ± 0.000 | 0.004 ± 0.002 | 0.003 ± 0.001 | Slightly worse |
| 0.1 | 0.028 ± 0.000 | 0.011 ± 0.003 | 0.010 ± 0.003 | Better |
| 0.3 | 0.138 ± 0.002 | 0.023 ± 0.008 | 0.018 ± 0.006 | Better |
| 1.0 | 0.119 ± 0.002 | 0.033 ± 0.006 | 0.036 ± 0.006 | Better |

When cost is ignored, steps + large is the best arm in every category, so there is nothing to gain from routing.

![Average test reward of each agent in the simulator at four cost weights](results/average_reward.png)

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

- LinUCB and Thompson sampling match the oracle's accuracy but spend more, so most of the remaining gap is cost.
- Epsilon-greedy, which ignores the question, only performs about as well as the best fixed arm.
- The accuracy and cost of the best fixed arm and epsilon-greedy vary between runs because short + large and steps + large earn almost the same average reward.

![Cumulative regret during training in the simulator](results/cumulative_regret.png)

### Accuracy versus cost

LinUCB and Thompson sampling stay close to the oracle's trade-off between accuracy and cost. Agents that ignore the question fall well below it, except at the most expensive end.

![Accuracy against cost for each agent in the simulator](results/accuracy_vs_cost.png)

### Which arms are chosen

The contextual agents learn to match arms to categories without ever seeing the category. Their weakest category is text manipulation, where they often choose short + large although short + small earns slightly more.

![Share of simulated test questions given to each arm, by agent and category](results/arm_choices.png)

## Limitations

- **The real questions were easy for these models.** Most arms scored above 90%, which leaves little room for routing. Harder or more varied questions could give a different result.
- **The real dataset is small.** There are 140 training questions, and each arm answered each question only once, so small differences may be due to chance.
- **The simulated data is invented.** Its probabilities and costs were chosen so that routing can help. It tests the algorithms, not the value of routing in practice.
- **The runs share one set of questions.** Confidence intervals reflect different shuffles and agent randomness, not a new set of questions.
- **The context is simple.** Five hand-made features and linear models may miss what makes a question hard.
- **Agent settings are untuned.** Different exploration settings could change the results.
- **The real oracle is optimistic.** It chooses after seeing each cached answer, which no agent could do.

## Getting started

Requires Python 3.11 or later.

```bash
git clone https://github.com/Kushal-Chandani/learn-to-route.git
cd learn-to-route
pip install -r requirements.txt
```

Run all experiments. This uses the cached LLM responses, so it needs no API key and makes no LLM calls:

```bash
python run.py
```

Run the tests:

```bash
python -m pytest
```

### Collecting new LLM responses

This is only needed if you change the questions, prompts or models.

1. Copy `.env.example` to `.env` and add your API key. Git ignores `.env`.
2. Set the models and prices in the `[llm]` section of `config.toml`. Any OpenAI-compatible endpoint can be configured, and the file includes notes for local models through Ollama. Only the OpenAI endpoint has been tested.
3. Run the collector. It shows the number of calls and the estimated cost, and asks for confirmation before making any calls.

```bash
python collect.py --estimate   # show the estimate only
python collect.py              # collect missing responses
```

Responses are saved as they arrive, so an interrupted run continues where it stopped.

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
| `[llm]` | - | Endpoint, models, prices and limits for real responses |

The confidence interval multiplier in `statistics_tools.py` is set for 20 runs, so update it if you change `n_runs`.

## Project structure

```
learn-to-route/
├── run.py                Runs all experiments
├── collect.py            Collects real LLM responses
├── config.toml           Settings
├── arms.py               The four prompt and model combinations
├── features.py           Turns question text into context features
├── agents.py             All five agents
├── oracle.py             Upper bound
├── environment.py        Computes and returns rewards
├── questions.py          Generates simulated questions
├── simulator.py          Hidden success probabilities and costs
├── real_questions.py     The 200 real questions and their answers
├── llm.py                LLM requests, costs and cache
├── checking.py           Checks LLM answers
├── real_environment.py   Builds the environment from cached responses
├── runner.py             Training and testing loops
├── experiment.py         Repeated runs and data splits
├── statistics_tools.py   Means and confidence intervals
├── tables.py             Summary tables and comparisons
├── plots.py              Charts
├── appendix.md           Glossary of terms
├── data/                 Real questions and cached responses
├── results/              Saved charts and tables
└── tests/                Automated tests
```

## License

Released under the [MIT License](LICENSE).
