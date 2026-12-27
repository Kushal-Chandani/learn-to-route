# Appendix: glossary of terms

Plain-language definitions of the terms used in [learn-to-route](README.md). New to the topic? Start with **arm**, **context**, **reward**, **regret**, **exploration** and **exploitation**.

- [The problem](#the-problem)
- [Scoring](#scoring)
- [Learning](#learning)
- [Agents](#agents)
- [Evaluation](#evaluation)
- [Language models](#language-models)

## The problem

| Term | Meaning |
|---|---|
| **Reinforcement learning (RL)** | Learning by trying actions and receiving rewards, instead of being shown the right answers |
| **Bandit** | A simple RL problem: choose one of several options, see its reward, repeat. Named after slot machines ("one-armed bandits") |
| **Contextual bandit** | A bandit where some information is available before each choice. In this project, that is the question |
| **Routing** | Choosing which model and prompt should handle each question |
| **Agent** | The program that makes the choices |
| **Environment** | Everything the agent interacts with. It provides questions and rewards |
| **Arm (action)** | One option the agent can choose. This project has four: 2 prompts × 2 models |
| **Context (features)** | The five numbers that describe a question: bias term, length, digit count, maths symbols and question words |
| **Bias term** | A feature that is always 1, which gives each arm a baseline score |
| **Policy** | The agent's rule for choosing an arm |

## Scoring

| Term | Meaning |
|---|---|
| **Reward** | The score for one choice: `correct - cost_weight × normalised_cost` |
| **Normalised cost** | Cost scaled to 0-1, where 1 is the most expensive |
| **`cost_weight`** | How strongly cost reduces the reward. At 0, only correctness matters |
| **Expected reward** | The average reward if the same choice could be repeated many times |
| **Regret** | The reward lost by not choosing the best arm. Lower is better |
| **Cumulative regret** | Regret added up over all questions so far. A flattening curve shows that the agent is learning |

## Learning

| Term | Meaning |
|---|---|
| **Exploration** | Trying an uncertain arm to learn more about it |
| **Exploitation** | Using the arm that looks best so far |
| **Partial feedback** | Seeing the reward of the chosen arm only |
| **Update** | Changing the agent's estimates after a reward |
| **Linear model** | A prediction made by multiplying each feature by a weight and adding the results |
| **Weights (θ)** | The numbers a linear model learns |
| **Ridge regression** | Fitting a linear model while pulling its weights towards zero, which keeps early estimates sensible |
| **`A` and `b`** | What each arm of a linear agent remembers. `A` records the contexts it has seen, and `b` adds up those contexts multiplied by their rewards. Together they give the weights: `θ = A⁻¹b` |

## Agents

| Term | Meaning |
|---|---|
| **Random** | Picks any arm with equal probability. The minimum to beat |
| **Best fixed arm** | Always uses the arm that did best in training. The main comparison in this project |
| **Epsilon-greedy** | Uses the best arm so far, but picks at random a small share of the time (epsilon, 10% by default) |
| **LinUCB** | Picks the arm with the highest estimated reward plus a bonus for uncertainty. UCB stands for upper confidence bound |
| **Alpha (α)** | The size of LinUCB's bonus. Larger values mean more exploration |
| **Thompson sampling** | Draws a random but plausible set of weights for each arm, then picks the arm that looks best |
| **Oracle** | A reference that already knows which arm is best. It shows the highest possible score and is not a competing agent |

## Evaluation

| Term | Meaning |
|---|---|
| **Simulator** | An artificial environment with invented success probabilities and costs |
| **Training / test split** | Learning on 70% of the questions, then measuring results on the other 30% |
| **Frozen** | Not learning or exploring, as during testing |
| **Seed** | A number that makes random results repeatable |
| **Run** | One full cycle of training and testing with a new shuffle. Each experiment has 20 |
| **95% confidence interval (±)** | A range that shows how uncertain an average is. Here it reflects different shuffles and agent randomness, not new questions |
| **Paired comparison** | Comparing two agents on the same questions in each run, which makes the difference fairer |
| **Baseline** | A simple method that a smarter one should beat |
| **Tuning** | Adjusting settings to improve results. It should never use test data. The agents in this project are untuned |

## Language models

| Term | Meaning |
|---|---|
| **Large language model (LLM)** | An AI model that generates text, such as an answer to a question |
| **Prompt** | The instructions sent to a model along with the question |
| **Step-by-step prompt** | A prompt that asks the model to show its working. It is often more accurate, but uses more tokens |
| **Token** | A piece of text, often part of a word. LLM providers usually charge per token |
| **Hidden reasoning** | Thinking that some models do, and charge for, before answering. It is switched off in this project so that only the prompt controls the working |
| **Cache** | Saved responses, which allow experiments to be repeated without new LLM calls |
| **API key** | A secret that gives access to a paid service. It is stored in `.env`, which Git ignores |
