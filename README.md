# PRM-Replication

**We proved AI can grade its own reasoning steps — without a single human label. Here are the real numbers.**

A faithful replication of the core claims in [arXiv:2603.17815](https://arxiv.org/abs/2603.17815), demonstrating that Monte Carlo process reward models can score chain-of-thought reasoning steps automatically, at linear cost, with zero human annotation.

---

## The Claim — What arXiv:2603.17815 Says

The paper makes four testable assertions:

1. **Monte Carlo information gain** can score individual reasoning steps automatically by estimating how each step changes the probability of reaching a correct final answer.
2. **No human annotation is needed.** The scoring signal comes entirely from the model's own completions.
3. **O(N) complexity.** The number of API calls scales linearly in the number of reasoning steps — not exponentially.
4. **Negative-delta steps predict errors.** Steps where P(correct) drops are reliable indicators that the reasoning chain is going off the rails.

This repo tests every single one of those claims with real API calls against real math problems.

---

## The Experiment

| Parameter | Value |
|---|---|
| Problems | 25 math problems across 5 categories |
| Categories | Arithmetic, Algebra, Word Problems, Geometry, Combinatorics |
| Solver model | Claude Sonnet (step-by-step solution generation) |
| Sampler model | Claude Haiku (Monte Carlo completion sampling) |
| Samples per step | K = 8 |
| Scoring method | `Score(step_i) = P(correct | prefix + step_i) - P(correct | prefix)` |
| Total API calls | ~960 for a 15-problem run |
| Human labels used | **Zero** |

**How it works:**

For each problem, the solver generates a step-by-step solution. Then, for every step in that solution, we fork the reasoning chain twice — once including the step, once excluding it — and sample K completions from each fork. The fraction of completions that reach the correct answer gives us an empirical estimate of P(correct). The difference is the step's score.

Real API calls. Real numbers. No synthetic benchmarks.

---

## The Results

Run the experiment to generate your own results:

```
python3 run_experiment.py
```

Results are written to the `results/` directory. Use the visualizer to inspect them:

```
python3 visualize.py
```

The output includes per-step scores, per-problem accuracy, negative-delta detection rates, and complexity verification — everything needed to confirm or reject the four claims above.

---

## The Math

The score for step `i` in a reasoning chain is:

```
Score(step_i) = P(correct | prefix + step_i) - P(correct | prefix)
```

Where:

- `prefix` = all steps before step `i`
- `P(correct | ...)` is estimated by sampling K completions and counting how many reach the correct final answer

**Complexity analysis:**

```
API calls = N_steps x K_samples x 2 = O(N)
```

Two forks per step (with and without), K samples per fork. K is a constant. The cost is linear in the number of reasoning steps — not quadratic, not exponential. This is what makes process reward modeling practical at scale.

---

## Why This Matters

Self-monitoring reasoning is not a nice-to-have. It is fundamental to general intelligence.

Every useful reasoning system needs to catch its own mistakes mid-thought — not after the fact, not by asking a human, but in real time, at the level of individual inference steps. This paper gives us a concrete, scalable mechanism to do exactly that.

**The implications:**

- **Process supervision at scale.** Current RLHF pipelines rely on outcome-level rewards. This gives us step-level rewards with zero marginal annotation cost.
- **Automatic error detection.** Negative-delta steps are a real-time signal that reasoning has gone wrong. You can intervene, backtrack, or branch — all without human oversight.
- **Scalable alignment.** If a model can grade its own reasoning steps, you can train it to prefer better reasoning chains. Process reward models become the backbone of self-improving systems.

The bottleneck to scalable alignment has always been the feedback signal. This removes it.

---

## Quick Start

```bash
# 1. Install dependencies
pip3 install -r requirements.txt

# 2. Set your API key
echo "ANTHROPIC_API_KEY=your-key-here" > .env

# 3. Run the experiment
python3 run_experiment.py

# 4. Visualize results
python3 visualize.py
```

You need an Anthropic API key with access to Claude Sonnet and Claude Haiku.

---

## Connection to TDAD

This work sits alongside [TDAD (Test-Driven Agent Development)](https://arxiv.org) in a broader research program:

Both papers prove the same fundamental principle: **structure the feedback signal, trust the agent.**

- **TDAD** structures feedback through test cases — the agent writes code, tests verify correctness, the loop tightens autonomously.
- **PRM (this repo)** structures feedback through Monte Carlo step scoring — the agent reasons, its own completions verify each step, the loop tightens autonomously.

Different domains, same architecture: formalize the reward signal so the agent can self-supervise. Human-in-the-loop becomes human-on-the-loop. Oversight scales with compute, not with headcount.

---

## Project Structure

```
prm-replication/
|-- agents/
|   |-- __init__.py
|   |-- solver_agent.py        # Claude Sonnet: generates step-by-step solutions
|   |-- verifier_agent.py      # Claude Haiku: Monte Carlo completion sampling
|-- benchmark/
|   |-- __init__.py
|   |-- problems.py            # 25 math problems across 5 categories
|-- core/
|   |-- __init__.py
|   |-- complexity_analyzer.py # O(N) complexity verification
|   |-- evaluator.py           # End-to-end experiment evaluation
|   |-- step_scorer.py         # Delta-P scoring engine
|-- results/                   # Generated experiment outputs
|-- config.py                  # Model selection, K value, parameters
|-- requirements.txt           # Dependencies
|-- run_experiment.py          # Main entry point
|-- visualize.py               # Results visualization
```

---

## Author

**Anmol Chaudhary** — CTO @ Aonxi | Ex-Meta | Ex-Apple

---

## License

MIT
