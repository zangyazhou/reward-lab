# reward-lab

**LLM-driven reward function design for reinforcement learning — with automatic reward-hacking detection and iterative refinement.**

`reward-lab` closes the loop on one of the hardest parts of reinforcement learning: designing a reward function. Instead of an expert hand-tuning rewards through trial and error, an LLM proposes reward code, the system trains a policy against it, *evaluates it against the environment's ground-truth reward*, diagnoses whether the agent is "gaming" the reward, and feeds that diagnosis back — or **hard-intercepts and forces a rewrite** — until the reward works.

```
   task spec ──► LLM generates reward ──► sandbox check ──► RL training
        ▲                                                   │
        │              collect diagnostics                  │
        └──── feedback ── reward-hacking detect ────────────┘
                  (soft feedback → hard intercept + regenerate)
```

The key design decision: **training uses the LLM-designed reward, evaluation uses the environment's native reward as ground truth.** Decoupling the two is what makes it possible to objectively tell a *good* reward from a *gamed* one.

---

## Why reward design is hard

The reward function decides what an agent optimizes, and agents are brilliant at exploiting it. On `MountainCar` — where the underpowered car must first swing *left* to build momentum before climbing the right slope — the "obvious" rewards all fail:

| Reward design | Result |
|---|---|
| `-|position - goal|` (reward "closer to goal") | **0%** — the car jitters in the valley, gaming tiny position deltas |
| `sin(3·position)` height potential | **0%** — a spurious local optimum traps it at the left wall |
| `10·|velocity| + 100·reached_goal` (momentum, direction-agnostic) | **100%** — learns to swing and climb |

Same task, same budget, **0% vs 100% depending on one line of reward code**. `reward-lab` automates finding the *right* line.

## Features

- **LLM reward generation** — OpenAI-compatible backend (DeepSeek by default), with a dependency-free mock for offline use.
- **Sandbox validation** — blocks dangerous calls and checks Python syntax before any code runs.
- **Train / eval decoupling** — trains on the LLM reward, evaluates on the native reward as ground truth.
- **Reward-hacking detection with a hard constraint** — three signatures (frozen / oscillating / stalled), automatic intercept + regenerate with quantified diagnosis, not just a soft hint.
- **Self-contained visualization** — every run emits a zero-dependency `report.html` (success-rate evolution + per-round diagnostics).
- **Three-tier benchmark** — human baseline vs. single-shot LLM vs. evolved LLM, under a fixed budget, with auto-generated conclusions.
- **Keep-best mechanism** — retains the historically best reward so later over-optimization can't regress it.

## Architecture

```
reward-lab/
├── orchestrator/            # Go control plane (stdlib only, no external deps)
│   ├── main.go              # CLI entry
│   └── internal/
│       ├── llm/             # Generator interface + DeepSeek client + MockLLM
│       ├── sandbox/         # reward code sandbox
│       └── pipeline/        # generate → validate → train → feedback → iterate
├── trainer/                 # Python RL worker (stable-baselines3 + gymnasium)
│   ├── train.py             # reward file → train → stats.json
│   ├── envs.py              # environment registry (cartpole / mountaincar)
│   └── rewards/             # hand-written baseline rewards
└── web/                     # reserved for an interactive frontend
```

The Go orchestrator shells out to the Python trainer; the trainer emits a `stats.json` (success rate, native return, diagnostics) that the orchestrator feeds back to the LLM.

## Quick start

### Prerequisites

- **Go 1.21+**
- **Python 3.10+** with `gymnasium` and `stable-baselines3`

### 1. Clone & install Python dependencies

```bash
git clone https://github.com/zangyazhou/reward-lab.git
cd reward-lab
python -m pip install gymnasium "stable-baselines3>=2.3"
```

### 2. Run an offline loop (no API key)

```bash
cd orchestrator
go build -o rewardlab .
./rewardlab -task mountaincar -llm mock -rounds 3 -steps 100000 -out ../results/demo
```

Each round leaves `reward.py` (the reward it generated) and `stats.json` (the training/eval result) under `results/demo/round-NN/`, and writes a self-contained `report.html`. Open it in any browser — no server needed.

### 3. Run with a real LLM

Set the API key as an environment variable (never in a file):

```bash
export DEEPSEEK_API_KEY="sk-..."
./rewardlab -task mountaincar -llm deepseek -steps 100000 -rounds 3 -seed 0 -out ../results/demo
```

Optional overrides:

```bash
export DEEPSEEK_BASE_URL="https://api.deepseek.com"   # or your OpenAI-compatible gateway
export DEEPSEEK_MODEL="deepseek-chat"
```

## Usage

Three modes share one binary.

**Single closed loop** — generate → validate → train → feedback → iterate:

```bash
./rewardlab -task mountaincar -llm deepseek -steps 100000 -rounds 3 -seed 0 -out ../results/run
```

**Three-tier benchmark** — human / single-shot LLM / evolved LLM under a fixed budget:

```bash
./rewardlab -benchmark -task mountaincar -llm deepseek -steps 100000 -rounds 4 -seed 0 -out ../results
```

**Report-only** — render an existing results directory without training:

```bash
./rewardlab -report ../results/run
```

### CLI reference

| Flag | Meaning | Default |
|---|---|---|
| `-task` | `cartpole` / `mountaincar` | `cartpole` |
| `-llm` | `mock` / `deepseek` | `mock` |
| `-rounds` | iteration rounds | `3` |
| `-steps` | training timesteps per round | `100000` |
| `-eval-episodes` | evaluation episodes | `20` |
| `-algo` | `ppo` / `dqn` (empty = auto: mountaincar→dqn) | auto |
| `-seed` | training seed (fixed for fair comparison) | `0` |
| `-hacking-retries` | max regenerations after a hacking hit per round (`0` disables) | `2` |
| `-benchmark` | run the three-tier benchmark | off |
| `-report <dir>` | render report.html for an existing directory | off |

## Anti reward-hacking loop

This is the core of the system. After each training run, the trainer reports diagnostics (max progress, mean absolute motion, velocity-flip rate) that are independent of the reward being tested. The orchestrator classifies the agent's behavior:

| Signature | Signal | Meaning |
|---|---|---|
| **Frozen** | `mean_abs_motion < 0.02` | the agent sits still and collects reward |
| **Oscillating** | `oscillation_rate > 0.05` | the agent jitters in place, gaming tiny deltas |
| **Stalled** | `max_progress < goal - 0.2` | it moves, but the "reach goal" signal is too weak to learn from |

When a signature fires **and** the success rate is below the threshold, the system does not merely *hint* at the problem — it **intercepts the reward and forces a rewrite**, injecting a quantified diagnosis (e.g. *"goal bonus ≥ 100, drop the clamp, use `abs(velocity)`"*) as a hard constraint. Measured on `MountainCar` (DQN, 100k steps, seed 0):

| Configuration | Round-by-round success rate |
|---|---|
| Guard **off** | 0 → 90 → 90 → 100 |
| Guard **on** (hard intercept) | **100 → 95 → 100** |

## Benchmark

`-benchmark` runs three reward-generation strategies under an identical budget (`steps`, `algo`, `eval_episodes`, `seed`) and emits `benchmark.html` + a JSON file with an auto-written conclusion.

**MountainCar** (DQN, 100k steps, seed 0):

| Tier | Candidate | Success |
|---|---|---|
| Human | momentum + height potential | 0% |
| Human | sparse goal | 55% |
| Human | pure momentum | **100%** |
| Single-shot LLM | first attempt, no feedback | 0% |
| Evolved LLM | multi-round + diagnosis + keep-best | **100%** |

The evolved LLM matches the best human reward without any domain knowledge — and on the easy `CartPole` all three tiers reach 100%, which is exactly why the hard environment is the real test.

## Configuration

| Env var | Meaning | Default |
|---|---|---|
| `DEEPSEEK_API_KEY` | API key (required for the `deepseek` backend) | — |
| `DEEPSEEK_BASE_URL` | OpenAI-compatible endpoint | `https://api.deepseek.com` |
| `DEEPSEEK_MODEL` | model name | `deepseek-chat` |

The key is read from the environment only — it is never written to disk.

## Testing

```bash
cd orchestrator
go test ./...
```

## Related work

- Ma et al., *Eureka: Human-Level Reward Design via Coding Large Language Models* (2023)
- Yu et al., *Language to Rewards for Robotic Skill Synthesis (L2R)* (2023)
- Xie et al., *Text2Reward: Reward Shaping with Language Models for RL* (2024)

## License

[MIT](LICENSE)
