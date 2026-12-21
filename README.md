# CMPS458 Assignment 4: A2C, PPO, and SAC

Educational PyTorch implementations of **A2C**, **PPO-Clip**, and **SAC** (discrete-action form) following the course slides directly (`08_Policy_Gradient_AC.pdf` and `09_Adv_Model_Free.pdf`), trained on `CartPole-v1`, `Acrobot-v1`, and `MountainCar-v0`.

## Setup

Use Python 3.10 or newer. From this directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate with `.\.venv\Scripts\Activate.ps1`. On macOS/Linux, use `source .venv/bin/activate`. CPU is used unless CUDA is available.

For W&B tracking, log in with `wandb login`. If W&B is not configured, runs continue locally without tracking. Pass `--no-wandb` to disable W&B explicitly.

## Algorithms (Slide-Aligned)

Only slide-specified hyperparameters and minimal defaults are used (no GAE, entropy bonuses on A2C/PPO, gradient clipping, KL early stopping, advantage normalization, SAC target networks, or automatic SAC temperature tuning):

| Algorithm | Networks | Advantage / Target | Key Fixed Defaults |
| --- | --- | --- | --- |
| `a2c` | Separate actor & critic (`V(s)`) | 1-step TD advantage `r + γV(s') − V(s)` (slides 50–54) | `n_steps = 16` |
| `ppo` | Separate actor & critic (`V(s)`) | Discounted rewards-to-go `R̂ₜ` and `R̂ₜ − V(sₜ)` (slides 57–61) | `n_steps = 1024`, `clip_ratio = 0.2`, `ppo_epochs = 10`, `minibatch_size = 64` |
| `sac` | 3 networks: actor + 2 critics (`Q₁`, `Q₂`) | Soft TD target with replay buffer (slides 37–44, discrete form per slide 42) | `sac_alpha = 0.2`, `buffer_size = 10000`, `batch_size = 64` |

Shared network default: `hidden_sizes = (128, 128)`. All configurable defaults live in `config/defaults.py`.

## Hyperparameter Sweep (9 Runs per Env / Algorithm)

The sweep script runs the Assignment 4 grid:

| Parameter | Values |
| --- | --- |
| Discount factor (`gamma`) | `0.5`, `0.7`, `0.9` |
| Learning rate (`learning_rate`) | `1e-3`, `1e-4`, `1e-5` |

Run a 9-run sweep by passing `--env`, `--algorithm`, and `--episodes`:

```powershell
python -m scripts.sweep --env CartPole-v1 --algorithm ppo --episodes 500
python -m scripts.sweep --env Acrobot-v1 --algorithm sac --episodes 500
python -m scripts.sweep --env MountainCar-v0 --algorithm a2c --episodes 500
```

You can also invoke it through `main.py`, preview the grid with `--dry-run`, set `--seed`, or disable W&B with `--no-wandb`:

```powershell
python main.py sweep --env CartPole-v1 --algorithm ppo --episodes 500 --dry-run
python main.py sweep --env CartPole-v1 --algorithm ppo --episodes 500 --no-wandb
```

For **each** of the 9 grid points, the sweep:
1. Trains the agent for `--episodes` episodes.
2. Evaluates the trained agent for **100 greedy episodes**, tracking reward and test episode duration (`eval_summary/episode_length_steps_{mean,std,min,max}`).
3. Records 1 greedy episode using Gymnasium's `RecordVideo` wrapper under `videos/` (and uploads it to that W&B run as `video/agent`).

With W&B enabled, the 9 runs are logged as a W&B grid Sweep (`a4-sweep-<env>-<algorithm>`). Sweep summaries are saved to `results/a4/<env>_<algorithm>_sweep_summary.json`.

## W&B Metric & Axis Naming

Only the following charts are logged to W&B (using `wandb.define_metric` so episodes and environment steps are never mixed up):

- `episode_length` vs `episode`
- `loss` vs `step` (environment steps)
- `training_time_seconds` vs `step` (environment steps)

Note: `epsilon` is not logged because A2C, PPO, and SAC are policy-gradient / entropy-based algorithms and do not use ε-greedy exploration (DQN/DDQN were removed). Evaluation and training summaries are recorded in `run.summary` (no extra charts) and saved locally under `results/`.

## Single-Run Commands

```powershell
python main.py train --algorithm ppo --env CartPole-v1 --gamma 0.9 --learning-rate 0.001 --episodes 500
python main.py evaluate --checkpoint checkpoints/CartPole-v1_ppo_RUN.pt --episodes 100
python main.py record --checkpoint checkpoints/CartPole-v1_ppo_RUN.pt --episodes 1
```

Available CLI flags on `main.py` (`train`, `evaluate`, `record`):
- `--algorithm` (`a2c`, `ppo`, `sac`)
- `--env` (`CartPole-v1`, `Acrobot-v1`, `MountainCar-v0`)
- `--gamma`
- `--learning-rate`
- `--episodes` (for `train` default `500`, `evaluate` default `100`, `record` default `1`)
- `--seed`
- `--checkpoint` (required for `evaluate` and `record`)
- `--no-wandb`

## Output Naming & Locations

Training checkpoints and logs encode the run configuration:

```text
CartPole-v1_ppo_g0.9_lr0.001_net128x128_ep500_s42_20261221-220000.pt
```

- `checkpoints/` — saved `.pt` model checkpoints
- `results/` — `<run>_train.csv`, `<run>_eval.csv`, `<run>_eval_summary.json`
- `results/a4/` — `<env>_<algorithm>_sweep_summary.json`
- `videos/` — recorded `.mp4` episodes from `RecordVideo`

## Layout

```text
main.py               # CLI entry point (train, evaluate, record, sweep)
agents/               # a2c.py, ppo.py, sac.py, factory.py, q_network.py,
                      # replay_buffer.py, rollout_buffer.py
config/               # defaults.py (RLConfig & sweep grid), naming.py
training/             # train.py, evaluate.py, record.py, env_utils.py, tracking.py
scripts/              # sweep.py (9-run gamma x learning_rate sweep)
```
