# RL Assignment: DQN and DDQN

Minimal PyTorch implementations of DQN and Double DQN for CartPole-v1, Acrobot-v1, and MountainCar-v0. Training, evaluation, video recording, and optional Weights & Biases tracking are included. MountainCar's sparse reward may prevent vanilla DQN/DDQN from learning; no reward shaping is applied.

## Setup

Use Python 3.10 or newer. From this directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate with `.\.venv\Scripts\Activate.ps1`. On macOS/Linux, use `source .venv/bin/activate`. CPU is used unless CUDA is available.

For W&B tracking, log in with `wandb login`. If W&B is not configured, runs continue without tracking and print this instruction. Pass `--no-wandb` to disable it explicitly.

## Commands

```powershell
python main.py train --algorithm dqn --env CartPole-v1 --episodes 500
python main.py train --algorithm ddqn --env Acrobot-v1 --gamma 0.99 --epsilon-decay 0.995 --learning-rate 0.001 --buffer-size 10000 --batch-size 64 --no-wandb
python main.py evaluate --checkpoint checkpoints/CartPole-v1_dqn_RUN.pt
python main.py record --checkpoint checkpoints/CartPole-v1_dqn_RUN.pt --episodes 1
python -m scripts.run_experiments --env CartPole-v1 --algorithm dqn --experiment-name cartpole-dqn
python -m scripts.plot_results
```

Evaluation defaults to 100 seeded episodes. Training checkpoints and per-episode logs go to `checkpoints/` and `results/`; evaluation CSVs, summaries, and duration plots go to `results/`; videos go to `videos/`. The one-factor experiment runner is intentionally not launched during setup.

## Layout

`agents/` contains the networks, replay buffer, DQN, and DDQN. `training/` contains environment utilities, training, evaluation, and W&B tracking. `config/defaults.py` holds the shared defaults. `scripts/` contains environment, smoke, Quickstart, experiment, plotting, and video utilities. `REPORT.md` and `submission.txt` are templates.