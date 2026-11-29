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
python main.py train --algorithm ddqn --env Acrobot-v1 --gamma 0.99 --epsilon-decay 0.995 --learning-rate 0.001 --buffer-size 10000 --batch-size 64 --target-update-type hard --target-update-frequency 100 --hidden-sizes 128,128 --no-wandb
python main.py train --algorithm dqn --env CartPole-v1 --epsilon-mode constant --constant-epsilon 0.99 --episodes 500 --no-wandb
python main.py evaluate --checkpoint checkpoints/CartPole-v1_dqn_RUN.pt
python main.py record --checkpoint checkpoints/CartPole-v1_dqn_RUN.pt --episodes 1
python -m scripts.run_experiments --env CartPole-v1 --algorithm dqn --experiment-name cartpole-dqn
python -m scripts.plot_results
```

Evaluation defaults to 100 seeded episodes. Training checkpoints and per-episode logs go to `checkpoints/` and `results/`; evaluation CSVs, summaries, and duration plots go to `results/`; videos go to `videos/`. The one-factor experiment runner is intentionally not launched during setup.

Target updates support `hard` synchronization every `--target-update-frequency` training steps, or `soft` Polyak updates every training step using `--target-update-tau`. Hidden layers are set with comma-separated widths such as `--hidden-sizes 64,64` or `--hidden-sizes 128,128,64`.

Training has a configurable replay warmup. `--warmup-steps N` delays gradient updates until `N` environment transitions have been collected. If omitted, warmup defaults to the batch size, so the first update occurs after one full batch is available. For example, `--batch-size 64` with no warmup option uses 64 warmup steps.

## Sweep Matrix

The one-factor-at-a-time runner uses the following values. All non-tested parameters remain at their baseline values for that environment/algorithm. The runner uses batch size 32 by default for faster comparisons; override it with `--batch-size` if needed.

| Parameter | Values | Target mode used |
| --- | --- | --- |
| Discount factor (`gamma`) | `0.80`, `0.99`, `0.999` | Baseline target mode |
| Constant epsilon | `0.9`, `0.99`, `0.999` | `epsilon_mode=constant` |
| Epsilon decay | `0.99`, `0.995`, `0.999` | `epsilon_mode=decay` |
| Soft update tau | `0.001`, `0.005`, `0.01` | `target_update_type=soft` |
| Hard update frequency | `50`, `200`, `500` steps | `target_update_type=hard` |
| Replay buffer size | `5000`, `10000`, `50000` | Baseline target mode |
| Network size | `32,32`, `64,64`, `128,128` | Baseline target mode |
| Learning rate | `0.01`, `0.001`, `0.0001` | Baseline target mode |

This gives 24 runs per environment and algorithm. Run one environment/algorithm at a time:

```powershell
python -m scripts.run_experiments --env CartPole-v1 --algorithm dqn --experiment-name cartpole-dqn-matrix --episodes 100 --no-wandb
python -m scripts.run_experiments --env Acrobot-v1 --algorithm ddqn --experiment-name acrobot-ddqn-matrix --episodes 500 --no-wandb
python -m scripts.run_experiments --env MountainCar-v0 --algorithm ddqn --experiment-name mountaincar-ddqn-matrix --episodes 1000 --no-wandb
```

For final report runs, repeat the selected configurations with W&B enabled and longer training. Constant epsilon values are exploration probabilities, so `0.999` means nearly random behavior throughout training; they are included for the requested comparison, but are unlikely to be strong final settings.

## Output Naming

New training outputs include their configuration, for example:

```text
CartPole-v1_dqn_g0.8_epsd0.992_lr0.001_buf10000_bs32_tuhard-f200_net64x64_ep600_s42_20261129-160206.pt
```

The filename fields are environment, algorithm, gamma, epsilon schedule, learning rate, buffer size, batch size, target update, network shape, episode count, seed, and run identifier. Training CSVs use the same stem with `_train.csv`; evaluation outputs derive their names from the checkpoint stem.

## Layout

`agents/` contains the networks, replay buffer, DQN, and DDQN. `training/` contains environment utilities, training, evaluation, and W&B tracking. `config/defaults.py` holds the shared defaults. `scripts/` contains environment, smoke, Quickstart, experiment, plotting, and video utilities. `REPORT.md` and `submission.txt` are templates.