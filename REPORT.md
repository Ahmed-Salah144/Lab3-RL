# RL Assignment Report Notes

## Outcome Summary
- CartPole best: soft-update DQN 100-test mean `445.38 +/- 84.58` steps, a large improvement over the earlier `238.41 +/- 11.05`
- Acrobot: matched tests gave DQN `-79.88` reward / `80.88` steps and DDQN `-82.56` / `83.56`.
- MountainCar: available DDQN log stayed at `-200`; no completed 100-test evaluation.

## CartPole-v1
### 1. DQN vs DDQN: training time/performance
- DQN example: `.75/.99/.0001`, buffer `20000`, batch `64`, hard frequency `1`, `64,64`: peak `384.82` at episode 770; `400.4 s`.
- Matched soft settings: gamma `.99`, decay `.992`, lr `.0003`, buffer `10000`, batch `128`, tau `.005`, `64,64`, 700 episodes. DQN test mean `445.38` (std `84.58`); DDQN mean `85.48` (std `31.27`).
- Soft tau coincided with a significant DQN improvement along with allowing for high gamma without Q loss explosion
### 2. Stability: test-duration figures
- New DQN range `264-500`; DDQN range `19-111`. DQN is stronger but variable; DDQN is consistently weak due to catastrophic forgetting.
### 3. Hyperparameter effects
- Lower gamma shortens planning; `.6` peaked at `162.38`, while `.75` runs did better.
- `.99` epsilon decay became greedy quickly but sometimes degraded; `.999` explored longer and one run peaked at `348.84`.
- Smaller learning rates (`.0001-.0005`) looked more stable; buffers `20000-30000` outperformed tiny `10-64` buffers in saved runs.
- Larger batches reduce noise; target frequencies `100-400`, `64,64` networks, and warmup are sensible. The tau `.005` DQN run is the best measured CartPole result.
### 4. Suitability
- Very suitable: four continuous values, two discrete actions; soft-update DQN was effective, while DDQN needs more tuning here.

## Acrobot-v1
### 1. DQN vs DDQN: training time/performance
- Matched 1000-episode runs: DQN `246.9 s/110127 steps`; DDQN `218.5 s/106462 steps`.
- Tests favoured DQN in this seed (`-79.88` vs `-82.56`); not enough to claim a general winner.
### 2. Stability: test-duration figures
- DQN: `80.88 +/- 17.49`, range `63-159`; DDQN: `83.56 +/- 19.10`, range `64-170`.
### 3. Hyperparameter effects
- Theory favours gamma near `.99`, slower epsilon decay, buffer `10000+`, batch `64/128`, moderate target frequency, and `64,64` or `128,128` networks.
- `.001` learning rate gave partial learning; higher rates risk unstable bootstrapped targets.
### 4. Suitability
- Reasonably suitable, but delayed swing-up credit and negative rewards make it harder than CartPole; DDQN may help overestimation.

## MountainCar-v0
### 1. DQN vs DDQN: training time/performance
- Available DDQN: gamma `.97`, decay `.999`, lr `.005`, buffer `10000`, batch `128`, frequency `300`, `128,128`; log stayed at `-200` through episode 1066.
- No matched DQN result; theory says DDQN alone cannot solve sparse exploration.
### 2. Stability: test-duration figures
- No completed 100-test figure. Maximum duration is 200; duration must be read with reward.
### 3. Hyperparameter effects
- Theory: gamma `.97-.999`, slow decay, lr `.0001-.001`, buffer `10000-50000`, batch `64/128`, target frequency `300-500`, and warmup are safer starting points.
### 4. Suitability
- Least suitable without reward shaping or stronger exploration: discrete actions fit DQN/DDQN, but successful trajectories are rare.
