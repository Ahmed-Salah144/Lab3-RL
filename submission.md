
Ahmed Salah Salem 1230008
Osama Said ElNaggar 1230018
https://forge.coreweave.com/wandb/ahmed10salah111-cairo-university/projects
https://forge.coreweave.com/wandb/osama-tawfik04-cairo-university/projects
## Summary

| Environment | PPO | A2C | SAC |
| --- | --- | --- | --- |
| CartPole-v1 (higher is better) | **500** | **500** | 459 |
| Acrobot-v1 (shorter is better) | **87 steps** | 411 (close to 170 in training) | 417 |
| MountainCar-v0 | 200 (failed) | 200 (failed) | 200 (failed) |

Values are mean test episode length over 100 greedy episodes, for the best run. PPO was the strongest and most consistent algorithm. No configuration solved MountainCar.


Best two runs per algorithm

### CartPole-v1

| Algorithm | γ, lr | Test length, mean ± std (min–max) | Env steps | Wall time (s) |
| --- | --- | --- | --- | --- |
| PPO | 0.9, 1e-4 | 500 ± 0 (500–500) | 516k | 1142 |
| PPO | 0.9, 1e-5 | 477 ± 45 (335–500) | 545k | 912 |
| A2C | 0.9, 1e-3 | 500 ± 0 (500–500) | 132k | 224 |
| A2C | 0.7, 1e-4 | 451 ± 61 (314–500) | 88k | 167 |
| SAC | 0.7, 1e-5 | 459 ± 62 (287–500) | 146k | 1519 |
| SAC | 0.5, 1e-4 | 401 ± 82 (203–500) | 42k | 726 |

### Acrobot-v1

| Algorithm | γ, lr | Test length, mean ± std (min–max) | Env steps | Wall time (s) |
| --- | --- | --- | --- | --- |
| PPO | 0.7, 1e-5 | 87 ± 24 (65–255) | 432k | 746 |
| PPO | 0.9, 1e-4 | 90 ± 32 (65–334) | 189k | 302 |
| SAC | 0.5, 1e-5 | 417 ± 135 (143–500) | 995k | 6693 |
| SAC | 0.5, 1e-3 | 500 ± 0 (failed) | 247k | 3516 |
| A2C | 0.9, 1e-5 | 411 ± 139 (158–500) | 820k | 651 |
| A2C | 0.7, 1e-4 | 500 ± 0 (training average reward −392) | 505k | 715 |

### MountainCar-v0

Every run scored 200 ± 0, so there is no best or second-best. The `best` entry in each summary file is only a tie.

## Q1.1 Training time and performance

- **CartPole:** A2C and PPO both reached 500. A2C’s best run used about a quarter of PPO’s environment steps and finished much sooner. PPO was far more reliable: 8 of its 9 runs averaged over 200, while 4 of A2C’s 9 stayed near 9 steps. SAC came close but did not reach 500.
- **Acrobot:** only PPO solved it well in testing. SAC’s best run took about 9 times the wall time of PPO’s best and performed much worse. A2C learned in training with γ=0.9 and lr=1e-5, but tested poorly.
- **MountainCar:** all algorithms failed. Extra episodes and lower learning rates changed nothing.

## Q1.2 Stability of the trained agents

The figures show mean test episode length for the two best runs. The tables above give the standard deviation and range.

*Chart: PPO gave the best test durations; no run solved MountainCar (Sweep summary files, 100 greedy test episodes per run. Bars are means, whiskers are min to max; blue is PPO. Run labels give γ, lr.)*

+ CartPole-v1 (longer is better)
+ PPO 0.9, 1e-4: mean 500 steps, range 500 to 500
+ PPO 0.9, 1e-5: mean 477 steps, range 335 to 500
+ A2C 0.9, 1e-3: mean 500 steps, range 500 to 500
+ A2C 0.7, 1e-4: mean 451 steps, range 314 to 500
+ SAC 0.7, 1e-5: mean 459 steps, range 287 to 500
+ SAC 0.5, 1e-4: mean 401 steps, range 203 to 500
+ Acrobot-v1 (shorter is better)
+ PPO 0.7, 1e-5: mean 87 steps, range 65 to 255
+ PPO 0.9, 1e-4: mean 90 steps, range 65 to 334
+ SAC 0.5, 1e-5: mean 417 steps, range 143 to 500
+ SAC 0.5, 1e-3: mean 500 steps, range 500 to 500
+ A2C 0.9, 1e-5: mean 411 steps, range 158 to 500
+ A2C 0.7, 1e-4: mean 500 steps, range 500 to 500
+ MountainCar-v0 (shorter is better)
+ PPO, every run: mean 200 steps, range 200 to 200
+ A2C, every run: mean 200 steps, range 200 to 200
+ SAC, every run: mean 200 steps, range 200 to 200

- **CartPole:** the best PPO and A2C agents were fully stable. The other top runs varied by 45 to 82 steps.
- **Acrobot:** PPO was fairly stable, with occasional long episodes. SAC and A2C were very unstable.
- **MountainCar:** zero variance here means consistent failure, not stability.

### Acrobot A2C: better in training than in testing

With γ=0.9 and lr=1e-5, A2C averaged −167 reward over its last 100 training episodes, using sampled actions. Tested with the argmax action, it averaged −411 (158–500 steps).

A likely explanation is that the three torque probabilities are close in many states. Sampling then mixes the actions, while argmax always takes the slightly larger one and can fail to build up the swing.

Acrobot does not itself require a random policy, since greedy PPO and DDQN agents average under 90 steps. More likely, this A2C policy has not yet clearly separated the right action for each state as the loss curve has not saturated at zero, meaning the A2C is just learning too slowly

Similar gaps appear elsewhere, for example Acrobot PPO with γ=0.7 and lr=1e-4 (−144 in training, −500 in testing).

## Q1.3 Suitability of Policy Gradient

- **CartPole:** well suited. A reward on every step gives a useful signal from the first episode.
- **Acrobot:** suitable with PPO, whose clipped updates allow repeated, controlled use of each rollout. A2C and SAC tested poorly in this implementation with A2C being slightly better.
- **MountainCar:** poorly suited as configured. Environment steps equal 200 × episodes in every run, so the car never reached the goal in training. All returns were identical, leaving nothing to learn from. Reward shaping or stronger exploration would be needed. A γ of 0.9 or less would also discount distant rewards heavily.

## Q2 Comparison with DDQN

Policy Gradient was better on CartPole, about level on Acrobot and clearly worse on MountainCar. DQN from the previous assignment is included for reference.

| Environment | Best Policy Gradient (test length) | DDQN (test length) | DQN (test length) |
| --- | --- | --- | --- |
| CartPole-v1 | 500 ± 0 (PPO, A2C) | 85 ± 31 | 445 ± 85 |
| Acrobot-v1 | 87 ± 24 (PPO) | 84 ± 19 | 81 ± 17 |
| MountainCar-v0 | 200 ± 0 (all failed) | 114 ± 8 | 101 ± 11 |

- **CartPole:** PPO and A2C beat the DDQN run, which used soft updates and was consistently weak.
- **Acrobot:** the difference between PPO and DDQN is small relative to the spread. DDQN needed about 106k environment steps, against 189k–432k for the two best PPO runs.
- **MountainCar:** DDQN solved it and no Policy Gradient run did. The earlier analysis credits optimistic initial Q-values with driving exploration. It also found that γ=0.95 never reached the flag, while this sweep stopped at 0.9.

## Q3 Hyperparameters

| Environment | PPO | A2C | SAC | Previous assignment |
| --- | --- | --- | --- | --- |
| CartPole-v1 | γ=0.9, lr=1e-4 | γ=0.9, lr=1e-3 | γ=0.7, lr=1e-5 | γ=0.99, lr=3e-4 (DQN) |
| Acrobot-v1 | γ=0.7, lr=1e-5 | γ=0.9, lr=1e-5 | γ=0.5, lr=1e-5 (only γ=0.5 run) | γ=0.99, lr=1e-3 |
| MountainCar-v0 | none | none | none | γ=0.99, lr=1e-3 |

- **No single setting won everywhere.** The best values depended on both algorithm and environment.
- **Discount factor:** for PPO on CartPole, γ=0.9 was best at every learning rate, consistent with a longer horizon helping balance.
- **Learning rate:** Slower learning rate is generally advised but at the cost of very long training time, some algorithms can get good results with very fast learning rates while others could not.
