# Assignment 4 Report: A2C, PPO and SAC with hyperparameter tuning

## Outcome summary

- **CartPole-v1:** all three models reach the 500-step limit in **all 100 test episodes** (500.0 ± 0.0). This beats the best Assignment 3 agents: DQN 445.4 ± 84.6 and DDQN 85.5 ± 31.3. γ=0.99 with lr=1e-3 gives a perfect agent for every model.
- **Acrobot-v1:** all three models swing up in about 82–87 steps: SAC 81.6 ± 16.4, A2C 82.5 ± 18.1, PPO 86.5 ± 25.0. This equals Assignment 3 (DQN 80.9 ± 17.5, DDQN 83.6 ± 19.1); the gaps are smaller than one standard deviation. Only γ=0.99 learns reliably.
- **MountainCar-v0:** **none of the 36 runs reached the flag**, in training or in testing (every episode lasted 200 steps). Assignment 3's DQN solved it (100.6 ± 12.8 steps). Without reward shaping, these policy-gradient models get no learning signal on this task.
- **Training cost:** A2C is the fastest (about 1 minute per 100k steps), then PPO (about 1.5 minutes), then SAC (about 11 minutes). SAC is the most sample-efficient on CartPole, but it is the slowest in wall time.
- **Tuning:** γ=0.99, the best value in Assignment 3, is also the best or tied for best here in every environment. The best learning rate depends on the model: 1e-4 for A2C/PPO on Acrobot, against 1e-3 for DQN in Assignment 3.

## Setup

| Item | Value |
| --- | --- |
| Models | A2C (bonus), PPO, SAC, written in PyTorch in `agents/` |
| Network | 128×128 MLP for actor and critic |
| Training budget | 100,000 environment steps (CartPole, Acrobot), 200,000 (MountainCar) |
| Grid | γ ∈ {0.5, 0.7, 0.9, 0.99} × lr ∈ {1e-3, 1e-4, 1e-5}, 12 runs per model per environment, 108 in total |
| Test | 100 greedy episodes per trained agent (most likely action, seeds 42–141); duration = steps until the episode ends |
| Seed | 42 for every run |
| Tracking | W&B project `rl-lab3`, one group per sweep (`a4-sweep-<env>-<model>`) |

We added γ=0.99 to the assignment's grid of [0.5, 0.7, 0.9] because Assignment 3's best agents all used 0.99. As shown below, Acrobot cannot be learned without it.

Other settings: A2C updates every 16 steps; PPO collects 1,024-step rollouts and runs 10 epochs with clip 0.2 and a KL stop at 0.02. Both use GAE (λ=0.95) and an entropy bonus of 0.01. SAC uses twin Q-networks, a 10,000-transition replay buffer, batch 64, Polyak τ=0.005, and an automatically tuned entropy temperature. The Spinning Up SAC is defined for continuous actions, so `agents/sac.py` uses the **discrete-action SAC** of Christodoulou (2019): the Q-networks output one value per action, and expectations are taken over the policy's action probabilities instead of by sampling.

**Selecting the best configuration:** the grid point with the highest mean test reward. When several points tie (for example several at 500 on CartPole), the first in grid order is kept. That is why CartPole shows γ=0.9 as "best" even though γ=0.99 scores the same.

**Wall-time caveat:** several sweeps ran in parallel on the same 8-core laptop, and some were interrupted and resumed. Identical settings therefore took up to 2× longer in some runs (CartPole A2C: 52–108 s). Compare times by order of magnitude, not to the second.

Reproduce: `python -m scripts.sweep --env <env> --algorithm <a2c|ppo|sac>` for each pair, then `python -m scripts.a4_report`.

**Deliverables in the repo**

- Videos of the best agent per model and environment: `Best_Videos/a4/`. They are also on W&B, in runs named `<run>-video`, under the `video/agent` panel.
- Figures and full tables: `results/a4/` (`summary_table.md` has every grid point).
- W&B charts: project `rl-lab3`, groups `a4-sweep-CartPole-v1-a2c` … `a4-sweep-MountainCar-v0-sac`. Each group holds the 12 grid runs, with training reward, episode length, losses and the 100 test episodes.

---

## CartPole-v1

Reward +1 per step; the episode ends when the pole falls or at 500 steps. **Longer is better.**

| Model | Best γ | Best lr | Train time (s) | Train episodes | Steps to moving avg ≥ 195* | Test duration | Min–max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A2C | 0.9 | 1e-3 | 56 | 647 | 36,581 (20 s) | **500.0 ± 0.0** | 500–500 |
| PPO | 0.9 | 1e-4 | 81 | 442 | 24,731 (20 s) | **500.0 ± 0.0** | 500–500 |
| SAC | 0.9 | 1e-5 | 660 | 1,391 | 42,325 (277 s) | **500.0 ± 0.0** | 500–500 |
| DQN (A3) | 0.99 | 3e-4 | 539 | 700 | 48,008 (149 s) | 445.4 ± 84.6 | 264–500 |
| DDQN (A3) | 0.99 | 3e-4 | 547 | 700 | 35,996 (124 s) | 85.5 ± 31.3 | 19–111 |

\* First point where the 100-episode moving average of training reward reached 195. With γ=0.99, lr=1e-3, which is perfect for all three models, the numbers are: PPO 21,558 steps (16 s), SAC 20,461 steps (128 s), A2C 46,327 steps (24 s).

### 1. Training time and performance

![CartPole training curves](results/a4/CartPole-v1_training_curves.png)

- **Performance:** all three best agents are perfect at test time. The models differ in how many grid points reach that level, and how quickly.
- **Training time:** A2C (about 55 s) and PPO (about 80 s) are about 10× faster than SAC (about 660 s). SAC does a gradient update on three networks (actor and two critics) after every environment step. PPO does far fewer updates: 10 epochs per 1,024-step rollout. A2C does one small update every 16 steps.
- **Sample efficiency** is the opposite of wall time. SAC and PPO need about 21k steps to reach an average of 195 at γ=0.99. A2C needs about 46k, because it reuses each sample once with no replay buffer and no epochs.
- The training curves (right panel) show that PPO climbs steadily. A2C is the most uneven: its moving average fell from 273 to about 215 near the end, but its greedy test policy is still perfect. Training reward uses the *sampled* stochastic policy, which drops the pole now and then. The test uses the most likely action.

### 2. Stability: test-duration figures

![CartPole test durations](results/a4/CartPole-v1_test_durations.png)

- The best agent of each model lasted 500 steps in **every** test episode (std 0). These are the most stable CartPole agents across both assignments. The Assignment 3 DQN varied between 264 and 500, and DDQN switched between about 100 and about 25.
- **Stability across hyperparameters** (heatmap below) is where the models differ:
  - **PPO** is the most robust: its worst grid point still averaged 211, and 7 of 12 points scored above 400. The clipped objective stops a bad update from wrecking the policy.
  - **A2C** is sensitive to the learning rate: lr=1e-5 averaged 23–46 (no learning), and γ=0.99 with lr=1e-4 only reached 81.
  - **SAC** sits in between: worst grid point 146, three perfect points.

![CartPole tuning heatmaps](results/a4/CartPole-v1_tuning_heatmaps.png)

### 3. How well-suited is policy gradient

Very well suited. CartPole gives a dense reward every step, the failure signal arrives within a few steps, and there are only two actions. A softmax policy and a value baseline learn it directly, and the result is a perfect deterministic policy. PPO is the best choice here: fast, robust to tuning and sample-efficient. A2C is the cheapest when its learning rate is right.

### 4. Comparison with DDQN (Assignment 3)

- **Performance:** all three policy-gradient models beat both DQN (445 ± 85) and DDQN (85 ± 31). DDQN suffered catastrophic forgetting in Assignment 3. None of the policy-gradient best agents did.
- **Training time:** A2C and PPO trained in under 1.5 minutes, against about 9 minutes for 700 DQN/DDQN episodes. SAC takes a little longer than DDQN (660 s against 547 s), but reaches the 195 average with fewer steps when γ=0.99.
- **Caveat:** Assignment 3 trained for a fixed number of episodes and this assignment for a fixed number of steps, so wall time and test results are the fair comparison, not episode counts.

### 5. Do the tuned values match Assignment 3?

- Assignment 3's best CartPole agent used **γ=0.99, lr=3e-4** (soft-update DQN). The best hard-update DQN used γ=0.75, lr=1e-4.
- Here, **γ=0.99 with lr=1e-3 or 1e-4 is perfect for every model** (A2C only at 1e-3). The 3e-4 of Assignment 3 lies between these two grid values. So the discount factor matches.
- **γ=0.9 is also enough.** The pole falls within a few steps of a bad action, so a short horizon (1/(1−γ) = 10 steps) already captures the consequence. This agrees with Assignment 3, where γ=0.75 worked for hard-update DQN.
- **The learning rates do not transfer exactly.** A2C needs 1e-3, while PPO and SAC work at 1e-4 as well. The best learning rate depends on the update rule (batch size, number of epochs, replay) more than on the task.

---

## Acrobot-v1

Reward −1 per step until the tip swings above the line; truncated at 500 steps. **Shorter is better**, and 500 means the agent failed.

| Model | Best γ | Best lr | Train time (s) | Train episodes | Steps to moving avg ≥ −150* | Test duration | Min–max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A2C | 0.99 | 1e-4 | 62 | 334 | 94,959 (59 s) | 82.5 ± 18.1 | 65–191 |
| PPO | 0.99 | 1e-4 | 87 | 762 | 45,626 (39 s) | 86.5 ± 25.0 | 64–235 |
| SAC | 0.99 | 1e-3 | 675 | 559 | 52,682 (350 s) | **81.6 ± 16.4** | 62–155 |
| DQN (A3) | 0.99 | 1e-3 | 247 | 1,000 | 33,702 (69 s) | **80.9 ± 17.5** | 63–159 |
| DDQN (A3) | 0.99 | 1e-3 | 219 | 1,000 | 31,798 (64 s) | 83.6 ± 19.1 | 64–170 |

\* With lr=1e-3, A2C reached −150 after 33,050 steps (21 s) and PPO after 28,158 steps (24 s); their test results were 89.8 and 89.6 steps.

### 1. Training time and performance

![Acrobot training curves](results/a4/Acrobot-v1_training_curves.png)

- **Performance:** the three models end within 5 steps of each other (81.6–86.5). With a std of 16–25, that difference is noise.
- **Training time:** A2C took about 60 s and PPO about 85 s. SAC took about 11 minutes, for the same reason as on CartPole.
- **Speed of learning:** PPO and A2C with lr=1e-3 learn the swing-up fastest (about 30k steps, about 20 s). Their best *test* results came from the slower lr=1e-4, which ended a few steps better.

### 2. Stability: test-duration figures

![Acrobot test durations](results/a4/Acrobot-v1_test_durations.png)

- All three agents solve **every** test episode (maximum 235 < 500). Most episodes take 65–100 steps, with a few slow outliers. The spread comes from the random start state: some starts need an extra swing.
- **SAC is the most consistent** (std 16.4, worst episode 155). **PPO has the largest outliers** (198 and 235 steps).
- **Across the grid, stability is poor.** Only γ=0.99 learns reliably. Every SAC point with γ < 0.99 failed every test episode, and so did SAC at γ=0.99 with lr ≤ 1e-4. Settings that learned only partly, such as A2C γ=0.7 (324 ± 162) and PPO γ=0.9, lr=1e-4 (313 ± 172), swing up from some starts and time out from others.

![Acrobot tuning heatmaps](results/a4/Acrobot-v1_tuning_heatmaps.png)

### 3. How well-suited is policy gradient

Suitable, but only with a long horizon. The reward is −1 every step, so with a small γ every action's return is nearly identical. With γ=0.5, the value is about −2 whatever the agent does. The advantage A = G − V(s) is then close to 0 everywhere, and the policy gradient has nothing to follow. With γ=0.99 (horizon about 100 steps), reaching the goal sooner gives a clearly higher return, and all three models learn. Random swinging reaches the goal often enough in Acrobot for the stochastic policy to find it. MountainCar is different on this point.

### 4. Comparison with DDQN (Assignment 3)

- **Performance:** the same. The DQN 80.9, SAC 81.6, A2C 82.5, DDQN 83.6 and PPO 86.5 test results are all within one standard deviation of each other.
- **Training time:** A2C and PPO need less than half of DDQN's wall time (60–90 s against 219 s) and reach a similar policy. SAC is about 3× slower than DDQN.
- **Sample efficiency:** DQN/DDQN reached −150 after about 32–34k steps. A2C/PPO with lr=1e-3 needed about 28–33k. They are comparable.

### 5. Do the tuned values match Assignment 3?

- **γ matches exactly:** 0.99 is the only value that works here, and it is the value Assignment 3 used. The assignment's suggested grid of [0.5, 0.7, 0.9] would have found no working SAC and only partly working A2C/PPO.
- **The learning rate matches for SAC (1e-3) but not for A2C/PPO (1e-4).** At 1e-3, A2C and PPO learned faster but ended a few steps worse (about 89.7 against 82.5/86.5), which is within noise. SAC is off-policy and value-based like DQN, so it shares DQN's preference for 1e-3. The on-policy methods prefer the smaller step.

---

## MountainCar-v0

Reward −1 per step until the car reaches the flag; truncated at 200 steps. **Shorter is better**, and 200 means it failed. No reward shaping.

| Model | γ | lr | Train time (s) | Train episodes | Train episodes reaching the flag | Test duration |
| --- | --- | --- | --- | --- | --- | --- |
| A2C | all 4 | all 3 | 112–212 | 1,000 | **0 in all 12 runs** | 200.0 ± 0.0 |
| PPO | all 4 | all 3 | 216–306 | 1,000 | **0 in all 12 runs** | 200.0 ± 0.0 |
| SAC | all 4 | all 3 | 1,152–1,423 | 1,000 | **0 in all 12 runs** | 200.0 ± 0.0 |
| DQN (A3) | 0.99 | 1e-3 | 504 | 800 | 169 | **100.6 ± 12.8** |
| DDQN (A3) | 0.99 | 1e-3 | 954 | 800 | 491 | 114.3 ± 7.8 |

All 36 grid points tie at 200 steps, so the "best" configuration in the figures and videos (γ=0.5, lr=1e-3) is simply the first in grid order. It is no better than the others.

### 1. Training time and performance

- **Performance:** zero for every model. No run reached the flag once in 1,000 training episodes (200,000 steps), and every test episode timed out.
- **Training time:** A2C about 2–3.5 minutes, PPO about 3.5–5 minutes, SAC about 19–24 minutes. Every episode runs the full 200 steps, so these are the costs of 200k steps with no early endings.

![MountainCar training curves](results/a4/MountainCar-v0_training_curves.png)

### 2. Stability: test-duration figures

![MountainCar test durations](results/a4/MountainCar-v0_test_durations.png)

The policy-gradient panels are flat lines at 200: these agents are consistently failing, not stable. The videos in `Best_Videos/a4/` show the car never reaching the flag. For contrast, the Assignment 3 DQN/DDQN panels solve every episode, in 85–163 steps.

### 3. How well-suited is policy gradient

Poorly suited, without help:

1. **No signal until the first success.** Every reward is −1, so every trajectory has the same return. The advantages are about zero, and the actor gets no gradient toward the flag. It only learns after it has reached the flag at least once.
2. **Undirected exploration.** A2C and PPO explore by sampling from their softmax policy, and SAC by maximising entropy. Both produce random dithering. Reaching the flag takes a coordinated swing of about 100 steps (left, then right, then left), and random actions almost never build enough momentum. The entropy bonus keeps the policy random, which does not help here. In 36,000 training episodes across the 36 runs, the car never got there.
3. **A low γ makes it worse.** A horizon of 1/(1−γ) ≤ 10 steps (γ ≤ 0.9) cannot connect a swing to a reward 100 steps later, even if the flag were reached.

Policy gradient can solve MountainCar with reward shaping (a bonus for height or speed), intrinsic or curiosity exploration bonuses, much longer training, or the continuous-action version of the task. We kept to the plain task, as in Assignment 3, so the two assignments can be compared directly.

### 4. Comparison with DDQN (Assignment 3)

DQN/DDQN clearly win here: 100.6 ± 12.8 (DQN) and 114.3 ± 7.8 (DDQN) steps, 100% solved, against 0% for every policy-gradient run. As discussed in Assignment 3, value-based agents get *directed* exploration for free. The Q-network starts near 0, while the true values are about −100. Unvisited states therefore look better than visited ones, and a greedy agent keeps trying new states until it reaches the flag. A policy network has no such optimism: when every return is the same, it has no reason to prefer any action. Even with this advantage, 11 of the 22 DQN/DDQN settings in Assignment 3 failed, so value-based methods also find this task hard.

### 5. Do the tuned values match Assignment 3?

The tuning gives no answer for MountainCar: all 12 points failed for every model, so no grid point is better than another. Assignment 3's working value (γ=0.99, lr=1e-3) was in our grid and still failed with A2C, PPO and SAC. The results do agree with Assignment 3 on one point: γ ≤ 0.95 cannot solve this task, because the horizon is shorter than the swing. In MountainCar, the exploration method matters more than γ and lr.

---

## Overall conclusions

1. **Which model:** PPO is the best all-round choice. It is perfect on CartPole, matches DQN on Acrobot, trains in about 1.5 minutes, and is the most tolerant of bad hyperparameters. A2C is the fastest and does as well when tuned, but it is more sensitive to the learning rate. SAC learns from the fewest samples and gives the most consistent Acrobot agent, but costs about 8–12× more wall time.
2. **Compared with DQN/DDQN:** policy gradient wins on CartPole, ties on Acrobot, and loses on MountainCar. The difference comes from exploration: undirected stochastic policies work when random behaviour sometimes reaches the reward, and fail when it does not.
3. **Tuning:** the discount factor depends on the task and transfers between assignments: γ=0.99 is the safe choice in all three environments. The learning rate depends on the algorithm and does not transfer exactly. lr=1e-5 is too small for a 100k-step budget in most cases: it failed everywhere on Acrobot, and on CartPole it worked only for SAC (γ=0.7 and 0.9) and PPO (γ=0.5).
