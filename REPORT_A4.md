# Assignment 4 Report: A2C, PPO and SAC with hyperparameter tuning

## Outcome summary

- **CartPole-v1:** all three models reach the 500-step limit in **all 100 test episodes** (500.0 ± 0.0). This beats the best Assignment 3 agents: DQN 445.4 ± 84.6 and DDQN 85.5 ± 31.3. γ=0.99 with lr=1e-3 gives a perfect agent for every model.
- **Acrobot-v1:** all three models swing up in about 82–87 steps: SAC 81.6 ± 16.4, A2C 82.5 ± 18.1, PPO 86.5 ± 25.0. This equals Assignment 3 (DQN 80.9 ± 17.5, DDQN 83.6 ± 19.1); the gaps are smaller than one standard deviation. Only γ=0.99 learns reliably.
- **MountainCar-v0:** **none of the 36 runs reached the flag**, in training or in testing (every episode lasted 200 steps). Assignment 3's DQN solved it (100.6 ± 12.8 steps). Without reward shaping, these policy-gradient models get no learning signal on this task. **Follow-up (section 6):** PPO with action repeat (holding each action for 32 steps), normalised inputs and rewards, and 16 environments solved it for all 3 seeds in about 102 steps, and discrete SAC with each action held for 16 steps solved it for all 3 seeds in about 100–102 steps. Both equal DQN, and neither changes the reward. A2C as given in the lecture (1-step advantage, raw inputs and rewards) failed on every seed even with action repeat; it needs a multi-step advantage and normalisation as well.
- **Training cost:** A2C is the fastest (about 1 minute per 100k steps), then PPO (about 1.5 minutes), then SAC (about 11 minutes). SAC is the most sample-efficient on CartPole, but it is the slowest in wall time.
- **Tuning:** γ=0.99, the best value in Assignment 3, is also the best or tied for best here in every environment. The best learning rate depends on the model: 1e-4 for A2C/PPO on Acrobot, against 1e-3 for DQN in Assignment 3.

## Setup

| Item            | Value                                                                                                             |
| --------------- | ----------------------------------------------------------------------------------------------------------------- |
| Models          | A2C (bonus), PPO, SAC, written in PyTorch in `agents/`                                                            |
| Network         | 128×128 MLP for actor and critic                                                                                  |
| Training budget | 100,000 environment steps (CartPole, Acrobot), 200,000 (MountainCar)                                              |
| Grid            | γ ∈ {0.5, 0.7, 0.9, 0.99} × lr ∈ {1e-3, 1e-4, 1e-5}, 12 runs per model per environment, 108 in total              |
| Test            | 100 greedy episodes per trained agent (most likely action, seeds 42–141); duration = steps until the episode ends |
| Seed            | 42 for every run                                                                                                  |
| Tracking        | W&B project `rl-lab4`, one group per sweep (`a4-sweep-<env>-<model>`)                                             |

We added γ=0.99 to the assignment's grid of [0.5, 0.7, 0.9] because Assignment 3's best agents all used 0.99. As shown below, Acrobot cannot be learned without it.

Other settings: A2C updates every 16 steps; PPO collects 1,024-step rollouts and runs 10 epochs with clip 0.2 and a KL stop at 0.02. Both use GAE (λ=0.95) and an entropy bonus of 0.01. SAC uses twin Q-networks, a 10,000-transition replay buffer, batch 64, Polyak τ=0.005, and an automatically tuned entropy temperature. The Spinning Up SAC is defined for continuous actions, so `agents/sac.py` uses the **discrete-action SAC** of Christodoulou (2019): the Q-networks output one value per action, and expectations are taken over the policy's action probabilities instead of by sampling.

**Selecting the best configuration:** the grid point with the highest mean test reward. When several points tie (for example several at 500 on CartPole), the first in grid order is kept. That is why CartPole shows γ=0.9 as "best" even though γ=0.99 scores the same.

**Wall-time caveat:** several sweeps ran in parallel on the same 8-core laptop, and some were interrupted and resumed. Identical settings therefore took up to 2× longer in some runs (CartPole A2C: 52–108 s). Compare times by order of magnitude, not to the second.

Reproduce: `python -m scripts.sweep --env <env> --algorithm <a2c|ppo|sac>` for each pair, then `python -m scripts.a4_report`.

**Deliverables in the repo**

- Videos of the best agent per model and environment: `Best_Videos/a4/`. They are also on W&B, in runs named `<run>-video`, under the `video/agent` panel.
- Figures and full tables: `results/a4/` (`summary_table.md` has every grid point).
- W&B charts: project `rl-lab4`, groups `a4-sweep-CartPole-v1-a2c` … `a4-sweep-MountainCar-v0-sac`. Each group holds the 12 grid runs, with training reward, episode length, losses and the 100 test episodes.
- MountainCar follow-up (section 6): code `scripts/mountaincar_followup.py`, results `results/a4_followup/`, videos `Best_Videos/a4/followup/`, W&B groups `a4-followup-MountainCar-v0-*`.

---

## CartPole-v1

Reward +1 per step; the episode ends when the pole falls or at 500 steps. **Longer is better.**

| Model     | Best γ | Best lr | Train time (s) | Train episodes | Steps to moving avg ≥ 195\* | Test duration   | Min–max |
| --------- | ------ | ------- | -------------- | -------------- | --------------------------- | --------------- | ------- |
| A2C       | 0.9    | 1e-3    | 56             | 647            | 36,581 (20 s)               | **500.0 ± 0.0** | 500–500 |
| PPO       | 0.9    | 1e-4    | 81             | 442            | 24,731 (20 s)               | **500.0 ± 0.0** | 500–500 |
| SAC       | 0.9    | 1e-5    | 660            | 1,391          | 42,325 (277 s)              | **500.0 ± 0.0** | 500–500 |
| DQN (A3)  | 0.99   | 3e-4    | 539            | 700            | 48,008 (149 s)              | 445.4 ± 84.6    | 264–500 |
| DDQN (A3) | 0.99   | 3e-4    | 547            | 700            | 35,996 (124 s)              | 85.5 ± 31.3     | 19–111  |

\* First point where the 100-episode moving average of training reward reached 195. With γ=0.99, lr=1e-3, which is perfect for all three models, the numbers are: PPO 21,558 steps (16 s), SAC 20,461 steps (128 s), A2C 46,327 steps (24 s).

### 1. Training time and performance

![CartPole training curves](results/a4/CartPole-v1_training_curves.png)

- **Performance:** all three best agents are perfect at test time. The models differ in how many grid points reach that level, and how quickly.
- **Training time:** A2C (about 55 s) and PPO (about 80 s) are about 10× faster than SAC (about 660 s). SAC does a gradient update on three networks (actor and two critics) after every environment step. PPO does far fewer updates: 10 epochs per 1,024-step rollout. A2C does one small update every 16 steps.
- **Sample efficiency** is the opposite of wall time. SAC and PPO need about 21k steps to reach an average of 195 at γ=0.99. A2C needs about 46k, because it reuses each sample once with no replay buffer and no epochs.
- The training curves (right panel) show that PPO climbs steadily. A2C is the most uneven: its moving average fell from 273 to about 215 near the end, but its greedy test policy is still perfect. Training reward uses the _sampled_ stochastic policy, which drops the pole now and then. The test uses the most likely action.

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

| Model     | Best γ | Best lr | Train time (s) | Train episodes | Steps to moving avg ≥ −150\* | Test duration   | Min–max |
| --------- | ------ | ------- | -------------- | -------------- | ---------------------------- | --------------- | ------- |
| A2C       | 0.99   | 1e-4    | 62             | 334            | 94,959 (59 s)                | 82.5 ± 18.1     | 65–191  |
| PPO       | 0.99   | 1e-4    | 87             | 762            | 45,626 (39 s)                | 86.5 ± 25.0     | 64–235  |
| SAC       | 0.99   | 1e-3    | 675            | 559            | 52,682 (350 s)               | **81.6 ± 16.4** | 62–155  |
| DQN (A3)  | 0.99   | 1e-3    | 247            | 1,000          | 33,702 (69 s)                | **80.9 ± 17.5** | 63–159  |
| DDQN (A3) | 0.99   | 1e-3    | 219            | 1,000          | 31,798 (64 s)                | 83.6 ± 19.1     | 64–170  |

\* With lr=1e-3, A2C reached −150 after 33,050 steps (21 s) and PPO after 28,158 steps (24 s); their test results were 89.8 and 89.6 steps.

### 1. Training time and performance

![Acrobot training curves](results/a4/Acrobot-v1_training_curves.png)

- **Performance:** the three models end within 5 steps of each other (81.6–86.5). With a std of 16–25, that difference is noise.
- **Training time:** A2C took about 60 s and PPO about 85 s. SAC took about 11 minutes, for the same reason as on CartPole.
- **Speed of learning:** PPO and A2C with lr=1e-3 learn the swing-up fastest (about 30k steps, about 20 s). Their best _test_ results came from the slower lr=1e-4, which ended a few steps better.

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

| Model     | γ     | lr    | Train time (s) | Train episodes | Train episodes reaching the flag | Test duration    |
| --------- | ----- | ----- | -------------- | -------------- | -------------------------------- | ---------------- |
| A2C       | all 4 | all 3 | 112–212        | 1,000          | **0 in all 12 runs**             | 200.0 ± 0.0      |
| PPO       | all 4 | all 3 | 216–306        | 1,000          | **0 in all 12 runs**             | 200.0 ± 0.0      |
| SAC       | all 4 | all 3 | 1,152–1,423    | 1,000          | **0 in all 12 runs**             | 200.0 ± 0.0      |
| DQN (A3)  | 0.99  | 1e-3  | 504            | 800            | 169                              | **100.6 ± 12.8** |
| DDQN (A3) | 0.99  | 1e-3  | 954            | 800            | 491                              | 114.3 ± 7.8      |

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

Policy gradient can solve MountainCar with reward shaping (a bonus for height or speed), intrinsic or curiosity exploration bonuses, or the continuous-action version of the task. We kept to the plain task, as in Assignment 3, so the two assignments can be compared directly. Section 6 shows that, even on the plain task, PPO and SAC succeed once their exploration lasts longer in time (action repeat); the lecture's A2C needs more changes than that. Longer training alone did not help.

### 4. Comparison with DDQN (Assignment 3)

DQN/DDQN clearly win here: 100.6 ± 12.8 (DQN) and 114.3 ± 7.8 (DDQN) steps, 100% solved, against 0% for every policy-gradient run. As discussed in Assignment 3, value-based agents get _directed_ exploration for free. The Q-network starts near 0, while the true values are about −100. Unvisited states therefore look better than visited ones, and a greedy agent keeps trying new states until it reaches the flag. A policy network has no such optimism: when every return is the same, it has no reason to prefer any action. Even with this advantage, 11 of the 22 DQN/DDQN settings in Assignment 3 failed, so value-based methods also find this task hard.

### 5. Do the tuned values match Assignment 3?

The tuning gives no answer for MountainCar: all 12 points failed for every model, so no grid point is better than another. Assignment 3's working value (γ=0.99, lr=1e-3) was in our grid and still failed with A2C, PPO and SAC. The results do agree with Assignment 3 on one point: γ ≤ 0.95 cannot solve this task, because the horizon is shorter than the swing. In MountainCar, the exploration method matters more than γ and lr.

### 6. Follow-up experiment: can policy gradient solve MountainCar without reward shaping?

After the grid failed, we checked whether a better *training setup* could make policy gradient solve the plain task. The environment and its reward were never changed. Every run below uses 3 seeds (42, 43, 44), 1M environment steps (5× the grid's budget), γ=0.99, a 64×64 network, no entropy bonus, and the same 100-episode greedy test. Code: `scripts/mountaincar_followup.py`. W&B: project `rl-lab4`, groups `a4-followup-MountainCar-v0-*`.

We added the changes one at a time:

1. **Input normalisation and 16 parallel environments** (the RL Baselines3 Zoo settings for this task). Velocity is about 20× smaller than position, so the network barely sees it. We scale both inputs by a running mean and standard deviation.
2. **Reward normalisation:** the learning signal is divided by the running standard deviation of the discounted return. This rescales the reward but does not change it: logs and test scores use the raw −1 per step.
3. **Action repeat k:** the agent chooses an action every k environment steps and holds it, like the frame skip DQN uses on Atari. Its policy and update rules are unchanged.

| Setup | Seeds that solved it | Training episodes reaching the flag | Test duration (100 episodes) | Training time |
| --- | --- | --- | --- | --- |
| PPO + (1) | 0 / 3 | 0 in every seed | 200 ± 0 (0% solved) | ~5.5 min |
| PPO + (1) + (2) | 0 / 3 | 0 in every seed | 200 ± 0 (0% solved) | ~4 min |
| PPO + (1) + (2) + repeat k=4 | 0 / 3 | 0 in every seed | 200 ± 0 (0% solved) | ~2 min |
| PPO + (1) + (2) + repeat k=8 | 0 / 3 | 0–1 | 200 ± 0 (0% solved) | ~1.5 min |
| PPO + (1) + (2) + repeat k=16 | 1 / 3 | 10 and 23 (failed seeds); 8,415 of 8,809 (seed 43) | seed 43: **99.2 ± 9.7** (100% solved); others 200 ± 0 | ~1 min |
| **PPO + (1) + (2) + repeat k=32** | **3 / 3** | about 8,300 of 8,750 in every seed | **102.1 ± 11.6, 102.2 ± 11.6, 101.7 ± 11.4** (100% solved, range 83–112) | **~1 min** |

![PPO action-repeat follow-up](results/a4_followup/mountaincar_followup_ppo_action_repeat.png)

**What fixed it: longer-lasting exploration.** We first measured how often a *random* policy reaches the flag in 300 episodes. If it picks a new random action every step, it never reaches the flag (0%), and that is how PPO explores. If it holds each random action for 8 steps it succeeds 3% of the time; for 16 steps, 8%; for 32 steps, 19%. Holding an action long enough builds momentum, while switching every step just shakes the car in place. The training runs follow the same pattern. The seeds that reached the flag about 30 or more times in their first 50,000 steps learned the task (k=32: 58–63 times; k=16 seed 43: 32 times). The others reached it at most 14 times and collapsed to the failing policy before they could learn from those successes (the early spikes in the k=8 and k=16 panels).

**Results.** With k=32, every seed learned within about 120,000 environment steps (100-episode average above −150 by episode 630–680, about 8 seconds of training) and solved all 100 test episodes in about 102 steps. That equals the best Assignment 3 agent (DQN, 100.6 ± 12.8) and beats the best DDQN (114.3 ± 7.8), with about 1 minute of training against 8–16 minutes. The test durations fall into two groups, around 85–94 and around 111 steps, depending on whether the start position needs one extra swing. This is the same two-group pattern the Assignment 3 DQN showed.

**Before action repeat, the agents settled into a local optimum.** Without it, the trained policies had almost no randomness left (entropy 0.00–0.02, against 1.10 for a uniform policy), and the car never got further right than x = −0.15 (the flag is at 0.5). This is the problem lecture 09 points out for policy gradient: it has "no explicit exploration" and can fall into a local optimum.

**Videos:** `Best_Videos/a4/followup/` has the k=32 seed 44 agent and the k=16 seed 43 agent. Both reach the flag in 91 steps from the start used for the videos (seed 42). On W&B they are in the runs named `…_repeat32_…_s44-video` and `…_repeat16_…_s43-video`.

**Conclusion.** Policy gradient *can* solve MountainCar without reward shaping. The algorithm was never the problem; exploration was. Tuning γ, the learning rate, input or reward normalisation, more environments or 5× more steps did not help. Making each exploratory action last 32 steps did, for every seed. The fix costs some control precision, since the agent can only change its action every 32 steps, but here that made no measurable difference to the test results.

#### SAC with action repeat

We then gave discrete SAC (`agents/sac.py`, unchanged) the same action repeat. SAC uses a replay buffer, so it runs on one environment, with 1,000 random decisions to start, batch 256, lr 3e-4, a 64×64 network and automatic α. Two settings differ from PPO, and neither changes the task. Inputs are scaled to [−1, 1] with the observation space's fixed bounds, because a running normaliser would change the meaning of states already stored in the buffer. Each stored transition holds the k summed rewards divided by k, which keeps the Q-values in a normal range; logs and tests use the raw −1 per step. 3 seeds, 1M environment steps.

| SAC action repeat | Seeds that solved it | Learned by (100-episode average ≥ −150) | Test duration (100 episodes) |
| --- | --- | --- | --- |
| k=1 (the grid, section 1) | 0 / 12 runs | never | 200 ± 0 (0% solved) |
| k=4 | 0 / 3 | never: 0 flags in the ~640k steps before the runs were stopped* | – |
| k=8 | 2 / 3 | about 40–47k steps (seeds 42, 44); seed 43 never reached the flag | **103.3 ± 11.5, 101.5 ± 10.2**; seed 43: 200 ± 0 |
| **k=16** | **3 / 3** | **about 45k steps (episode ~255) in every seed** | **100.2 ± 10.1, 100.4 ± 10.2, 101.7 ± 11.4** (100% solved) |
| k=32 | 3 / 3 | about 62–67k steps | 102.1 ± 11.6, 101.8 ± 11.5, 102.1 ± 11.6 (100% solved) |

\* The k=4 runs were stopped by the system at about 640k of 1M steps, while memory was low with 12 runs going at once. None had reached the flag, so they were not restarted. Their partial training logs are in `results/a4_followup/`.

![SAC action-repeat follow-up](results/a4_followup/mountaincar_followup_sac_action_repeat.png)

- **SAC needs less help than PPO.** It is reliable from k=16 (3/3 seeds) and works at k=8 (2/3), where PPO needed k=32 and failed at k=8 on every seed. It also learns faster: about 45k environment steps at k=16, against about 120k for PPO at k=32.
- **The replay buffer is the reason.** PPO uses each rollout once, so a few early successes are easily lost. PPO seeds with 10–23 early flag reaches never learned. SAC keeps every success in its buffer and trains on it repeatedly, and every SAC seed that reached the flag at all went on to solve the task. The one failure (k=8, seed 43) never reached the flag even once. This is the same advantage that let DQN, also replay-based, solve MountainCar in Assignment 3.
- **Results:** SAC with k=16 reached 100.2–101.7 steps, the best policy-gradient MountainCar agent and equal to Assignment 3's DQN (100.6 ± 12.8). SAC costs more compute per step than PPO. Our wall times (10–30 minutes per run) are inflated because 12 runs shared the CPU, but every run that succeeded had learned within about 25–70 seconds.
- **Video:** `Best_Videos/a4/followup/MountainCar-v0_sac_followup_fixedscale_repeat16_steps1000000_s42-episode-0.mp4` (91 steps), also on W&B in the run `…_sac_followup_fixedscale_repeat16_…_s42-video`.

#### A2C as in the lecture

For A2C we used the algorithm exactly as lecture 08 gives it (slides 49–53), with no RL Zoo changes: the 1-step advantage A = r + γV(s′) − V(s), actor loss −log π(a|s)·A, critic loss 0.5·A², separate actor and critic networks, Adam (lr 7e-4), raw (unnormalised) inputs and rewards, no gradient clipping and no entropy bonus. 16 environments are stepped together and averaged into one update, which is the synchronous part of A2C. The only addition is action repeat, which wraps the environment and leaves the algorithm unchanged. Code: `--algo a2c --lecture`. 3 seeds, 1M environment steps.

| Lecture A2C | Seeds that solved it | Training episodes reaching the flag | Test duration (100 episodes) | Training time |
| --- | --- | --- | --- | --- |
| No repeat | 0 / 3 | 0 in every seed | 200 ± 0 (0% solved) | ~4 min |
| Repeat k=16 | 0 / 3 | 31–43 of ~5,000, none after 92k steps | 200 ± 0 (0% solved) | ~50 s |
| Repeat k=32 | 0 / 3 | 132–165 of ~5,000 | 200 ± 0 (0% solved) | ~40 s |

![Lecture A2C action-repeat follow-up](results/a4_followup/mountaincar_followup_a2c_action_repeat.png)

**The lecture A2C does not solve MountainCar, even with action repeat.** Exploration was not the problem this time. With k=32 the lecture A2C reached the flag 45–65 times in its first 50,000 steps, about as often as the PPO seeds that went on to learn (59–64). It still did not learn from those successes. Every policy at k=16 and k=32 collapsed to "push right" in every state (policy entropy 0.000–0.001), which never reaches the flag.

**Which lecture choices cause the failure.** To find out, we added back the RL Zoo changes one at a time on seed 42 with k=32. This was a diagnostic only: one seed, not logged to W&B, results in `results/a4_followup/a2c_lecture_diagnostics/`.

| Lecture A2C (k=32, seed 42) plus | Training episodes reaching the flag | Test duration (100 episodes) |
| --- | --- | --- |
| nothing (lecture) | 165 / 5,032 | 200 ± 0 (0% solved) |
| input normalisation | 115 / 5,021 | 200 ± 0 (0%) |
| reward scaling | 104 / 5,021 | 200 ± 0 (0%) |
| gradient clipping | 300 / 5,072 | 200 ± 0 (0%) |
| RMSprop instead of Adam | 88 / 5,016 | 200 ± 0 (0%) |
| 5-step advantage | 2,062 / 5,564 | 200 ± 0 (0%) |
| input norm. + reward scaling + clipping (still 1-step) | 54 / 5,005 | 200 ± 0 (0%) |
| 5-step + reward scaling + clipping (no input norm.) | 2,985 / 5,863 | 139.7 ± 39.1 (100%) |
| 5-step + input norm. + clipping (no reward scaling) | 2,203 / 5,652 | 140.4 ± 41.8 (69%) |
| **5-step + input norm. + reward scaling** (no clipping) | 5,865 / 7,199 | **103.3 ± 11.6 (100%)** |
| 5-step + input norm. + reward scaling + clipping | 6,426 / 7,650 | 103.3 ± 11.6 (100%) |
| all of the above + RMSprop (the RL Zoo A2C) | 8,123 / 8,487 | 103.3 ± 11.6 (100%) |

- **The 1-step advantage is the main obstacle.** No version with the lecture's 1-step advantage learned, whatever else was added. A 1-step advantage depends completely on the critic's estimate V(s′). Early in training the critic has not yet learned that states near the flag are worth more, so a successful episode hardly changes the advantages and the policy gradient mostly follows critic error. With a 5-step advantage, the real rewards of 5 decisions enter the advantage directly. At k=32 that is most of a successful episode, so a success shows up straight away.
- **Normalisation is needed too.** The 5-step advantage alone reached the flag often during training but did not give a working greedy policy. Raw inputs (velocity about 20× smaller than position) and raw rewards (−32 per decision at k=32) make the updates badly scaled. Adding either normalisation gave a partial solution (69–100% solved, but about 140 steps), and adding both gave the full 103-step solution.
- **Clipping and the optimiser do not matter here.** Without clipping, or with Adam instead of RMSprop, the result was the same 103.3 ± 11.6.

So A2C *can* solve plain MountainCar with action repeat, but only with a multi-step advantage and normalised inputs and rewards, which are standard parts of practical A2C implementations but not of the lecture's version. These last results come from one seed and should be read as a diagnosis, not a measured success rate.

**Overall follow-up conclusion.** PPO and SAC solve plain MountainCar once each exploratory action lasts long enough to build momentum: 32 steps for PPO, 16 for SAC. The reward is never changed. For them, what decides the outcome is whether random exploration reaches the flag at all, and an off-policy method with a replay buffer (SAC, like DQN) gets more out of the few early successes than an on-policy one (PPO). The lecture's A2C shows that reaching the flag is necessary but not enough: with a 1-step advantage and raw inputs and rewards it reached the flag but could not learn from it.

---

## Overall conclusions

1. **Which model:** PPO is the best all-round choice. It is perfect on CartPole, matches DQN on Acrobot, trains in about 1.5 minutes, and is the most tolerant of bad hyperparameters. A2C is the fastest and does as well when tuned, but it is more sensitive to the learning rate. SAC learns from the fewest samples and gives the most consistent Acrobot agent, but costs about 8–12× more wall time.
2. **Compared with DQN/DDQN:** policy gradient wins on CartPole, ties on Acrobot, and loses on MountainCar. The difference comes from exploration: undirected stochastic policies work when random behaviour sometimes reaches the reward, and fail when it does not. The MountainCar follow-up confirms it: once each action was held for 32 steps (PPO) or 16 steps (SAC), so random behaviour sometimes reached the flag, both matched DQN (about 100–102 steps, 3 of 3 seeds). SAC needed less help because its replay buffer reuses the rare early successes, as DQN's does. The lecture's A2C failed even then: its 1-step advantage could not turn the early successes into learning.
3. **Tuning:** the discount factor depends on the task and transfers between assignments: γ=0.99 is the safe choice in all three environments. The learning rate depends on the algorithm and does not transfer exactly. lr=1e-5 is too small for a 100k-step budget in most cases: it failed everywhere on Acrobot, and on CartPole it worked only for SAC (γ=0.7 and 0.9) and PPO (γ=0.5).
