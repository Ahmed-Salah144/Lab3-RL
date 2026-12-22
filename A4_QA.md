# Assignment 4: answers to the questions

Branch `simplification`. Grid used everywhere: **γ ∈ {0.5, 0.7, 0.9} × lr ∈ {1e-3, 1e-4, 1e-5}** (9 points per model and environment), with 100 greedy test episodes per point. "Duration" means the test episode length in steps.

The answers rest on two data sets:

- **Part A: existing data.** The 81 grid runs already on W&B (projects `rl-lab4` and `rl-lab4-best`, groups `a4-sweep-<env>-<algo>`). **These runs were not produced by this branch.** They come from the original sweeps on the `lab4` branch (Dec 17), whose code differs from this branch's: PPO and the rollout buffer, SAC, the training loop and the sweep script have all changed since. They were also trained with a fixed budget of 100k environment steps per run (200k on MountainCar) instead of this branch's episode-based budget. Read Part A as results on the older code; Part B is the answer for this branch. The γ=0.99 runs from those sweeps are left out because γ=0.99 isn't in this branch's grid.
- **Part B: re-run on this branch.** All 9 sweeps re-run with this branch's code (`python -m scripts.sweep --env <env> --algorithm <algo> --episodes 500`), with training episodes scaled ×1, ×2 and ×4 for lr 1e-3, 1e-4 and 1e-5. W&B project `rl-lab4-selected`.

Assignment 3 reference numbers (DDQN, from the Assignment 3 report): CartPole 85.5 ± 31.3 steps (γ=0.99, lr=3e-4, 547 s), Acrobot 83.6 ± 19.1 steps (γ=0.99, lr=1e-3, 219 s), MountainCar 114.3 ± 7.8 steps (γ=0.99, lr=1e-3, 954 s).

Figures: `figures/a4_qa/<data>_<env>.png`, made by `python -m scripts.a4_qa_figures`.

---

# Part A: existing data

Wall times are noisy: the sweeps ran in parallel on one CPU, and some were resumed.

## CartPole-v1

Reward +1 per step; ends when the pole falls, or at 500 steps. **Longer is better.**

| Model     | Best γ | Best lr | Train time | Train episodes | Test duration   | Min–max | Grid points ≥ 475 | Mean train time per run |
| --------- | ------ | ------- | ---------- | -------------- | --------------- | ------- | ----------------- | ----------------------- |
| A2C       | 0.9    | 1e-3    | 56 s       | 647            | **500.0 ± 0.0** | 500–500 | 2 of 9            | 84 s                    |
| PPO       | 0.9    | 1e-4    | 81 s       | 442            | **500.0 ± 0.0** | 500–500 | 1 of 9            | 128 s                   |
| SAC       | 0.9    | 1e-5    | 660 s      | 1,391          | **500.0 ± 0.0** | 500–500 | 1 of 9            | 689 s                   |
| DDQN (A3) | 0.99   | 3e-4    | 547 s      | 700            | 85.5 ± 31.3     | 19–111  | –                 | –                       |

![CartPole test durations](figures/a4_qa/existing_CartPole-v1.png)

**1. Training time and performance.** All three models reach a perfect agent (500 steps in every test episode) at one grid point. They differ in cost: A2C and PPO need 1–2 minutes per 100k steps, while SAC needs about 11 minutes. SAC does a gradient step on 3 networks after every environment step; A2C and PPO update only once per rollout. A2C is the cheapest when its learning rate is right. PPO gets there in the fewest episodes (442).

**2. Stability.** The best agent of each model is perfectly stable (std 0, min = max = 500). Across the grid, many points are _consistently mediocre_ rather than unstable: for example A2C γ=0.7, lr=1e-3 gives 136.9 ± 5.4 and PPO γ=0.9, lr=1e-3 gives 211.3 ± 5.6. Each is a deterministic policy that balances for a while and then always drifts out. A2C is the most sensitive to the learning rate: lr=1e-5 never learned (23–46 steps). PPO is the most tolerant: all 9 points average above 200 steps.

**3. How well-suited is policy gradient?** Very well suited. CartPole gives a dense reward every step, a bad action shows its effect within a few steps, and there are only two actions. A softmax policy with a value baseline learns this directly and ends up as a perfect deterministic controller.

**4. Compared with DDQN.** All three policy-gradient models beat DDQN by a wide margin (500 against 85.5 ± 31.3). DDQN suffered catastrophic forgetting in Assignment 3, and none of the best policy-gradient agents did. A2C and PPO also trained in about a seventh to a tenth of DDQN's wall time. SAC took about as long as DDQN.

**5. Do the tuned values match Assignment 3?** Partly. Assignment 3's best γ was 0.99. Here the best γ is 0.9 for every model, which is the largest value in this grid, so both assignments favour the longest horizon available. On CartPole γ=0.9 (a horizon of about 10 steps) is already enough, because the pole falls within a few steps of a bad action. The learning rate doesn't transfer: Assignment 3 used 3e-4, and here A2C wants 1e-3, PPO 1e-4 and SAC 1e-5. The best learning rate depends on the update rule (rollout size, number of epochs, replay) more than on the task.

## Acrobot-v1

Reward −1 per step until the tip swings above the line; truncated at 500 steps. **Shorter is better**; 500 means it failed.

| Model     | Best γ | Best lr | Train time | Train episodes | Test duration              | Min–max | Grid points that never time out | Mean train time per run |
| --------- | ------ | ------- | ---------- | -------------- | -------------------------- | ------- | ------------------------------- | ----------------------- |
| A2C       | 0.9    | 1e-3    | 104 s      | 219            | 300.8 ± 105.8              | 161–500 | 0 of 9                          | 105 s                   |
| PPO       | 0.9    | 1e-4    | 87 s       | 287            | 313.1 ± 171.7              | 82–500  | 0 of 9                          | 129 s                   |
| SAC       | –      | –       | –          | –              | 500.0 ± 0.0 at every point | 500–500 | 0 of 9                          | 707 s                   |
| DDQN (A3) | 0.99   | 1e-3    | 219 s      | 1,000          | **83.6 ± 19.1**            | 64–170  | –                               | –                       |

![Acrobot test durations](figures/a4_qa/existing_Acrobot-v1.png)

**1. Training time and performance.** No model solves Acrobot reliably with this grid. A2C and PPO learn a partial swing-up at a few points (best about 300 steps on average), and SAC fails at all 9 points. Cost per run is the same as on CartPole: about 2 minutes for A2C and PPO, about 12 minutes for SAC.

**2. Stability.** Poor. The partly working agents have huge spreads (A2C 161–500, PPO 82–500): from some start states they swing up quickly, and from others they time out. Only 3 of 9 A2C points and 2 of 9 PPO points learned anything at all.

**3. How well-suited is policy gradient?** Suited, but only with a long horizon, and this grid doesn't have one. The reward is −1 every step, and a swing-up takes about 80 steps. With γ ≤ 0.9 the return looks only about 10 steps ahead, so every action's return is almost the same (with γ=0.5 it's about −2 whatever the agent does). The advantage is then close to 0 everywhere and the policy gradient has nothing to follow. The earlier sweep that also had γ=0.99 learned Acrobot with all three models (about 82–87 steps). So the failure here comes from the grid, not the models.

**4. Compared with DDQN.** DDQN wins clearly (83.6 ± 19.1 against about 300 at best), but it used γ=0.99.

**5. Do the tuned values match Assignment 3?** In direction, yes: the best grid point is the largest γ (0.9) for both A2C and PPO, which agrees with Assignment 3's γ=0.99. The learning rate matches for A2C (1e-3, as in Assignment 3) but not for PPO (1e-4). For SAC the tuning gives no answer, since every point failed.

## MountainCar-v0

Reward −1 per step until the car reaches the flag; truncated at 200 steps. **Shorter is better**; 200 means it failed.

| Model     | γ     | lr    | Mean train time per run | Train episodes | Train episodes reaching the flag | Test duration   |
| --------- | ----- | ----- | ----------------------- | -------------- | -------------------------------- | --------------- |
| A2C       | all 3 | all 3 | 163 s                   | 1,000          | **0 in all 9 runs**              | 200.0 ± 0.0     |
| PPO       | all 3 | all 3 | 245 s                   | 1,000          | **0 in all 9 runs**              | 200.0 ± 0.0     |
| SAC       | all 3 | all 3 | 1,383 s                 | 1,000          | **0 in all 9 runs**              | 200.0 ± 0.0     |
| DDQN (A3) | 0.99  | 1e-3  | 954 s                   | 800            | 491                              | **114.3 ± 7.8** |

![MountainCar test durations](figures/a4_qa/existing_MountainCar-v0.png)

**1. Training time and performance.** All 27 grid runs failed: no episode, in training or testing, reached the flag. SAC is again about 6× slower than A2C and PPO.

**2. Stability.** Every test episode lasted exactly 200 steps. That is a consistent failure, not a stable agent.

**3. How well-suited is policy gradient?** Not well suited in its basic form. Every episode that misses the flag scores exactly −200, so a random policy, which almost never reaches the flag, gets no signal about which actions help. The car needs about 100+ steps of rocking back and forth, which γ ≤ 0.9 can't credit anyway. Without an exploration bonus, the policy also turns deterministic early and stops exploring. The extra experiment below shows that a much longer horizon fixes this for PPO.

**4. Compared with DDQN.** DDQN wins (114.3 ± 7.8 steps, 100% solved, against 0%). Value-based agents get directed exploration for free: the Q-network starts near 0 while the true values are around −100, so unvisited states look better than visited ones, and a greedy agent keeps trying new states until it reaches the flag. A policy network has no such built-in optimism.

**5. Do the tuned values match Assignment 3?** The grid can't answer this: all 9 points tie at failure for every model. It agrees with Assignment 3 on one point: γ ≤ 0.95 can't solve MountainCar, because the horizon is shorter than the swing.

### Extra: can PPO or SAC solve MountainCar by changing only existing settings?

Only existing `RLConfig` values were changed; the code, the environment and the reward were not. Each run trained for 3,000 episodes (600k steps), followed by a 20-episode greedy test.

| Setting changes (rest default)                                                          | Seeds solved             | Greedy test                     |
| --------------------------------------------------------------------------------------- | ------------------------ | ------------------------------- |
| PPO γ=0.999, lr=3e-4, `n_steps`=4096, `ppo_epochs`=20                                   | **4 of 4** (seeds 42–45) | 19–20/20 solved, 104–132 steps  |
| PPO γ=0.999, lr=1e-3                                                                    | 2 of 4                   | 20/20 solved, 113 and 118 steps |
| PPO γ=0.999, lr=1e-3, `n_steps`=4096, `ppo_epochs`=20                                   | 1 of 1                   | 20/20 solved, 146 steps         |
| PPO γ=0.9999, lr=1e-3                                                                   | 1 of 1                   | 20/20 solved, 105 steps         |
| PPO γ=0.99 or 0.995 (8 combinations of lr, `n_steps`, epochs, clip ratio, network size) | 0                        | never reached the flag          |
| SAC γ=0.99/0.999, α=0.01–0.2, buffer 50k–100k, batch 128 (4 configs, 300k steps)        | 0                        | never reached the flag          |

The deciding setting is the discount factor. With γ=0.99, the reward for reaching the flag is discounted by about 0.99¹⁰⁰ ≈ 0.37 by the time it reaches the actions about 100 steps earlier that got the car there, too weak to stand out from noise. With γ=0.999 almost none of it is lost. Longer rollouts with more epochs make it reliable across seeds. The best result (104–132 steps) is close to DDQN's 114.3 ± 7.8. γ=0.999 is outside the assignment's grid, which is why the grid couldn't find it.

---

# Part B: re-run on this branch

_Running; this section is filled in when the 9 sweeps finish._
