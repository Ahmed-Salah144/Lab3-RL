# RL Assignment Report Notes

## Outcome Summary
- CartPole best: soft-update DQN 100-test mean `445.38 +/- 84.58` steps, a large improvement over the earlier `238.41 +/- 11.05`
- Acrobot: matched tests gave DQN `-79.88` reward / `80.88` steps and DDQN `-82.56` / `83.56`.
- MountainCar: 22-run sweep (DQN + DDQN, 5 hyperparameters × 3 values, 800 episodes, 100 tests each). Best DQN (baseline: gamma `.99`, decay `.99`, lr `.001`, buffer `50000`, batch `64`, hard frequency `200`, `64,64`) test mean `100.7 +/- 10.9` steps (reward about `-101.7`, 100% solved), matching the published SB3 agent's `-103.4`. Best DDQN (decay `.95`) `114.3 +/- 7.8`. 11/22 settings never solved it, and 2,000-episode reruns of the failed ones also failed.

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

**Setup.** No reward shaping: reward is −1 per step, and an episode is truncated at 200 steps. In the test charts, an episode length of **200 means the car never reached the flag**, and lower is better. All runs use seed 42 and a 64×64 MLP. They take 1 gradient step per environment step, use the Huber loss, and clip gradients at 10. ε starts at 1.0, is multiplied by `epsilon_decay` after each episode, and is floored at 0.01.

**Baseline** (found with an 8-run pilot): γ=0.99, ε-decay=0.99, lr=1e-3, replay buffer=50,000, batch=64, hard target update every 200 steps, 800 episodes. The sweep changes **one** hyperparameter at a time. Every trained agent is then tested for **100 greedy episodes** (ε=0, seeds 42…141). Runs are logged to W&B (project `rl-lab3`, group `mountaincar-sweep`).

The pilot showed why the earlier attempt (ε-decay 0.999, γ=0.97, lr=5e-3, buffer 10k, target update every 300) never learned. With ε-decay 0.999, ε was still 0.50 after 700 episodes, so the agent was close to random. A target update every 500 steps also failed (0/100 test episodes solved), while every 200 steps solved it.

Reproduce: `python -m scripts.mountaincar_experiments --stage sweep`, then `python -m scripts.mountaincar_report`.

**Results** (800 training episodes; test = 100 greedy episodes):

| Algorithm | Setting | Train time (s) | Train steps | First success (ep) | Train successes | Test mean steps | Test std | Test min | Test max | Test solved % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DQN | **baseline** | 710 | 138045 | 248 | 320 | **100.7** | 10.9 | 84 | 110 | 100% |
| DQN | gamma=0.95 | 832 | 160000 | - | 0 | 200.0 | 0.0 | 200 | 200 | 0% |
| DQN | gamma=0.999 | 796 | 153889 | 411 | 136 | 115.5 | **1.7** | 112 | 121 | 100% |
| DQN | epsilon_decay=0.95 | 734 | 142712 | 309 | 280 | 127.1 | 34.2 | 85 | 198 | 100% |
| DQN | epsilon_decay=0.995 | 823 | 160000 | - | 0 | 200.0 | 0.0 | 200 | 200 | 0% |
| DQN | learning_rate=0.0001 | 835 | 160000 | - | 0 | 200.0 | 0.0 | 200 | 200 | 0% |
| DQN | learning_rate=0.005 | 676 | 132372 | 205 | 458 | 125.5 | 37.0 | 85 | 200 | 98% |
| DQN | buffer_size=5000 | 504 | 149369 | 221 | 169 | **100.6** | 12.8 | 85 | 163 | 100% |
| DQN | buffer_size=200000 | 950 | 146147 | 248 | 244 | 148.3 | 40.0 | 109 | 200 | 63% |
| DQN | batch_size=32 | 794 | 160000 | - | 0 | 200.0 | 0.0 | 200 | 200 | 0% |
| DQN | batch_size=128 | 896 | 160000 | - | 0 | 200.0 | 0.0 | 200 | 200 | 0% |
| DDQN | baseline | 850 | 130726 | 233 | 468 | 127.3 | 28.9 | 85 | 177 | 100% |
| DDQN | gamma=0.95 | 1177 | 160000 | - | 0 | 200.0 | 0.0 | 200 | 200 | 0% |
| DDQN | gamma=0.999 | 1187 | 159907 | 422 | 5 | 200.0 | 0.0 | 200 | 200 | 0% |
| DDQN | epsilon_decay=0.95 | 954 | 125536 | 140 | 491 | **114.3** | 7.8 | 85 | 124 | 100% |
| DDQN | epsilon_decay=0.995 | 1189 | 160000 | - | 0 | 200.0 | 0.0 | 200 | 200 | 0% |
| DDQN | learning_rate=0.0001 | 1178 | 157102 | 377 | 89 | 185.9 | 19.2 | 157 | 200 | 36% |
| DDQN | learning_rate=0.005 | 1211 | 160000 | - | 0 | 200.0 | 0.0 | 200 | 200 | 0% |
| DDQN | buffer_size=5000 | 888 | 159881 | 750 | 4 | 200.0 | 0.0 | 200 | 200 | 0% |
| DDQN | buffer_size=200000 | 1296 | 142072 | 233 | 304 | 188.7 | 32.9 | 88 | 200 | 12% |
| DDQN | batch_size=32 | 1178 | 160000 | - | 0 | 200.0 | 0.0 | 200 | 200 | 0% |
| DDQN | batch_size=128 | 1188 | 142259 | 299 | 282 | 164.4 | 32.3 | 113 | 200 | 63% |

"Train successes" counts the training episodes (out of 800) in which the car reached the flag.

### 1. DQN vs DDQN: training time/performance

- **Training time.** At the baseline, DQN trained in 710 s and DDQN in 850 s. Part of the gap is that DDQN does an extra forward pass of the online network to choose the next action. The other part is that the DDQN runs shared the CPU with more processes. On the same 160k-step budget, the per-step cost is therefore roughly 10–20% higher for DDQN. Measured in *episodes*, both start learning at the same time: the first success came at episode 248 for DQN and 233 for DDQN. Wall time per run is dominated by episode length. A run that solves the task finishes episodes in about 100 steps instead of 200, so successful runs train faster (the DQN buffer=5,000 run took 504 s).
- **Performance.** At the baseline, DQN tested better: **100.7 ± 10.9** steps against **127.3 ± 28.9** for DDQN. Both solved 100% of test episodes. DQN was also more robust across the sweep. **5 of 11** DQN settings solved at least 98% of test episodes, compared with **2 of 11** for DDQN (baseline and ε-decay 0.95). DDQN's best setting (ε-decay 0.95: 114.3 ± 7.8) is still competitive.
- **Why DDQN doesn't help here.** DDQN fixes the *over*-estimation that comes from the max operator. In MountainCar, every reward is −1 until the flag, and the network starts with Q≈0. Overestimated Q-values for states the agent hasn't visited act as optimism that drives exploration. DQN's larger max-bias keeps that optimism alive for longer. DDQN's more conservative targets lose it sooner, which makes the sparse goal signal harder to discover and spread. This is the opposite of CartPole/Acrobot, where the bias mostly makes training unstable.

### 2. Stability: test-duration figures

![Baseline DQN vs DDQN](results/mountaincar/baseline_dqn_vs_ddqn.png)

- The **trained greedy agents are deterministic**, so the spread in the test charts comes entirely from the random start position (x ∈ [−0.6, −0.4]). The DQN baseline switches between two "modes": about 85–90 steps when it starts on the left, where one swing is enough, and about 110 steps when it needs an extra back-swing. Its worst test episode took 110 steps. DDQN shows the same two modes, but its second mode is slower (140–177 steps).
- The most **stable** agent is DQN with γ=0.999 (115.5 ± 1.7, range 112–121). It learned a single, uniform swing strategy.
- **Training** is far less stable than testing. The DQN baseline climbed to about −140 by episode 450, **collapsed** to about −185 around episode 520, then recovered to about −110 (see the training-reward panel). DDQN rose more smoothly but oscillated between −130 and −160. These collapses are typical of DQN on sparse tasks. Once the agent keeps succeeding, the buffer fills with successful transitions, the Q-values for failing states drift, and the policy briefly unlearns. This is why the checkpoint is taken at a fixed episode count, and why final results depend on when training stops.
- Partly solved agents are **unstable at test time**. Examples are DQN buffer=200k (63% solved, std 40) and DDQN batch=128 (63%, std 32): they solve from some start positions and fail completely from others.

### 3. Hyperparameter effects

**Discount factor γ** (0.95 / 0.99 / 0.999):

![gamma](results/mountaincar/effect_gamma.png)

- With γ=0.95 neither algorithm ever reached the flag (0 successes in 800 episodes). The effective horizon of 1/(1−γ) is about 20 steps, but a solution needs about 100 steps of swinging. The reward at the flag also never appears in the buffer, so no amount of tuning can bootstrap it.
- γ=0.99 (horizon about 100) worked for both.
- γ=0.999 gave DQN its most consistent policy (std 1.7), but it learned later (first success at episode 411). DDQN with γ=0.999 found the flag only 5 times and didn't converge within 800 episodes. With a long horizon the Q-targets are large (about −1/(1−γ) = −1,000) and slow to settle.

**ε-decay rate** (0.95 / 0.99 / 0.995 per episode):

![epsilon decay](results/mountaincar/effect_epsilon_decay.png)

- The rate decides how many episodes are spent exploring. ε reaches its 0.01 floor after about 90 episodes with 0.95, about 460 with 0.99, and about 920 with 0.995.
- With 0.995, both algorithms were still mostly random at episode 800 and never succeeded.
- 0.95 was the best DDQN setting (114 ± 7.8, first success at episode 140) and a good DQN setting (127 ± 34). This seems surprising, but in MountainCar random actions don't help much: random dithering almost never builds enough momentum. Exploration here comes mainly from the optimistic Q≈0 initialisation, which makes a *greedy* agent try new states systematically.

**Learning rate** (1e-4 / 1e-3 / 5e-3):

![learning rate](results/mountaincar/effect_learning_rate.png)

- 1e-4 is too slow: DQN never solved it, and DDQN reached 36% solved, 186 ± 19.
- 1e-3 is the reliable choice for both.
- 5e-3 split the algorithms. DQN learned *fastest* (first success at episode 205, 458 successes, 98% solved), while DDQN never succeeded. A large step size amplifies the noise in the bootstrapped targets. DQN's optimistic bias still pushed it to the goal, but DDQN's targets became unstable before the goal signal could spread back.

**Replay buffer size** (5,000 / 50,000 / 200,000):

![buffer size](results/mountaincar/effect_buffer_size.png)

- For DQN, a small buffer of 5,000 (about 25 episodes) did as well as the baseline (100.6 ± 12.8) and gave the fastest training (504 s). It forgets the hundreds of failed episodes quickly and trains on recent, successful data.
- For DDQN, the same small buffer failed (0%). Once the rare successes left the buffer, DDQN's conservative targets couldn't hold on to them.
- A very large buffer of 200,000 (larger than the whole run) dilutes the few successful transitions with old failures. It slowed both algorithms (DQN 63% solved, DDQN 12%).
- The medium buffer of 50,000 was the most robust choice.

**Batch size** (32 / 64 / 128):

![batch size](results/mountaincar/effect_batch_size.png)

- Batch size 32 failed for both algorithms. Each update rarely sees a goal transition, so the gradients are noisy and the goal value doesn't spread.
- 128 failed for DQN within 800 episodes (0 successes, with the same seed) and only partly worked for DDQN (63% solved, 164 ± 32).
- 64 worked best for both.
- The batch size changes how much learning each step does and the exploration trajectory (with a fixed seed, a different trajectory means different "lucky" first successes). Because of that, batch-size results here are partly *luck in finding the flag the first time*. This is a fundamental weakness on MountainCar, discussed in section 4.

**Overall best setup:** the **DQN baseline** (γ=0.99, ε-decay 0.99, lr=1e-3, buffer 50k, batch 64, target update every 200) with 100.7 ± 10.9 test steps, about −101.7 reward. DQN with buffer 5,000 is equivalent and trains faster. For comparison, the published RL-Zoo DQN agent reports −103.4 ± 7.5 ([sb3/dqn-MountainCar-v0](https://huggingface.co/sb3/dqn-MountainCar-v0)). The best DDQN setup is ε-decay 0.95: 114.3 ± 7.8.

**Extended training and a published configuration.** We checked whether the failed settings only needed more time by rerunning every DQN setting that solved 0% of test episodes for **2,000 episodes** (2.5× the budget). We also ran the published RL-Zoo DQN hyperparameters ([sgoodfriend/dqn-MountainCar-v0](https://huggingface.co/sgoodfriend/dqn-MountainCar-v0)): γ=0.98, lr=4e-3, buffer 10k, batch 128, target update every 600, 256×256 network, ε→0.07 over about 120 episodes.

| Run | Episodes | Train successes | Test mean steps | Test solved % |
| --- | --- | --- | --- | --- |
| DQN gamma=0.95 | 2000 | 0 | 200.0 | 0% |
| DQN epsilon_decay=0.995 | 2000 | 0 | 200.0 | 0% |
| DQN learning_rate=0.0001 | 2000 | 0 | 200.0 | 0% |
| DQN batch_size=32 | 2000 | 0 | 200.0 | 0% |
| DQN batch_size=128 | 2000 | 0 | 200.0 | 0% |
| DDQN, 6 failed settings (stopped early for time) | ~250 | 0 | – | – |
| DQN, published RL-Zoo config | 800 | 0 | 200.0 | 0% |
| DDQN, published RL-Zoo config | 800 | 0 | 200.0 | 0% |

- **More episodes did not help.** None of the five failed DQN settings reached the flag even once in 2,000 episodes. This is the key property of MountainCar with ε-greedy DQN: if the agent hasn't found the goal by the time ε reaches its floor (about episode 920 for ε-decay 0.995), the greedy policy keeps repeating the same failing behaviour, and the buffer never contains a goal transition to learn from.
- **Training length matters less than *whether* the first success happens while ε is still high and the Q-values are still optimistic.** That is decided by γ, ε-decay, lr, batch and buffer together.
- **Tuned hyperparameters don't transfer between implementations.** The published configuration, which scores −103 in Stable-Baselines3, never succeeded here. SB3 trains every 16 steps with 8 gradient steps, uses a 1,000-step warm-up, and decays ε linearly. Our agent instead takes one gradient step per environment step and decays ε per episode. The same numbers therefore mean a different learning process.

**Videos** of the greedy agents are in W&B, project `rl-lab3`: run `MountainCar-v0_dqn_sweep_baseline-video` (best DQN) and run `MountainCar-v0_ddqn_sweep_epsilon_decay-0.95-video` (best DDQN), under the `video/agent` panel.

### 4. Suitability

DQN/DDQN can solve MountainCar: our best agents reach the flag in 100% of 100 test episodes, at about 100 steps each, matching published baselines. But the algorithms are **poorly suited** to this problem, and the sweep shows why:

1. **Sparse reward plus undirected exploration.** ε-greedy exploration almost never reaches the flag by chance, because only a coordinated swing does. Learning depends on the first lucky success (episodes 140–750 here, or never). Until then the loss carries no useful information. 11 of the 22 sweep runs solved 0% of test episodes, and 9 of them never reached the flag even once during training. Training 2.5× longer did not rescue any of them, and neither did a published tuned configuration. Also, the hyperparameter → outcome relationship is noisy because that first success is close to random.
2. **Sensitive to every hyperparameter.** One change, such as γ=0.95, batch=32, lr=1e-4, or ε-decay=0.995, turns a 100%-solving agent into a 0% one. CartPole is much more forgiving.
3. **Training instability.** Performance collapses during training even after the task is solved, as in the DQN baseline around episode 500, so the final agent depends on when training stops.
4. **DDQN's main advantage becomes a disadvantage.** Removing the overestimation bias removes the optimism that was helping exploration.

Methods better suited to this problem add directed exploration or reward information: reward shaping (for example, a reward for height or velocity), count-based or curiosity bonuses, noisy networks, optimistic initialisation, or prioritized replay (which replays the rare goal transitions more often). A continuous-control method on MountainCarContinuous is another option. With any of these, the task is usually solved reliably within 100–200 episodes.
