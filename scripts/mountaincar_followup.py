"""Follow-up experiment: can A2C / PPO solve plain MountainCar-v0 with a better training setup?

The reward and the environment are left untouched. What changes, following the RL Baselines3 Zoo
MountainCar-v0 configurations:
  * observations are normalised with a running mean and std (velocity is ~20x smaller than position),
  * 16 environments are stepped in parallel,
  * 1M environment steps, gamma 0.99, no entropy bonus.

Train and test one agent:
    python -m scripts.mountaincar_followup --algo ppo --seed 42
A2C exactly as in lecture 08 (1-step advantage, raw inputs/rewards), with action repeat:
    python -m scripts.mountaincar_followup --algo a2c --lecture --action-repeat 32 --seed 42
Summarise every finished run:
    python -m scripts.mountaincar_followup --summarize
"""

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from agents.factory import make_agent
from agents.rollout_buffer import RolloutBatch
from config.defaults import RLConfig
from training.env_utils import seed_everything
from training.tracking import finish_wandb, log_metrics, start_wandb

ENV_NAME = "MountainCar-v0"
OUT_DIR = Path("results") / "a4_followup"
CKPT_DIR = Path("checkpoints") / "a4_followup"
WANDB_PROJECT = "rl-lab4"

# RL Zoo hyperparameters (A2C keeps the Zoo's RMSprop optimiser; see make_config).
ALGO_SETTINGS = {
    "ppo": dict(learning_rate=3e-4, n_steps=16, gae_lambda=0.98, ppo_epochs=4, minibatch_size=64),
    "a2c": dict(learning_rate=7e-4, n_steps=5, gae_lambda=1.0),
}


class RunningNorm:
    """Running mean/variance of observations (parallel Welford update), as in SB3's VecNormalize."""

    def __init__(self, dim: int, clip: float = 10.0, eps: float = 1e-8):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4
        self.clip = clip
        self.eps = eps

    def update(self, batch: np.ndarray) -> None:
        batch_mean, batch_var, batch_count = batch.mean(axis=0), batch.var(axis=0), batch.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean = self.mean + delta * batch_count / total
        m2 = self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / total
        self.var = m2 / total
        self.count = total

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return np.clip((obs - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip).astype(np.float32)

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": self.count}


def make_config(algo: str, seed: int) -> RLConfig:
    return RLConfig(
        env=ENV_NAME,
        algorithm=algo,
        gamma=0.99,
        hidden_sizes=(64, 64),
        entropy_coef=0.0,
        value_coef=0.5,
        pg_max_grad_norm=0.5,
        target_kl=None,
        seed=seed,
        wandb_project=WANDB_PROJECT,
        device="cpu",
        **ALGO_SETTINGS[algo],
    )


def compute_gae(rewards, values, dones, bootstraps, last_values, gamma, lam):
    """All arrays are (T, N). `bootstraps[t]` is V(final state) after a truncation, 0 after termination."""
    steps = rewards.shape[0]
    advantages = np.zeros_like(rewards)
    carried = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(steps)):
        following = last_values if t == steps - 1 else values[t + 1]
        next_value = np.where(dones[t], bootstraps[t], following)
        carried = np.where(dones[t], 0.0, carried)
        delta = rewards[t] + gamma * next_value - values[t]
        carried = delta + gamma * lam * carried
        advantages[t] = carried
    return advantages, advantages + values


class IdentityNorm(RunningNorm):
    """No input normalisation (mean 0, std 1, never updated): the raw position and velocity go to the network."""

    def update(self, batch: np.ndarray) -> None:
        pass


def train(algo: str, seed: int, total_steps: int, n_envs: int, use_wandb: bool, norm_reward: bool = False,
          action_repeat: int = 1, lecture: bool = False,
          lecture_add: tuple[str, ...] = ()) -> Path:
    """`action_repeat` k: the agent picks an action every k environment steps and holds it (frame skip).
    The environment and its reward are unchanged; one agent transition sums the k rewards."""
    torch.set_num_threads(1)
    seed_everything(seed)
    config = make_config(algo, seed)
    config.total_timesteps = total_steps
    if lecture:
        # A2C exactly as in lecture 08 (slides 49-53): 1-step advantage A = r + gamma*V(s') - V(s),
        # actor loss -log pi(a|s) * A, critic loss 0.5 * A^2, Adam, raw inputs and rewards, no clipping, no entropy.
        if algo != "a2c":
            raise ValueError("--lecture is only defined for A2C")
        config.n_steps = 1
        config.gae_lambda = 1.0
        config.pg_max_grad_norm = float("inf")
        norm_reward = "rnorm" in lecture_add  # diagnostic: add back one non-lecture change at a time
        if "clip" in lecture_add:
            config.pg_max_grad_norm = 0.5
        if "nstep5" in lecture_add:
            config.n_steps = 5
    tag = ("lecture" + "".join(f"+{x}" for x in lecture_add) if lecture else "norm_rnorm" if norm_reward else "norm") + (
        f"_repeat{action_repeat}" if action_repeat > 1 else "")
    run_name = f"{ENV_NAME}_{algo}_followup_{tag}_env{n_envs}_steps{total_steps}_s{seed}"
    envs = [gym.make(ENV_NAME) for _ in range(n_envs)]
    agent = make_agent(config, 2, 3)
    if algo == "a2c" and (not lecture or "rmsprop" in lecture_add):  # the lecture version keeps Adam
        params = list(agent.actor.parameters()) + list(agent.critic.parameters())
        agent.optimizer = torch.optim.RMSprop(params, lr=config.learning_rate, alpha=0.99, eps=1e-5)
    norm = IdentityNorm(2) if lecture and "obsnorm" not in lecture_add else RunningNorm(2)
    # Reward scaling as in SB3 VecNormalize: divide by the running std of the discounted return.
    # The reward itself is unchanged (logged and tested on raw values); only the learning signal is rescaled.
    ret_norm = RunningNorm(1)
    disc_return = np.zeros(n_envs)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    group = f"a4-followup-{ENV_NAME}-{algo}" + ("-rnorm" if norm_reward else "")
    if action_repeat > 1:
        group = f"a4-followup-{ENV_NAME}-{algo}-repeat{action_repeat}"
    if lecture:
        group = f"a4-followup-{ENV_NAME}-a2c-lecture" + (f"-repeat{action_repeat}" if action_repeat > 1 else "")
    run = start_wandb(config, run_name, group) if use_wandb else None

    raw_obs = np.stack([env.reset(seed=seed * 1000 + i)[0] for i, env in enumerate(envs)])
    norm.update(raw_obs)
    ep_reward = np.zeros(n_envs)
    ep_len = np.zeros(n_envs, dtype=int)
    episode = 0
    successes = 0
    first_success = None
    recent: list[float] = []
    started = time.perf_counter()
    steps_done = 0
    csv_path = OUT_DIR / f"{run_name}_train.csv"
    fields = ("episode", "reward", "episode_length", "moving_average_reward", "successes", "total_steps",
              "training_wall_time")

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fields)
            writer.writeheader()
            while steps_done < total_steps:  # counts environment steps, not agent decisions
                T = config.n_steps
                b_obs = np.zeros((T, n_envs, 2), dtype=np.float32)
                b_act = np.zeros((T, n_envs), dtype=np.int64)
                b_logp = np.zeros((T, n_envs), dtype=np.float32)
                b_val = np.zeros((T, n_envs), dtype=np.float32)
                b_rew = np.zeros((T, n_envs), dtype=np.float32)
                b_done = np.zeros((T, n_envs), dtype=bool)
                b_boot = np.zeros((T, n_envs), dtype=np.float32)
                for t in range(T):
                    obs = norm(raw_obs)
                    with torch.no_grad():
                        obs_t = torch.as_tensor(obs)
                        dist = torch.distributions.Categorical(logits=agent.actor(obs_t))
                        actions = dist.sample()
                        b_logp[t] = dist.log_prob(actions).numpy()
                        b_val[t] = agent.critic(obs_t).squeeze(1).numpy()
                    b_obs[t] = obs
                    b_act[t] = actions.numpy()
                    next_raw = np.empty_like(raw_obs)
                    truncated_final: dict[int, np.ndarray] = {}
                    for i, env in enumerate(envs):
                        r = 0.0
                        for _ in range(action_repeat):
                            o, r_step, term, trunc, _ = env.step(int(b_act[t, i]))
                            r += r_step
                            ep_len[i] += 1
                            steps_done += 1
                            if term or trunc:
                                break
                        b_rew[t, i] = r
                        ep_reward[i] += r
                        if term or trunc:
                            b_done[t, i] = True
                            if trunc and not term:
                                truncated_final[i] = o
                            episode += 1
                            solved = bool(term)
                            if solved:
                                successes += 1
                                first_success = first_success or episode
                            recent = (recent + [ep_reward[i]])[-100:]
                            row = {
                                "episode": episode,
                                "reward": float(ep_reward[i]),
                                "episode_length": int(ep_len[i]),
                                "moving_average_reward": float(np.mean(recent)),
                                "successes": successes,
                                "total_steps": steps_done,
                                "training_wall_time": time.perf_counter() - started,
                            }
                            writer.writerow(row)
                            log_metrics(run, row)
                            if episode % 200 == 0:
                                print(f"[{algo} s{seed}] steps {row['total_steps']:>8} ep {episode:>5} "
                                      f"avg100 {row['moving_average_reward']:7.1f} flag reached {successes}",
                                      flush=True)
                            ep_reward[i] = 0.0
                            ep_len[i] = 0
                            o, _ = env.reset()
                        next_raw[i] = o
                    if truncated_final:
                        idx = list(truncated_final)
                        with torch.no_grad():
                            final = torch.as_tensor(norm(np.stack([truncated_final[i] for i in idx])))
                            b_boot[t, idx] = agent.critic(final).squeeze(1).numpy()
                    raw_obs = next_raw
                    norm.update(raw_obs)
                    if norm_reward:
                        disc_return = disc_return * config.gamma + b_rew[t]
                        ret_norm.update(disc_return[:, None])
                        b_rew[t] = np.clip(b_rew[t] / np.sqrt(ret_norm.var[0] + 1e-8), -10, 10)
                        disc_return[b_done[t]] = 0.0
                with torch.no_grad():
                    last_values = agent.critic(torch.as_tensor(norm(raw_obs))).squeeze(1).numpy()
                adv, ret = compute_gae(b_rew, b_val, b_done, b_boot, last_values, config.gamma, config.gae_lambda)
                batch = RolloutBatch(
                    states=torch.as_tensor(b_obs.reshape(-1, 2)),
                    actions=torch.as_tensor(b_act.reshape(-1)),
                    log_probs=torch.as_tensor(b_logp.reshape(-1)),
                    advantages=torch.as_tensor(adv.reshape(-1)),
                    returns=torch.as_tensor(ret.reshape(-1)),
                )
                agent.update(batch)

        wall = time.perf_counter() - started
        ckpt = CKPT_DIR / f"{run_name}.pt"
        torch.save(
            {"actor_state_dict": agent.actor.state_dict(), "critic_state_dict": agent.critic.state_dict(),
             "config": asdict(config), "obs_norm": norm.state(), "action_repeat": action_repeat,
             "state_dim": 2, "action_dim": 3},
            ckpt,
        )
        print(f"[{algo} s{seed}] trained {steps_done} steps in {wall:.0f} s; flag reached in {successes} of "
              f"{episode} training episodes (first at episode {first_success})", flush=True)
        test(agent, norm, run_name, seed, run, wall, successes, episode, first_success, action_repeat)
        return ckpt
    finally:
        for env in envs:
            env.close()
        finish_wandb(run)


def train_sac(seed: int, total_steps: int, action_repeat: int, use_wandb: bool) -> Path:
    """Discrete SAC (agents/sac.py, unchanged) on one environment with action repeat.

    Inputs are scaled to [-1, 1] with the observation space's fixed bounds (a running normaliser would change
    the meaning of states already in the replay buffer). Each agent transition stores the k summed rewards
    divided by k, which rescales the reward without changing it; logs and tests use the raw -1 per step.
    """
    torch.set_num_threads(1)
    seed_everything(seed)
    config = RLConfig(
        env=ENV_NAME, algorithm="sac", gamma=0.99, learning_rate=3e-4, hidden_sizes=(64, 64), buffer_size=100_000,
        batch_size=256, sac_start_steps=1000, sac_update_every=1, target_update_tau=0.005, seed=seed,
        wandb_project=WANDB_PROJECT, device="cpu", total_timesteps=total_steps,
    )
    run_name = f"{ENV_NAME}_sac_followup_fixedscale_repeat{action_repeat}_steps{total_steps}_s{seed}"
    env = gym.make(ENV_NAME)
    agent = make_agent(config, 2, 3)
    norm = RunningNorm(2)  # used as a fixed scaler: centre and half-range of the observation bounds
    low, high = env.observation_space.low.astype(np.float64), env.observation_space.high.astype(np.float64)
    norm.mean, norm.var = (low + high) / 2, ((high - low) / 2) ** 2
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    run = start_wandb(config, run_name, f"a4-followup-{ENV_NAME}-sac-repeat{action_repeat}") if use_wandb else None
    fields = ("episode", "reward", "episode_length", "moving_average_reward", "successes", "total_steps",
              "training_wall_time")
    episode = successes = steps_done = decisions = 0
    first_success = None
    recent: list[float] = []
    started = time.perf_counter()
    try:
        with (OUT_DIR / f"{run_name}_train.csv").open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fields)
            writer.writeheader()
            obs, _ = env.reset(seed=seed * 1000)
            ep_reward, ep_len = 0.0, 0
            while steps_done < total_steps:
                state = norm(obs)
                decisions += 1
                action = int(env.action_space.sample()) if decisions <= config.sac_start_steps else agent.act(state)
                reward = 0.0
                for _ in range(action_repeat):
                    obs, r, term, trunc, _ = env.step(action)
                    reward += r
                    ep_len += 1
                    steps_done += 1
                    if term or trunc:
                        break
                ep_reward += reward
                agent.replay_buffer.store(state, action, reward / action_repeat, norm(obs), bool(term))
                if decisions > config.sac_start_steps:
                    agent.train_step()
                if not (term or trunc):
                    continue
                episode += 1
                if term:
                    successes += 1
                    first_success = first_success or episode
                recent = (recent + [ep_reward])[-100:]
                row = {"episode": episode, "reward": ep_reward, "episode_length": ep_len,
                       "moving_average_reward": float(np.mean(recent)), "successes": successes,
                       "total_steps": steps_done, "training_wall_time": time.perf_counter() - started}
                writer.writerow(row)
                log_metrics(run, row)
                if episode % 200 == 0:
                    print(f"[sac k{action_repeat} s{seed}] steps {steps_done:>8} ep {episode:>5} "
                          f"avg100 {row['moving_average_reward']:7.1f} flag reached {successes}", flush=True)
                obs, _ = env.reset()
                ep_reward, ep_len = 0.0, 0
        wall = time.perf_counter() - started
        ckpt = CKPT_DIR / f"{run_name}.pt"
        torch.save({"actor_state_dict": agent.actor.state_dict(), "config": asdict(config),
                    "obs_norm": norm.state(), "action_repeat": action_repeat, "state_dim": 2, "action_dim": 3}, ckpt)
        print(f"[sac k{action_repeat} s{seed}] trained {steps_done} steps in {wall:.0f} s; flag reached in "
              f"{successes} of {episode} training episodes (first at episode {first_success})", flush=True)
        test(agent, norm, run_name, seed, run, wall, successes, episode, first_success, action_repeat)
        return ckpt
    finally:
        env.close()
        finish_wandb(run)


def test(agent, norm, run_name, seed, run, wall, successes, episodes, first_success, action_repeat=1, n_tests=100):
    """100 greedy episodes (seeds 42..141, as in the other tests) with the normaliser frozen."""
    env = gym.make(ENV_NAME)
    lengths = []
    with (OUT_DIR / f"{run_name}_eval.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("episode", "reward", "episode_length"))
        writer.writeheader()
        for k in range(n_tests):
            length = play_greedy_episode(env, agent.actor, norm, action_repeat, seed=42 + k)
            lengths.append(length)
            writer.writerow({"episode": k + 1, "reward": -length, "episode_length": length})
            log_metrics(run, {"eval/episode_length": length, "eval/reward": -length})
    env.close()
    lengths_arr = np.array(lengths)
    summary = {
        "run": run_name,
        "train_wall_time_s": round(wall, 1),
        "train_episodes": episodes,
        "train_successes": successes,
        "first_success_episode": first_success,
        "test_mean_steps": float(lengths_arr.mean()),
        "test_std_steps": float(lengths_arr.std()),
        "test_min": int(lengths_arr.min()),
        "test_max": int(lengths_arr.max()),
        "test_solved_pct": float((lengths_arr < 200).mean() * 100),
    }
    (OUT_DIR / f"{run_name}_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if run is not None:
        run.summary.update({f"eval/{k}": v for k, v in summary.items() if k != "run"})
    print(f"[test] {run_name}: {summary['test_mean_steps']:.1f} +/- {summary['test_std_steps']:.1f} steps, "
          f"solved {summary['test_solved_pct']:.0f}%", flush=True)


def play_greedy_episode(env, actor, norm, action_repeat: int, seed: int) -> int:
    """Run one greedy episode (most likely action, held for `action_repeat` steps); returns its length."""
    obs, _ = env.reset(seed=seed)
    length = 0
    while True:
        with torch.no_grad():
            action = int(actor(torch.as_tensor(norm(obs[None]))).argmax(dim=1).item())
        for _ in range(action_repeat):
            obs, _, term, trunc, _ = env.step(action)
            length += 1
            if term or trunc:
                return length


def record_video(ckpt_path: Path, use_wandb: bool = True, seed: int = 42) -> None:
    """Record one greedy test episode of a saved follow-up agent to Best_Videos/a4/followup/ (and W&B)."""
    from agents.q_network import QNetwork

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = RLConfig(**{k: v for k, v in ckpt["config"].items() if k in RLConfig.__dataclass_fields__})
    actor = QNetwork(2, 3, tuple(config.hidden_sizes))
    actor.load_state_dict(ckpt["actor_state_dict"])
    norm = RunningNorm(2)
    norm.mean, norm.var = np.array(ckpt["obs_norm"]["mean"]), np.array(ckpt["obs_norm"]["var"])
    video_dir = Path("Best_Videos") / "a4" / "followup"
    env = gym.wrappers.RecordVideo(gym.make(ENV_NAME, render_mode="rgb_array"), video_folder=str(video_dir),
                                   episode_trigger=lambda _: True, name_prefix=ckpt_path.stem)
    length = play_greedy_episode(env, actor, norm, ckpt.get("action_repeat", 1), seed)
    env.close()
    videos = sorted(video_dir.glob(f"{ckpt_path.stem}-episode-*.mp4"))
    print(f"Recorded {ckpt_path.stem}: {length} steps -> {videos[-1] if videos else 'no file'}")
    if use_wandb and videos:
        run = start_wandb(config, f"{ckpt_path.stem}-video")
        if run is not None:
            import wandb

            run.log({"video/agent": wandb.Video(str(videos[-1]), format="mp4"), "video/episode_length": length})
            finish_wandb(run)


def plot(algo: str = "ppo") -> None:
    """Training curves and test durations of the follow-up runs of one algorithm (PPO k=1 means no repeat)."""
    import re

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if algo == "sac":
        configs = [(f"k={k}", f"sac_followup_fixedscale_repeat{k}_") for k in (4, 8, 16, 32)]
        title = "MountainCar-v0 follow-up: discrete SAC with fixed input scaling, 1 env, 1M steps"
    elif algo == "a2c":
        configs = [("k=1 (no repeat)", "a2c_followup_lecture_env")] + [
            (f"k={k}", f"a2c_followup_lecture_repeat{k}_") for k in (16, 32)]
        title = "MountainCar-v0 follow-up: A2C as in lecture 08 (1-step advantage, raw inputs and rewards), 16 envs, 1M steps"
    else:
        configs = [("k=1 (no repeat)", "ppo_followup_norm_rnorm_env")] + [
            (f"k={k}", f"ppo_followup_norm_rnorm_repeat{k}_") for k in (4, 8, 16, 32)]
        title = "MountainCar-v0 follow-up: PPO with normalised inputs and rewards, 16 envs, 1M steps"
    fig, axes = plt.subplots(2, len(configs), figsize=(4 * len(configs), 7), sharey="row")
    colors = {"42": "#1f77b4", "43": "#ff7f0e", "44": "#2ca02c"}
    for col, (label, key) in enumerate(configs):
        for path in sorted(OUT_DIR.glob(f"*{key}*_train.csv")):
            seed = re.search(r"_s(\d+)_train", path.name).group(1)
            rows = list(csv.DictReader(path.open(encoding="utf-8")))
            steps = [int(r["total_steps"]) for r in rows]
            avg = [float(r["moving_average_reward"]) for r in rows]
            axes[0, col].plot(steps, avg, color=colors[seed], label=f"seed {seed}")
            eval_path = OUT_DIR / path.name.replace("_train", "_eval")
            if not eval_path.exists():  # run stopped before its test
                axes[1, col].text(0.5, 0.5, "stopped before test", ha="center", transform=axes[1, col].transAxes)
                continue
            eval_rows = list(csv.DictReader(eval_path.open(encoding="utf-8")))
            lengths = [int(r["episode_length"]) for r in eval_rows]
            axes[1, col].plot(range(1, len(lengths) + 1), lengths, ".", color=colors[seed], label=f"seed {seed}")
        axes[0, col].set_title(f"{algo.upper()}, action repeat {label}")
        axes[0, col].set_xlabel("environment steps")
        axes[1, col].set_xlabel("test episode")
        axes[1, col].set_ylim(0, 210)
    axes[0, 0].set_ylabel("training reward, 100-episode moving average")
    axes[1, 0].set_ylabel("test episode duration (steps; 200 = failed)")
    axes[0, 0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    out = OUT_DIR / f"mountaincar_followup_{algo}_action_repeat.png"
    fig.savefig(out, dpi=110)
    print(f"Saved {out}")


def summarize() -> None:
    rows = [json.loads(p.read_text()) for p in sorted(OUT_DIR.glob("*_eval_summary.json"))]
    print("| Run | Train time (s) | Train episodes reaching flag | First success (ep) | Test mean steps | Test std "
          "| Min-max | Test solved % |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(f"| {r['run']} | {r['train_wall_time_s']:.0f} | {r['train_successes']} / {r['train_episodes']} | "
              f"{r['first_success_episode'] or '-'} | {r['test_mean_steps']:.1f} | {r['test_std_steps']:.1f} | "
              f"{r['test_min']}-{r['test_max']} | {r['test_solved_pct']:.0f}% |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", choices=("ppo", "a2c", "sac"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--norm-reward", action="store_true", help="also rescale rewards by the return std")
    parser.add_argument("--action-repeat", type=int, default=1, help="hold each chosen action for k env steps")
    parser.add_argument("--lecture", action="store_true",
                        help="A2C as in lecture 08: 1-step advantage, Adam, raw inputs/rewards, no clipping")
    parser.add_argument("--lecture-add", nargs="*", default=[], choices=("obsnorm", "rnorm", "clip", "nstep5", "rmsprop"),
                        help="diagnostic: lecture A2C plus these non-lecture changes")
    parser.add_argument("--video", metavar="CHECKPOINT", help="record one greedy episode of a saved agent")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--plot", action="store_true", help="draw the action-repeat figure of --algo (default ppo)")
    args = parser.parse_args()
    if args.summarize:
        summarize()
        return
    if args.plot:
        plot(args.algo or "ppo")
        return
    if args.video:
        record_video(Path(args.video), use_wandb=not args.no_wandb)
        return
    if args.algo is None:
        parser.error("--algo is required unless --summarize is given")
    if args.algo == "sac":
        train_sac(args.seed, args.steps, args.action_repeat, use_wandb=not args.no_wandb)
        return
    train(args.algo, args.seed, args.steps, args.n_envs, use_wandb=not args.no_wandb, norm_reward=args.norm_reward,
          action_repeat=args.action_repeat, lecture=args.lecture,
          lecture_add=tuple(args.lecture_add))


if __name__ == "__main__":
    main()
