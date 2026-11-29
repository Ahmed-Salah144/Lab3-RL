import argparse
from pathlib import Path

import gymnasium as gym

from agents.ddqn import DDQNAgent
from agents.dqn import DQNAgent
from training.env_utils import create_env, get_space_dimensions
from training.tracking import finish_wandb, start_wandb


def record(
    checkpoint_path: str,
    episodes: int = 1,
    seed: int | None = None,
    use_wandb: bool = True,
) -> Path:
    checkpoint_file = Path(checkpoint_path)
    checkpoint = __import__("torch").load(checkpoint_file, map_location="cpu", weights_only=False)
    config_data = checkpoint["config"]
    from config.defaults import RLConfig

    config = RLConfig(**{key: value for key, value in config_data.items() if key in RLConfig.__dataclass_fields__})
    run = start_wandb(config, f"{checkpoint_file.stem}-video") if use_wandb else None
    env = create_env(config.env, render_mode="rgb_array")
    state_dim, action_dim = get_space_dimensions(env)
    agent_class = DDQNAgent if config.algorithm.lower() == "ddqn" else DQNAgent
    agent = agent_class(state_dim, action_dim, config)
    agent.load_checkpoint(checkpoint_file)
    video_dir = Path("videos")
    video_dir.mkdir(parents=True, exist_ok=True)
    env.close()
    try:
        video_env = gym.wrappers.RecordVideo(
            create_env(config.env, render_mode="rgb_array"),
            video_folder=str(video_dir),
            episode_trigger=lambda episode_id: episode_id < episodes,
            name_prefix=checkpoint_file.stem,
        )
    except ImportError as exc:
        raise RuntimeError("Video recording needs moviepy. Install it with `pip install moviepy`.") from exc

    try:
        for episode in range(episodes):
            state, _ = video_env.reset(seed=(seed if seed is not None else config.seed) + episode)
            while True:
                action = agent.select_action(state, epsilon=0.0)
                state, _, terminated, truncated, _ = video_env.step(action)
                if terminated or truncated:
                    break
    finally:
        video_env.close()
    video_paths = sorted(video_dir.glob(f"{checkpoint_file.stem}-episode-*.mp4"))
    if run is not None:
        import wandb

        for video_path in video_paths:
            run.log({"video/agent": wandb.Video(str(video_path), format="mp4")})
        finish_wandb(run)
    print(f"Video saved under {video_dir}")
    if video_paths:
        print(f"Uploaded {len(video_paths)} video(s) to W&B run {run.name if run is not None else 'disabled'}")
    return video_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a greedy agent with Gymnasium RecordVideo")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    try:
        record(args.checkpoint, args.episodes, args.seed, use_wandb=not args.no_wandb)
    except RuntimeError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()