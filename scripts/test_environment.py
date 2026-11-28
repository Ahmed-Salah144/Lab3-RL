from config.defaults import default_config
from training.env_utils import create_env, get_space_dimensions


def main() -> None:
    for env_name in ("CartPole-v1", "Acrobot-v1", "MountainCar-v0"):
        env = create_env(env_name)
        try:
            state, info = env.reset(seed=default_config().seed)
            state_dim, action_dim = get_space_dimensions(env)
            next_state, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            assert len(state) == state_dim and len(next_state) == state_dim
            assert isinstance(reward, (int, float))
            assert isinstance(terminated, bool) and isinstance(truncated, bool)
            print(f"{env_name}: reset/step OK; state_dim={state_dim}, action_dim={action_dim}, info={bool(info)}")
        finally:
            env.close()


if __name__ == "__main__":
    main()