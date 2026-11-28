import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from agents.ddqn import DDQNAgent
from agents.dqn import DQNAgent
from agents.q_network import QNetwork
from agents.replay_buffer import ReplayBuffer
from config.defaults import default_config
from training.env_utils import create_env, get_space_dimensions


def main() -> None:
    config = default_config()
    for env_name in ("CartPole-v1", "Acrobot-v1", "MountainCar-v0"):
        env = create_env(env_name)
        try:
            state_dim, action_dim = get_space_dimensions(env)
            output = QNetwork(state_dim, action_dim, config.hidden_sizes)(torch.zeros(2, state_dim))
            assert output.shape == (2, action_dim)
            print(f"{env_name}: network output shape {tuple(output.shape)}")
        finally:
            env.close()

    buffer = ReplayBuffer(3)
    original = np.array([1.0, 2.0], dtype=np.float32)
    buffer.store(original, 0, 1.0, original, False)
    original[0] = 9.0
    for value in range(4):
        buffer.store(np.array([value, value], dtype=np.float32), 0, 1.0, np.zeros(2), False)
    assert len(buffer) == 3 and buffer.sample(2).states.shape == (2, 2)
    try:
        buffer.sample(4)
        raise AssertionError("Oversized batch should fail")
    except ValueError:
        pass
    print("Replay buffer: copying, sampling, capacity, and oversized-batch error OK")

    config = replace(config, device="cpu", batch_size=4, buffer_size=16, target_update_interval=1)
    for agent_type in (DQNAgent, DDQNAgent):
        agent = agent_type(4, 2, config)
        assert agent.select_action(np.zeros(4), epsilon=0.0) in range(2)
        assert agent.select_action(np.zeros(4), epsilon=1.0) in range(2)
        for _ in range(config.batch_size):
            agent.replay_buffer.store(np.zeros(4), 0, 1.0, np.ones(4), False)
        old_target = {key: value.clone() for key, value in agent.target_network.state_dict().items()}
        loss = agent.train_step()
        assert loss is not None and np.isfinite(loss)
        assert agent.train_steps == 1
        assert any(not torch.equal(old_target[key], value) for key, value in agent.online_network.state_dict().items())
        assert all(torch.equal(value, agent.target_network.state_dict()[key]) for key, value in agent.online_network.state_dict().items())
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "agent.pt"
            agent.save_checkpoint(path)
            restored = agent_type(4, 2, config)
            restored.load_checkpoint(path)
            for key, value in agent.online_network.state_dict().items():
                assert torch.equal(value, restored.online_network.state_dict()[key])
        print(f"{agent_type.__name__}: action selection, train step, target sync, checkpoint save/load OK")


if __name__ == "__main__":
    main()