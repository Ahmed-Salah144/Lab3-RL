from agents.a2c import A2CAgent
from agents.ppo import PPOAgent
from agents.sac import SACAgent
from config.defaults import RLConfig

AGENT_CLASSES = {"a2c": A2CAgent, "ppo": PPOAgent, "sac": SACAgent}
ALGORITHMS = tuple(AGENT_CLASSES)


def make_agent(config: RLConfig, state_dim: int, action_dim: int):
    try:
        agent_class = AGENT_CLASSES[config.algorithm.lower()]
    except KeyError:
        raise ValueError(f"Unknown algorithm '{config.algorithm}'. Choose from {sorted(AGENT_CLASSES)}") from None
    return agent_class(state_dim, action_dim, config)
