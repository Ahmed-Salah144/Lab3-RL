from datetime import datetime
import re

from config.defaults import RLConfig, resolved_total_timesteps


def _number(value: float) -> str:
    return f"{value:g}"


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value)


def experiment_name(config: RLConfig, timestamp: str | None = None) -> str:
    network = "x".join(str(width) for width in config.hidden_sizes)
    if config.algorithm.lower() in {"a2c", "ppo", "sac"}:
        stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
        return _safe(
            f"{config.env}_{config.algorithm}_g{_number(config.gamma)}_lr{_number(config.learning_rate)}"
            f"_net{network}_steps{resolved_total_timesteps(config)}_s{config.seed}_{stamp}"
        )
    if config.epsilon_mode == "constant":
        epsilon = f"epsc{_number(config.constant_epsilon)}"
    else:
        epsilon = f"epsd{_number(config.epsilon_decay)}"
    if config.target_update_type == "soft":
        target = f"tusoft-tau{_number(config.target_update_tau)}"
    else:
        target = f"tuhard-f{config.target_update_interval}"
    suffix = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    name = (
        f"{config.env}_{config.algorithm}_g{_number(config.gamma)}_{epsilon}"
        f"_lr{_number(config.learning_rate)}_buf{config.buffer_size}"
        f"_bs{config.batch_size}_wu{config.batch_size if config.warmup_steps is None else config.warmup_steps}"
        f"_{target}_net{network}"
        f"_ep{config.episodes}_s{config.seed}_{suffix}"
    )
    return _safe(name)