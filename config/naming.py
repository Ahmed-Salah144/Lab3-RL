from datetime import datetime
import re

from config.defaults import RLConfig, resolved_total_timesteps


def _number(value: float) -> str:
    return f"{value:g}"


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value)


def experiment_name(config: RLConfig, timestamp: str | None = None) -> str:
    network = "x".join(str(width) for width in config.hidden_sizes)
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    return _safe(
        f"{config.env}_{config.algorithm}_g{_number(config.gamma)}_lr{_number(config.learning_rate)}"
        f"_net{network}_steps{resolved_total_timesteps(config)}_s{config.seed}_{stamp}"
    )