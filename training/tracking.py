from typing import Any

from config.defaults import RLConfig


def start_wandb(config: RLConfig, run_name: str, group: str | None = None):
    try:
        import wandb

        if not wandb.login(prompt=False, relogin=False):
            print("W&B is enabled but not logged in. Run `wandb login`; continuing without W&B.")
            return None
        return wandb.init(
            project=config.wandb_project,
            entity=config.wandb_entity,
            name=run_name,
            group=group,
            config={key: value for key, value in vars(config).items()},
        )
    except Exception as exc:
        print(f"W&B unavailable ({exc}). Continuing without W&B.")
        return None


def log_metrics(run: Any, metrics: dict[str, float], step: int | None = None) -> None:
    if run is not None:
        run.log(metrics, step=step)


def finish_wandb(run: Any) -> None:
    if run is not None:
        run.finish()