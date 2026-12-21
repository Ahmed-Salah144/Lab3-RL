from typing import Any

from config.defaults import RLConfig


def configure_wandb_metrics(run: Any) -> None:
    """Define only the requested W&B charts and their exact x-axes."""
    if run is None:
        return
    # x-axis metrics: logged, but with no charts of their own
    run.define_metric("episode", hidden=True)
    run.define_metric("step", hidden=True)
    run.define_metric("episode_length", step_metric="episode")
    run.define_metric("loss", step_metric="step")
    run.define_metric("epsilon", step_metric="step")
    run.define_metric("training_time_seconds", step_metric="step")
    run.define_metric("moving_average_reward", step_metric="episode")

def start_wandb(config: RLConfig, run_name: str, group: str | None = None):
    try:
        import wandb

        if not wandb.login(prompt=False, relogin=False):
            print("W&B is enabled but not logged in. Run `wandb login`; continuing without W&B.")
            return None
        run = wandb.init(
            project=config.wandb_project,
            entity=config.wandb_entity,
            name=run_name,
            group=group,
            config={key: value for key, value in vars(config).items()},
        )
        configure_wandb_metrics(run)
        return run
    except Exception as exc:
        print(f"W&B unavailable ({exc}). Continuing without W&B.")
        return None


def log_metrics(run: Any, metrics: dict[str, float]) -> None:
    if run is not None:
        run.log(metrics)


def finish_wandb(run: Any) -> None:
    if run is not None:
        run.finish()