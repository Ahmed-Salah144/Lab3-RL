from dataclasses import replace

from config.defaults import default_config
from training.tracking import finish_wandb, start_wandb


def main() -> None:
    config = replace(default_config(), wandb_project="rl-lab3-quickstart")
    run = start_wandb(config, "quickstart-check")
    if run is None:
        print("Quickstart skipped: W&B login is not available. Run `wandb login` and retry.")
        return
    try:
        run.log({"quickstart/check": 1})
        print("W&B Quickstart check succeeded.")
    finally:
        finish_wandb(run)


if __name__ == "__main__":
    main()