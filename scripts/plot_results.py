import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot per-episode test durations from evaluation CSVs")
    parser.add_argument("--input-dir", default="results")
    args = parser.parse_args()
    result_dir = Path(args.input_dir)
    csv_files = sorted(result_dir.glob("*_eval.csv"))
    if not csv_files:
        parser.error(f"No evaluation CSV files found in {result_dir}")
    durations = []
    for path in csv_files:
        with path.open(newline="", encoding="utf-8") as csv_file:
            durations.append([int(row["episode_length"]) for row in csv.DictReader(csv_file)])
    labels = [path.stem.removesuffix("_eval") for path in csv_files]
    figure_width = max(8, len(labels) * 1.2)
    figure, axis = plt.subplots(figsize=(figure_width, 5))
    axis.boxplot(durations, tick_labels=labels, showfliers=True)
    axis.set_ylabel("Test episode duration (steps)")
    axis.set_title("Evaluation episode durations")
    axis.tick_params(axis="x", labelrotation=35)
    figure.tight_layout()
    output_path = result_dir / "evaluation_durations.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    print(f"Duration plot saved to {output_path}")


if __name__ == "__main__":
    main()