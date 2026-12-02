"""Export per-configuration train-validation-gap targets from results.csv."""

from pathlib import Path

import pandas as pd

if __package__:
    from .analysis_config import TARGET_COLUMN
else:
    from analysis_config import TARGET_COLUMN


def generate_train_validation_gap_targets(
    results_csv: str | Path = "./results/results.csv",
    output_dir: str | Path = Path(__file__).parent / "outputs",
) -> None:
    results_csv = Path(results_csv)
    if not results_csv.exists():
        raise FileNotFoundError(f"Training results CSV not found: {results_csv}")

    results = pd.read_csv(results_csv)
    required_columns = {
        "dataset",
        "model",
        "fraction",
        TARGET_COLUMN,
    }
    missing_columns = required_columns.difference(results.columns)
    if missing_columns:
        raise ValueError(
            "The results CSV is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    for column, default in (
        ("max_trace_length", 0),
        ("entropy_sampling", "full"),
        ("output_suffix", ""),
    ):
        if column not in results.columns:
            results[column] = default
        results[column] = results[column].fillna(default)

    results[TARGET_COLUMN] = pd.to_numeric(results[TARGET_COLUMN], errors="coerce")
    results = results.dropna(subset=[TARGET_COLUMN])
    if results.empty:
        raise ValueError("The results CSV contains no valid train-validation gaps.")

    group_columns = [
        "dataset",
        "model",
        "fraction",
        "max_trace_length",
        "entropy_sampling",
        "output_suffix",
    ]
    targets = (
        results.groupby(group_columns, dropna=False, as_index=False)
        .agg(
            train_validation_gap=(TARGET_COLUMN, "mean"),
            run_count=(TARGET_COLUMN, "count"),
        )
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for dataset, dataset_targets in targets.groupby("dataset", sort=True):
        output_path = output_dir / f"gen_gaps_and_targets_{dataset}.csv"
        dataset_targets.to_csv(output_path, index=False)
        print(f"Saved train-validation-gap targets to {output_path}")


if __name__ == "__main__":
    generate_train_validation_gap_targets()
