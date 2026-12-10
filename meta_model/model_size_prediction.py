from collections.abc import Mapping
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SIZE_FEATURE_COLUMNS = [
    "nr_cases",
    "nr_distinct_activities",
    "nr_variants",
    "relative_nr_variants",
    "mean_trace_length",
    "trace_entropy",
    "variant_entropy",
]
LOG_FEATURE_COLUMNS = {
    "nr_cases",
    "nr_distinct_activities",
    "nr_variants",
    "mean_trace_length",
}
TARGET_COLUMN = "ideal_model_parameters"
OPTIONAL_RESULT_COLUMNS = [
    "accuracy",
    "precision",
    "recall",
    "fscore",
    "train_loss",
    "train_validation_gap",
    "best_epoch",
]
OPTIONAL_METADATA_COLUMNS = ["gpu_setup"]
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "outputs" / "model_size_prediction"


def _transform_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame[SIZE_FEATURE_COLUMNS].astype(float).copy()
    for column in LOG_FEATURE_COLUMNS:
        features[column] = np.log1p(features[column].clip(lower=0))
    return features


def build_model_size_targets(
    results_csv: str | Path,
    datasets: list[str] | None = None,
    models: list[str] | None = None,
    training_version: str = "model_size_v1",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    results_path = Path(results_csv)
    if not results_path.exists():
        raise FileNotFoundError(f"Training results CSV not found: {results_path}")

    results = pd.read_csv(results_path)
    required_columns = {
        "dataset",
        "model",
        "learning_rate",
        "batch_size",
        "epochs",
        "model_parameters",
        "val_loss",
        "training_version",
        *SIZE_FEATURE_COLUMNS,
    }
    missing_columns = required_columns.difference(results.columns)
    if missing_columns:
        raise ValueError(
            "The results CSV is missing required model-size columns: "
            f"{sorted(missing_columns)}"
        )

    selected = results.loc[
        results["training_version"].astype(str).eq(training_version)
    ].copy()
    if datasets is not None:
        requested_datasets = list(dict.fromkeys(str(item) for item in datasets))
        selected = selected.loc[
            selected["dataset"].astype(str).isin(requested_datasets)
        ]
    if models is not None:
        requested_models = list(dict.fromkeys(str(item) for item in models))
        selected = selected.loc[selected["model"].astype(str).isin(requested_models)]
    if selected.empty:
        raise ValueError(
            "No results match the requested datasets, models, and training version."
        )

    numeric_columns = [
        "learning_rate",
        "batch_size",
        "epochs",
        "model_parameters",
        "val_loss",
        *SIZE_FEATURE_COLUMNS,
    ]
    optional_numeric_columns = [
        column for column in OPTIONAL_RESULT_COLUMNS if column in selected.columns
    ]
    selected[numeric_columns + optional_numeric_columns] = selected[
        numeric_columns + optional_numeric_columns
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )
    finite_rows = np.isfinite(selected[numeric_columns].to_numpy(dtype=float)).all(
        axis=1
    )
    selected = selected.loc[
        finite_rows & selected["model_parameters"].gt(0)
    ].copy()
    if selected.empty:
        raise ValueError("No complete finite model-size results were found.")

    if datasets is not None:
        missing_datasets = set(requested_datasets).difference(
            selected["dataset"].astype(str).unique()
        )
        if missing_datasets:
            raise ValueError(
                "No current model-size results found for datasets: "
                f"{sorted(missing_datasets)}"
            )

    stable_sort_columns = [
        "dataset",
        "val_loss",
        "model_parameters",
        "model",
        "learning_rate",
        "batch_size",
    ]
    selected = selected.sort_values(stable_sort_columns, kind="mergesort")
    candidates = selected.drop_duplicates(
        subset=["dataset", "model_parameters"],
        keep="first",
    ).copy()
    candidate_counts = candidates.groupby("dataset")["model_parameters"].nunique()
    too_few_candidates = candidate_counts.loc[candidate_counts < 2].index.tolist()
    if too_few_candidates:
        raise ValueError(
            "At least two distinct model sizes are required per dataset; "
            f"insufficient results for: {sorted(too_few_candidates)}"
        )

    dataset_features = selected.groupby("dataset", as_index=False)[
        SIZE_FEATURE_COLUMNS
    ].mean()
    best_candidates = candidates.sort_values(
        ["dataset", "val_loss", "model_parameters", "model"],
        kind="mergesort",
    ).drop_duplicates("dataset", keep="first")
    targets = best_candidates[
        [
            "dataset",
            "model",
            "model_parameters",
            "val_loss",
            "learning_rate",
            "batch_size",
            "epochs",
            *[
                column
                for column in OPTIONAL_RESULT_COLUMNS
                if column in best_candidates.columns
            ],
            *[
                column
                for column in OPTIONAL_METADATA_COLUMNS
                if column in best_candidates.columns
            ],
        ]
    ].rename(
        columns={
            "model": "ideal_model",
            "model_parameters": TARGET_COLUMN,
            "val_loss": "ideal_val_loss",
            "learning_rate": "ideal_learning_rate",
            "batch_size": "ideal_batch_size",
            "epochs": "ideal_epochs",
            **{
                column: f"ideal_{column}"
                for column in OPTIONAL_RESULT_COLUMNS
                if column in best_candidates.columns
            },
            **{
                column: f"ideal_{column}"
                for column in OPTIONAL_METADATA_COLUMNS
                if column in best_candidates.columns
            },
        }
    )
    targets = targets.merge(dataset_features, on="dataset", validate="one_to_one")
    targets = targets.sort_values("dataset").reset_index(drop=True)
    candidates = candidates.sort_values(
        ["dataset", "model_parameters", "val_loss", "model"],
        kind="mergesort",
    ).reset_index(drop=True)
    return targets, candidates


def _new_meta_model():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def _predict_parameters(model, features: pd.DataFrame) -> float:
    log_prediction = float(model.predict(_transform_features(features))[0])
    return float(np.expm1(max(0.0, log_prediction)))


def _select_candidate(candidates: pd.DataFrame, predicted_parameters: float):
    ranked = candidates.assign(
        parameter_distance=(
            candidates["model_parameters"] - predicted_parameters
        ).abs()
    ).sort_values(
        ["parameter_distance", "model_parameters", "val_loss", "model"],
        kind="mergesort",
    )
    return ranked.iloc[0]


def _safe_r2(actual, predicted) -> float:
    if len(actual) < 2:
        return float("nan")
    return float(r2_score(actual, predicted))


def run_model_size_pipeline(
    results_csv: str | Path = "./results/results.csv",
    datasets: list[str] | None = None,
    models: list[str] | None = None,
    training_version: str = "model_size_v1",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> None:
    targets, candidates = build_model_size_targets(
        results_csv=results_csv,
        datasets=datasets,
        models=models,
        training_version=training_version,
    )
    if len(targets) < 2:
        raise ValueError(
            "Leave-one-dataset-out model-size evaluation requires at least "
            "two datasets."
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    targets.to_csv(output_path / "ideal_model_size_targets.csv", index=False)
    predictions = []

    for dataset in targets["dataset"]:
        training_rows = targets.loc[targets["dataset"] != dataset]
        evaluation_row = targets.loc[targets["dataset"] == dataset].iloc[0]
        model = _new_meta_model()
        training_features = _transform_features(training_rows)
        training_targets = np.log1p(training_rows[TARGET_COLUMN].to_numpy())
        model.fit(training_features, training_targets)

        evaluation_features = pd.DataFrame([evaluation_row])
        predicted_parameters = _predict_parameters(model, evaluation_features)
        baseline_parameters = float(np.expm1(training_targets.mean()))
        dataset_candidates = candidates.loc[candidates["dataset"] == dataset]
        selected_candidate = _select_candidate(
            dataset_candidates,
            predicted_parameters,
        )
        baseline_candidate = _select_candidate(
            dataset_candidates,
            baseline_parameters,
        )
        oracle_loss = float(evaluation_row["ideal_val_loss"])
        predictions.append({
            "dataset": dataset,
            "oracle_model": evaluation_row["ideal_model"],
            "oracle_model_parameters": float(evaluation_row[TARGET_COLUMN]),
            "oracle_val_loss": oracle_loss,
            "oracle_learning_rate": float(evaluation_row["ideal_learning_rate"]),
            "oracle_batch_size": int(evaluation_row["ideal_batch_size"]),
            "oracle_epochs": int(evaluation_row["ideal_epochs"]),
            "predicted_model_parameters": predicted_parameters,
            "selected_model": selected_candidate["model"],
            "selected_model_parameters": float(
                selected_candidate["model_parameters"]
            ),
            "selected_val_loss": float(selected_candidate["val_loss"]),
            "selected_learning_rate": float(selected_candidate["learning_rate"]),
            "selected_batch_size": int(selected_candidate["batch_size"]),
            "selected_epochs": int(selected_candidate["epochs"]),
            "selected_loss_regret": float(selected_candidate["val_loss"] - oracle_loss),
            "baseline_predicted_model_parameters": baseline_parameters,
            "baseline_selected_model": baseline_candidate["model"],
            "baseline_selected_model_parameters": float(
                baseline_candidate["model_parameters"]
            ),
            "baseline_selected_val_loss": float(baseline_candidate["val_loss"]),
            "baseline_selected_learning_rate": float(
                baseline_candidate["learning_rate"]
            ),
            "baseline_selected_batch_size": int(baseline_candidate["batch_size"]),
            "baseline_selected_epochs": int(baseline_candidate["epochs"]),
            "baseline_loss_regret": float(
                baseline_candidate["val_loss"] - oracle_loss
            ),
        })
        for column in OPTIONAL_RESULT_COLUMNS:
            if column in candidates.columns:
                ideal_column = f"ideal_{column}"
                if ideal_column in evaluation_row:
                    predictions[-1][f"oracle_{column}"] = float(
                        evaluation_row[ideal_column]
                    )
                predictions[-1][f"selected_{column}"] = float(
                    selected_candidate[column]
                )
                predictions[-1][f"baseline_selected_{column}"] = float(
                    baseline_candidate[column]
                )
        for column in SIZE_FEATURE_COLUMNS:
            predictions[-1][column] = float(evaluation_row[column])
        for column in OPTIONAL_METADATA_COLUMNS:
            if column in candidates.columns:
                ideal_column = f"ideal_{column}"
                if ideal_column in evaluation_row:
                    predictions[-1][f"oracle_{column}"] = evaluation_row[
                        ideal_column
                    ]
                predictions[-1][f"selected_{column}"] = selected_candidate[column]
                predictions[-1][f"baseline_selected_{column}"] = (
                    baseline_candidate[column]
                )

    prediction_frame = pd.DataFrame(predictions)
    prediction_frame.to_csv(
        output_path / "leave_one_dataset_out_predictions.csv",
        index=False,
    )

    actual_parameters = prediction_frame["oracle_model_parameters"]
    predicted_parameters = prediction_frame["predicted_model_parameters"]
    baseline_parameters = prediction_frame["baseline_predicted_model_parameters"]
    selected_parameter_error = (
        prediction_frame["selected_model_parameters"] - actual_parameters
    ).abs()
    baseline_selected_parameter_error = (
        prediction_frame["baseline_selected_model_parameters"] - actual_parameters
    ).abs()
    metrics = [{
        "evaluation_dataset": "ALL",
        "n_datasets": len(prediction_frame),
        "parameter_mae": mean_absolute_error(
            actual_parameters,
            predicted_parameters,
        ),
        "parameter_r2": _safe_r2(actual_parameters, predicted_parameters),
        "mean_predictor_parameter_mae": mean_absolute_error(
            actual_parameters,
            baseline_parameters,
        ),
        "mean_predictor_parameter_r2": _safe_r2(
            actual_parameters,
            baseline_parameters,
        ),
        "selected_candidate_parameter_mae": float(selected_parameter_error.mean()),
        "baseline_candidate_parameter_mae": float(
            baseline_selected_parameter_error.mean()
        ),
        "selected_validation_loss_regret": float(
            prediction_frame["selected_loss_regret"].mean()
        ),
        "baseline_validation_loss_regret": float(
            prediction_frame["baseline_loss_regret"].mean()
        ),
    }]
    pd.DataFrame(metrics).to_csv(
        output_path / "leave_one_dataset_out_metrics.csv",
        index=False,
    )

    final_model = _new_meta_model()
    final_model.fit(
        _transform_features(targets),
        np.log1p(targets[TARGET_COLUMN].to_numpy()),
    )
    joblib.dump(
        {
            "model": final_model,
            "feature_columns": SIZE_FEATURE_COLUMNS,
            "training_version": training_version,
            "training_datasets": targets["dataset"].tolist(),
        },
        output_path / "ideal_model_size_model.joblib",
    )
    print(f"Model-size predictions and evaluation saved to {output_path}")


def predict_ideal_model_parameters(
    features: Mapping[str, float],
    model_path: str | Path = DEFAULT_OUTPUT_DIR / "ideal_model_size_model.joblib",
) -> float:
    missing_features = set(SIZE_FEATURE_COLUMNS).difference(features)
    if missing_features:
        raise ValueError(
            "Missing model-size features: "
            f"{sorted(missing_features)}"
        )
    feature_frame = pd.DataFrame([{
        column: features[column]
        for column in SIZE_FEATURE_COLUMNS
    }])
    numeric_features = feature_frame.apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric_features.to_numpy(dtype=float)).all():
        raise ValueError("Model-size features must all be finite numeric values.")

    artifact = joblib.load(model_path)
    model = artifact["model"]
    return _predict_parameters(model, numeric_features)
