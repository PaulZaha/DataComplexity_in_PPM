from collections.abc import Mapping
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATASET_FEATURE_COLUMNS = [
    "nr_cases",
    "nr_prefix_target_pairs",
    "nr_distinct_activities",
    "nr_variants",
    "relative_nr_variants",
    "mean_trace_length",
    "trace_entropy",
    "conditional_next_activity_entropy",
    "variant_entropy",
]
CONFIGURATION_NUMERIC_COLUMNS = [
    "model_parameters",
    "learning_rate",
    "batch_size",
    "epochs",
]
CONFIGURATION_CATEGORICAL_COLUMNS = ["model_family", "model"]
MODEL_CONFIGURATION_COLUMNS = [
    "model",
    "learning_rate",
    "batch_size",
    "epochs",
    "model_parameters",
]
CONFIGURATION_KEY_COLUMNS = [
    "model",
    "learning_rate",
    "batch_size",
    "epochs",
]
TARGET_COLUMNS = ["val_loss", "train_validation_gap"]
RIDGE_ALPHA_CANDIDATES = (
    0.0001,
    0.001,
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
    1000.0,
    10000.0,
)
OPTIONAL_RESULT_COLUMNS = [
    "accuracy",
    "precision",
    "recall",
    "fscore",
    "best_epoch",
]
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "outputs" / "model_size_prediction"


def _model_family(model_name: str) -> str:
    normalized = str(model_name).strip().lower()
    for family in ("transformer", "lstm", "rnn", "gru"):
        if normalized.startswith(family):
            return family
    return normalized


def _configuration_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame[
        DATASET_FEATURE_COLUMNS + MODEL_CONFIGURATION_COLUMNS
    ].copy()
    for column in (
        "nr_cases",
        "nr_prefix_target_pairs",
        "nr_distinct_activities",
        "nr_variants",
        "mean_trace_length",
        "model_parameters",
        "batch_size",
        "epochs",
    ):
        features[column] = np.log1p(
            pd.to_numeric(features[column], errors="raise").clip(lower=0)
        )
    learning_rates = pd.to_numeric(features["learning_rate"], errors="raise")
    if learning_rates.le(0).any():
        raise ValueError("Learning rates must be positive.")
    features["learning_rate"] = np.log10(learning_rates)
    features["model"] = features["model"].astype(str)
    features["model_family"] = features["model"].map(_model_family)
    return features


def build_configuration_dataset(
    results_csv: str | Path,
    datasets: list[str] | None = None,
    models: list[str] | None = None,
    training_version: str = "run_configuration_meta_v2",
) -> pd.DataFrame:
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
        "train_validation_gap",
        "training_version",
        *DATASET_FEATURE_COLUMNS,
    }
    missing_columns = required_columns.difference(results.columns)
    if missing_columns:
        raise ValueError(
            "The results CSV is missing required configuration columns: "
            f"{sorted(missing_columns)}"
        )

    selected = results.loc[
        results["training_version"].astype(str).eq(training_version)
    ].copy()
    requested_datasets = None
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
        *DATASET_FEATURE_COLUMNS,
        *CONFIGURATION_NUMERIC_COLUMNS,
        *TARGET_COLUMNS,
        *[
            column
            for column in OPTIONAL_RESULT_COLUMNS
            if column in selected.columns
        ],
    ]
    selected[numeric_columns] = selected[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )
    finite_rows = np.isfinite(selected[numeric_columns].to_numpy(dtype=float)).all(
        axis=1
    )
    if not finite_rows.all():
        raise ValueError(
            f"{int((~finite_rows).sum())} result rows contain missing or "
            "non-finite model features or metrics."
        )
    if selected["model"].isna().any() or selected["dataset"].isna().any():
        raise ValueError("Dataset and model names cannot be empty.")
    invalid_rows = (
        selected["model_parameters"].le(0)
        | selected["learning_rate"].le(0)
        | selected["batch_size"].le(0)
        | selected["epochs"].le(0)
    )
    if invalid_rows.any():
        raise ValueError(
            f"{int(invalid_rows.sum())} result rows contain invalid configuration values."
        )

    selected["dataset"] = selected["dataset"].astype(str)
    selected["model"] = selected["model"].astype(str)
    if requested_datasets is not None:
        missing_datasets = set(requested_datasets).difference(
            selected["dataset"].unique()
        )
        if missing_datasets:
            raise ValueError(
                "No current configuration results found for datasets: "
                f"{sorted(missing_datasets)}"
            )

    return selected.sort_values(
        ["dataset", *CONFIGURATION_KEY_COLUMNS],
        kind="mergesort",
    ).reset_index(drop=True)


def _new_regressor(alpha: float | None = 1.0):
    numeric_features = DATASET_FEATURE_COLUMNS + CONFIGURATION_NUMERIC_COLUMNS
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CONFIGURATION_CATEGORICAL_COLUMNS,
            ),
        ]
    )
    regressor = (
        DummyRegressor(strategy="mean")
        if alpha is None
        else Ridge(alpha=alpha)
    )
    return make_pipeline(preprocessor, regressor)


def _predict_configuration_metrics(
    validation_loss_model,
    gap_model,
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    features = _configuration_features(candidates)
    predictions = candidates.copy()
    predictions["predicted_val_loss"] = np.maximum(
        0.0,
        validation_loss_model.predict(features),
    )
    predictions["predicted_train_validation_gap"] = gap_model.predict(features)
    return predictions


def _recommendation_order(
    frame: pd.DataFrame,
    score_column: str,
) -> pd.DataFrame:
    return frame.sort_values(
        [
            score_column,
            "model_parameters",
            "model",
            "learning_rate",
            "batch_size",
            "epochs",
        ],
        kind="mergesort",
    )


def _rank_candidate_configurations(
    frame: pd.DataFrame,
    score_column: str,
    rank_column: str,
) -> pd.DataFrame:
    ranked = frame.sort_values(
        [
            "dataset",
            score_column,
            "model_parameters",
            "model",
            "learning_rate",
            "batch_size",
            "epochs",
        ],
        kind="mergesort",
    ).copy()
    ranked[rank_column] = (
        ranked.groupby("dataset", sort=False).cumcount() + 1
    )
    return ranked


def _best_mean_configuration(training_rows: pd.DataFrame) -> pd.Series:
    mean_scores = training_rows.groupby(
        CONFIGURATION_KEY_COLUMNS,
        as_index=False,
        dropna=False,
    ).agg(
        mean_val_loss=("val_loss", "mean"),
        mean_model_parameters=("model_parameters", "mean"),
    )
    return mean_scores.sort_values(
        ["mean_val_loss", "mean_model_parameters", *CONFIGURATION_KEY_COLUMNS],
        kind="mergesort",
    ).iloc[0]


def _tune_ridge_alpha(
    training_rows: pd.DataFrame,
    target_column: str,
    objective: str,
) -> tuple[
    float | None,
    dict[float | None, float],
    dict[float | None, float],
    float | None,
]:
    expected_objective = {
        "val_loss": "recommendation_regret",
        "train_validation_gap": "mae",
    }
    if target_column not in expected_objective:
        raise ValueError(f"Unsupported meta-model target: {target_column}")
    if objective != expected_objective[target_column]:
        raise ValueError(
            f"Target {target_column} must be tuned with "
            f"{expected_objective[target_column]}."
        )

    datasets = sorted(training_rows["dataset"].unique())
    if len(datasets) < 2:
        raise ValueError("Alpha tuning requires at least two training datasets.")

    candidates: list[float | None] = list(RIDGE_ALPHA_CANDIDATES)
    if target_column == "train_validation_gap":
        candidates.insert(0, None)

    fold_scores = {alpha: [] for alpha in candidates}
    for evaluation_dataset in datasets:
        inner_training_rows = training_rows.loc[
            training_rows["dataset"] != evaluation_dataset
        ]
        inner_test_rows = training_rows.loc[
            training_rows["dataset"] == evaluation_dataset
        ]
        training_features = _configuration_features(inner_training_rows)
        test_features = _configuration_features(inner_test_rows)

        for alpha in candidates:
            model = _new_regressor(alpha)
            model.fit(training_features, inner_training_rows[target_column])
            predictions = model.predict(test_features)

            if objective == "recommendation_regret":
                predicted_rows = inner_test_rows.copy()
                predicted_rows["predicted_val_loss"] = np.maximum(0.0, predictions)
                recommended = _recommendation_order(
                    predicted_rows,
                    "predicted_val_loss",
                ).iloc[0]
                oracle = _recommendation_order(
                    inner_test_rows,
                    "val_loss",
                ).iloc[0]
                score = float(recommended["val_loss"] - oracle["val_loss"])
            else:
                score = float(
                    mean_absolute_error(
                        inner_test_rows[target_column],
                        predictions,
                    )
                )
            fold_scores[alpha].append(score)

    scores = {
        alpha: float(np.mean(alpha_scores))
        for alpha, alpha_scores in fold_scores.items()
    }
    standard_errors = {
        alpha: float(
            np.std(alpha_scores, ddof=1) / np.sqrt(len(alpha_scores))
        )
        if len(alpha_scores) > 1
        else 0.0
        for alpha, alpha_scores in fold_scores.items()
    }
    best_alpha = min(
        scores,
        key=lambda alpha: (
            scores[alpha],
            alpha is not None,
            0.0 if alpha is None else alpha,
        ),
    )
    selection_threshold = None
    selected_alpha = best_alpha
    if objective == "mae":
        selection_threshold = (
            scores[best_alpha] + standard_errors[best_alpha]
        )
        eligible_alphas = [
            alpha
            for alpha, score in scores.items()
            if score <= selection_threshold
        ]
        selected_alpha = max(
            eligible_alphas,
            key=lambda alpha: float("inf") if alpha is None else alpha,
        )
    return selected_alpha, scores, standard_errors, selection_threshold


def _record_alpha_search(
    search_rows: list[dict],
    evaluation_dataset: str,
    target_column: str,
    objective: str,
    selected_alpha: float | None,
    scores: dict[float | None, float],
    standard_errors: dict[float | None, float],
    selection_threshold: float | None,
) -> None:
    for alpha, score in scores.items():
        search_rows.append({
            "evaluation_dataset": evaluation_dataset,
            "target": target_column,
            "objective": objective,
            "model_type": "mean_baseline" if alpha is None else "ridge",
            "alpha": alpha,
            "mean_inner_score": score,
            "inner_score_standard_error": standard_errors[alpha],
            "selection_threshold": selection_threshold,
            "selected": alpha == selected_alpha,
        })


def _matching_configuration(
    candidates: pd.DataFrame,
    configuration: pd.Series,
) -> pd.Series:
    matches = pd.Series(True, index=candidates.index)
    for column in CONFIGURATION_KEY_COLUMNS:
        matches &= candidates[column].eq(configuration[column])
    matching_rows = candidates.loc[matches]
    if matching_rows.empty:
        raise ValueError(
            "A leave-one-dataset-out fold is missing a configuration from the "
            "training-fold mean baseline: "
            f"{configuration[CONFIGURATION_KEY_COLUMNS].to_dict()}"
        )
    return matching_rows.sort_values(
        ["model_parameters", "val_loss"],
        kind="mergesort",
    ).iloc[0]


def run_model_size_pipeline(
    results_csv: str | Path = "./results/results.csv",
    datasets: list[str] | None = None,
    models: list[str] | None = None,
    training_version: str = "run_configuration_meta_v2",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> None:
    configurations = build_configuration_dataset(
        results_csv=results_csv,
        datasets=datasets,
        models=models,
        training_version=training_version,
    )
    available_datasets = configurations["dataset"].unique().tolist()
    if len(available_datasets) < 2:
        raise ValueError(
            "Leave-one-dataset-out configuration evaluation requires at least "
            "two datasets."
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    all_candidate_predictions = []
    recommendation_rows = []
    fold_metric_rows = []
    alpha_search_rows = []

    for evaluation_dataset in available_datasets:
        training_rows = configurations.loc[
            configurations["dataset"] != evaluation_dataset
        ].copy()
        test_rows = configurations.loc[
            configurations["dataset"] == evaluation_dataset
        ].copy()
        (
            validation_loss_alpha,
            validation_loss_alpha_scores,
            validation_loss_alpha_errors,
            validation_loss_selection_threshold,
        ) = _tune_ridge_alpha(
            training_rows,
            target_column="val_loss",
            objective="recommendation_regret",
        )
        (
            gap_alpha,
            gap_alpha_scores,
            gap_alpha_errors,
            gap_selection_threshold,
        ) = _tune_ridge_alpha(
            training_rows,
            target_column="train_validation_gap",
            objective="mae",
        )
        _record_alpha_search(
            alpha_search_rows,
            evaluation_dataset,
            "val_loss",
            "recommendation_regret",
            validation_loss_alpha,
            validation_loss_alpha_scores,
            validation_loss_alpha_errors,
            validation_loss_selection_threshold,
        )
        _record_alpha_search(
            alpha_search_rows,
            evaluation_dataset,
            "train_validation_gap",
            "mae",
            gap_alpha,
            gap_alpha_scores,
            gap_alpha_errors,
            gap_selection_threshold,
        )

        validation_loss_model = _new_regressor(validation_loss_alpha)
        gap_model = _new_regressor(gap_alpha)
        training_features = _configuration_features(training_rows)
        validation_loss_model.fit(training_features, training_rows["val_loss"])
        gap_model.fit(training_features, training_rows["train_validation_gap"])

        candidate_predictions = _predict_configuration_metrics(
            validation_loss_model,
            gap_model,
            test_rows,
        )
        candidate_predictions["gap_model_type"] = (
            "mean_baseline" if gap_alpha is None else "ridge"
        )
        all_candidate_predictions.append(candidate_predictions)
        recommended = _recommendation_order(
            candidate_predictions,
            "predicted_val_loss",
        ).iloc[0]
        oracle = _recommendation_order(test_rows, "val_loss").iloc[0]

        baseline_configuration = _best_mean_configuration(training_rows)
        baseline = _matching_configuration(test_rows, baseline_configuration)

        recommendation = {
            "dataset": evaluation_dataset,
            "n_candidate_configurations": len(test_rows),
            "recommended_model": recommended["model"],
            "recommended_model_parameters": int(recommended["model_parameters"]),
            "recommended_learning_rate": float(recommended["learning_rate"]),
            "recommended_batch_size": int(recommended["batch_size"]),
            "recommended_epochs": int(recommended["epochs"]),
            "predicted_val_loss": float(recommended["predicted_val_loss"]),
            "predicted_train_validation_gap": float(
                recommended["predicted_train_validation_gap"]
            ),
            "observed_val_loss": float(recommended["val_loss"]),
            "observed_train_validation_gap": float(
                recommended["train_validation_gap"]
            ),
            "oracle_model": oracle["model"],
            "oracle_model_parameters": int(oracle["model_parameters"]),
            "oracle_learning_rate": float(oracle["learning_rate"]),
            "oracle_batch_size": float(oracle["batch_size"]),
            "oracle_epochs": int(oracle["epochs"]),
            "oracle_val_loss": float(oracle["val_loss"]),
            "oracle_train_validation_gap": float(oracle["train_validation_gap"]),
            "validation_loss_regret": float(
                recommended["val_loss"] - oracle["val_loss"]
            ),
            "baseline_model": baseline["model"],
            "baseline_model_parameters": int(baseline["model_parameters"]),
            "baseline_learning_rate": float(baseline["learning_rate"]),
            "baseline_batch_size": float(baseline["batch_size"]),
            "baseline_epochs": int(baseline["epochs"]),
            "baseline_val_loss": float(baseline["val_loss"]),
            "baseline_train_validation_gap": float(
                baseline["train_validation_gap"]
            ),
            "baseline_validation_loss_regret": float(
                baseline["val_loss"] - oracle["val_loss"]
            ),
            "recommendation_matches_oracle": bool(
                recommended[CONFIGURATION_KEY_COLUMNS].to_list()
                == oracle[CONFIGURATION_KEY_COLUMNS].to_list()
            ),
        }
        for column in OPTIONAL_RESULT_COLUMNS:
            if column in configurations.columns:
                recommendation[f"recommended_{column}"] = float(
                    recommended[column]
                )
                recommendation[f"oracle_{column}"] = float(oracle[column])
                recommendation[f"baseline_{column}"] = float(baseline[column])
        for column in DATASET_FEATURE_COLUMNS:
            recommendation[column] = float(recommended[column])
        recommendation_rows.append(recommendation)

        fold_metric_rows.append({
            "evaluation_dataset": evaluation_dataset,
            "n_candidate_configurations": len(test_rows),
            "val_loss_mae": mean_absolute_error(
                candidate_predictions["val_loss"],
                candidate_predictions["predicted_val_loss"],
            ),
            "train_validation_gap_mae": mean_absolute_error(
                candidate_predictions["train_validation_gap"],
                candidate_predictions["predicted_train_validation_gap"],
            ),
            "recommended_val_loss": float(recommended["val_loss"]),
            "oracle_val_loss": float(oracle["val_loss"]),
            "validation_loss_regret": float(
                recommended["val_loss"] - oracle["val_loss"]
            ),
            "baseline_val_loss": float(baseline["val_loss"]),
            "baseline_validation_loss_regret": float(
                baseline["val_loss"] - oracle["val_loss"]
            ),
            "validation_loss_ridge_alpha": validation_loss_alpha,
            "gap_ridge_alpha": gap_alpha,
            "gap_model_type": "mean_baseline" if gap_alpha is None else "ridge",
            "validation_loss_tuning_score": validation_loss_alpha_scores[
                validation_loss_alpha
            ],
            "gap_tuning_score": gap_alpha_scores[gap_alpha],
            "recommended_model_parameters": int(recommended["model_parameters"]),
            "oracle_model_parameters": int(oracle["model_parameters"]),
        })

    candidate_prediction_frame = pd.concat(
        all_candidate_predictions,
        ignore_index=True,
    )
    recommendation_frame = pd.DataFrame(recommendation_rows)
    leaderboard = _rank_candidate_configurations(
        candidate_prediction_frame,
        score_column="val_loss",
        rank_column="rank",
    )
    predicted_ranks = _rank_candidate_configurations(
        candidate_prediction_frame,
        score_column="predicted_val_loss",
        rank_column="predicted_rank",
    )["predicted_rank"]
    leaderboard["predicted_rank"] = predicted_ranks.reindex(leaderboard.index)
    leaderboard["is_recommended"] = False
    leaderboard["is_baseline"] = False
    configuration_ranks = {
        "recommended": [],
        "baseline": [],
    }
    for _, recommendation in recommendation_frame.iterrows():
        for prefix, marker_column in (
            ("recommended", "is_recommended"),
            ("baseline", "is_baseline"),
        ):
            matches = leaderboard["dataset"].eq(recommendation["dataset"])
            for column in CONFIGURATION_KEY_COLUMNS:
                matches &= leaderboard[column].eq(
                    recommendation[f"{prefix}_{column}"]
                )
            matching_candidates = leaderboard.loc[matches]
            if matching_candidates.empty:
                raise ValueError(
                    f"The {prefix} configuration is missing from the candidate "
                    f"ranking for dataset {recommendation['dataset']}."
                )
            selected_candidate = matching_candidates.sort_values(
                "rank",
                kind="mergesort",
            ).iloc[0]
            configuration_ranks[prefix].append(int(selected_candidate["rank"]))
            leaderboard.loc[selected_candidate.name, marker_column] = True
    recommendation_frame["recommended_rank"] = configuration_ranks["recommended"]
    recommendation_frame["baseline_rank"] = configuration_ranks["baseline"]

    candidate_prediction_frame.to_csv(
        output_path / "leave_one_dataset_out_candidate_predictions.csv",
        index=False,
    )
    leaderboard_columns = [
        "dataset",
        "rank",
        "predicted_rank",
        "is_recommended",
        "is_baseline",
        *CONFIGURATION_KEY_COLUMNS,
        "model_parameters",
        "val_loss",
        "predicted_val_loss",
        "train_validation_gap",
        "predicted_train_validation_gap",
        *[
            column
            for column in OPTIONAL_RESULT_COLUMNS
            if column in leaderboard.columns
        ],
    ]
    leaderboard[leaderboard_columns].to_csv(
        output_path / "leave_one_dataset_out_configuration_ranking.csv",
        index=False,
    )
    recommendation_frame.to_csv(
        output_path / "leave_one_dataset_out_recommendations.csv",
        index=False,
    )

    overall_metrics = {
        "evaluation_dataset": "ALL",
        "n_candidate_configurations": len(candidate_prediction_frame),
        "val_loss_mae": mean_absolute_error(
            candidate_prediction_frame["val_loss"],
            candidate_prediction_frame["predicted_val_loss"],
        ),
        "train_validation_gap_mae": mean_absolute_error(
            candidate_prediction_frame["train_validation_gap"],
            candidate_prediction_frame["predicted_train_validation_gap"],
        ),
        "recommended_val_loss": float(
            recommendation_frame["observed_val_loss"].mean()
        ),
        "oracle_val_loss": float(recommendation_frame["oracle_val_loss"].mean()),
        "validation_loss_regret": float(
            recommendation_frame["validation_loss_regret"].mean()
        ),
        "baseline_val_loss": float(recommendation_frame["baseline_val_loss"].mean()),
        "baseline_validation_loss_regret": float(
            recommendation_frame["baseline_validation_loss_regret"].mean()
        ),
        "recommended_model_parameters": float(
            recommendation_frame["recommended_model_parameters"].mean()
        ),
        "oracle_model_parameters": float(
            recommendation_frame["oracle_model_parameters"].mean()
        ),
    }
    (
        final_validation_loss_alpha,
        final_validation_loss_alpha_scores,
        final_validation_loss_alpha_errors,
        final_validation_loss_selection_threshold,
    ) = _tune_ridge_alpha(
        configurations,
        target_column="val_loss",
        objective="recommendation_regret",
    )
    (
        final_gap_alpha,
        final_gap_alpha_scores,
        final_gap_alpha_errors,
        final_gap_selection_threshold,
    ) = _tune_ridge_alpha(
        configurations,
        target_column="train_validation_gap",
        objective="mae",
    )
    _record_alpha_search(
        alpha_search_rows,
        "ALL",
        "val_loss",
        "recommendation_regret",
        final_validation_loss_alpha,
        final_validation_loss_alpha_scores,
        final_validation_loss_alpha_errors,
        final_validation_loss_selection_threshold,
    )
    _record_alpha_search(
        alpha_search_rows,
        "ALL",
        "train_validation_gap",
        "mae",
        final_gap_alpha,
        final_gap_alpha_scores,
        final_gap_alpha_errors,
        final_gap_selection_threshold,
    )
    pd.DataFrame(alpha_search_rows).to_csv(
        output_path / "meta_model_hyperparameter_search.csv",
        index=False,
    )

    overall_metrics["validation_loss_ridge_alpha"] = final_validation_loss_alpha
    overall_metrics["gap_ridge_alpha"] = final_gap_alpha
    overall_metrics["gap_model_type"] = (
        "mean_baseline" if final_gap_alpha is None else "ridge"
    )
    overall_metrics["validation_loss_tuning_score"] = (
        final_validation_loss_alpha_scores[final_validation_loss_alpha]
    )
    overall_metrics["gap_tuning_score"] = final_gap_alpha_scores[final_gap_alpha]
    metrics_frame = pd.DataFrame([*fold_metric_rows, overall_metrics])
    metrics_frame.to_csv(
        output_path / "leave_one_dataset_out_metrics.csv",
        index=False,
    )

    final_validation_loss_model = _new_regressor(final_validation_loss_alpha)
    final_gap_model = _new_regressor(final_gap_alpha)
    all_features = _configuration_features(configurations)
    final_validation_loss_model.fit(all_features, configurations["val_loss"])
    final_gap_model.fit(all_features, configurations["train_validation_gap"])
    joblib.dump(
        {
            "validation_loss_model": final_validation_loss_model,
            "gap_model": final_gap_model,
            "dataset_feature_columns": DATASET_FEATURE_COLUMNS,
            "configuration_columns": MODEL_CONFIGURATION_COLUMNS,
            "training_version": training_version,
            "training_datasets": available_datasets,
            "validation_loss_ridge_alpha": final_validation_loss_alpha,
            "gap_ridge_alpha": final_gap_alpha,
            "gap_model_type": (
                "mean_baseline" if final_gap_alpha is None else "ridge"
            ),
        },
        output_path / "configuration_meta_model.joblib",
    )
    print(f"Configuration recommendations and evaluation saved to {output_path}")


def recommend_configuration(
    dataset_features: Mapping[str, float],
    candidate_configurations: pd.DataFrame,
    model_path: str | Path = (
        DEFAULT_OUTPUT_DIR / "configuration_meta_model.joblib"
    ),
) -> dict:
    missing_features = set(DATASET_FEATURE_COLUMNS).difference(dataset_features)
    if missing_features:
        raise ValueError(
            f"Missing dataset features: {sorted(missing_features)}"
        )
    missing_configuration_columns = set(MODEL_CONFIGURATION_COLUMNS).difference(
        candidate_configurations.columns
    )
    if missing_configuration_columns:
        raise ValueError(
            "Candidate configurations are missing columns: "
            f"{sorted(missing_configuration_columns)}"
        )
    if candidate_configurations.empty:
        raise ValueError("At least one candidate configuration is required.")

    candidates = candidate_configurations.copy()
    for column in DATASET_FEATURE_COLUMNS:
        candidates[column] = dataset_features[column]
    features = _configuration_features(candidates)
    if not np.isfinite(
        features[DATASET_FEATURE_COLUMNS + CONFIGURATION_NUMERIC_COLUMNS]
        .to_numpy(dtype=float)
    ).all():
        raise ValueError("Dataset and configuration features must be finite.")

    artifact = joblib.load(model_path)
    predictions = _predict_configuration_metrics(
        artifact["validation_loss_model"],
        artifact["gap_model"],
        candidates,
    )
    recommended = _recommendation_order(
        predictions,
        "predicted_val_loss",
    ).iloc[0]
    return {
        "model": recommended["model"],
        "model_parameters": int(recommended["model_parameters"]),
        "learning_rate": float(recommended["learning_rate"]),
        "batch_size": int(recommended["batch_size"]),
        "epochs": int(recommended["epochs"]),
        "predicted_val_loss": float(recommended["predicted_val_loss"]),
        "predicted_train_validation_gap": float(
            recommended["predicted_train_validation_gap"]
        ),
    }


def build_candidate_configurations(
    models: list[str],
    learning_rates: list[float],
    batch_sizes: list[int],
    epochs: int,
    vocab_size: int,
    num_output: int,
    max_case_length: int,
) -> pd.DataFrame:
    if min(vocab_size, num_output, max_case_length, epochs) <= 0:
        raise ValueError(
            "Vocabulary size, output size, prefix length, and epochs must be positive."
        )
    if not models or not learning_rates or not batch_sizes:
        raise ValueError(
            "Models, learning rates, and batch sizes must be non-empty."
        )

    from src.models.processtransformer.models import recurrent, transformer
    from src.train import (
        _get_recurrent_variant_config,
        _get_transformer_variant_config,
    )

    rows = []
    for model_name in models:
        recurrent_variant = _get_recurrent_variant_config(model_name)
        if recurrent_variant is not None:
            model = recurrent.get_next_activity_model(
                max_case_length=max_case_length,
                vocab_size=vocab_size,
                output_dim=num_output,
                model_name=recurrent_variant["model_type"],
                units=recurrent_variant["units"],
                embed_dim=recurrent_variant["embed_dim"],
                dense_units=recurrent_variant["dense_units"],
            )
        else:
            transformer_variant = _get_transformer_variant_config(model_name)
            model = transformer.get_next_activity_model(
                max_case_length=max_case_length,
                vocab_size=vocab_size,
                output_dim=num_output,
                embed_dim=transformer_variant["embed_dim"],
                num_heads=transformer_variant["num_heads"],
                ff_dim=transformer_variant["ff_dim"],
            )
        parameter_count = int(model.count_params())
        del model

        for learning_rate in learning_rates:
            for batch_size in batch_sizes:
                rows.append({
                    "model": model_name,
                    "model_parameters": parameter_count,
                    "learning_rate": float(learning_rate),
                    "batch_size": int(batch_size),
                    "epochs": int(epochs),
                })
    return pd.DataFrame(rows)


def recommend_new_dataset_configuration(
    train_df: pd.DataFrame,
    x_word_dict: dict,
    y_word_dict: dict,
    nr_train_cases: int,
    config_path: str | Path = "training_config.json",
    model_path: str | Path = (
        DEFAULT_OUTPUT_DIR / "configuration_meta_model.joblib"
    ),
) -> dict:
    from src.train import _get_max_case_length, _training_complexity_metrics

    config_file_path = Path(config_path)
    if not config_file_path.exists():
        raise FileNotFoundError(f"Training configuration not found: {config_file_path}")
    with config_file_path.open("r", encoding="utf-8") as config_file:
        training_config = json.load(config_file)

    dataset_features = _training_complexity_metrics(
        train_df,
        nr_train_cases=nr_train_cases,
    )
    candidate_configurations = build_candidate_configurations(
        models=training_config["models"],
        learning_rates=training_config["learning_rate"],
        batch_sizes=training_config["batch_size"],
        epochs=training_config["epochs"],
        vocab_size=len(x_word_dict),
        num_output=len(y_word_dict),
        max_case_length=_get_max_case_length(train_df["prefix"].values),
    )
    return recommend_configuration(
        dataset_features=dataset_features,
        candidate_configurations=candidate_configurations,
        model_path=model_path,
    )
