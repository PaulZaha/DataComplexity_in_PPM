import pandas as pd
import numpy as np
from pathlib import Path
import xgboost as xgb
from itertools import product
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import shap
import seaborn as sns

if __package__:
    from .analysis_config import (
        COLS_FOR_PCA,
        LOGARITHMIC_FEATURES,
        META_MODEL_COLS_TO_DROP,
        META_MODEL_DEFAULT_FEATURES,
        TARGET_COLUMN,
    )
else:
    from analysis_config import (
        COLS_FOR_PCA,
        LOGARITHMIC_FEATURES,
        META_MODEL_COLS_TO_DROP,
        META_MODEL_DEFAULT_FEATURES,
        TARGET_COLUMN,
    )


RENAME_MATHEMATICAL_NOTATION = {
    'model_parameters': r'$\mathcal{N}^{\theta}$',
    'feature_space': r'$\mathscr{d}(\mathcal{D})$',
    'nr_cases': r'$\mathcal{N}^{d}$',
    'dataset_complexity_pca': r'$\mathscr{c}(\mathcal{D})$'
}


def build_feature_dataset(results_csv: str | Path, datasets) -> pd.DataFrame:
    results = pd.read_csv(results_csv)
    required_columns = {
        "dataset",
        "model",
        "learning_rate",
        "batch_size",
        "epochs",
        "model_parameters",
        "nr_cases",
        "nr_distinct_activities",
        "nr_variants",
        "relative_nr_variants",
        "mean_trace_length",
        "trace_entropy",
        "variant_entropy",
        TARGET_COLUMN,
    }
    missing_columns = required_columns.difference(results.columns)
    if missing_columns:
        raise ValueError(
            "The results CSV is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    selected_results = results.loc[results["dataset"].isin(datasets)].copy()
    if selected_results.empty:
        raise ValueError(
            f"No result rows found for datasets: {sorted(datasets)}"
        )
    numeric_columns = [
        "learning_rate",
        "batch_size",
        "epochs",
        "model_parameters",
        "nr_cases",
        "nr_distinct_activities",
        "nr_variants",
        "relative_nr_variants",
        "mean_trace_length",
        "trace_entropy",
        "variant_entropy",
        TARGET_COLUMN,
    ]
    selected_results[numeric_columns] = selected_results[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )
    selected_results = selected_results.dropna(subset=numeric_columns)
    if selected_results.empty:
        raise ValueError(
            "Selected result rows contain no complete training metrics."
        )

    group_columns = [
        "dataset",
        "model",
        "learning_rate",
        "batch_size",
        "epochs",
    ]
    aggregate_columns = [
        column for column in numeric_columns if column not in group_columns
    ]
    return selected_results.groupby(
        group_columns,
        as_index=False,
        dropna=False,
        sort=False,
    )[aggregate_columns].mean()


def _add_derived_features(
    df: pd.DataFrame,
    scaler: StandardScaler | None = None,
    pca: PCA | None = None,
):
    df = df.copy()
    df["feature_space"] = df["mean_trace_length"] * df["nr_distinct_activities"]

    if LOGARITHMIC_FEATURES:
        df["feature_space"] = np.log1p(df["feature_space"])
        df["nr_cases"] = np.log1p(df["nr_cases"])
        df["model_parameters"] = np.log1p(df["model_parameters"])

    if scaler is None and pca is None:
        scaler = StandardScaler()
        pca = PCA(n_components=1)
        scaled_features = scaler.fit_transform(df[COLS_FOR_PCA])
        pca.fit(scaled_features)
        print("PCA Explained Variance Ratio: ", pca.explained_variance_ratio_)
    elif scaler is None or pca is None:
        raise ValueError("Both scaler and PCA must be provided together.")

    df["dataset_complexity_pca"] = pca.transform(
        scaler.transform(df[COLS_FOR_PCA])
    ).ravel()
    return df, scaler, pca


def run_xgb_regressor(
    df,
    model_type,
    dataset,
    output_dir: Path,
    cols_to_drop=None,
    fShowXgbImportancePlot=False,
):
    cols_to_drop = cols_to_drop or []

    if len(df) < 2:
        raise ValueError("At least two training examples are required for the meta-model.")
    output_dir.mkdir(parents=True, exist_ok=True)

    if model_type == '':
        model_type = 'All_Models'

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    if cols_to_drop:
        X = X.drop(columns=cols_to_drop)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Trainingsdaten: {X_train.shape[0]} Zeilen")
    print(f"Testdaten: {X_test.shape[0]} Zeilen")
    mean_prediction = float(y_train.mean())

    model = xgb.XGBRegressor(
        n_estimators=1500,
        learning_rate=0.015,
        max_depth=3,
        early_stopping_rounds=80,
        random_state=42,
        min_child_weight=15,
        subsample=0.7,
        colsample_bytree=0.7,
        num_parallel_tree=3,
        reg_lambda=15.0,
        reg_alpha=0.2,
    )

    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    print(f"Internal validation MAE: {mae:.4f}")
    print(f"Internal validation R² Score: {r2:.4f}")
    print(
        "Internal validation mean predictor MAE: "
        f"{mean_absolute_error(y_test, np.full(len(y_test), mean_prediction)):.4f}"
    )

    if fShowXgbImportancePlot:
        xgb.plot_importance(model, max_num_features=11, importance_type='gain')
        plt.show()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_train)
    df_analysis = X_train.copy()
    for i, col in enumerate(X_train.columns):
        df_analysis[f"shap_{col}"] = shap_values[:, i]
    df_analysis.to_csv(output_dir / "shap_analysis_train.csv", index=False)

    plt.figure(figsize=(12, 4))
    shap.summary_plot(shap_values, X_train.rename(columns=RENAME_MATHEMATICAL_NOTATION), alpha=0.9, show=False)
    plt.savefig(output_dir / f"SHAP_{model_type}_{dataset}.pdf")
    plt.close()

    plt.figure(figsize=(12, 4))
    shap_interaction = explainer.shap_interaction_values(X_train)
    shap.summary_plot(
        shap_interaction,
        X_train.rename(columns=RENAME_MATHEMATICAL_NOTATION),
        alpha=0.9,
        show=False,
    )
    plt.savefig(output_dir / 'SHAP_Interaction_Plot.png')
    plt.close()

    features = [feature for feature in META_MODEL_DEFAULT_FEATURES if feature in X_train.columns]
    for feat_x, feat_color in product(features, repeat=2):
        fig, plot_axis = plt.subplots(figsize=(12, 4))
        shap.dependence_plot(
            ind=feat_x,
            interaction_index=feat_color,
            shap_values=shap_values,
            features=X_train,
            ax=plot_axis,
            show=False,
        )
        plot_axis.set_xlabel(RENAME_MATHEMATICAL_NOTATION.get(feat_x, feat_x))
        plot_axis.set_ylabel(f"SHAP({RENAME_MATHEMATICAL_NOTATION.get(feat_x, feat_x)})")
        cbar = fig.axes[-1]  # last axis is usually the colorbar
        #cbar.set_ylabel(RENAME_MATHEMATICAL_NOTATION.get(feat_color, feat_color))

        fig.set_size_inches(12, 4)
        fig.savefig(
            output_dir / f"SHAP_Dependence_{feat_x}_{feat_color}.pdf",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    shap_df = pd.DataFrame(shap_values, columns=X_train.columns)
    shap_corr = shap_df.corr(method='spearman')
    raw_corr = X_train.corr(method='spearman')

    fig, ax = plt.subplots(1, 2, figsize=(20, 8))
    sns.heatmap(raw_corr, annot=True, cmap='viridis', ax=ax[0], cbar=False)
    ax[0].set_title('Korrelation der Rohdaten (Features)')
    sns.heatmap(shap_corr, annot=True, cmap='RdBu_r', center=0, ax=ax[1])
    ax[1].set_title('Korrelation der SHAP-Values (Modell-Logik)')
    plt.tight_layout()
    plt.savefig(output_dir / 'Korr_Matrizen.png')
    plt.close()

    model_path = output_dir / "xgboost_train_validation_gap.json"
    model.save_model(str(output_dir / "xgboost_train_validation_gap.ubj"))
    model.save_model(str(model_path))
    return model_path, mean_prediction


def train_meta_model(results_csv, train_datasets, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_training_data = build_feature_dataset(results_csv, train_datasets)
    training_data, scaler, pca = _add_derived_features(raw_training_data)
    training_data.to_csv(output_dir / "training_data_complete.csv", index=False)

    model_path, mean_prediction = run_xgb_regressor(
        df=training_data,
        model_type='',
        dataset='training_datasets',
        output_dir=output_dir,
        cols_to_drop=META_MODEL_COLS_TO_DROP,
    )
    return model_path, scaler, pca, mean_prediction


def evaluate_dataset(
    dataset,
    results_csv,
    xgb_model_json,
    output_dir: Path,
    scaler: StandardScaler,
    pca: PCA,
    mean_prediction: float,
):
    xgb_model = xgb.Booster()
    xgb_model.load_model(str(xgb_model_json))

    raw_eval_data = build_feature_dataset(results_csv, [dataset])
    df_eval, _, _ = _add_derived_features(raw_eval_data, scaler=scaler, pca=pca)
    output_dir.mkdir(parents=True, exist_ok=True)
    df_eval.to_csv(output_dir / "training_data_complete_eval.csv", index=False)

    target_column = TARGET_COLUMN
    X_eval = df_eval.drop(columns=META_MODEL_COLS_TO_DROP + [target_column], errors="ignore")
    y_eval = df_eval[target_column]

    X_eval_dMat = xgb.DMatrix(data=X_eval)
    y_pred = xgb_model.predict(X_eval_dMat)

    mae = mean_absolute_error(y_eval, y_pred)
    r2 = r2_score(y_eval, y_pred) if len(y_eval) > 1 else np.nan
    print(f"MAE: {mae:.4f}")
    print(f"R² Score: {r2:.4f}")
    mean_predictions = np.full(len(y_eval), mean_prediction)
    mean_mae = mean_absolute_error(y_eval, mean_predictions)
    mean_r2 = r2_score(y_eval, mean_predictions) if len(y_eval) > 1 else np.nan
    print(f"Mean predictor MAE: {mean_mae:.4f}")
    print(f"Mean predictor R² Score: {mean_r2:.4f}")

    prediction_columns = [
        "dataset",
        "model",
        "learning_rate",
        "batch_size",
        "epochs",
    ]
    predictions = df_eval[prediction_columns].copy()
    predictions[TARGET_COLUMN] = y_eval.to_numpy()
    predictions["predicted_train_validation_gap"] = y_pred
    predictions["mean_predicted_train_validation_gap"] = mean_predictions
    predictions.to_csv(output_dir / f"evaluation_{dataset}.csv", index=False)

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_eval)
    df_analysis = X_eval.copy()
    for i, col in enumerate(X_eval.columns):
        df_analysis[f"shap_{col}"] = shap_values[:, i]
    df_analysis.to_csv(output_dir / "shap_analysis_eval.csv", index=False)

    plt.figure(figsize=(12, 4))
    shap.summary_plot(shap_values, X_eval.rename(columns=RENAME_MATHEMATICAL_NOTATION), alpha=0.9, show=False)
    plt.savefig(output_dir / f"SHAP_TEST_{dataset.upper()}.pdf")
    plt.close()
    shap.summary_plot(shap_values, X_eval.rename(columns=RENAME_MATHEMATICAL_NOTATION), alpha=0.9, show=False)
    plt.savefig(output_dir / 'SHAP_Summary_Eval.pdf')
    plt.close()

    return predictions


def run_meta_model_pipeline(
    results_csv: str | Path = "./results/results.csv",
    datasets: list[str] | None = None,
) -> None:
    results_csv = Path(results_csv)
    if not results_csv.exists():
        raise FileNotFoundError(f"Training results CSV not found: {results_csv}")

    result_datasets = pd.read_csv(results_csv, usecols=["dataset"])["dataset"]
    available_datasets = sorted(result_datasets.dropna().astype(str).unique())
    evaluation_datasets = (
        available_datasets
        if datasets is None
        else list(dict.fromkeys(str(dataset) for dataset in datasets))
    )
    missing_datasets = set(evaluation_datasets).difference(available_datasets)
    if missing_datasets:
        raise ValueError(
            "Configured datasets are missing from the results CSV: "
            f"{sorted(missing_datasets)}"
        )
    if len(evaluation_datasets) < 2:
        raise ValueError(
            "Leave-one-dataset-out evaluation requires at least two datasets."
        )

    output_dir = Path(__file__).parent / "outputs"
    fold_root = output_dir / "leave_one_dataset_out"
    fold_metrics = []
    fold_predictions = []
    for evaluation_dataset in evaluation_datasets:
        train_datasets = [
            dataset
            for dataset in evaluation_datasets
            if dataset != evaluation_dataset
        ]
        fold_output_dir = fold_root / evaluation_dataset
        print(
            f"Hold-out: {evaluation_dataset}; "
            f"training on: {train_datasets}"
        )
        model_path, scaler, pca, mean_prediction = train_meta_model(
            results_csv=results_csv,
            train_datasets=train_datasets,
            output_dir=fold_output_dir,
        )
        predictions = evaluate_dataset(
            dataset=evaluation_dataset,
            results_csv=results_csv,
            xgb_model_json=model_path,
            output_dir=fold_output_dir,
            scaler=scaler,
            pca=pca,
            mean_prediction=mean_prediction,
        )
        fold_predictions.append(predictions)
        fold_metrics.append({
            "evaluation_dataset": evaluation_dataset,
            "training_datasets": ", ".join(train_datasets),
            "n_samples": len(predictions),
            "mae": mean_absolute_error(
                predictions[TARGET_COLUMN],
                predictions["predicted_train_validation_gap"],
            ),
            "r2": (
                r2_score(
                    predictions[TARGET_COLUMN],
                    predictions["predicted_train_validation_gap"],
                )
                if len(predictions) > 1
                else np.nan
            ),
            "mean_predictor_mae": mean_absolute_error(
                predictions[TARGET_COLUMN],
                predictions["mean_predicted_train_validation_gap"],
            ),
            "mean_predictor_r2": (
                r2_score(
                    predictions[TARGET_COLUMN],
                    predictions["mean_predicted_train_validation_gap"],
                )
                if len(predictions) > 1
                else np.nan
            ),
        })

    all_predictions = pd.concat(fold_predictions, ignore_index=True)
    all_predictions.to_csv(
        fold_root / "leave_one_dataset_out_predictions.csv",
        index=False,
    )
    overall_metrics = {
        "evaluation_dataset": "ALL",
        "training_datasets": "all other configured datasets per fold",
        "n_samples": len(all_predictions),
        "mae": mean_absolute_error(
            all_predictions[TARGET_COLUMN],
            all_predictions["predicted_train_validation_gap"],
        ),
        "r2": (
            r2_score(
                all_predictions[TARGET_COLUMN],
                all_predictions["predicted_train_validation_gap"],
            )
            if len(all_predictions) > 1
            else np.nan
        ),
        "mean_predictor_mae": mean_absolute_error(
            all_predictions[TARGET_COLUMN],
            all_predictions["mean_predicted_train_validation_gap"],
        ),
        "mean_predictor_r2": (
            r2_score(
                all_predictions[TARGET_COLUMN],
                all_predictions["mean_predicted_train_validation_gap"],
            )
            if len(all_predictions) > 1
            else np.nan
        ),
    }
    pd.DataFrame(fold_metrics + [overall_metrics]).to_csv(
        fold_root / "leave_one_dataset_out_metrics.csv",
        index=False,
    )

    print(f"Leave-one-dataset-out results saved to {fold_root}")
    print("END LEAVE-ONE-DATASET-OUT META-MODEL EVALUATION")


if __name__ == "__main__":
    run_meta_model_pipeline()

