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
        META_EVALUATION_DATASET,
        META_MODEL_COLS_TO_DROP,
        META_MODEL_DEFAULT_FEATURES,
        TARGET_COLUMN,
    )
else:
    from analysis_config import (
        COLS_FOR_PCA,
        LOGARITHMIC_FEATURES,
        META_EVALUATION_DATASET,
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


def _training_split_path(results_root: Path, result_config: pd.Series) -> Path:
    dataset = str(result_config["dataset"])
    model = str(result_config["model"])
    fraction = float(result_config["fraction"])
    output_suffix = str(result_config.get("output_suffix", "") or "")

    fraction_label = f"_frac{fraction:.5f}" if fraction < 1.0 else ""
    base_path = (
        results_root
        / dataset
        / f"split_train_{model}{fraction_label}{output_suffix}.csv"
    )
    if base_path.exists():
        return base_path
    raise FileNotFoundError(
        f"Training split for dataset={dataset}, model={model}, "
        f"fraction={fraction} not found at {base_path}."
    )


def _training_split_features(split_path: Path, max_trace_length: int) -> dict:
    split_df = pd.read_csv(split_path, usecols=["case_id", "prefix"])
    case_traces = split_df.groupby("case_id", sort=False)["prefix"].agg(
        lambda prefixes: max(
            (str(prefix) for prefix in prefixes.dropna()),
            key=lambda prefix: len(prefix.split()),
            default="",
        )
    )
    if max_trace_length > 0:
        case_traces = case_traces.map(
            lambda trace: " ".join(trace.split()[-max_trace_length:])
        )
    case_traces = case_traces[case_traces.str.len() > 0]
    if case_traces.empty:
        raise ValueError(f"Training split has no cases: {split_path}")

    trace_lengths = case_traces.map(lambda trace: len(trace.split()))
    variant_counts = case_traces.value_counts()
    variant_probabilities = variant_counts / variant_counts.sum()
    trace_entropy = float(
        -(variant_probabilities * np.log2(variant_probabilities)).sum()
    )
    activities = {
        activity
        for trace in case_traces
        for activity in trace.split()
    }
    nr_cases = int(len(case_traces))
    nr_variants = int(case_traces.nunique())

    return {
        "nr_cases": nr_cases,
        "nr_distinct_activities": len(activities),
        "nr_variants": nr_variants,
        "relative_nr_variants": nr_variants / nr_cases,
        "max_actual_trace_length": int(trace_lengths.max()),
        "mean_trace_length": float(trace_lengths.mean()),
        "trace_entropy": trace_entropy,
    }


def build_feature_dataset(results_csv: str | Path, datasets) -> pd.DataFrame:
    results = pd.read_csv(results_csv)
    required_columns = {
        "dataset",
        "model",
        "fraction",
        "model_parameters",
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

    results["fraction"] = pd.to_numeric(results["fraction"], errors="coerce")
    results["max_trace_length"] = pd.to_numeric(
        results["max_trace_length"],
        errors="coerce",
    ).fillna(0).astype(int)
    results[TARGET_COLUMN] = pd.to_numeric(results[TARGET_COLUMN], errors="coerce")
    results["model_parameters"] = pd.to_numeric(
        results["model_parameters"],
        errors="coerce",
    )
    selected_results = results.loc[results["dataset"].isin(datasets)].copy()
    if selected_results.empty:
        raise ValueError(
            f"No result rows found for datasets: {sorted(datasets)}"
        )
    if selected_results[[TARGET_COLUMN, "model_parameters"]].isna().any().any():
        raise ValueError(
            "Selected result rows contain missing train-validation gaps or "
            "model parameter counts."
        )

    group_columns = [
        "dataset",
        "model",
        "fraction",
        "max_trace_length",
        "entropy_sampling",
        "output_suffix",
    ]
    feature_rows = []
    for _, result_group in selected_results.groupby(
        group_columns,
        dropna=False,
        sort=False,
    ):
        config = result_group.iloc[0]
        split_path = _training_split_path(Path(results_csv).parent, config)
        feature_row = _training_split_features(
            split_path,
            max_trace_length=int(config["max_trace_length"]),
        )
        feature_row.update({
            "fraction": float(config["fraction"]),
            "model_parameters": float(result_group["model_parameters"].mean()),
            TARGET_COLUMN: float(result_group[TARGET_COLUMN].mean()),
        })
        feature_rows.append(feature_row)

    return pd.DataFrame(feature_rows)


def _add_derived_features(
    df: pd.DataFrame,
    scaler: StandardScaler | None = None,
    pca: PCA | None = None,
):
    df = df.copy()
    df["feature_space"] = (
        df["max_actual_trace_length"] * df["nr_distinct_activities"]
    )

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
    print(f"MAE: {mae:.4f}")
    print(f"R² Score: {r2:.4f}")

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
    return model_path


def train_meta_model(results_csv, train_datasets, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_training_data = build_feature_dataset(results_csv, train_datasets)
    training_data, scaler, pca = _add_derived_features(raw_training_data)
    training_data.to_csv(output_dir / "training_data_complete.csv", index=False)

    model_path = run_xgb_regressor(
        df=training_data,
        model_type='',
        dataset='training_datasets',
        output_dir=output_dir,
        cols_to_drop=META_MODEL_COLS_TO_DROP,
    )
    return model_path, scaler, pca


def evaluate_dataset(
    dataset,
    results_csv,
    xgb_model_json,
    output_dir: Path,
    scaler: StandardScaler,
    pca: PCA,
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

    pd.DataFrame({
        TARGET_COLUMN: y_eval.to_numpy(),
        "predicted_train_validation_gap": y_pred,
    }).to_csv(output_dir / f"evaluation_{dataset}.csv", index=False)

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


def run_meta_model_pipeline(results_csv: str | Path = "./results/results.csv") -> None:
    results_csv = Path(results_csv)
    if not results_csv.exists():
        raise FileNotFoundError(f"Training results CSV not found: {results_csv}")

    result_datasets = pd.read_csv(results_csv, usecols=["dataset"])["dataset"]
    available_datasets = sorted(result_datasets.dropna().astype(str).unique())
    if META_EVALUATION_DATASET not in available_datasets:
        raise ValueError(
            f"Evaluation dataset '{META_EVALUATION_DATASET}' is missing from "
            f"{results_csv}."
        )
    train_datasets = [
        dataset
        for dataset in available_datasets
        if dataset != META_EVALUATION_DATASET
    ]
    if not train_datasets:
        raise ValueError(
            "At least one dataset besides the evaluation dataset is required "
            "to train the meta-model."
        )

    output_dir = Path(__file__).parent / "outputs"
    print(f"Training meta-model on datasets: {train_datasets}")
    model_path, scaler, pca = train_meta_model(
        results_csv=results_csv,
        train_datasets=train_datasets,
        output_dir=output_dir,
    )
    print(f"Evaluating meta-model on dataset: {META_EVALUATION_DATASET}")
    evaluate_dataset(
        dataset=META_EVALUATION_DATASET,
        results_csv=results_csv,
        xgb_model_json=model_path,
        output_dir=output_dir,
        scaler=scaler,
        pca=pca,
    )

    print("END META-MODEL TRAINING AND EVALUATION")


if __name__ == "__main__":
    run_meta_model_pipeline()

