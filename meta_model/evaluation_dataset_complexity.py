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

from analysis_config import (
    MODEL_NAME_MAP,
    MODEL_TYPES_EVALUATION,
    META_MODEL_COLS_TO_DROP,
    META_MODEL_DEFAULT_FEATURES,
    COLS_FOR_PCA,
    BASE_INFORMATION_COLUMNS,
    EVALUATION_OF_META_MODEL,
    LOGARITHMIC_FEATURES,
    TARGET_COLUMN,
)


RENAME_MATHEMATICAL_NOTATION = {
    'model_parameters': r'$\mathcal{N}^{\theta}$',
    'feature_space': r'$\mathscr{d}(\mathcal{D})$',
    'nr_cases': r'$\mathcal{N}^{d}$',
    'dataset_complexity_pca': r'$\mathscr{c}(\mathcal{D})$'
}


def concat_filename(
        dataset='bpi12',
        model_type='transformer',
        run_type='test',
        name_part_entropy='enthigh',
        max_trace_length='0'
):
    return (f"analysis_{dataset}_{model_type}_{run_type}_"
            f"{name_part_entropy}_mtl_{max_trace_length}.csv")


def _load_gap_targets(gen_gap_csv_path: str, model_type: str) -> pd.DataFrame:
    df_targets = pd.read_csv(
        gen_gap_csv_path,
        sep=';',
        usecols=['filename', TARGET_COLUMN],
    )

    regex_pattern = r'^([^_]+)_frac([\d.]+)_mtl(\d+)(?:_(\w+))?(?:\.csv)'
    extracted = df_targets['filename'].str.extract(regex_pattern)
    extracted.columns = ['model_type', 'fraction', 'max_trace_len', 'entropy_type']

    extracted['fraction'] = pd.to_numeric(extracted['fraction'])
    extracted['entropy_type'] = extracted['entropy_type'].fillna('random')

    targets = pd.concat([extracted, df_targets[TARGET_COLUMN]], axis=1)
    return targets[targets['model_type'] == model_type].copy()


def read_only_train_data(
        dataset='bpi12',
        model_type='transformer',
        max_trace_lens=('0',),
        samples=None,
):
    if samples is None:
        samples = [f'sample_{i}' for i in range(1, 11)]

    script_path = Path(__file__).parent
    model_folder_name = MODEL_NAME_MAP.get(model_type, model_type)
    base_train = script_path / f"Analysis_Results_{dataset.upper()}_Train_Splits" / model_folder_name

    gap_targets = _load_gap_targets(
        f"gen_gaps_and_targets_{dataset}.csv",
        model_type,
    )
    gap_targets.to_csv('gap_target_filtered.csv')

    df_train_list = []

    for sample in samples:
        for mtl in max_trace_lens:
            f_train = base_train / concat_filename(dataset, model_type, 'train', sample, mtl)
            if f_train.exists():
                temp_train = pd.read_csv(f_train, usecols=BASE_INFORMATION_COLUMNS)
                temp_train['max_trace_len'] = mtl
                temp_train['entropy_type'] = sample
                df_train_list.append(temp_train)

    df_train = pd.concat(df_train_list, ignore_index=True)
    df_train.to_csv('training_data_for_xgboost_regressor_without_gap_target.csv')

    df_train = pd.merge(
        df_train,
        gap_targets[
            ['fraction', 'max_trace_len', 'entropy_type', TARGET_COLUMN]
        ],
        on=['fraction', 'max_trace_len', 'entropy_type'],
        how='left',
    )
    df_train = df_train.drop(columns=['max_trace_len', 'entropy_type'])
    df_train.to_csv('training_data_for_xgboost_regressor.csv')
    return df_train


def _add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['nr_cases'] = df['nr_cases'] * 1000
    df['feature_space'] = df['max_actual_trace_length'] * df['nr_distinct_activities']

    if LOGARITHMIC_FEATURES:
        df['feature_space'] = np.log1p(df['max_actual_trace_length'] * df['nr_distinct_activities'])
        df['nr_cases'] = np.log1p(df['nr_cases'])
        df['model_parameters'] = np.log1p(df['model_parameters'])

    data_complexity_scaled = StandardScaler().fit_transform(df[COLS_FOR_PCA])
    pca = PCA(n_components=1)
    pca_result = pca.fit_transform(data_complexity_scaled)
    print("PCA Explained Variance Ratio: ", pca.explained_variance_ratio_)
    df.loc[:, 'dataset_complexity_pca'] = pca_result.ravel()
    return df


def build_feature_dataset(datasets, models, max_trace_lens=('0',)) -> pd.DataFrame:
    df_list = [
        read_only_train_data(dataset, model, max_trace_lens=list(max_trace_lens))
        for dataset in datasets
        for model in models
    ]
    df = pd.concat(df_list)
    return _add_derived_features(df)


def run_xgb_regressor(
    df,
    model_type,
    dataset,
    cols_to_drop=None,
    fShowXgbImportancePlot=False,
):
    cols_to_drop = cols_to_drop or []

    if df.empty:
        return 0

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
    df_analysis.to_csv("shap_analysis_train.csv", index=False)

    plt.figure(figsize=(12, 4))
    shap.summary_plot(shap_values, X_train.rename(columns=RENAME_MATHEMATICAL_NOTATION), alpha=0.9, show=False)
    plt.savefig(f"SHAP_{model_type}_{dataset}.pdf")
    plt.close()

    plt.figure(figsize=(12, 4))
    shap_interaction = explainer.shap_interaction_values(X_train)
    shap.summary_plot(
        shap_interaction,
        X_train.rename(columns=RENAME_MATHEMATICAL_NOTATION),
        alpha=0.9,
        show=False,
    )
    plt.savefig('SHAP_Interaction_Plot.png')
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
        fig.savefig(f"SHAP_Dependence_{feat_x}_{feat_color}.pdf", dpi=300, bbox_inches="tight")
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
    plt.savefig('Korr_Matrizen.png')
    plt.close()

    model.save_model("xgboost_model_relative_nr_variants.ubj")
    model.save_model("xgboost_model_relative_nr_variants.json")


def train_meta_model():
    df = build_feature_dataset(
        datasets=['trafficfine', 'bpi17', 'sepsis', 'hospitalbilling'],
        models=MODEL_TYPES_EVALUATION,
    )
    df.to_csv('training_data_complete.csv', index=False)

    run_xgb_regressor(
        df=df,
        model_type='',
        dataset='all_datasets',
        cols_to_drop=META_MODEL_COLS_TO_DROP,
    )


def evaluate_dataset(dataset, xgb_model_json):
    xgb_model = xgb.Booster()
    xgb_model.load_model(xgb_model_json)

    df_eval = build_feature_dataset(datasets=[dataset], models=MODEL_TYPES_EVALUATION)
    df_eval.to_csv('training_data_complete_eval.csv', index=False)

    target_column = TARGET_COLUMN
    X_eval = df_eval.drop(columns=META_MODEL_COLS_TO_DROP + [target_column], errors="ignore")
    y_eval = df_eval[target_column]

    X_eval_dMat = xgb.DMatrix(data=X_eval)
    y_pred = xgb_model.predict(X_eval_dMat)

    mae = mean_absolute_error(y_eval, y_pred)
    r2 = r2_score(y_eval, y_pred)
    print(f"MAE: {mae:.4f}")
    print(f"R² Score: {r2:.4f}")

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_eval)
    df_analysis = X_eval.copy()
    for i, col in enumerate(X_eval.columns):
        df_analysis[f"shap_{col}"] = shap_values[:, i]
    df_analysis.to_csv("shap_analysis_eval.csv", index=False)

    plt.figure(figsize=(12, 4))
    shap.summary_plot(shap_values, X_eval.rename(columns=RENAME_MATHEMATICAL_NOTATION), alpha=0.9, show=False)
    plt.savefig(f"SHAP_TEST_{dataset.upper()}.pdf")
    plt.close()
    shap.summary_plot(shap_values, X_eval.rename(columns=RENAME_MATHEMATICAL_NOTATION), alpha=0.9, show=False)
    plt.savefig('SHAP_Summary_Eval.pdf')
    plt.close()


if __name__ == "__main__":

    train_meta_model()

    if EVALUATION_OF_META_MODEL:
        evaluate_dataset(
            dataset='bpi12',
            xgb_model_json='xgboost_model_relative_nr_variants.json',
        )

    print('END MODEL GENERATION')

