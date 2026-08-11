from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def display_label(column: str) -> str:
    if column == "nr_cases":
        return r"$\mathcal{N}^{~d}$"
    elif column == "model_parameters":
        return r"$\mathcal{N}^{~\theta}$"
    elif column == "feature_space":
        return r"$d(\mathcal{D})$"
    elif column == "dataset_complexity_pca":
        return r"$c(\mathcal{D})$"
    return column


def main():
    data_path = Path(__file__).with_name("data.csv")
    df = pd.read_csv(data_path)
    df = df[
        [
            "nr_cases",
            "model_parameters",
            "feature_space",
            "dataset_complexity_pca",
        ]
    ]

    numeric_df = df.select_dtypes(include="number")
    n_cols = 2
    n_rows = (len(numeric_df.columns) + n_cols - 1) // n_cols

    sns.set_theme(style="whitegrid", context="talk")
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
    axes = axes.flatten()

    for ax, column in zip(axes, numeric_df.columns):
        sns.boxplot(
            x=numeric_df[column],
            ax=ax,
            color="#B10034",
            showfliers=False,
        )
        sns.stripplot(
            x=numeric_df[column],
            ax=ax,
            color="#179C7D",
            size=4,
            alpha=0.45,
            jitter=0.18,
        )
        label = display_label(column)
        ax.set_xlabel(label)

    for ax in axes[len(numeric_df.columns):]:
        fig.delaxes(ax)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
