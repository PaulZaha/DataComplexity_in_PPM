import pandas as pd
import numpy as np
from scipy.stats import spearmanr


# Load data

train = pd.read_csv("training_data_complete.csv")
bpi12 = pd.read_csv("training_data_complete_eval.csv")

feature_col = "feature_space" # adjust if needed
TRAIN_COLOR = "#3C89F3"#"#499A7F"
EVAL_COLOR = "#EA3356" #"#A22037"
TRAIN_ALPHA = 1.0


RENAME_MATHEMATICAL_NOTATION = {
    'model_parameters': r'$\mathcal{N}^{\theta}$',
    'feature_space': r'$\mathscr{d}(\mathcal{D})$',
    'nr_cases': r'$\mathcal{N}^{d}$',
    'dataset_complexity_pca': r'$\mathscr{c}(\mathcal{D})$'
}

# Basic statistics

def summarize(series):
    return pd.Series({

        "min": series.min(),
        "q25": series.quantile(0.25),
        "median": series.median(),
        "mean": series.mean(),
        "q75": series.quantile(0.75),
        "max": series.max(),
        "std": series.std(),
        "range": series.max() - series.min()
    })

summary = pd.DataFrame({

"Training": summarize(train[feature_col]),
"BPI12": summarize(bpi12[feature_col])

})

print(summary)

train = pd.read_csv("shap_analysis_train.csv")
eval = pd.read_csv("shap_analysis_eval.csv")

corr_train, p_train = spearmanr(
    train["feature_space"],
    train["shap_feature_space"]
)

corr_eval, p_eval = spearmanr(
    eval["feature_space"],
    eval["shap_feature_space"]
)

print("Training")
print("Correlation:", corr_train)
print("p-value:", p_train)
print("\nBPI12")
print("Correlation:", corr_eval)
print("p-value:", p_eval)

print(eval["feature_space"].nunique())
print(eval["shap_feature_space"].nunique())
print(eval["shap_feature_space"].dtype)


z = (eval["feature_space"]- train["feature_space"].mean()) / train["feature_space"].std()
print("z.min = " ,z.min())
print("z.max = " ,z.max())

import matplotlib.pyplot as plt

plt.hist(
    train["feature_space"],
    bins=30,
    alpha=0.5,
    label="Training"
)

plt.hist(
    eval["feature_space"],
    bins=30,
    alpha=0.5,
    label="BPI12")

plt.legend()
plt.show()

plt.scatter(
    train["feature_space"],
    train["shap_feature_space"],
    alpha=TRAIN_ALPHA,
    color=TRAIN_COLOR
)

plt.xlabel(RENAME_MATHEMATICAL_NOTATION[feature_col])
plt.ylabel(f"SHAP({RENAME_MATHEMATICAL_NOTATION[feature_col]})")
plt.show()


import seaborn as sns

sns.regplot(
    data=train,
    x="feature_space",
    y="shap_feature_space",
    lowess=True
)

plt.tight_layout()
plt.show()

lower = eval["feature_space"].min()
upper = eval["feature_space"].max()

train_subset = train[
(train["feature_space"] >= lower) &
(train["feature_space"] <= upper)
]


corr_subset, p_subset = spearmanr(
train_subset["feature_space"],
train_subset["shap_feature_space"]
)

print(corr_subset)

import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))

plt.scatter(
    train["feature_space"],
    train["shap_feature_space"],
    alpha=TRAIN_ALPHA,
    color=TRAIN_COLOR,
    label="Training"
)

plt.scatter(
    eval["feature_space"],
    eval["shap_feature_space"],
    alpha=0.8,
    color=EVAL_COLOR,
    label="BPI12"
)

plt.xlabel(RENAME_MATHEMATICAL_NOTATION[feature_col])
plt.ylabel(f"SHAP({RENAME_MATHEMATICAL_NOTATION[feature_col]})")
plt.legend()

plt.tight_layout()
plt.show()
