# Data Complexity Analysis

This project analyzes dataset complexity, generates normalized generalization scores, and trains a meta-model to predict those scores.

## Required Folder Structure

Before running the scripts, establish the analysis-result folders for every dataset and split:

```text
Analysis_Results_<Dataset>_Train_Splits/
Analysis_Results_<Dataset>_Test_Splits/
Analysis_Results_<Dataset>_Val_Splits/
```

Each split folder must contain one folder for every transformer model:

```text
Transformer/
Transformer_Small/
Transformer_Tiny/
Transformer_XSmall/
Transformer_XTiny/
Transformer_XXSmall/
Transformer_XXXSmall/
```

For example:

```text
Analysis_Results_BPI12_Train_Splits/
    Transformer/
    Transformer_Small/
    Transformer_Tiny/
    Transformer_XSmall/
    Transformer_XTiny/
    Transformer_XXSmall/
    Transformer_XXXSmall/
```

The analysis CSV files must be located inside the corresponding model folders and follow the filename convention used by the scripts.

The configured datasets are:

- `trafficfine`
- `bpi17`
- `sepsis`
- `bpi12`
- `hospitalbilling`

The sampled data, training histories, and result files referenced by `io_utils.py` must also exist before running the pipeline.

## Execution Order

Run the scripts from the project directory in this order:

### 1. Create dataset-complexity analysis files

```bash
python3 dataset_complexity_analysis.py
```

This reads the sampled datasets and model result files and creates the analysis CSV files under the `Analysis_Results_<Dataset>_<Split>_Splits` folders.

### 2. Generate normalized generalization scores

```bash
python3 gen_gap_vector.py
```

This creates:

```text
gen_gaps_and_norm_bpi12.csv
gen_gaps_and_norm_bpi17.csv
gen_gaps_and_norm_hospitalbilling.csv
gen_gaps_and_norm_sepsis.csv
gen_gaps_and_norm_trafficfine.csv
```

The selected metric is controlled by `METRIC` in `gen_gap_vector.py`.

### 3. Train and evaluate the meta-model

```bash
python3 evaluation_dataset_complexity.py
```

This builds the complete training dataframe, trains the XGBoost meta-model, saves the model and SHAP outputs, and evaluates it on the configured evaluation dataset.

## Dependency Note

`global_min_val_loss_and_avg_epoch1.py` does not need to be executed separately as part of the pipeline.

It is required by `gen_gap_vector.py` when:

```python
METRIC = "Standardized_Underfitting"
```

In that mode, `gen_gap_vector.py` calls `save_min_local_val_losses_per_dataset()` from the helper to obtain the local minimum validation losses used to calculate the scaled underfitting scores.

For metrics such as `Standardized_Overfitting` or `F1-Score`, this helper is not needed by the active calculation. The import can then be removed from `gen_gap_vector.py` if those modes are used exclusively.

## Configuration

Shared datasets, model types, input columns, PCA columns, and meta-model feature selection are defined in `analysis_config.py`.

The default meta-model features are:

```text
nr_cases
model_parameters
feature_space
dataset_complexity_pca
```

Optional default-feature removals can be configured with `META_MODEL_FEATURES_TO_DROP` in `analysis_config.py`.
