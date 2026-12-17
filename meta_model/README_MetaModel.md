# Configuration Meta-Model

## End-to-end run

From the repository root, run:

```bash
uv run main.py
```

To rerun only the meta-model analysis using the existing
`results/results.csv`, without preprocessing or training the process models:

```bash
uv run main.py --metaonly
```

The `--meta-only` spelling is also accepted.

The default `training_config.json` sweeps seven Transformer sizes plus four
LSTM and four RNN sizes, learning rates, and batch sizes for each dataset.
Each measured dataset/configuration pair is a separate meta-model training
row. The model predicts both validation loss and the train-validation gap
from dataset-complexity features and configuration features, including model
family, parameter count, learning rate, batch size, and epoch limit.

Leave-one-dataset-out evaluation scores every candidate configuration for the
held-out log and recommends the one with the lowest predicted validation loss;
ties go to the smaller model. The recommendation is compared with the best
measured configuration (oracle) and the configuration with the best mean
validation loss across the training logs. At least two datasets are required.

Ridge regularization strength (`alpha`) is selected from a logarithmic grid
using an inner leave-one-dataset-out search within each outer training fold.
The validation-loss model minimizes recommendation regret, while the
train-validation-gap model minimizes mean absolute error and also compares
Ridge against a training-mean baseline. This keeps the outer held-out dataset
out of hyperparameter selection and avoids forcing a complex predictor when
the gap does not generalize across logs. Gap selection uses the one-standard-
error rule to prefer the simpler predictor when its score is statistically
indistinguishable from the best score. The final saved models use
hyperparameters selected by the same search across all available datasets.

Cases are shuffled into train/validation/test splits with a fixed seed before
prefix generation. Activity vocabularies are built from the training cases
only, and unseen validation/test activities map to `[UNK]`. Both training and
validation loss for the saved train-validation gap are evaluated on the same
restored best-validation checkpoint.

Artifacts are written to `meta_model/outputs/model_size_prediction/`:

- `leave_one_dataset_out_candidate_predictions.csv`: out-of-fold predictions
  for every candidate configuration
- `leave_one_dataset_out_recommendations.csv`: recommended model and
  hyperparameters, measured outcomes, oracle, baseline, and the measured
  ranks of both the recommendation and baseline among candidates per held-out log
- `leave_one_dataset_out_configuration_ranking.csv`: per-dataset leaderboard
  sorted by measured validation loss; includes measured and predicted ranks and
  marks the meta-model recommendation and the baseline configuration
- `leave_one_dataset_out_metrics.csv`: per-log and overall prediction and
  recommendation metrics
- `meta_model_hyperparameter_search.csv`: inner-fold score for each tested
  Ridge alpha and the selected alpha
- `configuration_meta_model.joblib`: final models fitted on all measured
  configurations

For a new log, call `recommend_new_dataset_configuration(train_df,
x_word_dict, y_word_dict, nr_train_cases)` after preprocessing its training
split. The helper
derives the dataset features, calculates exact parameter counts for every model
in `training_config.json`, scores its model/hyperparameter candidates, and
returns the recommended configuration. `recommend_configuration` is also
available when candidate configurations and dataset features have already
been prepared.
The current dataset collection is small, so cross-validation metrics should
be interpreted as an initial estimate rather than a strong generalization
guarantee.
