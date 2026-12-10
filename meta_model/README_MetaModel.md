# Configuration Meta-Model

## End-to-end run

From the repository root, run:

```bash
uv run main.py
```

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

Cases are shuffled into train/validation/test splits with a fixed seed before
prefix generation. Activity vocabularies are built from the training cases
only, and unseen validation/test activities map to `[UNK]`. Both training and
validation loss for the saved train-validation gap are evaluated on the same
restored best-validation checkpoint.

Artifacts are written to `meta_model/outputs/model_size_prediction/`:

- `leave_one_dataset_out_candidate_predictions.csv`: out-of-fold predictions
  for every candidate configuration
- `leave_one_dataset_out_recommendations.csv`: recommended model and
  hyperparameters, measured outcomes, oracle, and baseline per held-out log
- `leave_one_dataset_out_metrics.csv`: per-log and overall prediction and
  recommendation metrics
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
