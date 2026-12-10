# Model-size Meta-Model

## End-to-end run

From the repository root, run:

```bash
uv run main.py
```

The default `training_config.json` sweeps seven Transformer sizes for each
configured dataset, learning rate, and batch size. `main.py` then selects the
ideal parameter count for each dataset from the run with minimum `val_loss`;
exact ties are resolved by choosing fewer parameters.

The meta-model uses training-split case counts and trace/variant complexity
metrics to predict the selected parameter count. It is evaluated with
leave-one-dataset-out cross-validation: each dataset is held out once, and a
baseline that predicts the exponentiated training-fold mean of `log1p`
parameter counts is reported alongside it. At least two datasets are
required for this evaluation.

Artifacts are written to `meta_model/outputs/model_size_prediction/`:

- `ideal_model_size_targets.csv`: per-dataset features and selected target
- `leave_one_dataset_out_predictions.csv`: out-of-fold parameter predictions,
  selected model and training hyperparameters, validation metrics, loss regret,
  and baseline results
- `leave_one_dataset_out_metrics.csv`: overall prediction and model-selection
  metrics
- `ideal_model_size_model.joblib`: final model fitted on all available datasets

The fitted model can be used for a new dataset with
`predict_ideal_model_parameters`, supplying the same training-split complexity
features used by the training pipeline. With only two datasets the evaluation is possible but has high uncertainty.
The current dataset collection is
small, so cross-validation metrics should be interpreted as an initial
estimate rather than a strong generalization guarantee.
