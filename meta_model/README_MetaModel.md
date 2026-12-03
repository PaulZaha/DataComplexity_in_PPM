# Meta-Model

## End-to-end run

From the repository root, run:

```bash
uv run main.py
```

After all configured training combinations complete, `main.py` reads
`results/results.csv`, including the complexity metrics calculated from each
configuration's training split. It performs leave-one-dataset-out evaluation:
each XES dataset discovered directly in `data/` is held out once, and the
meta-model is trained on all the other discovered datasets for that fold.

The target is `train_validation_gap`: validation loss minus training loss at
the epoch with the minimum validation loss. Each result row identifies one
dataset, model, learning rate, batch size, and epoch limit. It also contains case/variant
counts, mean trace length, mean within-trace activity entropy, and variant
entropy, all calculated from the training split. Positive and negative gaps
are retained. The model, evaluation metrics, predictions, and SHAP artifacts
are written to `meta_model/outputs/leave_one_dataset_out/<dataset>/`. Combined
out-of-fold predictions and per-dataset plus overall metrics are saved in
`meta_model/outputs/leave_one_dataset_out/`.

## Configuration

The target column, feature selection, and complexity features are configured
in `analysis_config.py`. The evaluation requires at least two discovered XES datasets, and result rows
must have
train-validation gaps, model parameter counts, learning-rate/batch-size values,
and the training-split complexity metrics.
