# Meta-Model

## End-to-end run

From the repository root, run:

```bash
uv run main.py
```

After all configured training combinations complete, `main.py` reads
`results/results.csv`, including the complexity metrics calculated from each
configuration's training split. It trains the XGBoost meta-model on all
available datasets except `META_EVALUATION_DATASET`, then evaluates it on that
held-out dataset. The default held-out dataset is `bpi12`.

The target is `train_validation_gap`: validation loss minus training loss at
the epoch with the minimum validation loss. Each result row identifies one
dataset, model, learning rate, and batch size. It also contains case/variant
counts, mean trace length, mean within-trace activity entropy, and variant
entropy, all calculated from the training split. Positive and negative gaps
are retained. The model, evaluation metrics, predictions, and SHAP artifacts
are written to `meta_model/outputs/`.

## Configuration

The target column, held-out dataset, feature selection, and complexity features
are configured in `analysis_config.py`. The meta-model requires at least one
training dataset besides the held-out dataset, and result rows must have
train-validation gaps, model parameter counts, learning-rate/batch-size values,
and the training-split complexity metrics.
