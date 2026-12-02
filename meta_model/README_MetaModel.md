# Meta-Model

## End-to-end run

From the repository root, run:

```bash
uv run main.py
```

After all configured training combinations complete, `main.py` reads
`results/results.csv` and the corresponding `results/<dataset>/split_train_*.csv`
files. It builds dataset-complexity features, trains the XGBoost meta-model on
all available datasets except `META_EVALUATION_DATASET`, then evaluates it on
that held-out dataset. The default held-out dataset is `bpi12`.

The target is `train_validation_gap`: for each run, validation loss minus
training loss at the epoch with that run's minimum validation loss. Gaps from
multiple runs of the same configuration are averaged. Each configuration uses
one filtered split, shared by its training runs. Positive and negative gaps are
retained. The model, evaluation metrics, predictions, and SHAP artifacts are
written to `meta_model/outputs/`.

## Configuration

The target column, held-out dataset, feature selection, and complexity features
are configured in `analysis_config.py`. The meta-model requires at least one
training dataset besides the held-out dataset, and result rows must have
train-validation gaps and model parameter counts.
