# Data Complexity in Predictive Process Monitoring - Understanding Generalization

## Installation

```bash
git clone https://github.com/PaulZaha/DataComplexity.git
cd DataComplexity
```

**Windows:**
```bash
python -m venv environment
environment\Scripts\activate
```

**Linux/Mac:**
```bash
python -m venv environment
source environment/bin/activate
```

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Add Your Dataset

Put each raw XES event log directly in `data/`. Every top-level `.xes` file is
discovered and used automatically; its filename (without `.xes`) becomes the
dataset name, for example:

```bash
data/
  bpi12.xes
  bpi17.xes
```

`main.py` reads and preprocesses these XES files directly; no `xes2csv.py`
conversion is needed. CSV-only files are not included in the discovered
datasets.

### 2. Train Models

Configure model variants, learning rates, and batch sizes in
`training_config.json`. The Cartesian product is run for every discovered XES
dataset. Set the shared epoch limit with `epochs`; GPU discovery and
distribution are controlled by `gpu_setup` (`automatic`), then run:

```bash
python main.py
```

The default configuration trains seven Transformer sizes, from
`transformerxtiny` through `transformer`, plus four sizes each of LSTM and RNN,
for every configured learning-rate and batch-size combination. Once training
is complete, the pipeline chooses each dataset's ideal model by minimum
validation loss, breaking ties in favor of fewer parameters. With at least two
datasets, it automatically evaluates a complexity-based parameter-count
meta-model using leave-one-dataset-out cross-validation. Targets, predictions,
metrics, and the final fitted model are saved under
`meta_model/outputs/model_size_prediction/`.

The default sweep includes LSTM and simple RNN variants with 16, 32, 64, and
128 recurrent units. Their embedding and dense dimensions scale proportionally
with the recurrent size; the 64-unit variants preserve the previous model
dimensions. Recurrent prefixes are right-padded for compatibility with GPU
LSTM kernels.

The default sweep contains 15 model variants, three learning rates, and three
batch sizes per dataset. GPU devices are detected automatically. Cases are
shuffled into train/validation/test splits with a fixed seed before prefixes
are generated; activity vocabularies are built from training cases only, and
unseen validation/test activities map to `[UNK]`. The saved train-validation
gap is evaluated on the same restored best-validation checkpoint.

After training, the meta-model learns from every dataset/configuration row,
predicts validation loss and train-validation gap, and recommends the
configuration with the lowest predicted validation loss (breaking ties by
fewer parameters). Leave-one-dataset-out evaluation compares the recommended
configuration with the best measured configuration and a training-fold
mean-performance configuration. `main.py` skips only configurations with a
matching result row from the current preprocessing/training versions.
If the central `results/results.csv` is missing a completed configuration,
the pipeline also checks its individual `results/<dataset>/config_runs/`
result file, validates it, and restores the row before skipping training.
Newly completed worker results are merged immediately, so they are retained
if a later worker fails.

### 3. Analyze Results

Generate performance visualizations:

```bash
python results_analysis.py --dataset sepsis
```
