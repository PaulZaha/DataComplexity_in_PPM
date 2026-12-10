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
`transformerxtiny` through `transformer`, for every configured learning-rate
and batch-size combination. Once training is complete, the pipeline chooses
each dataset's ideal size by minimum validation loss, breaking ties in favor
of fewer parameters. With at least three datasets, it automatically evaluates
a complexity-based parameter-count meta-model using leave-one-dataset-out
cross-validation. Targets, predictions, metrics, and the final fitted model
are saved under `meta_model/outputs/model_size_prediction/`.

The `models` list supports `lstm` and `rnn` (a simple RNN) alongside
`transformer` and its variants. Both recurrent models use a masked activity
embedding, 64 recurrent units, and predict the next activity.
Their prefixes are right-padded for compatibility with GPU LSTM kernels.

GPU devices are detected automatically. Configurations run in parallel across
available GPUs; dropout is disabled and training uses the complete traces.
Before preparing data or training, `main.py` checks `results/results.csv` and
skips configurations that already have a matching result row.

### 3. Analyze Results

Generate performance visualizations:

```bash
python results_analysis.py --dataset sepsis
```
