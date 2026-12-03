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

Put each raw XES event log directly in `data/`. The filename (without
`.xes`) must match the dataset name in `training_config.json`, for example:

```bash
data/
  bpi12.xes
  bpi17.xes
```

`main.py` reads and preprocesses these XES files directly; no `xes2csv.py`
conversion is needed. Existing `data/<dataset>.csv` files remain supported
for compatibility, but a matching `.xes` file takes precedence.

### 2. Train Models

Configure the Cartesian product of datasets, model variants, learning rates,
and batch sizes in `training_config.json`, then run:

```bash
python main.py
```

GPU devices are detected automatically. Configurations run in parallel across
available GPUs; dropout is disabled and training uses the complete traces.

### 3. Analyze Results

Generate performance visualizations:

```bash
python results_analysis.py --dataset sepsis
```
