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

### 1. Prepare Your Dataset

Process raw event logs into training-ready format:

```bash
python src/data_processing.py \
    --dataset sepsis \
    --raw_log_file ./src/datasets/sepsis.csv \
    --task next_activity \
    --config_file ./src/datasets/config_sepsis.json
```

### 2. Train Models

Run experiments with automated parallel processing over multiple GPUs:

```bash
python runs.py \
    --dataset sepsis \
    --runs 8 \
    --batch_size 32 \
    --epochs 15 \
    --parallel 4
```

### 3. Analyze Results

Generate performance visualizations:

```bash
python results_analysis.py --dataset sepsis
```
