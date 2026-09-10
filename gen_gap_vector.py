"""
Build the "generalisation gap" feature vector for every trained model
config. The resulting `norm_score` is the regression target consumed
later in evaluation_dataset_complexity.py.
"""

import pandas as pd
import numpy as np
from itertools import product

from analysis_config import CONFIG, DATASETS, METRIC
from io_utils import history_filename, history_filepath, results_filepath, should_skip_fraction
from global_min_val_loss_and_avg_epoch1 import save_min_local_val_losses_per_dataset


def find_min_val_loss(dataset='bpi12'):
    loop_iterator = product(
        CONFIG['models'],
        CONFIG['samples'][dataset],
        CONFIG['mtls'][dataset],
        CONFIG['fractions'][dataset],
    )

    global_min_val_loss = np.inf
    all_local_minima = []

    for model_type, entropy_type, mtl, fraction in loop_iterator:
        filepath = history_filepath(dataset, model_type, fraction, mtl, entropy_type)

        val_losses = pd.read_csv(filepath, usecols=['val_loss'])
        local_min_val_loss = float(val_losses['val_loss'].min())
        all_local_minima.append(local_min_val_loss)

        if local_min_val_loss < global_min_val_loss:
            global_min_val_loss = local_min_val_loss
            print("Filepath: ", filepath)

    global_worst_min_val_loss = np.percentile(all_local_minima, 75)
    print("Min Validation-Loss: ", global_min_val_loss)

    return global_min_val_loss, global_worst_min_val_loss


def _standardized_underfitting_score(all_min_val_losses, sample_chars, dataset):
    """Look up the pre-scaled (0-100) underfitting score for this run."""
    return all_min_val_losses.loc[
        (all_min_val_losses.index == sample_chars) & (all_min_val_losses["dataset"] == dataset),
        "scaled_loss",
    ].values[0]


def build_scaled_min_val_losses(datasets):
    all_min_val_losses = []
    for dataset in datasets:
        all_min_val_losses += save_min_local_val_losses_per_dataset(dataset)

    df_min_val_losses = pd.DataFrame(all_min_val_losses)
    min_val = df_min_val_losses["min_loss"].min()
    max_val = df_min_val_losses["min_loss"].max()
    df_min_val_losses["scaled_loss"] = (
        (max_val - df_min_val_losses["min_loss"]) / (max_val - min_val)
    ) * 100
    return df_min_val_losses.set_index("filename")


def _standardized_overfitting_score(train_vals, val_vals):
    nr_epochs = len(train_vals)
    epoch_indices = np.arange(1, nr_epochs + 1)
    epoch_weights = epoch_indices / np.sum(epoch_indices)
    epoch_overfitting_quotient = (val_vals - train_vals) / val_vals
    cumulative_overfitting = np.sum(epoch_overfitting_quotient * epoch_weights)
    cumulative_overfitting = np.maximum(0, cumulative_overfitting)

    return (1 / (1 + cumulative_overfitting)) * 100


def calc_gen_gap_vector_and_norm(
        all_min_val_losses=None,
        dataset='bpi12',
        model_type='transformer',
        fraction='0.005',
        max_trace_len='0',
        entropy_type=''
):
    sample_chars = history_filename(model_type, fraction, max_trace_len, entropy_type)
    filepath = history_filepath(dataset, model_type, fraction, max_trace_len, entropy_type)

    df = pd.read_csv(filepath, usecols=['epoch', 'run', 'train_loss', 'val_loss'])
    train_vals = df['train_loss'].values
    val_vals = df['val_loss'].values

    match METRIC:
        case "Standardized_Underfitting":
            gen_gaps = []
            norm = _standardized_underfitting_score(all_min_val_losses, sample_chars, dataset)

        case "Standardized_Overfitting":
            gen_gaps = []
            norm = _standardized_overfitting_score(train_vals, val_vals)

        case "F1-Score":
            gen_gaps = []
            filepath_results = results_filepath(dataset, model_type, fraction, max_trace_len, entropy_type)
            norm = pd.read_csv(filepath_results, usecols=['fscore']).iloc[0]['fscore'] * 100


    print(norm)
    return {sample_chars: (gen_gaps, norm)}


def calc_gen_gap_vector_for_all_fractions(
        all_min_val_losses,
        gen_gap_vectors,
        fractions,
        dataset='bpi12',
        model_type='transformer',
        max_trace_len='0',
        entropy_type=''
):
    for fraction in fractions:
        if should_skip_fraction(dataset, fraction, model_type, max_trace_len):
            break

        gen_gap_vectors.append(calc_gen_gap_vector_and_norm(
            all_min_val_losses=all_min_val_losses,
            dataset=dataset,
            model_type=model_type,
            fraction=fraction,
            max_trace_len=max_trace_len,
            entropy_type=entropy_type,
        ))

    return gen_gap_vectors


def calc_gen_gap_vector_for_whole_dataset(dataset='bpi12', all_min_val_losses=None):
    gen_gap_vectors = []

    loop_iterator = product(
        CONFIG['models'],
        CONFIG['samples'][dataset],
        CONFIG['mtls'][dataset],
    )

    for model_type, entropy_type, mtl in loop_iterator:
        calc_gen_gap_vector_for_all_fractions(
            all_min_val_losses,
            gen_gap_vectors,
            CONFIG['fractions'][dataset],
            dataset,
            model_type,
            mtl,
            entropy_type,
        )

    return gen_gap_vectors


def generate_gen_gaps_and_norm_csvs():
    df_min_val_losses = None
    if METRIC == "Standardized_Underfitting":
        df_min_val_losses = build_scaled_min_val_losses(DATASETS)

    for dataset in DATASETS:
        gen_gaps_and_norm = calc_gen_gap_vector_for_whole_dataset(dataset, df_min_val_losses)

        rows = [
            {'filename': filename, 'gap_vector': vector, 'norm_score': score}
            for entry in gen_gaps_and_norm
            for filename, (vector, score) in entry.items()
        ]

        df = pd.DataFrame(rows)
        print(df.head())
        df.to_csv(f"gen_gaps_and_norm_{dataset}.csv", index=False, sep=';', encoding='utf-8-sig')


if __name__ == "__main__":
    generate_gen_gaps_and_norm_csvs()

    print('END NORM SCORE GENERATION')
