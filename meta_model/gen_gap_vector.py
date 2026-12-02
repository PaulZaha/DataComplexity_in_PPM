"""Build per-configuration signed train-validation-gap regression targets."""

import pandas as pd
import numpy as np
from itertools import product

from analysis_config import CONFIG, DATASETS, TARGET_COLUMN
from io_utils import history_filename, history_filepath, should_skip_fraction


def _mean_train_validation_gap_at_best_epoch(history_df):
    if "run" not in history_df.columns:
        history_df = history_df.assign(run=1)

    run_gaps = []
    for _, run_history in history_df.groupby("run", sort=False):
        train_losses = pd.to_numeric(run_history["train_loss"], errors="coerce")
        val_losses = pd.to_numeric(run_history["val_loss"], errors="coerce")
        valid = np.isfinite(train_losses) & np.isfinite(val_losses)
        if not valid.any():
            continue

        valid_history = run_history.loc[valid, ["train_loss", "val_loss"]].copy()
        valid_history["train_loss"] = train_losses.loc[valid]
        valid_history["val_loss"] = val_losses.loc[valid]
        best_epoch_idx = valid_history["val_loss"].idxmin()
        best_epoch = valid_history.loc[best_epoch_idx]
        run_gaps.append(
            float(best_epoch["val_loss"] - best_epoch["train_loss"])
        )

    if not run_gaps:
        raise ValueError(
            "No run has finite training and validation losses to calculate a gap."
        )
    return float(np.mean(run_gaps))


def calc_gen_gap_vector_and_target(
        dataset='bpi12',
        model_type='transformer',
        fraction='0.005',
        max_trace_len='0',
        entropy_type=''
):
    sample_chars = history_filename(model_type, fraction, max_trace_len, entropy_type)
    filepath = history_filepath(dataset, model_type, fraction, max_trace_len, entropy_type)

    df = pd.read_csv(filepath, usecols=['epoch', 'run', 'train_loss', 'val_loss'])
    train_validation_gap = _mean_train_validation_gap_at_best_epoch(df)

    print(train_validation_gap)
    return {sample_chars: ([], train_validation_gap)}


def calc_gen_gap_vector_for_all_fractions(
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

        gen_gap_vectors.append(calc_gen_gap_vector_and_target(
            dataset=dataset,
            model_type=model_type,
            fraction=fraction,
            max_trace_len=max_trace_len,
            entropy_type=entropy_type,
        ))

    return gen_gap_vectors


def calc_gen_gap_vector_for_whole_dataset(dataset='bpi12'):
    gen_gap_vectors = []

    loop_iterator = product(
        CONFIG['models'],
        CONFIG['samples'][dataset],
        CONFIG['mtls'][dataset],
    )

    for model_type, entropy_type, mtl in loop_iterator:
        calc_gen_gap_vector_for_all_fractions(
            gen_gap_vectors,
            CONFIG['fractions'][dataset],
            dataset,
            model_type,
            mtl,
            entropy_type,
        )

    return gen_gap_vectors


def generate_train_validation_gap_targets():
    for dataset in DATASETS:
        gen_gaps_and_targets = calc_gen_gap_vector_for_whole_dataset(dataset)

        rows = [
            {'filename': filename, 'gap_vector': vector, TARGET_COLUMN: target}
            for entry in gen_gaps_and_targets
            for filename, (vector, target) in entry.items()
        ]

        df = pd.DataFrame(rows)
        print(df.head())
        df.to_csv(
            f"gen_gaps_and_targets_{dataset}.csv",
            index=False,
            sep=';',
            encoding='utf-8-sig',
        )


if __name__ == "__main__":
    generate_train_validation_gap_targets()

    print('END TRAIN-VALIDATION-GAP GENERATION')
