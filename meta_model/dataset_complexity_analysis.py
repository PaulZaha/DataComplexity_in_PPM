import pandas as pd
from scipy.stats import entropy
from itertools import product

from analysis_config import CONFIG, DATASETS, MODEL_NAME_MAP, DATASET_NAME_MAP
from io_utils import (
    analysis_result_filepath,
    results_filepath,
    samples_filepath,
    should_skip_fraction,
)


def in_depth_analysis(
    dataset="bpi12",
    split_type="train",
    model_type="transformer",
    fraction="0.005",
    entropy_type="",
):
    filepath_samples = samples_filepath(
        dataset,
        split_type,
        model_type,
        fraction,
        entropy_type,
    )
    filepath_results = results_filepath(
        dataset,
        model_type,
        fraction,
        entropy_type,
    )

    df_samples = pd.read_csv(filepath_samples, usecols=["prefix", "k"])
    df_results = pd.read_csv(filepath_results, usecols=["model_parameters"])

    counts = df_samples["prefix"].value_counts()
    nr_cases = len(df_samples)
    nr_variants = len(counts)
    relative_nr_of_variants = nr_variants / nr_cases if nr_cases > 0 else 0

    unique_prefixes = counts.index.to_series()
    nr_distinct_activities = unique_prefixes.str.split().explode().nunique()

    return {
        "fraction": fraction,
        "nr_cases": nr_cases / 1000,
        "nr_distinct_activities": nr_distinct_activities,
        "nr_variants": nr_variants,
        "relative_nr_variants": relative_nr_of_variants,
        "mean_trace_length": df_samples["k"].mean(),
        "trace_entropy": entropy(counts, base=2),
        "model_parameters": df_results["model_parameters"].item(),
    }


def analysis_loop_dataset(
    analysis_results,
    fractions,
    dataset="bpi12",
    split_type="train",
    model_type="transformer",
    entropy_type="",
):
    for fraction in fractions.get(dataset, []):
        if should_skip_fraction(dataset, fraction, model_type):
            break

        analysis_results.append(
            in_depth_analysis(
                dataset=dataset,
                split_type=split_type,
                model_type=model_type,
                fraction=fraction,
                entropy_type=entropy_type,
            )
        )


def data_complexity_analysis_for_whole_dataset(dataset="bpi12"):
    loop_iterator = product(
        CONFIG["models"],
        CONFIG["splits"],
        CONFIG["samples"][dataset],
    )

    for model_type, split_type, entropy_type in loop_iterator:
        analysis_results = []
        analysis_loop_dataset(
            analysis_results,
            CONFIG["fractions"],
            dataset,
            split_type,
            model_type,
            entropy_type,
        )

        if analysis_results:
            csv_path = analysis_result_filepath(
                DATASET_NAME_MAP,
                MODEL_NAME_MAP,
                dataset,
                model_type,
                split_type,
                entropy_type,
            )
            pd.DataFrame(analysis_results).to_csv(csv_path, index=False)


if __name__ == "__main__":
    for dataset in DATASETS:
        data_complexity_analysis_for_whole_dataset(dataset=dataset)
    print("END DATA ANALYSIS")
