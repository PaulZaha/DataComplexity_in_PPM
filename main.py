import argparse
import json
import multiprocessing as mp
import os
import re
import time
from itertools import product
from pathlib import Path

import pandas as pd

from src.preprocessing.preprocessing import (
    preprocess,
    raw_dataset_path,
)
from src.preprocessing.utils.constants import Task
from src.preprocessing.utils.processor import PREPROCESSING_VERSION

GLOBAL_RESULTS_CSV = "./results/results.csv"
LEGACY_DEFAULT_EPOCHS = 100
TRAINING_VERSION = "run_configuration_meta_v2"
REMOVED_RESULT_COLUMNS = [
    "output_suffix",
    "run",
    "fraction",
    "entropy_sampling",
    "max_trace_length",
    "dropout_rate",
]
REQUIRED_RESULT_COLUMNS = {
    "dataset",
    "model",
    "learning_rate",
    "batch_size",
    "epochs",
    "gpu_setup",
    "nr_cases",
    "nr_distinct_activities",
    "nr_variants",
    "relative_nr_variants",
    "mean_trace_length",
    "trace_entropy",
    "variant_entropy",
    "nr_prefix_target_pairs",
    "conditional_next_activity_entropy",
    "train_validation_gap",
    "model_parameters",
    "val_loss",
    "training_version",
}


def discover_datasets(data_directory: str | Path = "./data") -> list[str]:
    """Return names of all top-level XES files in the data directory."""
    data_path = Path(data_directory)
    if not data_path.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {data_path}")

    xes_files = sorted(
        (
            path
            for path in data_path.iterdir()
            if path.is_file() and path.suffix.lower() == ".xes"
        ),
        key=lambda path: path.name.casefold(),
    )
    if not xes_files:
        raise FileNotFoundError(
            f"No XES event logs found directly in {data_path}."
        )
    return [path.stem for path in xes_files]


def read_config():
    """Validate training settings and expand parameter lists into jobs."""
    with open("training_config.json", "r", encoding="utf-8") as config_file:
        config = json.load(config_file)

    fields = ("models", "learning_rate", "batch_size")
    for field in fields:
        values = config.get(field)
        if not isinstance(values, list) or not values:
            raise ValueError(f"training_config.json must define a non-empty {field} list.")

    datasets = discover_datasets()
    epochs = config.get("epochs")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("training_config.json must define a positive integer epochs.")
    gpu_setup = config.get("gpu_setup")
    if gpu_setup != "automatic":
        raise ValueError(
            "training_config.json gpu_setup must currently be 'automatic'."
        )

    combinations = []
    seen = set()
    for dataset, model, learning_rate, batch_size in product(
        datasets,
        config["models"],
        config["learning_rate"],
        config["batch_size"],
    ):
        combination = {
            "dataset": str(dataset),
            "model": str(model),
            "learning_rate": float(learning_rate),
            "batch_size": int(batch_size),
            "epochs": epochs,
            "gpu_setup": gpu_setup,
            "training_version": TRAINING_VERSION,
        }
        key = (
            combination["dataset"],
            combination["model"],
            combination["learning_rate"],
            combination["batch_size"],
            combination["epochs"],
            combination["gpu_setup"],
            combination["training_version"],
        )
        if key not in seen:
            combinations.append(combination)
            seen.add(key)

    return combinations


def load_and_split_data(dataset_name):
    """Load processed splits and their vocabulary metadata."""
    data_dir = f"./data/processed/{dataset_name}"
    train_df = pd.read_csv(f"{data_dir}/train.csv")
    val_df = pd.read_csv(f"{data_dir}/val.csv")
    test_df = pd.read_csv(f"{data_dir}/test.csv")

    with open(f"{data_dir}/metadata.json", "r", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    x_word_dict = metadata["x_word_dict"]
    y_word_dict = metadata["y_word_dict"]
    return (
        train_df,
        val_df,
        test_df,
        x_word_dict,
        y_word_dict,
        len(x_word_dict),
        len(y_word_dict),
        int(metadata["train_nr_cases"]),
    )


def _is_processed_dataset_current(dataset_name):
    raw_path = raw_dataset_path(dataset_name)
    processed_paths = [
        f"./data/processed/{dataset_name}/{filename}"
        for filename in ("metadata.json", "train.csv", "val.csv", "test.csv")
    ]
    if not all(os.path.exists(path) for path in processed_paths):
        return False

    with open(processed_paths[0], "r", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    if (
        metadata.get("source_file") != raw_path.name
        or metadata.get("source_mtime_ns") != raw_path.stat().st_mtime_ns
        or metadata.get("preprocessing_version") != PREPROCESSING_VERSION
    ):
        return False

    raw_mtime = raw_path.stat().st_mtime
    return all(os.path.getmtime(path) >= raw_mtime for path in processed_paths)


def _configuration_key(combination):
    model = re.sub(r"[^A-Za-z0-9._-]+", "_", combination["model"]).strip("_")
    learning_rate = format(combination["learning_rate"], ".17g")
    learning_rate = learning_rate.replace("-", "m").replace(".", "p")
    return (
        f"{model}_lr{learning_rate}_bs{combination['batch_size']}"
        f"_ep{combination['epochs']}_gpu{combination['gpu_setup']}"
        f"_run{combination['training_version']}"
    )


def _artifact_directory(combination):
    return os.path.join(
        "results",
        combination["dataset"],
        "config_runs",
        _configuration_key(combination),
    )


def _read_results():
    if not os.path.exists(GLOBAL_RESULTS_CSV):
        return pd.DataFrame()
    results = pd.read_csv(GLOBAL_RESULTS_CSV)
    legacy_columns = [
        column for column in REMOVED_RESULT_COLUMNS if column in results.columns
    ]
    if legacy_columns:
        results = results.drop(columns=legacy_columns)
        results.to_csv(GLOBAL_RESULTS_CSV, index=False)
    return results


def _result_configuration_mask(results, combination):
    required_columns = {
        "dataset",
        "model",
        "learning_rate",
        "batch_size",
    }
    if not required_columns.issubset(results.columns):
        return pd.Series(False, index=results.index)

    matches = (
        results["dataset"].astype(str).eq(combination["dataset"])
        & results["model"].astype(str).eq(combination["model"])
        & pd.to_numeric(results["learning_rate"], errors="coerce").eq(
            combination["learning_rate"]
        )
        & pd.to_numeric(results["batch_size"], errors="coerce").eq(
            combination["batch_size"]
        )
    )
    if "epochs" in results.columns:
        matches &= pd.to_numeric(results["epochs"], errors="coerce").eq(
            combination["epochs"]
        )
    elif combination["epochs"] != LEGACY_DEFAULT_EPOCHS:
        return pd.Series(False, index=results.index)

    if "gpu_setup" in results.columns:
        matches &= results["gpu_setup"].astype(str).eq(combination["gpu_setup"])
    elif combination["gpu_setup"] != "automatic":
        return pd.Series(False, index=results.index)
    if "training_version" not in results.columns:
        return pd.Series(False, index=results.index)
    matches &= results["training_version"].astype(str).eq(
        combination["training_version"]
    )
    return matches


def _is_configuration_completed(combination):
    results = _read_results()
    if not results.empty and _result_configuration_mask(results, combination).any():
        return True

    result_path = os.path.join(_artifact_directory(combination), "results.csv")
    if os.path.isfile(result_path):
        _merge_worker_result(combination)
        print(f"Recovered completed result: {result_path}")
        return True
    return False


def _merge_worker_result(combination):
    result_path = os.path.join(_artifact_directory(combination), "results.csv")
    if not os.path.exists(result_path):
        raise FileNotFoundError(
            f"Training worker did not produce its result file: {result_path}"
        )

    worker_results = pd.read_csv(result_path).drop(
        columns=REMOVED_RESULT_COLUMNS,
        errors="ignore",
    )
    missing_columns = REQUIRED_RESULT_COLUMNS.difference(worker_results.columns)
    if missing_columns:
        raise ValueError(
            f"Worker results are missing columns: {sorted(missing_columns)}"
        )
    if len(worker_results) != 1:
        raise ValueError(
            f"Expected one result row in {result_path}, found {len(worker_results)}."
        )
    if not _result_configuration_mask(worker_results, combination).all():
        raise ValueError(
            f"Result configuration in {result_path} does not match its training job."
        )

    results = _read_results()
    if not results.empty:
        results = results.loc[~_result_configuration_mask(results, combination)]
    results = pd.concat([results, worker_results], ignore_index=True)
    results.to_csv(GLOBAL_RESULTS_CSV, index=False)


def _available_gpu_ids(gpu_setup):
    if gpu_setup != "automatic":
        raise ValueError(f"Unsupported GPU setup: {gpu_setup}")

    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_devices is not None:
        device_ids = [
            device.strip()
            for device in visible_devices.split(",")
            if device.strip()
        ]
        if not device_ids or "-1" in device_ids:
            return []
        return list(dict.fromkeys(device_ids))

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    import tensorflow as tf

    return [
        str(index)
        for index, _ in enumerate(tf.config.list_physical_devices("GPU"))
    ]


def _training_gpu_slots(combinations, gpu_ids):
    if gpu_ids:
        if len(combinations) == 1:
            return [gpu_ids]
        return [[gpu_id] for gpu_id in gpu_ids]

    cpu_count = max(1, os.cpu_count() or 1)
    return [[] for _ in range(min(cpu_count, len(combinations)))]


def _run_training_worker(job):
    gpu_ids = job["gpu_ids"]
    cpu_threads = job["cpu_threads"]
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
    ):
        os.environ[variable] = str(cpu_threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"

    from src.train import train_and_evaluate

    combination = job["combination"]
    data = load_and_split_data(combination["dataset"])
    train_and_evaluate(
        train_df=data[0],
        val_df=data[1],
        test_df=data[2],
        x_word_dict=data[3],
        y_word_dict=data[4],
        vocab_size=data[5],
        num_output=data[6],
        dataset_name=combination["dataset"],
        model_name=combination["model"],
        learning_rate=combination["learning_rate"],
        batch_size=combination["batch_size"],
        artifact_dir=job["artifact_dir"],
        parameters={
            **job["parameters"],
            "nr_train_cases": data[7],
        },
    )


def _start_training_worker(context, job):
    cpu_threads = job["cpu_threads"]
    environment = {
        "CUDA_VISIBLE_DEVICES": ",".join(job["gpu_ids"]),
        "OMP_NUM_THREADS": str(cpu_threads),
        "OPENBLAS_NUM_THREADS": str(cpu_threads),
        "MKL_NUM_THREADS": str(cpu_threads),
        "NUMEXPR_NUM_THREADS": str(cpu_threads),
        "TF_NUM_INTRAOP_THREADS": str(cpu_threads),
        "TF_NUM_INTEROP_THREADS": "1",
    }
    previous_environment = {
        key: os.environ.get(key)
        for key in environment
    }

    try:
        os.environ.update(environment)
        process = context.Process(target=_run_training_worker, args=(job,))
        process.start()
    finally:
        for key, value in previous_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return process


def _train_configurations_parallel(combinations):
    if not combinations:
        return

    gpu_setup = combinations[0]["gpu_setup"]
    if any(item["gpu_setup"] != gpu_setup for item in combinations):
        raise ValueError("All jobs must use the same GPU setup.")
    gpu_ids = _available_gpu_ids(gpu_setup)
    gpu_slots = _training_gpu_slots(combinations, gpu_ids)
    worker_count = min(len(gpu_slots), len(combinations))
    cpu_count = max(1, os.cpu_count() or 1)
    cpu_threads = max(1, cpu_count // worker_count)
    print(
        f"Launching {worker_count} configuration workers "
        f"with {cpu_threads} CPU threads each; GPU slots={gpu_slots}"
    )

    context = mp.get_context("spawn")
    pending = list(combinations)
    free_slots = list(range(len(gpu_slots)))
    active = {}
    failures = []

    while pending or active:
        while pending and free_slots and not failures:
            combination = pending.pop(0)
            slot_index = free_slots.pop(0)
            gpu_ids_for_job = gpu_slots[slot_index]
            artifact_dir = _artifact_directory(combination)
            parameters = {
                "epochs": combination["epochs"],
                "gpu_setup": combination["gpu_setup"],
                "training_version": combination["training_version"],
                "parallel_gpus": len(gpu_ids_for_job),
                "cpu_threads": cpu_threads,
                "inter_op_threads": 1,
            }
            job = {
                "combination": combination,
                "gpu_ids": gpu_ids_for_job,
                "cpu_threads": cpu_threads,
                "artifact_dir": artifact_dir,
                "parameters": parameters,
            }
            process = _start_training_worker(context, job)
            active[process.pid] = (process, combination, slot_index)
            print(
                f"Started {combination['dataset']} / {combination['model']} "
                f"/ lr={combination['learning_rate']} "
                f"/ batch={combination['batch_size']} "
                f"on GPUs {gpu_ids_for_job or 'CPU'}"
            )

        finished_ids = [
            process_id
            for process_id, (process, _, _) in active.items()
            if not process.is_alive()
        ]
        if not finished_ids:
            if active:
                time.sleep(0.1)
            elif pending and failures:
                break
            continue

        for process_id in finished_ids:
            process, combination, slot_index = active.pop(process_id)
            process.join()
            free_slots.append(slot_index)
            free_slots.sort()
            if process.exitcode != 0:
                failures.append(
                    f"{combination['dataset']}/{combination['model']} "
                    f"lr={combination['learning_rate']} "
                    f"batch={combination['batch_size']} "
                    f"exited with code {process.exitcode}"
                )
                continue
            _merge_worker_result(combination)

    if failures:
        raise RuntimeError(
            "One or more configuration workers failed: " + "; ".join(failures)
        )


def _run_meta_model(datasets=None, models=None):
    from meta_model.model_size_prediction import run_model_size_pipeline

    run_model_size_pipeline(
        results_csv=GLOBAL_RESULTS_CSV,
        datasets=datasets,
        models=models,
        training_version=TRAINING_VERSION,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train models and run meta-analysis.")
    parser.add_argument(
        "--metaonly",
        "--meta-only",
        dest="meta_only",
        action="store_true",
        help="Run the meta-model analysis using existing results/results.csv only.",
    )
    args = parser.parse_args(argv)

    if args.meta_only:
        print("Running meta-model analysis only; skipping preprocessing and training.")
        _run_meta_model()
        return

    combinations = read_config()
    datasets = list(dict.fromkeys(item["dataset"] for item in combinations))
    print(f"Discovered XES event logs: {datasets}")

    pending = []
    for combination in combinations:
        if _is_configuration_completed(combination):
            print(f"Skipping configuration already in results.csv: {combination}")
            continue
        print(f"Queued configuration: {combination}")
        pending.append(combination)

    datasets_to_prepare = list(
        dict.fromkeys(item["dataset"] for item in pending)
    )
    for dataset in datasets_to_prepare:
        if _is_processed_dataset_current(dataset):
            print(f"Using current preprocessed data: {dataset}")
        else:
            print(f"Preprocessing dataset: {dataset}")
            preprocess(dataset=dataset, task=Task.NEXT_ACTIVITY)

    _train_configurations_parallel(pending)

    print("\nPredicting ideal model sizes and evaluating the meta-model...")
    _run_meta_model(
        datasets=datasets,
        models=list(dict.fromkeys(item["model"] for item in combinations)),
    )


if __name__ == "__main__":
    main()
