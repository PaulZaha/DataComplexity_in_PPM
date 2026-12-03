import json
import hashlib
import multiprocessing as mp
import os
import shutil
import time

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.preprocessing.preprocessing import preprocess
from src.preprocessing.utils.constants import Task

GLOBAL_RESULTS_CSV = "./results/results.csv"


def read_config():
    """Load configuration from training_config.json."""
    with open("training_config.json", "r") as f:
        config = json.load(f)

    base_parameters = config.get("parameter", {})
    training_combinations = []

    for run in config.get("runs", []):
        dataset_name = run["dataset"]
        fractions = run.get("fractions", [1.0])
        model_names = run.get("models", ["transformer"])
        max_trace_lengths = run.get(
            "max_trace_lengths",
            [base_parameters.get("max_trace_length", 0)],
        )

        for fraction in fractions:
            for model_name in model_names:
                for max_trace_length in max_trace_lengths:

                    parameters = dict(base_parameters)
                    parameters.update(run.get("parameters", {}))
                    parameters["max_trace_length"] = int(max_trace_length)

                    combination = {
                        "dataset": dataset_name,
                        "fraction": fraction,
                        "model_name": model_name,
                        "max_trace_length": int(max_trace_length),
                        "parameters": parameters,
                    }
                    training_combinations.append(combination)

    return training_combinations


def load_and_split_data(dataset_name):
    """
    Load processed data and perform train/val/test split.

    Returns:
        Tuple of (train_df, val_df, test_df, x_word_dict, y_word_dict,
                  vocab_size, num_output)
    """
    # Load all splits (they were created during preprocessing)
    train_path = f"./data/processed/{dataset_name}/train.csv"
    val_path = f"./data/processed/{dataset_name}/val.csv"
    test_path = f"./data/processed/{dataset_name}/test.csv"

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    # Load metadata
    metadata_path = f"./data/processed/{dataset_name}/metadata.json"
    with open(metadata_path, "r") as json_file:
        metadata = json.load(json_file)

    x_word_dict = metadata["x_word_dict"]
    y_word_dict = metadata["y_word_dict"]
    vocab_size = len(x_word_dict)
    num_output = len(y_word_dict)

    return (train_df, val_df, test_df, x_word_dict, y_word_dict,
            vocab_size, num_output)


def _is_processed_dataset_current(dataset_name):
    raw_path = f"./data/{dataset_name}.csv"
    processed_paths = [
        f"./data/processed/{dataset_name}/{filename}"
        for filename in ("metadata.json", "train.csv", "val.csv", "test.csv")
    ]
    if not os.path.exists(raw_path) or not all(
        os.path.exists(path) for path in processed_paths
    ):
        return False

    raw_mtime = os.path.getmtime(raw_path)
    return all(os.path.getmtime(path) >= raw_mtime for path in processed_paths)


def _artifact_paths(dataset_name, model_name, fraction, suffix=""):
    result_dir = f"./results/{dataset_name}"
    target_dir = result_dir
    if "__tmpw" in suffix:
        target_dir = f"{result_dir}/.tmp_parallel"
    frac_label = f"_frac{fraction:.5f}" if fraction < 1.0 else ""
    model_label = f"_{model_name}"
    return {
        "results": (
            f"{target_dir}/results{model_label}{frac_label}{suffix}.csv"
            if "__tmpw" in suffix
            else GLOBAL_RESULTS_CSV
        ),
        "history": f"{target_dir}/history{model_label}{frac_label}{suffix}.csv",
        "loss": f"{target_dir}/loss{model_label}{frac_label}{suffix}.png",
        "split_train": f"{target_dir}/split_train{model_label}{frac_label}{suffix}.csv",
        "split_val": f"{target_dir}/split_val{model_label}{frac_label}{suffix}.csv",
        "split_test": f"{target_dir}/split_test{model_label}{frac_label}{suffix}.csv",
    }


def _result_configuration_mask(
    results_df,
    dataset_name,
    model_name,
    fraction,
    output_suffix,
):
    required_columns = {"dataset", "model", "fraction", "output_suffix"}
    if not required_columns.issubset(results_df.columns):
        return pd.Series(False, index=results_df.index)

    return (
        results_df["dataset"].astype(str).eq(str(dataset_name))
        & results_df["model"].astype(str).eq(str(model_name))
        & pd.to_numeric(results_df["fraction"], errors="coerce").eq(float(fraction))
        & results_df["output_suffix"].fillna("").astype(str).eq(str(output_suffix))
    )


def _load_completed_runs_from_artifacts(
    results_csv,
    history_csv,
    dataset_name,
    model_name,
    fraction,
    output_suffix,
):
    if not os.path.exists(results_csv) or not os.path.exists(history_csv):
        return set()

    try:
        results_df = pd.read_csv(results_csv)
        history_df = pd.read_csv(history_csv)
    except Exception as exc:
        print(f"Could not read existing artifacts for completion check: {exc}")
        return set()

    if results_df.empty or history_df.empty:
        return set()

    if "train_validation_gap" not in results_df.columns:
        return set()
    results_df = results_df.loc[
        _result_configuration_mask(
            results_df,
            dataset_name=dataset_name,
            model_name=model_name,
            fraction=fraction,
            output_suffix=output_suffix,
        )
    ]
    if "sample" in results_df.columns and results_df["sample"].notna().any():
        return set()
    results_df = results_df.loc[results_df["train_validation_gap"].notna()]
    if results_df.empty:
        return set()

    if "run" not in results_df.columns:
        results_df = results_df.copy()
        results_df.insert(0, "run", range(1, len(results_df) + 1))

    if "run" not in history_df.columns:
        return set()

    result_runs = set(results_df["run"].astype(int).tolist())
    history_runs = set(history_df["run"].astype(int).unique().tolist())
    return result_runs.intersection(history_runs)


def _is_training_combination_completed(
    dataset_name,
    model_name,
    fraction,
    output_suffix,
):
    paths = _artifact_paths(
        dataset_name=dataset_name,
        model_name=model_name,
        fraction=fraction,
        suffix=output_suffix,
    )
    completed_runs = _load_completed_runs_from_artifacts(
        results_csv=paths["results"],
        history_csv=paths["history"],
        dataset_name=dataset_name,
        model_name=model_name,
        fraction=fraction,
        output_suffix=output_suffix,
    )
    return 1 in completed_runs, completed_runs


def _plot_loss_from_history(
    history_df,
    dataset_name,
    model_name,
    fraction,
    loss_plot,
    parameters,
):
    fig, ax = plt.subplots(figsize=(10, 6))
    for run_id, group in history_df.groupby("run"):
        ax.plot(
            group["epoch"],
            group["train_loss"],
            color="tab:blue",
            alpha=0.14,
        )
        ax.plot(
            group["epoch"],
            group["val_loss"],
            color="tab:orange",
            linestyle="--",
            alpha=0.14,
        )

    mean_history = history_df.groupby("epoch", as_index=False)[["train_loss", "val_loss"]].mean()
    if not mean_history.empty:
        ax.plot(
            mean_history["epoch"],
            mean_history["train_loss"],
            color="tab:blue",
            linewidth=2.5,
            label="train mean",
        )
        ax.plot(
            mean_history["epoch"],
            mean_history["val_loss"],
            color="tab:orange",
            linestyle="--",
            linewidth=2.5,
            label="val mean",
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    title = (f"Training Loss - {dataset_name} "
             f"({model_name}, fraction={fraction})")
    ax.set_title(title)
    ax.legend(fontsize="small", ncol=2)
    parameter_lines = [
        f"batch={int(parameters.get('batch_size', 0))}",
        f"lr={float(parameters.get('learning_rate', 0.0))}",
        f"epochs={int(parameters.get('epochs', 0))}",
        f"dropout={float(parameters.get('dropout_rate', 0.0))}",
        f"mtl={int(parameters.get('max_trace_length', 0) or 0)}",
        f"seed={int(parameters.get('fraction_seed_base', 42))}",
    ]
    ax.text(
        0.99,
        0.02,
        " | ".join(parameter_lines),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8},
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(loss_plot, dpi=150)
    plt.close(fig)


def _merge_partial_results(dataset_name, model_name, fraction, suffixes, parameters):
    result_parts = []
    history_parts = []

    def _fallback_worker_paths(worker_suffix):
        # Some worker runs write into results root (src/train.py), not .tmp_parallel.
        result_dir = f"./results/{dataset_name}"
        frac_label = f"_frac{fraction:.5f}" if fraction < 1.0 else ""
        model_label = f"_{model_name}"
        return {
            "results": f"{result_dir}/results{model_label}{frac_label}{worker_suffix}.csv",
            "history": f"{result_dir}/history{model_label}{frac_label}{worker_suffix}.csv",
            "loss": f"{result_dir}/loss{model_label}{frac_label}{worker_suffix}.png",
            "split_train": f"{result_dir}/split_train{model_label}{frac_label}{worker_suffix}.csv",
            "split_val": f"{result_dir}/split_val{model_label}{frac_label}{worker_suffix}.csv",
            "split_test": f"{result_dir}/split_test{model_label}{frac_label}{worker_suffix}.csv",
        }

    for suffix in suffixes:
        paths = _artifact_paths(
            dataset_name,
            model_name,
            fraction,
            suffix=suffix,
        )
        fallback_paths = _fallback_worker_paths(suffix)

        results_path = paths["results"] if os.path.exists(paths["results"]) else fallback_paths["results"]
        history_path = paths["history"] if os.path.exists(paths["history"]) else fallback_paths["history"]

        if os.path.exists(results_path):
            result_parts.append(pd.read_csv(results_path))
        if os.path.exists(history_path):
            history_parts.append(pd.read_csv(history_path))

    if not result_parts or not history_parts:
        raise RuntimeError("Could not find all partial result files to merge.")

    merged_results = pd.concat(result_parts, ignore_index=True)
    merged_results = (
        merged_results
        .sort_values("run")
        .drop_duplicates(subset=["run"], keep="last")
    )
    merged_results["output_suffix"] = (
        suffixes[0].split("__tmpw")[0] if suffixes else ""
    )

    merged_history = pd.concat(history_parts, ignore_index=True)
    merged_history = (
        merged_history
        .sort_values(["run", "epoch"])
        .drop_duplicates(subset=["run", "epoch"], keep="last")
    )

    base_suffix = suffixes[0].split("__tmpw")[0] if suffixes else ""
    base_paths = _artifact_paths(
        dataset_name,
        model_name,
        fraction,
        suffix=base_suffix,
    )
    if os.path.exists(base_paths["results"]):
        all_results = pd.read_csv(base_paths["results"])
        existing_combination = _result_configuration_mask(
            all_results,
            dataset_name=dataset_name,
            model_name=model_name,
            fraction=fraction,
            output_suffix=base_suffix,
        )
        all_results = all_results.loc[~existing_combination]
        all_results = pd.concat([all_results, merged_results], ignore_index=True)
    else:
        all_results = merged_results
    all_results.to_csv(base_paths["results"], index=False)
    merged_history.to_csv(base_paths["history"], index=False)

    for split_key in ["split_train", "split_val", "split_test"]:
        for suffix in suffixes:
            worker_paths = _artifact_paths(
                dataset_name,
                model_name,
                fraction,
                suffix=suffix,
            )
            fallback_paths = _fallback_worker_paths(suffix)
            split_path = worker_paths[split_key] if os.path.exists(worker_paths[split_key]) else fallback_paths[split_key]
            if os.path.exists(split_path):
                shutil.copyfile(split_path, base_paths[split_key])
                break

    _plot_loss_from_history(
        merged_history,
        dataset_name=dataset_name,
        model_name=model_name,
        fraction=fraction,
        loss_plot=base_paths["loss"],
        parameters=parameters,
    )

    # Cleanup temporary worker artifacts after successful merge.
    for suffix in suffixes:
        worker_paths = _artifact_paths(
            dataset_name,
            model_name,
            fraction,
            suffix=suffix,
        )
        fallback_paths = _fallback_worker_paths(suffix)
        for key in ["results", "history", "loss", "split_train", "split_val", "split_test"]:
            if os.path.exists(worker_paths[key]):
                os.remove(worker_paths[key])
            if os.path.exists(fallback_paths[key]):
                os.remove(fallback_paths[key])


def _run_training_worker(job):
    gpu_ids = job["gpu_ids"]
    cpu_threads = job["cpu_threads"]
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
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

    (train_df, val_df, test_df, x_word_dict, y_word_dict,
     vocab_size, num_output) = load_and_split_data(job["dataset_name"])

    train_and_evaluate(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        x_word_dict=x_word_dict,
        y_word_dict=y_word_dict,
        vocab_size=vocab_size,
        num_output=num_output,
        dataset_name=job["dataset_name"],
        fraction=job["fraction"],
        model_name=job["model_name"],
        parameters=job["parameters"],
    )


def _configuration_signature(combination):
    parameters = {
        key: value
        for key, value in combination["parameters"].items()
        if key not in {
            "output_suffix",
            "parallel_gpus",
            "gpu_ids",
            "cpu_threads",
            "inter_op_threads",
        }
    }
    identity = {
        "dataset": combination["dataset"],
        "fraction": float(combination["fraction"]),
        "model_name": combination["model_name"],
        "max_trace_length": combination["max_trace_length"],
        "parameters": parameters,
    }
    return json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str)


def _assign_configuration_suffixes(combinations):
    signatures_by_artifact = {}
    for combination in combinations:
        parameters = combination["parameters"]
        artifact_key = (
            combination["dataset"],
            combination["model_name"],
            float(combination["fraction"]),
            str(parameters.get("output_suffix", "")),
        )
        signatures_by_artifact.setdefault(artifact_key, set()).add(
            _configuration_signature(combination)
        )

    assigned = []
    seen = set()
    for combination in combinations:
        signature = _configuration_signature(combination)
        parameters = combination["parameters"]
        base_suffix = str(parameters.get("output_suffix", ""))
        artifact_key = (
            combination["dataset"],
            combination["model_name"],
            float(combination["fraction"]),
            base_suffix,
        )
        identity = (artifact_key, signature)
        if identity in seen:
            continue
        seen.add(identity)

        if len(signatures_by_artifact[artifact_key]) > 1:
            config_hash = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:10]
            parameters["output_suffix"] = f"{base_suffix}__cfg{config_hash}"
        else:
            parameters["output_suffix"] = base_suffix
        assigned.append(combination)

    return assigned


def _training_gpu_slots(combinations):
    parameters = combinations[0]["parameters"]
    parallel_gpus = max(0, int(parameters.get("parallel_gpus", 1)))
    configured_gpu_ids = parameters.get(
        "gpu_ids",
        list(range(parallel_gpus)),
    )
    gpu_ids = list(dict.fromkeys(int(gpu_id) for gpu_id in configured_gpu_ids))
    gpu_ids = gpu_ids[:parallel_gpus]

    if gpu_ids:
        if len(combinations) == 1:
            return [gpu_ids]
        return [[gpu_id] for gpu_id in gpu_ids]

    cpu_count = max(1, os.cpu_count() or 1)
    return [[] for _ in range(min(cpu_count, len(combinations)))]


def _start_training_worker(ctx, job):
    gpu_ids = job["gpu_ids"]
    cpu_threads = job["cpu_threads"]
    environment = {
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpu_ids)),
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
        process = ctx.Process(target=_run_training_worker, args=(job,))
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

    gpu_slots = _training_gpu_slots(combinations)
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
    completed = []
    failures = []

    while pending or active:
        while pending and free_slots and not failures:
            combination = pending.pop(0)
            slot_index = free_slots.pop(0)
            parameters = dict(combination["parameters"])
            base_suffix = str(parameters.get("output_suffix", ""))
            worker_suffix = f"{base_suffix}__tmpw0"
            gpu_ids = gpu_slots[slot_index]
            parameters["output_suffix"] = worker_suffix
            parameters["parallel_gpus"] = len(gpu_ids)
            parameters["cpu_threads"] = cpu_threads
            parameters["inter_op_threads"] = 1
            job = {
                "dataset_name": combination["dataset"],
                "fraction": combination["fraction"],
                "model_name": combination["model_name"],
                "gpu_ids": gpu_ids,
                "cpu_threads": cpu_threads,
                "parameters": parameters,
            }
            process = _start_training_worker(context, job)
            active[process.pid] = (
                process,
                combination,
                worker_suffix,
                slot_index,
            )
            print(
                f"Started {combination['dataset']} / {combination['model_name']} "
                f"/ fraction={combination['fraction']} on GPUs {gpu_ids or 'CPU'}"
            )

        finished_ids = [
            process_id
            for process_id, (process, _, _, _) in active.items()
            if not process.is_alive()
        ]
        if not finished_ids:
            if active:
                time.sleep(0.1)
            elif pending and failures:
                break
            continue

        for process_id in finished_ids:
            process, combination, worker_suffix, slot_index = active.pop(process_id)
            process.join()
            free_slots.append(slot_index)
            free_slots.sort()
            if process.exitcode != 0:
                failures.append(
                    f"{combination['dataset']}/{combination['model_name']} "
                    f"exited with code {process.exitcode}"
                )
                continue
            completed.append((combination, worker_suffix))

    if failures:
        raise RuntimeError(
            "One or more configuration workers failed: " + "; ".join(failures)
        )

    for combination, worker_suffix in completed:
        _merge_partial_results(
            combination["dataset"],
            combination["model_name"],
            combination["fraction"],
            [worker_suffix],
            combination["parameters"],
        )


def main():
    """Main: preprocessing, then training with different configs."""

    training_combinations = _assign_configuration_suffixes(read_config())
    datasets_seen = set()
    for combination in training_combinations:
        dataset_name = combination["dataset"]
        if dataset_name not in datasets_seen:
            print(f"\n{'='*60}")
            if _is_processed_dataset_current(dataset_name):
                print(f"Using current preprocessed data: {dataset_name}")
            else:
                print(f"Preprocessing dataset: {dataset_name}")
                preprocess(
                    dataset=dataset_name,
                    task=Task.NEXT_ACTIVITY
                )
            print(f"{'='*60}")
            datasets_seen.add(dataset_name)

    pending_combinations = []
    for combination in training_combinations:
        dataset_name = combination["dataset"]
        fraction = combination["fraction"]
        model_name = combination["model_name"]
        max_trace_length = combination["max_trace_length"]
        output_suffix = combination["parameters"].get("output_suffix", "")
        is_completed, completed_runs = _is_training_combination_completed(
            dataset_name=dataset_name,
            model_name=model_name,
            fraction=fraction,
            output_suffix=output_suffix,
        )
        if is_completed:
            print(
                "Skipping completed configuration: "
                f"{dataset_name} / {model_name} / fraction={fraction}"
            )
            continue

        if completed_runs:
            print(
                "Resuming combination with already completed runs: "
                f"{sorted(completed_runs)}"
            )

        print(
            f"Queued: {dataset_name} | fraction={fraction} | "
            f"model={model_name} | max_trace_length={max_trace_length}"
        )
        pending_combinations.append(combination)

    _train_configurations_parallel(pending_combinations)

    print("\nTraining and evaluating the meta-model...")
    from meta_model.evaluation_dataset_complexity import run_meta_model_pipeline

    run_meta_model_pipeline(results_csv=GLOBAL_RESULTS_CSV)


if __name__ == "__main__":
    main()
