import json
import math
import multiprocessing as mp
import os
import shutil

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.preprocessing.preprocessing import preprocess
from src.preprocessing.utils.constants import Task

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
        entropy_options = run.get("entropy", ["full"])
        if not entropy_options:
            entropy_options = ["full"]
        max_trace_lengths = run.get(
            "max_trace_lengths",
            [base_parameters.get("max_trace_length", 0)],
        )

        for fraction in fractions:
            for model_name in model_names:
                for max_trace_length in max_trace_lengths:

                    parameters = dict(base_parameters)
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


def _artifact_paths(dataset_name, model_name, fraction, suffix="", sample_number=None):
    result_dir = f"./results/{dataset_name}"
    target_dir = result_dir
    if "__tmpw" in suffix:
        target_dir = f"{result_dir}/.tmp_parallel"
    frac_label = f"_frac{fraction:.5f}" if fraction < 1.0 else ""
    model_label = f"_{model_name}"
    return {
        "results": f"{target_dir}/results{model_label}{frac_label}{suffix}.csv",
        "history": f"{target_dir}/history{model_label}{frac_label}{suffix}.csv",
        "loss": f"{target_dir}/loss{model_label}{frac_label}{suffix}.png",
        "split_train": f"{target_dir}/split_train{model_label}{frac_label}{suffix}.csv",
        "split_val": f"{target_dir}/split_val{model_label}{frac_label}{suffix}.csv",
        "split_test": f"{target_dir}/split_test{model_label}{frac_label}{suffix}.csv",
        "analysis": f"{target_dir}/analysis{model_label}{frac_label}{suffix}.json",
        "trace_dist": (
            f"{target_dir}/trace_length_distribution"
            f"{model_label}{frac_label}{suffix}.png"
        ),
        "variant_dist": (
            f"{target_dir}/trace_variant_distribution"
            f"{model_label}{frac_label}{suffix}.png"
        ),
        "entropy_dist": (
            f"{target_dir}/trace_entropy_distribution"
            f"{model_label}{frac_label}{suffix}.png"
        ),
    }


def _load_completed_runs_from_artifacts(results_csv, history_csv):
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
    run_number,
    sample_number=1,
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
    )
    required_run_count = int(run_number) * int(sample_number)
    required_runs = set(range(1, required_run_count + 1))

    return required_runs.issubset(completed_runs), completed_runs


def _compute_fraction_seed(dataset_name, fraction, seed_base):
    dataset_component = sum(ord(ch) for ch in dataset_name)
    fraction_component = int(round(fraction * 1_000_000))
    return int(seed_base) + dataset_component + fraction_component


def _truncate_prefix(prefix, max_trace_length):
    if max_trace_length <= 0:
        return prefix
    tokens = prefix.split()
    if len(tokens) <= max_trace_length:
        return prefix
    return " ".join(tokens[-max_trace_length:])





def _compute_case_trace_variants(sampled_train_df, max_trace_length):
    case_trace_series = sampled_train_df.groupby("case_id")["prefix"].agg(
        lambda s: max(s, key=lambda x: len(str(x).split()))
    )
    case_trace_series = case_trace_series.apply(
        lambda p: _truncate_prefix(str(p), max_trace_length)
    )
    return case_trace_series


def _compute_trace_entropy(trace):
    tokens = str(trace).split()
    if not tokens:
        return 0.0
    counts = pd.Series(tokens).value_counts()
    probs = counts / counts.sum()
    return float(-sum(p * math.log2(p) for p in probs if p > 0))


def _sample_training_df_with_strategy(
    train_df,
    fraction,
    seed,
    max_trace_length
):
    case_trace_series = _compute_case_trace_variants(
        train_df,
        max_trace_length=max_trace_length,
    )
    if case_trace_series.empty:
        return train_df.iloc[0:0].copy()

    all_case_ids = list(case_trace_series.index)
    total_case_count = len(all_case_ids)
    if fraction >= 1.0:
        target_size = total_case_count
    else:
        target_size = max(1, int(round(total_case_count * fraction)))
        target_size = min(target_size, total_case_count)


    selected_case_ids = pd.Series(list(all_case_ids)).sample(
            n=min(target_size, len(all_case_ids)),
            random_state=seed,
        )

    selected_case_ids = list(selected_case_ids)
    if len(selected_case_ids) < target_size:
        remaining_ids = [cid for cid in all_case_ids if cid not in set(selected_case_ids)]
        fill_ids = pd.Series(remaining_ids).sample(
            n=min(target_size - len(selected_case_ids), len(remaining_ids)),
            random_state=seed + 2,
        ) if remaining_ids else []
        selected_case_ids.extend(list(fill_ids))

    return train_df[train_df["case_id"].isin(selected_case_ids)].copy()


def _save_pretraining_analysis(
    dataset_name,
    model_name,
    fraction,
    max_trace_length,
    output_suffix,
    train_df,
    parameters,
):
    result_dir = f"./results/{dataset_name}"
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    seed_base = int(parameters.get("fraction_seed_base", 42))
    fraction_seed = _compute_fraction_seed(dataset_name, fraction, seed_base)

    sampled_train_df = _sample_training_df_with_strategy(
        train_df=train_df,
        fraction=fraction,
        seed=fraction_seed,
        max_trace_length=max_trace_length
    )

    case_trace_series = _compute_case_trace_variants(
        sampled_train_df,
        max_trace_length=max_trace_length,
    )
    trace_lengths = case_trace_series.apply(lambda x: len(str(x).split()))
    variant_counts = case_trace_series.value_counts()
    case_entropy_series = case_trace_series.apply(_compute_trace_entropy)

    if variant_counts.empty:
        variant_entropy = 0.0
    else:
        probs = (variant_counts / variant_counts.sum()).tolist()
        variant_entropy = -sum(p * math.log2(p) for p in probs if p > 0)

    paths = _artifact_paths(
        dataset_name=dataset_name,
        model_name=model_name,
        fraction=fraction,
        suffix=output_suffix,
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    if not trace_lengths.empty:
        bins = min(40, max(1, int(trace_lengths.max())))
        ax.hist(trace_lengths, bins=bins, edgecolor="black", alpha=0.8)
    ax.set_xlabel("Trace Length")
    ax.set_ylabel("Count")
    ax.set_title(
        "Trace Length Distribution "
        f"- {dataset_name} ({model_name}, fraction={fraction}, mtl={max_trace_length})"
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(paths["trace_dist"], dpi=150)
    plt.close(fig)

    # Plot variant distribution (top 20 for readability).
    fig, ax = plt.subplots(figsize=(12, 6))
    top_variants = variant_counts.head(20)
    if not top_variants.empty:
        labels = [f"v{i+1}" for i in range(len(top_variants))]
        ax.bar(labels, top_variants.values, edgecolor="black", alpha=0.8)
    ax.set_xlabel("Trace Variant (Top 20)")
    ax.set_ylabel("Count")
    ax.set_title(
        "Trace Variant Distribution "
        f"- {dataset_name} ({model_name}, fraction={fraction}, mtl={max_trace_length})"
    )
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(paths["variant_dist"], dpi=150)
    plt.close(fig)

    # Plot entropy distribution across case traces.
    fig, ax = plt.subplots(figsize=(10, 6))
    if not case_entropy_series.empty:
        bins = min(20, max(5, int(math.sqrt(len(case_entropy_series)))))
        ax.hist(case_entropy_series, bins=bins, edgecolor="black", alpha=0.8)
    ax.set_xlabel("Trace Entropy")
    ax.set_ylabel("Count")
    ax.set_title(
        "Trace Entropy Distribution "
        f"- {dataset_name} ({model_name}, fraction={fraction}, mtl={max_trace_length})"
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(paths["entropy_dist"], dpi=150)
    plt.close(fig)

    entropy_histogram = {}
    if not case_entropy_series.empty:
        hist_counts, hist_edges = np.histogram(case_entropy_series.values, bins=10)
        for idx, count in enumerate(hist_counts):
            left = float(hist_edges[idx])
            right = float(hist_edges[idx + 1])
            entropy_histogram[f"[{left:.4f}, {right:.4f})"] = int(count)

    analysis_payload = {
        "dataset": dataset_name,
        "model": model_name,
        "fraction": fraction,
        "max_trace_length": int(max_trace_length),
        "fraction_seed": int(fraction_seed),
        "num_training_samples": int(len(sampled_train_df)),
        "num_cases": int(sampled_train_df["case_id"].nunique()),
        "average_trace_length": float(trace_lengths.mean()) if not trace_lengths.empty else 0.0,
        "num_unique_trace_variants": int(case_trace_series.nunique()),
        "number_of_unique_variants": int(case_trace_series.nunique()),
        "trace_variant_distribution": {
            str(variant): int(count)
            for variant, count in variant_counts.items()
        },
        "trace_entropy": float(variant_entropy),
        "mean_trace_entropy": (
            float(case_entropy_series.mean()) if not case_entropy_series.empty else 0.0
        ),
        "trace_entropy_distribution": entropy_histogram,
        "trace_entropy_quantiles": {
            "q10": float(case_entropy_series.quantile(0.10)) if not case_entropy_series.empty else 0.0,
            "q25": float(case_entropy_series.quantile(0.25)) if not case_entropy_series.empty else 0.0,
            "q50": float(case_entropy_series.quantile(0.50)) if not case_entropy_series.empty else 0.0,
            "q75": float(case_entropy_series.quantile(0.75)) if not case_entropy_series.empty else 0.0,
            "q90": float(case_entropy_series.quantile(0.90)) if not case_entropy_series.empty else 0.0,
        },
        "trace_length_distribution_plot": paths["trace_dist"],
        "trace_variant_distribution_plot": paths["variant_dist"],
        "trace_entropy_distribution_plot": paths["entropy_dist"],
    }

    with open(paths["analysis"], "w") as f:
        json.dump(analysis_payload, f, indent=2)

    print("Saved pre-training analysis:")
    print(f"  - {paths['analysis']}")
    print(f"  - {paths['trace_dist']}")
    print(f"  - {paths['variant_dist']}")
    print(f"  - {paths['entropy_dist']}")
    print(
        "  - mean trace entropy: "
        f"{analysis_payload['mean_trace_entropy']:.4f}"
    )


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
        f"runs={int(parameters.get('run_number', 0))}",
        f"samples={int(parameters.get('sample_number', 1))}",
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
    sample_number = int(parameters.get("sample_number", 1))

    def _with_sample_suffix(path, sample_idx):
        root, ext = os.path.splitext(path)
        return f"{root}_sample_{int(sample_idx)}{ext}"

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
            sample_number=sample_number,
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
        sample_number=sample_number,
    )
    merged_results.to_csv(base_paths["results"], index=False)
    merged_history.to_csv(base_paths["history"], index=False)

    if "sample" in merged_results.columns and "sample" in merged_history.columns:
        sample_ids = (
            merged_results["sample"]
            .dropna()
            .astype(int)
            .sort_values()
            .unique()
            .tolist()
        )
        for sample_idx in sample_ids:
            sample_results_path = _with_sample_suffix(base_paths["results"], sample_idx)
            sample_history_path = _with_sample_suffix(base_paths["history"], sample_idx)

            merged_results[
                merged_results["sample"].astype(int) == int(sample_idx)
            ].sort_values("run").to_csv(sample_results_path, index=False)

            merged_history[
                merged_history["sample"].astype(int) == int(sample_idx)
            ].sort_values(["run", "epoch"]).to_csv(sample_history_path, index=False)

    if "sample" in merged_results.columns:
        sample_ids = (
            merged_results["sample"]
            .dropna()
            .astype(int)
            .sort_values()
            .unique()
            .tolist()
        )

        for sample_idx in sample_ids:
            for split_key in ["split_train", "split_val", "split_test"]:
                sample_split_target = _with_sample_suffix(
                    base_paths[split_key],
                    sample_idx,
                )

                for suffix in suffixes:
                    worker_paths = _artifact_paths(
                        dataset_name,
                        model_name,
                        fraction,
                        suffix=suffix,
                        sample_number=sample_number,
                    )
                    fallback_paths = _fallback_worker_paths(suffix)
                    worker_split_path = _with_sample_suffix(
                        worker_paths[split_key],
                        sample_idx,
                    )
                    fallback_split_path = _with_sample_suffix(
                        fallback_paths[split_key],
                        sample_idx,
                    )
                    split_path = (
                        worker_split_path
                        if os.path.exists(worker_split_path)
                        else fallback_split_path
                    )
                    if os.path.exists(split_path):
                        shutil.copyfile(split_path, sample_split_target)
                        break

    for split_key in ["split_train", "split_val", "split_test"]:
        for suffix in suffixes:
            worker_paths = _artifact_paths(
                dataset_name,
                model_name,
                fraction,
                suffix=suffix,
                sample_number=sample_number,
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
            sample_number=sample_number,
        )
        fallback_paths = _fallback_worker_paths(suffix)
        for key in ["results", "history", "loss", "split_train", "split_val", "split_test"]:
            if os.path.exists(worker_paths[key]):
                os.remove(worker_paths[key])
            if os.path.exists(fallback_paths[key]):
                os.remove(fallback_paths[key])


def _run_training_worker(job):
    # Set visible GPU before importing TensorFlow via src.train.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(job["gpu_id"])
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


def _split_runs(total_runs, workers):
    base = total_runs // workers
    remainder = total_runs % workers
    split = []
    start = 0
    for i in range(workers):
        count = base + (1 if i < remainder else 0)
        if count == 0:
            continue
        split.append((start, count))
        start += count
    return split


def _train_parallel_by_gpu(dataset_name, fraction, model_name, parameters):
    parallel_gpus = int(parameters.get("parallel_gpus", 1))
    gpu_ids = parameters.get("gpu_ids", list(range(parallel_gpus)))
    run_number = int(parameters.get("run_number", 30))
    sample_number = int(parameters.get("sample_number", 1))
    total_run_positions = run_number * sample_number

    worker_count = min(parallel_gpus, len(gpu_ids), total_run_positions)
    if worker_count <= 1:
        print("Parallel workers disabled; running single-process training.")
        from src.train import train_and_evaluate
        (train_df, val_df, test_df, x_word_dict, y_word_dict,
         vocab_size, num_output) = load_and_split_data(dataset_name)
        train_and_evaluate(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            x_word_dict=x_word_dict,
            y_word_dict=y_word_dict,
            vocab_size=vocab_size,
            num_output=num_output,
            dataset_name=dataset_name,
            fraction=fraction,
            model_name=model_name,
            parameters=parameters,
        )
        return

    selected_gpu_ids = gpu_ids[:worker_count]
    tmp_dir = f"./results/{dataset_name}/.tmp_parallel"
    if not os.path.exists(tmp_dir):
        os.makedirs(tmp_dir)
    print(
        f"Launching {worker_count} workers for {total_run_positions} run positions "
        f"({sample_number} samples x {run_number} runs) "
        f"on GPUs {selected_gpu_ids}"
    )

    run_splits = _split_runs(total_run_positions, worker_count)
    jobs = []
    worker_suffixes = []
    base_output_suffix = str(parameters.get("output_suffix", ""))

    for worker_idx, ((run_start, run_count), gpu_id) in enumerate(
        zip(run_splits, selected_gpu_ids)
    ):
        worker_suffix = f"{base_output_suffix}__tmpw{worker_idx}"
        worker_suffixes.append(worker_suffix)
        worker_params = dict(parameters)
        worker_params["run_number"] = run_count
        worker_params["run_start"] = run_start
        worker_params["run_number_per_sample"] = run_number
        worker_params["sample_number"] = sample_number
        worker_params["total_run_positions"] = total_run_positions
        worker_params["output_suffix"] = worker_suffix
        worker_params["parallel_gpus"] = 1
        jobs.append({
            "dataset_name": dataset_name,
            "fraction": fraction,
            "model_name": model_name,
            "gpu_id": gpu_id,
            "parameters": worker_params,
        })

    ctx = mp.get_context("spawn")
    processes = []
    for job in jobs:
        process = ctx.Process(target=_run_training_worker, args=(job,))
        process.start()
        processes.append(process)

    for process in processes:
        process.join()

    failed = [p.exitcode for p in processes if p.exitcode != 0]
    if failed:
        raise RuntimeError(f"One or more training workers failed: {failed}")

    _merge_partial_results(
        dataset_name,
        model_name,
        fraction,
        worker_suffixes,
        parameters,
    )


def main():
    """Main: preprocessing, then training with different configs."""

    # Read configuration
    training_combinations = read_config()

    # Group by dataset to avoid duplicate preprocessing
    datasets_seen = set()

    for combination in training_combinations:
        dataset_name = combination["dataset"]
        fraction = combination["fraction"]
        model_name = combination["model_name"]
        max_trace_length = combination["max_trace_length"]
        parameters = combination["parameters"]
        output_suffix = parameters.get("output_suffix", "")
        run_number = int(parameters.get("run_number", 30))
        sample_number = int(parameters.get("sample_number", 1))
        total_run_positions = run_number * sample_number

        # Preprocess dataset only once per unique dataset
        if dataset_name not in datasets_seen:
            print(f"\n{'='*60}")
            print(f"Preprocessing dataset: {dataset_name}")
            print(f"{'='*60}")
            preprocess(
                dataset=dataset_name,
                task=Task.NEXT_ACTIVITY
            )
            datasets_seen.add(dataset_name)

        print(f"\n{'='*60}")
        print(f"Training: {dataset_name} | Frac: {fraction} |"
              f" Model: {model_name} |"
              f" MaxTraceLen: {max_trace_length} |"
              f" Samples: {sample_number} | Runs/Sample: {run_number}")
        print(f"{'='*60}")

        is_completed, completed_runs = _is_training_combination_completed(
            dataset_name=dataset_name,
            model_name=model_name,
            fraction=fraction,
            output_suffix=output_suffix,
            run_number=run_number,
            sample_number=sample_number,
        )
        if is_completed:
            print(
                "Skipping training combination because results already exist "
                "for all requested run positions "
                f"(1..{total_run_positions})."
            )
            continue

        if completed_runs:
            print(
                "Resuming combination with already completed runs: "
                f"{sorted(completed_runs)}"
            )

        print(f"\nLoading data for {dataset_name}...")
        train_df, _, _, _, _, _, _ = load_and_split_data(dataset_name)
        _save_pretraining_analysis(
            dataset_name=dataset_name,
            model_name=model_name,
            fraction=fraction,
            max_trace_length=max_trace_length,
            output_suffix=output_suffix,
            train_df=train_df,
            parameters=parameters,
        )

        _train_parallel_by_gpu(
            dataset_name=dataset_name,
            fraction=fraction,
            model_name=model_name,
            parameters=parameters,
        )


if __name__ == "__main__":
    main()
