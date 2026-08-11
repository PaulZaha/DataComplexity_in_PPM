import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import random
import warnings
import math

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn import metrics, utils
from sklearn.utils.class_weight import compute_class_weight

from src.models.processtransformer.models import transformer

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

warnings.filterwarnings("ignore")


def _normalize_model_name(model_name: str):
    normalized = str(model_name).strip().lower().replace("_", "").replace("-", "")
    alias_map = {
        "transformer": "transformer",
        "transformerbase": "transformer",
        "transformersmall": "transformersmall",
        "transformerxsmall": "transformerxsmall",
        "transformerxxsmall": "transformerxxsmall",
        "transformerxxxsmall": "transformerxxxsmall",
        "transformertiny": "transformertiny",
        "transformerxtiny": "transformerxtiny",
    }
    return alias_map.get(normalized, normalized)


def _get_transformer_variant_config(model_name: str):
    normalized = _normalize_model_name(model_name)
    variant_configs = {
        "transformer": {
            "variant": "base",
            "embed_dim": 36,
            "num_heads": 4,
            "ff_dim": 64,
        },
        "transformersmall": {
            "variant": "small",
            "embed_dim": 36,
            "num_heads": 2,
            "ff_dim": 16,
        },
        "transformerxsmall": {
            "variant": "xsmall",
            "embed_dim": 36,
            "num_heads": 1,
            "ff_dim": 4,
        },
        "transformerxxsmall": {
            "variant": "xxsmall",
            "embed_dim": 36,
            "num_heads": 1,
            "ff_dim": 2,
        },
        "transformerxxxsmall": {
            "variant": "xxxsmall",
            "embed_dim": 24,
            "num_heads": 1,
            "ff_dim": 1,
        },
        "transformertiny": {
            "variant": "tiny",
            "embed_dim": 16,
            "num_heads": 1,
            "ff_dim": 1,
        },
        "transformerxtiny": {
            "variant": "xtiny",
            "embed_dim": 8,
            "num_heads": 1,
            "ff_dim": 1,
        },
    }

    if normalized not in variant_configs:
        raise ValueError(f"Unknown model: {model_name}")

    return variant_configs[normalized]


def _build_distribution_strategy(max_gpus: int = 3):
    """Create a TF distribution strategy using up to max_gpus GPUs."""
    gpus = tf.config.list_physical_devices("GPU")

    if not gpus:
        print("No GPU found. Using default CPU strategy.")
        return tf.distribute.get_strategy(), 0

    # Avoid OOM by allowing memory to grow as needed per visible GPU.
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            # Memory growth can only be set before runtime init.
            pass

    gpu_count = min(len(gpus), max_gpus)
    devices = [f"/GPU:{idx}" for idx in range(gpu_count)]

    if gpu_count > 1:
        print(f"Using MirroredStrategy on {gpu_count} GPUs: {devices}")
        return tf.distribute.MirroredStrategy(devices=devices), gpu_count

    print("Single GPU detected. Using default strategy.")
    return tf.distribute.get_strategy(), gpu_count


def _get_effective_global_batch_size(batch_size: int, gpu_count: int):
    """Return a global batch size divisible by number of GPUs."""
    if gpu_count <= 1:
        return batch_size

    if batch_size % gpu_count == 0:
        return batch_size

    # Use the closest lower divisible batch size and keep minimum = gpu_count.
    effective = (batch_size // gpu_count) * gpu_count
    if effective < gpu_count:
        effective = gpu_count

    print(
        "Adjusted batch_size "
        f"from {batch_size} to {effective} for {gpu_count} GPUs "
        "(must be divisible by number of replicas)."
    )
    return effective


def _load_existing_artifacts(results_csv: str, history_csv: str):
    existing_results_df = pd.DataFrame(columns=[
        "run", "accuracy", "precision", "recall", "fscore", "train_loss", "val_loss",
        "model_parameters"
    ])
    existing_history_df = pd.DataFrame(columns=["run", "epoch", "train_loss", "val_loss"])

    if os.path.exists(results_csv):
        existing_results_df = pd.read_csv(results_csv)
        if "run" not in existing_results_df.columns:
            # Backward compatibility: old files had implicit run ordering.
            existing_results_df = existing_results_df.copy()
            existing_results_df.insert(0, "run", range(1, len(existing_results_df) + 1))

    if os.path.exists(history_csv):
        existing_history_df = pd.read_csv(history_csv)

    if not existing_results_df.empty:
        if "model_parameters" not in existing_results_df.columns:
            existing_results_df["model_parameters"] = np.nan
        existing_results_df["run"] = existing_results_df["run"].astype(int)
        existing_results_df = existing_results_df.sort_values("run")

    if not existing_history_df.empty:
        existing_history_df["run"] = existing_history_df["run"].astype(int)
        existing_history_df = existing_history_df.sort_values(["run", "epoch"])

    return existing_results_df, existing_history_df


def _get_completed_runs(results_df: pd.DataFrame, history_df: pd.DataFrame):
    if results_df.empty:
        return set()

    result_runs = set(results_df["run"].astype(int).tolist())
    if history_df.empty:
        return result_runs

    history_runs = set(history_df["run"].astype(int).unique().tolist())
    return result_runs.intersection(history_runs)


def _save_artifacts(results_df, history_df, results_csv, history_csv, loss_plot,
                    dataset_name, model_name, fraction, parameters):
    results_df = results_df.sort_values("run").reset_index(drop=True)
    history_df = history_df.sort_values(["run", "epoch"]).reset_index(drop=True)

    results_df.to_csv(results_csv, index=False)
    history_df.to_csv(history_csv, index=False)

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
        f"runs={int(parameters.get('run_number_per_sample', parameters.get('run_number', 0)))}",
        f"samples={int(parameters.get('sample_number', 1))}",
        f"batch={int(parameters.get('batch_size', 0))}",
        f"lr={float(parameters.get('learning_rate', 0.0))}",
        f"epochs={int(parameters.get('epochs', 0))}",
        f"dropout={float(parameters.get('dropout_rate', 0.0))}",
        f"mtl={int(parameters.get('max_trace_length', 0) or 0)}",
        f"ent={str(parameters.get('entropy_sampling', 'full'))}",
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


def _save_split_csvs(split_frames: dict, split_csv_paths: dict):
    for split_name, split_df in split_frames.items():
        split_df.to_csv(split_csv_paths[split_name], index=False)


def _with_sample_suffix(path: str, sample_idx: int):
    root, ext = os.path.splitext(path)
    return f"{root}_sample_{int(sample_idx)}{ext}"


def _compute_fraction_seed(dataset_name: str, fraction: float, seed_base: int):
    dataset_component = sum(ord(ch) for ch in dataset_name)
    fraction_component = int(round(fraction * 1_000_000))
    return seed_base + dataset_component + fraction_component


def _sample_seed_from_fraction_seed(fraction_seed: int, sample_idx: int):
    # Keep large deterministic stride to avoid overlap between sample seeds.
    return int(fraction_seed + (int(sample_idx) - 1) * 100_000)


def _resolve_sample_and_run(global_run_idx: int, runs_per_sample: int):
    sample_idx = ((int(global_run_idx) - 1) // int(runs_per_sample)) + 1
    run_in_sample = ((int(global_run_idx) - 1) % int(runs_per_sample)) + 1
    return sample_idx, run_in_sample


def _truncate_prefix(prefix: str, max_trace_length: int):
    if max_trace_length is None or max_trace_length <= 0:
        return prefix

    tokens = prefix.split()
    if len(tokens) <= max_trace_length:
        return prefix

    return " ".join(tokens[-max_trace_length:])


def _normalize_entropy_sampling(entropy_sampling):
    normalized = str(entropy_sampling).strip().lower()
    if normalized in {"", "0", "none", "null", "full"}:
        return "full"
    if normalized not in {"high", "medium", "low"}:
        raise ValueError(
            "entropy_sampling must be one of: full, high, medium, low"
        )
    return normalized


def _compute_trace_entropy(trace: str):
    tokens = str(trace).split()
    if not tokens:
        return 0.0
    counts = pd.Series(tokens).value_counts()
    probs = counts / counts.sum()
    return float(-sum(p * math.log2(p) for p in probs if p > 0))


def _case_traces_from_split(df: pd.DataFrame, max_trace_length: int):
    if df.empty:
        return pd.Series(dtype=str)

    case_trace_series = df.groupby("case_id")["prefix"].agg(
        lambda s: max(s, key=lambda x: len(str(x).split()))
    )
    case_trace_series = case_trace_series.apply(
        lambda p: _truncate_prefix(str(p), max_trace_length=max_trace_length)
    )
    return case_trace_series


def _sample_case_ids_random(case_ids, fraction: float, seed: int):
    case_ids = list(case_ids)
    if not case_ids:
        return []
    if fraction >= 1.0:
        return case_ids

    sample_size = max(1, int(round(len(case_ids) * fraction)))
    sample_size = min(sample_size, len(case_ids))
    sampled_case_ids = pd.Series(case_ids).sample(n=sample_size, random_state=seed)
    return sampled_case_ids.tolist()


def _sample_case_ids_n(case_ids, sample_size: int, seed: int):
    case_ids = list(case_ids)
    if not case_ids:
        return []

    sample_size = max(1, int(sample_size))
    sample_size = min(sample_size, len(case_ids))
    sampled_case_ids = pd.Series(case_ids).sample(n=sample_size, random_state=seed)
    return sampled_case_ids.tolist()


def _select_case_ids_for_split(
    df: pd.DataFrame,
    fraction: float,
    max_trace_length: int,
    entropy_sampling: str,
    seed: int,
):
    case_traces = _case_traces_from_split(df, max_trace_length=max_trace_length)
    if case_traces.empty:
        return []

    all_case_ids = list(case_traces.index)

    total_case_count = len(case_traces)
    if fraction >= 1.0:
        target_size = total_case_count
    else:
        target_size = max(1, int(round(total_case_count * fraction)))
        target_size = min(target_size, total_case_count)

    if entropy_sampling in {"high", "medium", "low"}:
        entropy_scores = case_traces.apply(_compute_trace_entropy)
        sorted_scores = entropy_scores.sort_values(ascending=True)
        total = len(sorted_scores)
        take = min(target_size, total)

        if entropy_sampling == "low":
            selected = sorted_scores.head(take).index
        elif entropy_sampling == "high":
            selected = sorted_scores.tail(take).index
        else:  # medium
            start = max(0, (total - take) // 2)
            selected = sorted_scores.iloc[start:start + take].index

        selected_ids = list(selected)
        if len(selected_ids) < target_size:
            remaining_ids = [cid for cid in case_traces.index if cid not in set(selected_ids)]
            fill_ids = _sample_case_ids_n(
                remaining_ids,
                sample_size=target_size - len(selected_ids),
                seed=seed + 1,
            )
            selected_ids.extend(fill_ids)

        return selected_ids

    return _sample_case_ids_n(all_case_ids, sample_size=target_size, seed=seed)


def _apply_case_selection_to_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fraction: float,
    max_trace_length: int,
    entropy_sampling: str,
    fraction_seed: int,
):
    split_frames = {
        "train": train_df,
        "val": val_df,
        "test": test_df,
    }
    selected_case_ids = {}
    filtered_splits = {}
    split_seed_offsets = {
        "train": 0,
        "val": 10_000,
        "test": 20_000,
    }
    split_fractions = {
        "train": fraction,
        "val": fraction,
        "test": fraction,
    }

    for split_name, split_df in split_frames.items():
        split_seed = int(fraction_seed + split_seed_offsets[split_name])
        selected_ids = _select_case_ids_for_split(
            split_df,
            fraction=split_fractions[split_name],
            max_trace_length=max_trace_length,
            entropy_sampling=entropy_sampling,
            seed=split_seed,
        )
        selected_case_ids[split_name] = selected_ids
        filtered_splits[split_name] = split_df[
            split_df["case_id"].isin(selected_ids)
        ].copy()

    return filtered_splits, selected_case_ids


def _format_entropy_distribution(entropy_values: pd.Series, bins: int = 5):
    if entropy_values.empty:
        return {}

    hist_counts, hist_edges = np.histogram(entropy_values.values, bins=bins)
    distribution = {}
    for idx, count in enumerate(hist_counts):
        left = float(hist_edges[idx])
        right = float(hist_edges[idx + 1])
        distribution[f"[{left:.3f}, {right:.3f})"] = int(count)
    return distribution


def _print_split_entropy_stats(split_name: str, split_df: pd.DataFrame, max_trace_length: int):
    case_traces = _case_traces_from_split(split_df, max_trace_length=max_trace_length)
    if case_traces.empty:
        print(f"{split_name} entropy: no cases")
        return

    entropy_values = case_traces.apply(_compute_trace_entropy)
    mean_entropy = float(entropy_values.mean())
    entropy_distribution = _format_entropy_distribution(entropy_values, bins=5)
    print(
        f"{split_name} entropy: mean={mean_entropy:.4f}, "
        f"distribution={entropy_distribution}"
    )


def train_and_evaluate(
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        x_word_dict: dict,
        y_word_dict: dict,
        vocab_size: int,
        num_output: int,
        dataset_name: str,
        fraction: float,
        model_name: str,
        parameters: dict,
):
    """
    Train and evaluate a model with the given configuration.

    Args:
        train_df: Training dataframe
        val_df: Validation dataframe
        test_df: Test dataframe
        x_word_dict: Vocabulary dict for input
        y_word_dict: Vocabulary dict for output (activities)
        vocab_size: Size of vocabulary
        num_output: Number of output classes
        dataset_name: Name of dataset
        fraction: Fraction of training data to use
        model_name: Name of model architecture
        parameters: Dict with run_number, batch_size, learning_rate,
                    epochs, dropout_rate, etc.
    """
    strategy, strategy_gpu_count = _build_distribution_strategy(max_gpus=3)
    if strategy_gpu_count < 3:
        print(f"Requested up to 3 GPUs, available: {strategy_gpu_count}")

    # Extract parameters
    assigned_run_positions = int(parameters.get("run_number", 30))
    run_start = int(parameters.get("run_start", 0))
    runs_per_sample = int(
        parameters.get("run_number_per_sample", assigned_run_positions)
    )
    sample_number = int(parameters.get("sample_number", 1))
    total_run_positions = int(
        parameters.get(
            "total_run_positions",
            runs_per_sample * sample_number,
        )
    )
    batch_size = int(parameters.get("batch_size", 8))
    learning_rate = float(parameters.get("learning_rate", 0.001))
    epochs = int(parameters.get("epochs", 25))
    dropout_rate = float(parameters.get("dropout_rate", 0.1))
    output_suffix = str(parameters.get("output_suffix", ""))
    max_trace_length = int(parameters.get("max_trace_length", 0) or 0)
    entropy_sampling = _normalize_entropy_sampling(
        parameters.get("entropy_sampling", "full")
    )
    fraction_seed_base = int(parameters.get("fraction_seed_base", SEED))
    fraction_seed = _compute_fraction_seed(
        dataset_name=dataset_name,
        fraction=fraction,
        seed_base=fraction_seed_base,
    )
    effective_batch_size = _get_effective_global_batch_size(
        batch_size=batch_size,
        gpu_count=strategy_gpu_count,
    )

    # Create result directory. Worker shards are written to a temp folder.
    result_dir = f"./results/{dataset_name}"
    if "__tmpw" in output_suffix:
        result_dir = f"{result_dir}/.tmp_parallel"
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    frac_label = f"_frac{fraction:.5f}" if fraction < 1.0 else ""
    model_label = f"_{model_name}"

    results_csv = (
        f"{result_dir}/results{model_label}{frac_label}{output_suffix}.csv"
    )
    history_csv = (
        f"{result_dir}/history{model_label}{frac_label}{output_suffix}.csv"
    )
    loss_plot = (
        f"{result_dir}/loss{model_label}{frac_label}{output_suffix}.png"
    )
    split_csv_paths = {
            "train": (
                f"{result_dir}/split_train{model_label}{frac_label}"
                f"{output_suffix}.csv"
            ),
            "val": (
                f"{result_dir}/split_val{model_label}{frac_label}"
                f"{output_suffix}.csv"
            ),
            "test": (
                f"{result_dir}/split_test{model_label}{frac_label}"
                f"{output_suffix}.csv"
            ),
        }

    results_df, history_df = _load_existing_artifacts(results_csv, history_csv)
    completed_runs = _get_completed_runs(results_df, history_df)
    transformer_variant = _get_transformer_variant_config(model_name)
    model_parameter_count = None

    run_ids = list(
        range(run_start + 1, run_start + assigned_run_positions + 1)
    )
    existing_in_target = sorted([r for r in completed_runs if r in run_ids])
    if existing_in_target:
        print(
            f"Found {len(existing_in_target)} completed runs in artifacts: "
            f"{existing_in_target}"
        )

    remaining_runs = [r for r in run_ids if r not in completed_runs]
    if not remaining_runs:
        print("All requested runs are already completed. Nothing to do.")
        return

    print(
        f"Starting/resuming {len(remaining_runs)} runs: "
        f"{remaining_runs}"
    )
    print(
        "Run layout: "
        f"samples={sample_number}, "
        f"runs_per_sample={runs_per_sample}, "
        f"total_positions={total_run_positions}"
    )
    print(f"Using fixed fraction seed: {fraction_seed}")
    if max_trace_length > 0:
        print(f"Using max_trace_length={max_trace_length} (left truncation)")
    if entropy_sampling in {"high", "medium", "low"}:
        pct = fraction * 100
        print(f"Using entropy sampling='{entropy_sampling}' with fraction={pct:.1f}%")
    else:
        print("Using entropy sampling='full' (no entropy filtering)")

    sample_cache = {}

    for i, global_run_idx in enumerate(remaining_runs, start=1):
        sample_idx, run_in_sample = _resolve_sample_and_run(
            global_run_idx,
            runs_per_sample=runs_per_sample,
        )
        print(
            f"\nRun {global_run_idx} ({i}/{len(remaining_runs)} remaining) | "
            f"sample {sample_idx}/{sample_number}, "
            f"run {run_in_sample}/{runs_per_sample}"
        )

        if sample_idx not in sample_cache:
            sample_fraction_seed = _sample_seed_from_fraction_seed(
                fraction_seed=fraction_seed,
                sample_idx=sample_idx,
            )
            filtered_splits, selected_case_ids = _apply_case_selection_to_splits(
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                fraction=fraction,
                max_trace_length=max_trace_length,
                entropy_sampling=entropy_sampling,
                fraction_seed=sample_fraction_seed,
            )

            sampled_train_df = filtered_splits["train"]
            sampled_val_df = filtered_splits["val"]
            sampled_test_df = filtered_splits["test"]

            print(
                "Applied consistent case filtering across splits: "
                f"train={len(selected_case_ids['train'])} cases, "
                f"val={len(selected_case_ids['val'])} cases, "
                f"test={len(selected_case_ids['test'])} cases"
            )
            _print_split_entropy_stats("train", sampled_train_df, max_trace_length)
            _print_split_entropy_stats("val", sampled_val_df, max_trace_length)
            _print_split_entropy_stats("test", sampled_test_df, max_trace_length)

            _save_split_csvs(filtered_splits, split_csv_paths)
            if sample_number > 1:
                sample_split_csv_paths = {
                    split_name: _with_sample_suffix(path, sample_idx)
                    for split_name, path in split_csv_paths.items()
                }
                _save_split_csvs(filtered_splits, sample_split_csv_paths)

            if sampled_train_df.empty:
                raise ValueError(
                    "Filtered training split is empty. Increase fraction or relax filters."
                )

            sample_cache[sample_idx] = {
                "train_df": sampled_train_df,
                "val_df": sampled_val_df,
                "test_df": sampled_test_df,
            }

        sampled_train_df = sample_cache[sample_idx]["train_df"]
        sampled_val_df = sample_cache[sample_idx]["val_df"]
        sampled_test_df = sample_cache[sample_idx]["test_df"]

        max_case_length = _get_max_case_length(
            sampled_train_df["prefix"].values
        )
        if max_trace_length > 0:
            max_case_length = min(max_case_length, max_trace_length)

        # Prepare training examples for next activity prediction task
        train_token_x, train_token_y = _prepare_data_next_activity(
            sampled_train_df,
            x_word_dict,
            y_word_dict,
            max_case_length,
            max_trace_length=max_trace_length,
        )
        val_token_x, val_token_y = _prepare_data_next_activity(
            sampled_val_df,
            x_word_dict,
            y_word_dict,
            max_case_length,
            max_trace_length=max_trace_length,
        )

        # Class weights to counter class imbalance
        classes = np.unique(train_token_y)
        class_weights = compute_class_weight(
            "balanced", classes=classes, y=train_token_y
        )
        class_weight_dict = dict(
            zip(classes.astype(int), class_weights)
        )
        train_sample_weights = np.array(
            [class_weight_dict[int(c)] for c in train_token_y],
            dtype=np.float32,
        )

        # Set all seeds deterministically per run for reproducibility
        run_seed = SEED + global_run_idx * 100
        random.seed(run_seed)
        np.random.seed(run_seed)
        tf.random.set_seed(run_seed)

        # Build and compile model under distribution scope for multi-GPU.
        with strategy.scope():
            transformer_model = transformer.get_next_activity_model(
                max_case_length=max_case_length,
                vocab_size=vocab_size,
                output_dim=num_output,
                embed_dim=transformer_variant["embed_dim"],
                num_heads=transformer_variant["num_heads"],
                ff_dim=transformer_variant["ff_dim"],
                dropout_rate=dropout_rate,
            )

            transformer_model.compile(
                optimizer=tf.keras.optimizers.Adam(
                    learning_rate, clipnorm=1.0
                ),
                loss=(
                    tf.keras.losses.SparseCategoricalCrossentropy(
                        from_logits=True
                    )
                ),
                metrics=[tf.keras.metrics.SparseCategoricalAccuracy()],
            )

        current_parameter_count = int(transformer_model.count_params())
        if model_parameter_count is None:
            model_parameter_count = current_parameter_count
            print(
                "Using transformer variant "
                f"'{transformer_variant['variant']}' with {model_parameter_count} "
                "trainable+non-trainable parameters"
            )

        has_validation = len(val_token_y) > 0
        monitor_metric = "val_loss" if has_validation else "loss"
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor_metric,
                patience=20,
                min_delta=0.005,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=monitor_metric,
                factor=0.5,
                patience=10,
                min_lr=1e-6,
            ),
        ]

        if len(train_token_y) == 0:
            raise ValueError(
                "Filtered training tokens are empty; cannot train with 0 samples."
            )

        train_dataset = tf.data.Dataset.from_tensor_slices(
            (train_token_x, train_token_y, train_sample_weights)
        ).shuffle(
            len(train_token_y), seed=run_seed, reshuffle_each_iteration=True
        ).batch(
            effective_batch_size, drop_remainder=False
        ).prefetch(
            tf.data.AUTOTUNE
        )

        fit_kwargs = {
            "x": train_dataset,
            "epochs": epochs,
            "verbose": 2,
            "callbacks": callbacks,
        }
        if has_validation:
            val_dataset = tf.data.Dataset.from_tensor_slices(
                (val_token_x, val_token_y)
            ).batch(
                effective_batch_size, drop_remainder=False
            ).prefetch(
                tf.data.AUTOTUNE
            )
            fit_kwargs["validation_data"] = val_dataset
        else:
            print("Validation tokens are empty; fitting without validation_data.")

        history = transformer_model.fit(**fit_kwargs)

        # Evaluate on test set
        test_token_x, test_token_y = _prepare_data_next_activity(
            sampled_test_df,
            x_word_dict,
            y_word_dict,
            max_case_length,
            max_trace_length=max_trace_length,
        )
        # Run inference in batches to avoid quadratic attention OOM on large test sets.
        test_dataset = tf.data.Dataset.from_tensor_slices(test_token_x).batch(
            effective_batch_size, drop_remainder=False
        )
        logits = transformer_model.predict(test_dataset, verbose=0)
        y_pred = np.argmax(logits, axis=1)
        accuracy = metrics.accuracy_score(test_token_y, y_pred)

        # Compute global metrics
        precision, recall, fscore, _ = (
            metrics.precision_recall_fscore_support(
                test_token_y, y_pred, average="weighted"
            )
        )
        print(f"Accuracy run {global_run_idx}: {accuracy:.4f}")
        print(f"Precision run {global_run_idx}: {precision:.4f}")
        print(f"Recall run {global_run_idx}: {recall:.4f}")
        print(f"F-score run {global_run_idx}: {fscore:.4f}")

        run_result = {
            "run": global_run_idx,
            "sample": sample_idx,
            "run_in_sample": run_in_sample,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "fscore": fscore,
        }

        history_train_loss = history.history.get("loss", [])
        history_val_loss = history.history.get("val_loss")
        if history_val_loss:
            best_epoch = int(np.argmin(history_val_loss))
            run_result["train_loss"] = history_train_loss[best_epoch]
            run_result["val_loss"] = history_val_loss[best_epoch]
        else:
            best_epoch = int(np.argmin(history_train_loss)) if history_train_loss else 0
            run_result["train_loss"] = (
                history_train_loss[best_epoch] if history_train_loss else np.nan
            )
            run_result["val_loss"] = np.nan
        run_result["model_parameters"] = current_parameter_count

        results_df = results_df[results_df["run"] != global_run_idx]
        results_df = pd.concat([results_df, pd.DataFrame([run_result])], ignore_index=True)

        run_history_rows = []
        if history_val_loss is None:
            history_val_loss = [np.nan] * len(history_train_loss)
        for epoch, (tl, vl) in enumerate(
            zip(history_train_loss, history_val_loss),
            start=1,
        ):
            run_history_rows.append({
                "run": global_run_idx,
                "sample": sample_idx,
                "run_in_sample": run_in_sample,
                "epoch": epoch,
                "train_loss": tl,
                "val_loss": vl,
            })

        history_df = history_df[history_df["run"] != global_run_idx]
        history_df = pd.concat([history_df, pd.DataFrame(run_history_rows)], ignore_index=True)

        # Persist after every successful run so interrupted jobs can resume.
        _save_artifacts(
            results_df=results_df,
            history_df=history_df,
            results_csv=results_csv,
            history_csv=history_csv,
            loss_plot=loss_plot,
            dataset_name=dataset_name,
            model_name=model_name,
            fraction=fraction,
            parameters=parameters,
        )

        if (
            sample_number > 1
            and "sample" in results_df.columns
            and "sample" in history_df.columns
        ):
            sample_results_csv = _with_sample_suffix(results_csv, sample_idx)
            sample_history_csv = _with_sample_suffix(history_csv, sample_idx)
            sample_results_df = (
                results_df[results_df["sample"] == sample_idx]
                .sort_values("run")
                .reset_index(drop=True)
            )
            sample_history_df = (
                history_df[history_df["sample"] == sample_idx]
                .sort_values(["run", "epoch"])
                .reset_index(drop=True)
            )
            sample_results_df.to_csv(sample_results_csv, index=False)
            sample_history_df.to_csv(sample_history_csv, index=False)

    print(f"\nResults saved to {result_dir}/")


def train_and_evaluate_pretraining(
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        x_word_dict: dict,
        y_word_dict: dict,
        vocab_size: int,
        num_output: int,
        dataset_name: str,
        fraction: float,
        model_name: str,
        parameters: dict,
):
    """
    Train and evaluate with a fixed two-stage schedule per run:
    1) first half of epochs on high-entropy sampled data,
    2) remaining epochs on random sampled data.
    """
    strategy, strategy_gpu_count = _build_distribution_strategy(max_gpus=3)
    if strategy_gpu_count < 3:
        print(f"Requested up to 3 GPUs, available: {strategy_gpu_count}")

    assigned_run_positions = int(parameters.get("run_number", 30))
    run_start = int(parameters.get("run_start", 0))
    runs_per_sample = int(
        parameters.get("run_number_per_sample", assigned_run_positions)
    )
    sample_number = int(parameters.get("sample_number", 1))
    total_run_positions = int(
        parameters.get(
            "total_run_positions",
            runs_per_sample * sample_number,
        )
    )
    batch_size = int(parameters.get("batch_size", 8))
    learning_rate = float(parameters.get("learning_rate", 0.001))
    epochs = int(parameters.get("epochs", 25))
    dropout_rate = float(parameters.get("dropout_rate", 0.1))
    output_suffix = str(parameters.get("output_suffix", ""))
    max_trace_length = int(parameters.get("max_trace_length", 0) or 0)
    fraction_seed_base = int(parameters.get("fraction_seed_base", SEED))

    # Fixed schedule requested by user: first half high entropy, then random/full.
    high_entropy_epochs = epochs // 2
    random_epochs = epochs - high_entropy_epochs
    if high_entropy_epochs == 0:
        high_entropy_epochs = 1
        random_epochs = max(0, epochs - high_entropy_epochs)

    fraction_seed = _compute_fraction_seed(
        dataset_name=dataset_name,
        fraction=fraction,
        seed_base=fraction_seed_base,
    )
    effective_batch_size = _get_effective_global_batch_size(
        batch_size=batch_size,
        gpu_count=strategy_gpu_count,
    )

    result_dir = f"./results/{dataset_name}"
    if "__tmpw" in output_suffix:
        result_dir = f"{result_dir}/.tmp_parallel"
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    frac_label = f"_frac{fraction:.5f}" if fraction < 1.0 else ""
    model_label = f"_{model_name}"
    results_csv = f"{result_dir}/results{model_label}{frac_label}{output_suffix}.csv"
    history_csv = f"{result_dir}/history{model_label}{frac_label}{output_suffix}.csv"
    loss_plot = f"{result_dir}/loss{model_label}{frac_label}{output_suffix}.png"
    split_csv_paths = {
            "train": (
                f"{result_dir}/split_train{model_label}{frac_label}"
                f"{output_suffix}.csv"
            ),
            "val": (
                f"{result_dir}/split_val{model_label}{frac_label}"
                f"{output_suffix}.csv"
            ),
            "test": (
                f"{result_dir}/split_test{model_label}{frac_label}"
                f"{output_suffix}.csv"
            ),
        }

    results_df, history_df = _load_existing_artifacts(results_csv, history_csv)
    completed_runs = _get_completed_runs(results_df, history_df)
    transformer_variant = _get_transformer_variant_config(model_name)
    model_parameter_count = None

    run_ids = list(
        range(run_start + 1, run_start + assigned_run_positions + 1)
    )
    existing_in_target = sorted([r for r in completed_runs if r in run_ids])
    if existing_in_target:
        print(
            f"Found {len(existing_in_target)} completed runs in artifacts: "
            f"{existing_in_target}"
        )

    remaining_runs = [r for r in run_ids if r not in completed_runs]
    if not remaining_runs:
        print("All requested runs are already completed. Nothing to do.")
        return

    print(
        f"Starting/resuming {len(remaining_runs)} pretraining runs: "
        f"{remaining_runs}"
    )
    print(
        "Run layout: "
        f"samples={sample_number}, "
        f"runs_per_sample={runs_per_sample}, "
        f"total_positions={total_run_positions}"
    )
    print(f"Using fixed fraction seed: {fraction_seed}")
    print(
        "Using staged schedule: "
        f"high-entropy epochs={high_entropy_epochs}, "
        f"random epochs={random_epochs}"
    )
    if max_trace_length > 0:
        print(f"Using max_trace_length={max_trace_length} (left truncation)")

    sample_cache = {}

    def _tokenize_splits(split_frames, max_case_length_local):
        train_x, train_y = _prepare_data_next_activity(
            split_frames["train"],
            x_word_dict,
            y_word_dict,
            max_case_length_local,
            max_trace_length=max_trace_length,
        )
        val_x, val_y = _prepare_data_next_activity(
            split_frames["val"],
            x_word_dict,
            y_word_dict,
            max_case_length_local,
            max_trace_length=max_trace_length,
        )
        test_x, test_y = _prepare_data_next_activity(
            split_frames["test"],
            x_word_dict,
            y_word_dict,
            max_case_length_local,
            max_trace_length=max_trace_length,
        )
        return train_x, train_y, val_x, val_y, test_x, test_y

    def _phase_fit(
        model,
        train_token_x,
        train_token_y,
        val_token_x,
        val_token_y,
        run_seed,
        phase_epochs,
    ):
        if phase_epochs <= 0:
            return {"loss": [], "val_loss": []}

        classes = np.unique(train_token_y)
        class_weights = compute_class_weight(
            "balanced", classes=classes, y=train_token_y
        )
        class_weight_dict = dict(zip(classes.astype(int), class_weights))
        train_sample_weights = np.array(
            [class_weight_dict[int(c)] for c in train_token_y],
            dtype=np.float32,
        )

        train_dataset = tf.data.Dataset.from_tensor_slices(
            (train_token_x, train_token_y, train_sample_weights)
        ).shuffle(
            len(train_token_y), seed=run_seed, reshuffle_each_iteration=True
        ).batch(
            effective_batch_size, drop_remainder=False
        ).prefetch(
            tf.data.AUTOTUNE
        )

        has_validation = len(val_token_y) > 0
        monitor_metric = "val_loss" if has_validation else "loss"
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor_metric,
                patience=max(3, min(20, phase_epochs // 2)),
                min_delta=0.005,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=monitor_metric,
                factor=0.5,
                patience=max(2, min(10, phase_epochs // 3 if phase_epochs > 2 else 2)),
                min_lr=1e-6,
            ),
        ]

        fit_kwargs = {
            "x": train_dataset,
            "epochs": phase_epochs,
            "verbose": 2,
            "callbacks": callbacks,
        }
        if has_validation:
            val_dataset = tf.data.Dataset.from_tensor_slices(
                (val_token_x, val_token_y)
            ).batch(
                effective_batch_size, drop_remainder=False
            ).prefetch(
                tf.data.AUTOTUNE
            )
            fit_kwargs["validation_data"] = val_dataset

        history = model.fit(**fit_kwargs)
        return {
            "loss": history.history.get("loss", []),
            "val_loss": history.history.get("val_loss", []),
        }

    for i, global_run_idx in enumerate(remaining_runs, start=1):
        sample_idx, run_in_sample = _resolve_sample_and_run(
            global_run_idx,
            runs_per_sample=runs_per_sample,
        )
        print(
            f"\nPretrain run {global_run_idx} ({i}/{len(remaining_runs)} remaining) | "
            f"sample {sample_idx}/{sample_number}, "
            f"run {run_in_sample}/{runs_per_sample}"
        )

        if sample_idx not in sample_cache:
            sample_fraction_seed = _sample_seed_from_fraction_seed(
                fraction_seed=fraction_seed,
                sample_idx=sample_idx,
            )
            filtered_high, selected_high = _apply_case_selection_to_splits(
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                fraction=fraction,
                max_trace_length=max_trace_length,
                entropy_sampling="high",
                fraction_seed=sample_fraction_seed,
            )

            filtered_random, selected_random = _apply_case_selection_to_splits(
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                fraction=fraction,
                max_trace_length=max_trace_length,
                entropy_sampling="full",
                fraction_seed=sample_fraction_seed + 50_000,
            )

            print(
                "Stage 1 (high entropy) case filtering: "
                f"train={len(selected_high['train'])}, "
                f"val={len(selected_high['val'])}, "
                f"test={len(selected_high['test'])}"
            )
            print(
                "Stage 2 (random) case filtering: "
                f"train={len(selected_random['train'])}, "
                f"val={len(selected_random['val'])}, "
                f"test={len(selected_random['test'])}"
            )

            _print_split_entropy_stats(
                "train high",
                filtered_high["train"],
                max_trace_length,
            )
            _print_split_entropy_stats(
                "train random",
                filtered_random["train"],
                max_trace_length,
            )

            # Persist random split as canonical split artifact for pretraining runs.
            _save_split_csvs(filtered_random, split_csv_paths)
            if sample_number > 1:
                sample_split_csv_paths = {
                    split_name: _with_sample_suffix(path, sample_idx)
                    for split_name, path in split_csv_paths.items()
                }
                _save_split_csvs(filtered_random, sample_split_csv_paths)

            if filtered_high["train"].empty:
                raise ValueError(
                    "High-entropy training split is empty. Increase fraction."
                )
            if filtered_random["train"].empty:
                raise ValueError(
                    "Random training split is empty. Increase fraction."
                )

            sample_cache[sample_idx] = {
                "filtered_high": filtered_high,
                "filtered_random": filtered_random,
            }

        filtered_high = sample_cache[sample_idx]["filtered_high"]
        filtered_random = sample_cache[sample_idx]["filtered_random"]

        max_case_length = max(
            _get_max_case_length(filtered_high["train"]["prefix"].values),
            _get_max_case_length(filtered_random["train"]["prefix"].values),
        )
        if max_trace_length > 0:
            max_case_length = min(max_case_length, max_trace_length)

        (high_train_x, high_train_y,
         high_val_x, high_val_y,
         _high_test_x, _high_test_y) = _tokenize_splits(filtered_high, max_case_length)

        (rand_train_x, rand_train_y,
         rand_val_x, rand_val_y,
         rand_test_x, rand_test_y) = _tokenize_splits(filtered_random, max_case_length)

        if len(high_train_y) == 0 or len(rand_train_y) == 0:
            raise ValueError("One of the staged training token sets is empty.")

        run_seed = SEED + global_run_idx * 100
        random.seed(run_seed)
        np.random.seed(run_seed)
        tf.random.set_seed(run_seed)

        with strategy.scope():
            transformer_model = transformer.get_next_activity_model(
                max_case_length=max_case_length,
                vocab_size=vocab_size,
                output_dim=num_output,
                embed_dim=transformer_variant["embed_dim"],
                num_heads=transformer_variant["num_heads"],
                ff_dim=transformer_variant["ff_dim"],
                dropout_rate=dropout_rate,
            )

            transformer_model.compile(
                optimizer=tf.keras.optimizers.Adam(
                    learning_rate, clipnorm=1.0
                ),
                loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                metrics=[tf.keras.metrics.SparseCategoricalAccuracy()],
            )

        current_parameter_count = int(transformer_model.count_params())
        if model_parameter_count is None:
            model_parameter_count = current_parameter_count
            print(
                "Using transformer variant "
                f"'{transformer_variant['variant']}' with {model_parameter_count} "
                "trainable+non-trainable parameters"
            )

        high_history = _phase_fit(
            model=transformer_model,
            train_token_x=high_train_x,
            train_token_y=high_train_y,
            val_token_x=high_val_x,
            val_token_y=high_val_y,
            run_seed=run_seed,
            phase_epochs=high_entropy_epochs,
        )

        random_history = _phase_fit(
            model=transformer_model,
            train_token_x=rand_train_x,
            train_token_y=rand_train_y,
            val_token_x=rand_val_x,
            val_token_y=rand_val_y,
            run_seed=run_seed + 1,
            phase_epochs=random_epochs,
        )

        train_history_combined = list(high_history["loss"]) + list(random_history["loss"])
        val_history_high = high_history.get("val_loss") or [np.nan] * len(high_history["loss"])
        val_history_random = random_history.get("val_loss") or [np.nan] * len(random_history["loss"])
        val_history_combined = list(val_history_high) + list(val_history_random)

        test_dataset = tf.data.Dataset.from_tensor_slices(rand_test_x).batch(
            effective_batch_size,
            drop_remainder=False,
        )
        logits = transformer_model.predict(test_dataset, verbose=0)
        y_pred = np.argmax(logits, axis=1)
        accuracy = metrics.accuracy_score(rand_test_y, y_pred)
        precision, recall, fscore, _ = metrics.precision_recall_fscore_support(
            rand_test_y, y_pred, average="weighted"
        )

        print(f"Accuracy run {global_run_idx}: {accuracy:.4f}")
        print(f"Precision run {global_run_idx}: {precision:.4f}")
        print(f"Recall run {global_run_idx}: {recall:.4f}")
        print(f"F-score run {global_run_idx}: {fscore:.4f}")

        run_result = {
            "run": global_run_idx,
            "sample": sample_idx,
            "run_in_sample": run_in_sample,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "fscore": fscore,
            "model_parameters": current_parameter_count,
        }

        if val_history_combined and not all(pd.isna(v) for v in val_history_combined):
            best_epoch = int(np.nanargmin(np.array(val_history_combined, dtype=float)))
            run_result["train_loss"] = train_history_combined[best_epoch]
            run_result["val_loss"] = val_history_combined[best_epoch]
        else:
            best_epoch = int(np.argmin(np.array(train_history_combined, dtype=float)))
            run_result["train_loss"] = train_history_combined[best_epoch]
            run_result["val_loss"] = np.nan

        results_df = results_df[results_df["run"] != global_run_idx]
        results_df = pd.concat([results_df, pd.DataFrame([run_result])], ignore_index=True)

        run_history_rows = []
        for epoch, (tl, vl) in enumerate(
            zip(train_history_combined, val_history_combined),
            start=1,
        ):
            run_history_rows.append({
                "run": global_run_idx,
                "sample": sample_idx,
                "run_in_sample": run_in_sample,
                "epoch": epoch,
                "train_loss": tl,
                "val_loss": vl,
            })

        history_df = history_df[history_df["run"] != global_run_idx]
        history_df = pd.concat([history_df, pd.DataFrame(run_history_rows)], ignore_index=True)

        _save_artifacts(
            results_df=results_df,
            history_df=history_df,
            results_csv=results_csv,
            history_csv=history_csv,
            loss_plot=loss_plot,
            dataset_name=dataset_name,
            model_name=model_name,
            fraction=fraction,
            parameters=parameters,
        )

        if (
            sample_number > 1
            and "sample" in results_df.columns
            and "sample" in history_df.columns
        ):
            sample_results_csv = _with_sample_suffix(results_csv, sample_idx)
            sample_history_csv = _with_sample_suffix(history_csv, sample_idx)
            sample_results_df = (
                results_df[results_df["sample"] == sample_idx]
                .sort_values("run")
                .reset_index(drop=True)
            )
            sample_history_df = (
                history_df[history_df["sample"] == sample_idx]
                .sort_values(["run", "epoch"])
                .reset_index(drop=True)
            )
            sample_results_df.to_csv(sample_results_csv, index=False)
            sample_history_df.to_csv(sample_history_csv, index=False)

    print(f"\nPretraining results saved to {result_dir}/")


def _get_max_case_length(prefix_series):
    """Get maximum case length from prefix series."""
    max_length = 0
    for prefix in prefix_series:
        length = len(prefix.split())
        max_length = max(max_length, length)
    return max_length


def _prepare_data_next_activity(
    df,
    x_word_dict,
    y_word_dict,
    max_case_length,
    shuffle=False,
    max_trace_length=0,
):
    """Prepare data for next activity prediction."""
    x = df["prefix"].values
    y = df["next_act"].values

    if shuffle:
        x, y = utils.shuffle(x, y)

    token_x = list()
    for _x in x:
        truncated_prefix = _truncate_prefix(_x, max_trace_length=max_trace_length)
        token_x.append([x_word_dict[s] for s in truncated_prefix.split()])

    token_y = list()
    for _y in y:
        token_y.append(y_word_dict[_y])

    token_x = tf.keras.preprocessing.sequence.pad_sequences(
        token_x, maxlen=max_case_length
    )

    token_x = np.array(token_x, dtype=np.int32)
    token_y = np.array(token_y, dtype=np.int32)

    return token_x, token_y
