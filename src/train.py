import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import random
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn import metrics

from src.models.processtransformer.models import recurrent, transformer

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


def _get_recurrent_variant_config(model_name: str):
    normalized = _normalize_model_name(model_name)
    recurrent_types = ("lstm", "rnn")
    supported_units = (16, 32, 64, 128)
    for model_type in recurrent_types:
        if normalized == model_type:
            units = 64
        elif normalized.startswith(model_type):
            try:
                units = int(normalized[len(model_type):])
            except ValueError:
                continue
            if units not in supported_units:
                raise ValueError(f"Unknown recurrent model size: {model_name}")
        else:
            continue

        return {
            "model_type": model_type,
            "units": units,
            "embed_dim": 36 * units // 64,
            "dense_units": units,
        }
    return None


def _build_distribution_strategy(max_gpus: int):
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus or max_gpus <= 0:
        print("No GPU assigned. Using default CPU strategy.")
        return tf.distribute.get_strategy(), 0

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    gpu_count = min(len(gpus), max_gpus)
    devices = [f"/GPU:{index}" for index in range(gpu_count)]
    if gpu_count > 1:
        print(f"Using MirroredStrategy on {gpu_count} GPUs: {devices}")
        return tf.distribute.MirroredStrategy(devices=devices), gpu_count

    print("Using a single GPU.")
    return tf.distribute.get_strategy(), gpu_count


def _get_effective_global_batch_size(batch_size: int, gpu_count: int):
    if gpu_count <= 1 or batch_size % gpu_count == 0:
        return batch_size

    effective = max(gpu_count, (batch_size // gpu_count) * gpu_count)
    print(
        f"Adjusted batch_size from {batch_size} to {effective} for "
        f"{gpu_count} GPUs (must be divisible by number of replicas)."
    )
    return effective


def _case_traces_from_split(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=str)

    final_rows = df.loc[
        df.groupby("case_id", sort=False)["k"].idxmax()
    ].set_index("case_id")
    traces = final_rows.apply(
        lambda row: " ".join(
            value
            for value in (
                str(row["prefix"]) if pd.notna(row["prefix"]) else "",
                str(row["next_act"]) if pd.notna(row["next_act"]) else "",
            )
            if value
        ),
        axis=1,
    )
    return traces.loc[traces.str.len() > 0]


def _compute_trace_entropy(trace: str) -> float:
    tokens = str(trace).split()
    if not tokens:
        return 0.0
    counts = pd.Series(tokens).value_counts().to_numpy(dtype=float)
    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _training_complexity_metrics(
    train_df: pd.DataFrame,
    nr_train_cases: int | None = None,
) -> dict:
    case_traces = _case_traces_from_split(train_df)
    if case_traces.empty:
        raise ValueError("Training split has no non-empty case traces.")
    observed_cases = len(case_traces)
    if nr_train_cases is not None and nr_train_cases < observed_cases:
        raise ValueError(
            "nr_train_cases cannot be lower than the number of cases with "
            "prefix-target pairs."
        )

    variant_counts = case_traces.value_counts()
    variant_probabilities = variant_counts / variant_counts.sum()
    trace_lengths = case_traces.map(lambda trace: len(trace.split()))
    nr_variants = int(case_traces.nunique())
    current_activities = train_df["prefix"].astype(str).str.split().str[-1]
    transitions = pd.DataFrame({
        "current_activity": current_activities.to_numpy(),
        "next_activity": train_df["next_act"].astype(str).to_numpy(),
    }).groupby(
        ["current_activity", "next_activity"],
        sort=False,
    ).size()
    transition_totals = transitions.groupby(level=0).transform("sum")
    transition_probabilities = transitions / transition_totals
    conditional_entropies = -(
        transition_probabilities * np.log2(transition_probabilities)
    ).groupby(level=0).sum()
    activity_weights = transition_totals.groupby(level=0).first()
    conditional_next_activity_entropy = float(np.average(
        conditional_entropies.to_numpy(dtype=float),
        weights=activity_weights.to_numpy(dtype=float),
    ))

    return {
        "nr_cases": int(nr_train_cases or observed_cases),
        "nr_prefix_target_pairs": int(len(train_df)),
        "nr_distinct_activities": len({
            activity
            for trace in case_traces
            for activity in trace.split()
        }),
        "nr_variants": nr_variants,
        "relative_nr_variants": float(nr_variants / len(case_traces)),
        "mean_trace_length": float(trace_lengths.mean()),
        "trace_entropy": float(case_traces.map(_compute_trace_entropy).mean()),
        "conditional_next_activity_entropy": conditional_next_activity_entropy,
        "variant_entropy": float(
            -(variant_probabilities * np.log2(variant_probabilities)).sum()
        ),
    }


def _best_validation_epoch_metrics(
    train_losses: list[float],
    validation_losses: list[float],
) -> tuple[int, float, float, float]:
    comparable_epochs = min(len(train_losses), len(validation_losses))
    validation_values = np.asarray(validation_losses[:comparable_epochs], dtype=float)
    finite_epochs = np.flatnonzero(np.isfinite(validation_values))
    if not finite_epochs.size:
        raise ValueError(
            "No finite validation loss; cannot calculate train-validation gap."
        )

    best_epoch = int(finite_epochs[np.argmin(validation_values[finite_epochs])])
    train_loss = float(train_losses[best_epoch])
    val_loss = float(validation_values[best_epoch])
    if not np.isfinite(train_loss):
        raise ValueError("Training loss is non-finite at the best validation epoch.")
    return best_epoch + 1, train_loss, val_loss, val_loss - train_loss


def _save_artifacts(
    result: dict,
    history: pd.DataFrame,
    artifact_dir: str,
    dataset_name: str,
    model_name: str,
    learning_rate: float,
    batch_size: int,
    epochs: int,
):
    os.makedirs(artifact_dir, exist_ok=True)
    pd.DataFrame([result]).to_csv(
        os.path.join(artifact_dir, "results.csv"),
        index=False,
    )
    history.to_csv(os.path.join(artifact_dir, "history.csv"), index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(history["epoch"], history["train_loss"], label="train")
    ax.plot(history["epoch"], history["val_loss"], label="validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"Training Loss - {dataset_name} ({model_name})")
    ax.legend()
    ax.text(
        0.99,
        0.02,
        f"batch={batch_size} | lr={learning_rate:g} | epochs={epochs}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(artifact_dir, "loss.png"), dpi=150)
    plt.close(fig)


def train_and_evaluate(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    x_word_dict: dict,
    y_word_dict: dict,
    vocab_size: int,
    num_output: int,
    dataset_name: str,
    model_name: str,
    learning_rate: float,
    batch_size: int,
    artifact_dir: str,
    parameters: dict,
):
    cpu_threads = max(1, int(parameters.get("cpu_threads", os.cpu_count() or 1)))
    inter_op_threads = max(1, int(parameters.get("inter_op_threads", 1)))
    tf.config.threading.set_intra_op_parallelism_threads(cpu_threads)
    tf.config.threading.set_inter_op_parallelism_threads(inter_op_threads)

    max_gpus = max(0, int(parameters.get("parallel_gpus", 0)))
    strategy, strategy_gpu_count = _build_distribution_strategy(max_gpus)
    effective_batch_size = _get_effective_global_batch_size(
        batch_size,
        strategy_gpu_count,
    )
    epochs = int(parameters.get("epochs", 100))
    complexity_metrics = _training_complexity_metrics(
        train_df,
        nr_train_cases=parameters.get("nr_train_cases"),
    )
    print(
        f"Training {dataset_name}/{model_name} with "
        f"{complexity_metrics['nr_cases']} train cases"
    )

    recurrent_variant = _get_recurrent_variant_config(model_name)
    padding = "post" if recurrent_variant is not None else "pre"
    max_case_length = _get_max_case_length(train_df["prefix"].values)
    train_token_x, train_token_y = _prepare_data_next_activity(
        train_df,
        x_word_dict,
        y_word_dict,
        max_case_length,
        padding=padding,
    )
    val_token_x, val_token_y = _prepare_data_next_activity(
        val_df,
        x_word_dict,
        y_word_dict,
        max_case_length,
        padding=padding,
    )
    if not len(val_token_y):
        raise ValueError(
            "Validation tokens are required to select and evaluate the best checkpoint."
        )

    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    with strategy.scope():
        if recurrent_variant is not None:
            model = recurrent.get_next_activity_model(
                max_case_length=max_case_length,
                vocab_size=vocab_size,
                output_dim=num_output,
                model_name=recurrent_variant["model_type"],
                units=recurrent_variant["units"],
                embed_dim=recurrent_variant["embed_dim"],
                dense_units=recurrent_variant["dense_units"],
            )
        else:
            variant = _get_transformer_variant_config(model_name)
            model = transformer.get_next_activity_model(
                max_case_length=max_case_length,
                vocab_size=vocab_size,
                output_dim=num_output,
                embed_dim=variant["embed_dim"],
                num_heads=variant["num_heads"],
                ff_dim=variant["ff_dim"],
            )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate, clipnorm=1.0),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy()],
        )

    model_parameter_count = int(model.count_params())
    print(
        f"Using model '{model_name}' with "
        f"{model_parameter_count} parameters"
    )
    monitor_metric = "val_loss"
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

    train_dataset = tf.data.Dataset.from_tensor_slices(
        (train_token_x, train_token_y)
    ).shuffle(
        len(train_token_y),
        seed=SEED,
        reshuffle_each_iteration=True,
    ).batch(
        effective_batch_size,
        drop_remainder=False,
    ).prefetch(
        tf.data.AUTOTUNE
    )
    train_evaluation_dataset = tf.data.Dataset.from_tensor_slices(
        (train_token_x, train_token_y)
    ).batch(
        effective_batch_size,
        drop_remainder=False,
    ).prefetch(
        tf.data.AUTOTUNE
    )
    fit_kwargs = {
        "x": train_dataset,
        "epochs": epochs,
        "verbose": 2,
        "callbacks": callbacks,
    }
    val_dataset = tf.data.Dataset.from_tensor_slices(
        (val_token_x, val_token_y)
    ).batch(
        effective_batch_size,
        drop_remainder=False,
    ).prefetch(
        tf.data.AUTOTUNE
    )
    fit_kwargs["validation_data"] = val_dataset

    history = model.fit(**fit_kwargs)
    test_token_x, test_token_y = _prepare_data_next_activity(
        test_df,
        x_word_dict,
        y_word_dict,
        max_case_length,
        padding=padding,
    )
    test_dataset = tf.data.Dataset.from_tensor_slices(test_token_x).batch(
        effective_batch_size,
        drop_remainder=False,
    )
    logits = model.predict(test_dataset, verbose=0)
    predictions = np.argmax(logits, axis=1)
    accuracy = metrics.accuracy_score(test_token_y, predictions)
    precision, recall, fscore, _ = metrics.precision_recall_fscore_support(
        test_token_y,
        predictions,
        average="weighted",
    )

    train_losses = history.history.get("loss", [])
    val_losses = history.history.get("val_loss", [])
    best_epoch, _, _, _ = (
        _best_validation_epoch_metrics(train_losses, val_losses)
    )
    checkpoint_train_evaluation = model.evaluate(
        train_evaluation_dataset,
        verbose=0,
        return_dict=True,
    )
    checkpoint_val_evaluation = model.evaluate(
        val_dataset,
        verbose=0,
        return_dict=True,
    )
    best_train_loss = float(checkpoint_train_evaluation["loss"])
    best_val_loss = float(checkpoint_val_evaluation["loss"])
    train_validation_gap = best_val_loss - best_train_loss
    result = {
        "dataset": dataset_name,
        "model": model_name,
        "learning_rate": float(learning_rate),
        "batch_size": int(batch_size),
        "epochs": epochs,
        "gpu_setup": str(parameters.get("gpu_setup", "automatic")),
        "training_version": str(parameters.get("training_version", "unversioned")),
        **complexity_metrics,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "fscore": float(fscore),
        "train_loss": best_train_loss,
        "val_loss": best_val_loss,
        "train_validation_gap": train_validation_gap,
        "best_epoch": best_epoch,
        "model_parameters": model_parameter_count,
    }
    history_frame = pd.DataFrame({
        "epoch": range(1, len(train_losses) + 1),
        "train_loss": train_losses,
        "val_loss": val_losses,
    })
    _save_artifacts(
        result=result,
        history=history_frame,
        artifact_dir=artifact_dir,
        dataset_name=dataset_name,
        model_name=model_name,
        learning_rate=learning_rate,
        batch_size=batch_size,
        epochs=epochs,
    )
    print(f"Results saved to {os.path.join(artifact_dir, 'results.csv')}")


def _get_max_case_length(prefix_series):
    """Get the padding length needed for the untruncated training traces."""
    return max((len(str(prefix).split()) for prefix in prefix_series), default=0)


def _prepare_data_next_activity(
    df,
    x_word_dict,
    y_word_dict,
    max_case_length,
    padding="pre",
):
    """Prepare full, untruncated prefixes for next-activity prediction."""
    unknown_x_id = x_word_dict.get("[UNK]")
    unknown_y_id = y_word_dict.get("[UNK]")
    token_x = []
    for prefix in df["prefix"].values:
        encoded_prefix = []
        for token in str(prefix).split():
            token_id = x_word_dict.get(token, unknown_x_id)
            if token_id is None:
                raise KeyError(f"Unknown input activity without [UNK] token: {token}")
            encoded_prefix.append(token_id)
        token_x.append(encoded_prefix)

    token_y = []
    for label in df["next_act"].values:
        label_id = y_word_dict.get(label, unknown_y_id)
        if label_id is None:
            raise KeyError(f"Unknown target activity without [UNK] class: {label}")
        token_y.append(label_id)
    token_y = np.asarray(token_y, dtype=np.int32)
    token_x = tf.keras.preprocessing.sequence.pad_sequences(
        token_x,
        maxlen=max_case_length,
        padding=padding,
    )
    return np.asarray(token_x, dtype=np.int32), token_y
