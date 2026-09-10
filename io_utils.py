def entropy_suffix(entropy_type: str) -> str:
    return f"_{entropy_type}" if entropy_type else ""


def should_skip_fraction(dataset: str, fraction: str, model_type: str, max_trace_len: str) -> bool:
    return (
        dataset == 'bpi12'
        and fraction == '0.500'
        and not (model_type == 'transformer' and max_trace_len == '0')
    )


# ---------------------------------------------------------------------
# Training-history CSVs (train_loss / val_loss per epoch)
# ---------------------------------------------------------------------

def history_filename(model_type: str, fraction: str, mtl: str, entropy_type: str) -> str:
    return f"{model_type}_frac{fraction}_mtl{mtl}{entropy_suffix(entropy_type)}.csv"


def history_filepath(dataset: str, model_type: str, fraction: str, mtl: str, entropy_type: str) -> str:
    filename = history_filename(model_type, fraction, mtl, entropy_type)
    return f"{dataset}_train_history/history_{filename}"


def complete_dataset_history_filepath(dataset: str, model_type: str, mtl: str, entropy_type: str) -> str:
    filename = f"{model_type}_mtl{mtl}{entropy_suffix(entropy_type)}.csv"
    return f"Training_On_Complete_Datasets/{dataset}/history_{filename}"


# ---------------------------------------------------------------------
# Dataset-complexity sample/result CSVs
# ---------------------------------------------------------------------

def samples_filepath(dataset: str, split_type: str, model_type: str, fraction: str, mtl: str, entropy_type: str) -> str:
    return (f"{dataset}_samples/split_{split_type}_{model_type}_"
            f"frac{fraction}_mtl{mtl}{entropy_suffix(entropy_type)}.csv")


def results_filepath(dataset: str, model_type: str, fraction: str, mtl: str, entropy_type: str) -> str:
    return (f"{dataset}_results/results_{model_type}_"
            f"frac{fraction}_mtl{mtl}{entropy_suffix(entropy_type)}.csv")


# ---------------------------------------------------------------------
# Analysis-result CSVs
# (written by dataset_complexity_analysis.py, read by evaluation_dataset_complexity.py)
# ---------------------------------------------------------------------

def analysis_result_filename(dataset: str, model_type: str, split_type: str, entropy_type: str, mtl: str) -> str:
    entropy_label = entropy_type if entropy_type else "random"
    return f"analysis_{dataset}_{model_type}_{split_type}_{entropy_label}_mtl_{mtl}.csv"


def analysis_result_filepath(
    dataset_name_map: dict,
    model_name_map: dict,
    dataset: str,
    model_type: str,
    split_type: str,
    entropy_type: str,
    mtl: str,
) -> str:
    folder = (f"Analysis_Results_{dataset_name_map[dataset]}_{split_type.capitalize()}_Splits/"
              f"{model_name_map[model_type]}")
    filename = analysis_result_filename(dataset, model_type, split_type, entropy_type, mtl)
    return f"{folder}/{filename}"
