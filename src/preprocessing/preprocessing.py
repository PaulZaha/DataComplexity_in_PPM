import time
from pathlib import Path

from src.preprocessing.utils.processor import LogsDataProcessor
from src.preprocessing.utils.constants import Task


def raw_dataset_path(dataset: str) -> Path:
    """Return the raw dataset file, preferring XES over legacy CSV input."""
    data_dir = Path("./data")
    for extension in (".xes", ".csv"):
        filepath = data_dir / f"{dataset}{extension}"
        if filepath.is_file():
            return filepath

    raise FileNotFoundError(
        f"Dataset '{dataset}' was not found. Expected "
        f"'./data/{dataset}.xes' (or legacy './data/{dataset}.csv')."
    )


def preprocess(dataset: str, task: Task, random_seed: int = 42):
    """
    Preprocess raw logs and create train/val/test split.

    Args:
        dataset: Name of the dataset (e.g., 'sepsis', 'bpi12', 'bpi17')
        task: Task type (e.g., Task.NEXT_ACTIVITY)
    """
    start = time.time()

    data_processor = LogsDataProcessor(
        name=dataset,
        filepath=raw_dataset_path(dataset),
        columns=["case:concept:name", "concept:name", "time:timestamp"],
        dir_path=f"./data/processed/{dataset}",
        pool=12
    )

    # Ensure prefix generation follows chronological event order.
    data_processor.process_logs(
        task=task,
        sort_temporally=True,
        random_seed=random_seed,
    )

    end = time.time()
    print(f"Total processing time for {dataset}: {end - start:.2f}s")

