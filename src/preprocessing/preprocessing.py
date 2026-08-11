import time

from src.preprocessing.utils.processor import LogsDataProcessor
from src.preprocessing.utils.constants import Task


def preprocess(dataset: str, task: Task):
    """
    Preprocess raw logs and create train/val/test split.

    Args:
        dataset: Name of the dataset (e.g., 'sepsis', 'bpi12', 'bpi17')
        task: Task type (e.g., Task.NEXT_ACTIVITY)
    """
    start = time.time()

    data_processor = LogsDataProcessor(
        name=dataset,
        filepath=f"./data/{dataset}.csv",
        columns=["case:concept:name", "concept:name", "time:timestamp"],
        dir_path=f"./data/processed/{dataset}",
        pool=12
    )

    # Ensure prefix generation follows chronological event order.
    data_processor.process_logs(task=task, sort_temporally=True)

    end = time.time()
    print(f"Total processing time for {dataset}: {end - start:.2f}s")

