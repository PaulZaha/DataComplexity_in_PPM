import os
import json
from pathlib import Path
import pandas as pd
import numpy as np
from multiprocessing import  Pool
from src.preprocessing.utils.constants import Task

PREPROCESSING_VERSION = "case_split_train_vocab_v2"


class LogsDataProcessor:
    def __init__(self, 
                 name, 
                 filepath, 
                 columns, 
                 dir_path, 
                 pool = 1
                 ):
        """Provides support for processing raw logs.
        Args:
            name: str: Dataset name
            filepath: str: Path to raw logs dataset
            columns: list: name of column names
            dir_path:  str: Path to directory for saving the processed dataset
            pool: Number of CPUs (processes) to be used for data processing
        """
        self._name = name
        self._filepath = filepath
        self._org_columns = columns
        self._dir_path = dir_path
        if not os.path.exists(f"{dir_path}"):
            os.makedirs(f"{dir_path}")
        self._pool = pool

    def _load_df(self, sort_temporally = False):
        """Load and normalize event log DataFrame.
        
        Performs the following normalizations:
        - Standardizes column names to expected format
        - Converts activity names to lowercase
        - Replaces spaces with hyphens in activity names
        - Standardizes timestamp format to 'YYYY-MM-DD HH:MM:SS'
        - Optionally sorts events by timestamp
        
        Args:
            sort_temporally: Whether to sort events chronologically
            
        Returns:
            pd.DataFrame: Normalized event log with standardized columns
        """
        if Path(self._filepath).suffix.lower() == ".xes":
            import pm4py

            event_log = pm4py.read_xes(str(self._filepath))
            df = pm4py.convert_to_dataframe(event_log)
        else:
            df = pd.read_csv(self._filepath)
        df = df[self._org_columns]
        df.columns = ["case:concept:name", 
            "concept:name", "time:timestamp"]
        df["concept:name"] = df["concept:name"].str.lower()
        df["concept:name"] = df["concept:name"].str.replace(" ", "-")
        df["time:timestamp"] = pd.to_datetime(
                                                df["time:timestamp"]
                                                .astype("string")
                                                .str.replace("/", "-", regex=False),
                                                format="ISO8601",
                                                utc=True
                                            ).dt.strftime("%Y-%m-%d %H:%M:%S")
        if sort_temporally:
            df.sort_values(by = ["time:timestamp"], inplace = True)
        return df

    def _extract_logs_metadata(self, df, random_seed, train_case_count):
        """Extract and save activity vocabulary mappings.
        
        Creates two dictionaries:
        - x_word_dict: Maps activities to IDs, includes [PAD] and [UNK] tokens
        - y_word_dict: Maps activities to IDs for prediction targets (no special tokens)
        
        Saves mappings to metadata.json in the output directory.
        
        Args:
            df: Event log DataFrame with standardized columns
        """
        keys = ["[PAD]", "[UNK]"]
        activities = list(df["concept:name"].unique())
        keys.extend(activities)
        val = range(len(keys))

        coded_activity = dict({"x_word_dict":dict(zip(keys, val))})
        target_keys = ["[UNK]", *activities]
        code_activity_normal = dict({
            "y_word_dict": dict(zip(target_keys, range(len(target_keys))))
        })
        coded_activity.update(code_activity_normal)
        coded_activity["source_file"] = os.path.basename(self._filepath)
        coded_activity["source_mtime_ns"] = os.stat(self._filepath).st_mtime_ns
        coded_activity["preprocessing_version"] = PREPROCESSING_VERSION
        coded_activity["split_random_seed"] = int(random_seed)
        coded_activity["train_nr_cases"] = int(train_case_count)
        coded_activity["train_nr_events"] = int(len(df))
        coded_json = json.dumps(coded_activity)
        with open(f"{self._dir_path}/metadata.json", "w") as metadata_file:
            metadata_file.write(coded_json)

    def _next_activity_helper_func(self, df):
        case_id, case_name = "case:concept:name", "concept:name"
        processed_df = pd.DataFrame(columns = ["case_id", 
        "prefix", "k", "next_act"])
        idx = 0
        unique_cases = df[case_id].unique()
        for _, case in enumerate(unique_cases):
            act = df[df[case_id] == case][case_name].to_list()
            for i in range(len(act) - 1):
                prefix = np.where(i == 0, act[0], " ".join(act[:i+1]))        
                next_act = act[i+1]
                processed_df.at[idx, "case_id"]  =  case
                processed_df.at[idx, "prefix"]  =  prefix
                processed_df.at[idx, "k"] =  i
                processed_df.at[idx, "next_act"] = next_act
                idx = idx + 1
        return processed_df

    def _next_activity_cases_chunk(self, payload):
        df, case_ids = payload
        chunk_df = df[df["case:concept:name"].isin(case_ids)]
        return self._next_activity_helper_func(chunk_df)

    def _process_next_activity(self, df, train_list, val_list, test_list):
        processed_splits = []
        if self._pool > 1:
            pool_context = Pool(processes=self._pool)
        else:
            pool_context = None

        try:
            for case_ids in (train_list, val_list, test_list):
                split_events = df.loc[
                    df["case:concept:name"].isin(case_ids)
                ]
                if split_events.empty:
                    processed_splits.append(pd.DataFrame(
                        columns=["case_id", "prefix", "k", "next_act"]
                    ))
                    continue

                if pool_context is None:
                    processed_splits.append(
                        self._next_activity_helper_func(split_events)
                    )
                    continue

                unique_cases = split_events["case:concept:name"].unique()
                case_splits = np.array_split(unique_cases, self._pool)
                payloads = [
                    (split_events, case_split.tolist())
                    for case_split in case_splits
                    if len(case_split) > 0
                ]
                processed_splits.append(pd.concat(
                    pool_context.imap_unordered(
                        self._next_activity_cases_chunk,
                        payloads,
                    ),
                    ignore_index=True,
                ))
        finally:
            if pool_context is not None:
                pool_context.close()
                pool_context.join()

        return tuple(processed_splits)

    @staticmethod
    def _split_case_ids(
        case_ids,
        train_test_ratio=0.80,
        val_ratio=0.50,
        random_seed=42,
    ):
        if not 0 < train_test_ratio < 1:
            raise ValueError("train_test_ratio must be between 0 and 1.")
        if not 0 < val_ratio < 1:
            raise ValueError("val_ratio must be between 0 and 1.")

        shuffled_cases = np.random.default_rng(random_seed).permutation(case_ids)
        train_end = int(len(shuffled_cases) * train_test_ratio)
        remainder = shuffled_cases[train_end:]
        test_end = int(len(remainder) * val_ratio)
        if train_end == 0 or test_end == 0 or test_end == len(remainder):
            raise ValueError(
                "The dataset does not contain enough cases for non-empty "
                "train, validation, and test splits with these ratios."
            )
        return (
            shuffled_cases[:train_end],
            remainder[test_end:],
            remainder[:test_end],
        )


    def process_logs(
        self,
        task,
        sort_temporally=False,
        train_test_ratio=0.80,
        val_ratio=0.50,
        random_seed=42,
    ):
        df = self._load_df(sort_temporally)
        train_list, val_list, test_list = self._split_case_ids(
            df["case:concept:name"].drop_duplicates().to_numpy(),
            train_test_ratio=train_test_ratio,
            val_ratio=val_ratio,
            random_seed=random_seed,
        )
        train_events = df.loc[df["case:concept:name"].isin(train_list)]
        self._extract_logs_metadata(
            train_events,
            random_seed,
            train_case_count=len(train_list),
        )
        if task == Task.NEXT_ACTIVITY:
            train_df, val_df, test_df = self._process_next_activity(df,
                                                            train_list=train_list,
                                                            val_list=val_list,
                                                            test_list=test_list)
        elif task == Task.NEXT_TIME:
            self._process_next_time(df, train_list, test_list)
        elif task == Task.REMAINING_TIME:
            self._process_remaining_time(df, train_list, test_list)
        else:
            raise ValueError("Invalid task.")


        train_df.to_csv(f"{self._dir_path}/train.csv", index=False)
        val_df.to_csv(f"{self._dir_path}/val.csv", index=False)
        test_df.to_csv(f"{self._dir_path}/test.csv", index=False)

