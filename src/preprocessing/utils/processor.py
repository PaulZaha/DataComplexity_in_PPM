import os
import json
from pathlib import Path
import pandas as pd
import numpy as np
import datetime
from multiprocessing import  Pool
from src.preprocessing.utils.constants import Task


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

    def _extract_logs_metadata(self, df):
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
        code_activity_normal = dict({"y_word_dict": dict(zip(activities, range(len(activities))))})

        coded_activity.update(code_activity_normal)
        coded_activity["source_file"] = os.path.basename(self._filepath)
        coded_activity["source_mtime_ns"] = os.stat(self._filepath).st_mtime_ns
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
        unique_cases = df["case:concept:name"].unique()
        case_splits = np.array_split(unique_cases, self._pool)
        payloads = [(df, split.tolist()) for split in case_splits if len(split) > 0]

        with Pool(processes=self._pool) as pool:
            processed_df = pd.concat(
                pool.imap_unordered(self._next_activity_cases_chunk, payloads)
            )
        train_df = processed_df[processed_df["case_id"].isin(train_list)]
        val_df = processed_df[processed_df["case_id"].isin(val_list)]
        test_df = processed_df[processed_df["case_id"].isin(test_list)]

        return train_df, val_df, test_df


    def process_logs(self, 
                     task, 
                     sort_temporally = False, 
                     train_test_ratio = 0.80,
                     val_ratio = 0.50
                     ):
        df = self._load_df(sort_temporally)
        self._extract_logs_metadata(df)
        train_test_ratio = int(abs(df["case:concept:name"].nunique()*train_test_ratio))
        train_list = df["case:concept:name"].unique()[:train_test_ratio]
        test_list = df["case:concept:name"].unique()[train_test_ratio:]
        val_list = test_list[int(len(test_list)*val_ratio):]
        test_list = test_list[:int(len(test_list)*val_ratio)]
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

