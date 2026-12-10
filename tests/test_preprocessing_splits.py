import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.preprocessing.utils.constants import Task
from src.preprocessing.utils.processor import LogsDataProcessor
from src.train import _prepare_data_next_activity


class PreprocessingSplitTests(unittest.TestCase):
    def test_case_split_is_seeded_disjoint_and_complete(self):
        case_ids = [f"case_{index}" for index in range(20)]
        first_split = LogsDataProcessor._split_case_ids(
            case_ids,
            random_seed=42,
        )
        second_split = LogsDataProcessor._split_case_ids(
            case_ids,
            random_seed=42,
        )

        for first, second in zip(first_split, second_split):
            self.assertListEqual(first.tolist(), second.tolist())
        split_sets = [set(split.tolist()) for split in first_split]
        self.assertFalse(split_sets[0] & split_sets[1])
        self.assertFalse(split_sets[0] & split_sets[2])
        self.assertFalse(split_sets[1] & split_sets[2])
        self.assertSetEqual(set.union(*split_sets), set(case_ids))

    def test_vocabulary_uses_training_cases_and_maps_unseen_targets_to_unk(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            source_path = temporary_path / "events.csv"
            processed_path = temporary_path / "processed"
            case_ids = [f"case_{index}" for index in range(10)]
            _, validation_cases, _ = LogsDataProcessor._split_case_ids(
                case_ids,
                train_test_ratio=0.6,
                val_ratio=0.5,
                random_seed=42,
            )
            unseen_activity_case = validation_cases[0]
            events = []
            for case_index, case_id in enumerate(case_ids):
                second_activity = (
                    "rare"
                    if case_id == unseen_activity_case
                    else "other"
                )
                for event_index, activity in enumerate(("common", second_activity)):
                    events.append({
                        "case:concept:name": case_id,
                        "concept:name": activity,
                        "time:timestamp": (
                            f"2020-01-{case_index + 1:02d}T00:0{event_index}:00Z"
                        ),
                    })
            pd.DataFrame(events).to_csv(source_path, index=False)

            processor = LogsDataProcessor(
                name="synthetic",
                filepath=str(source_path),
                columns=[
                    "case:concept:name",
                    "concept:name",
                    "time:timestamp",
                ],
                dir_path=str(processed_path),
                pool=1,
            )
            processor.process_logs(
                task=Task.NEXT_ACTIVITY,
                sort_temporally=True,
                train_test_ratio=0.6,
                val_ratio=0.5,
                random_seed=42,
            )

            metadata = json.loads(
                (processed_path / "metadata.json").read_text(encoding="utf-8")
            )
            train = pd.read_csv(processed_path / "train.csv")
            validation = pd.read_csv(processed_path / "val.csv")
            test = pd.read_csv(processed_path / "test.csv")
            self.assertNotIn("rare", metadata["x_word_dict"])
            self.assertNotIn("rare", metadata["y_word_dict"])
            self.assertEqual(metadata["split_random_seed"], 42)
            self.assertEqual(metadata["train_nr_cases"], 6)
            self.assertIn("rare", validation["next_act"].values)

            tokens, labels = _prepare_data_next_activity(
                validation,
                metadata["x_word_dict"],
                metadata["y_word_dict"],
                max_case_length=1,
            )
            unknown_label = metadata["y_word_dict"]["[UNK]"]
            rare_row = validation["next_act"].eq("rare").to_numpy()
            self.assertTrue((labels[rare_row] == unknown_label).all())
            self.assertEqual(tokens.shape[0], len(validation))

            train_cases = set(train["case_id"])
            validation_cases = set(validation["case_id"])
            test_cases = set(test["case_id"])
            self.assertFalse(train_cases & validation_cases)
            self.assertFalse(train_cases & test_cases)
            self.assertFalse(validation_cases & test_cases)


if __name__ == "__main__":
    unittest.main()
