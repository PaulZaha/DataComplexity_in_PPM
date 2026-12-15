import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

import main


class TrainingResumeTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.combination = {
            "dataset": "example",
            "model": "lstm16",
            "learning_rate": 0.001,
            "batch_size": 8,
            "epochs": 50,
            "gpu_setup": "automatic",
            "training_version": main.TRAINING_VERSION,
        }
        self.result = {column: 1 for column in main.REQUIRED_RESULT_COLUMNS}
        self.result.update(self.combination)
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        self.global_results = self.root / "results.csv"
        self.global_patch = patch.object(
            main, "GLOBAL_RESULTS_CSV", str(self.global_results)
        )
        self.artifact_patch = patch.object(
            main, "_artifact_directory", return_value=str(self.run_dir)
        )
        self.global_patch.start()
        self.artifact_patch.start()
        self.addCleanup(self.global_patch.stop)
        self.addCleanup(self.artifact_patch.stop)

    def test_recovers_worker_result_and_skips_retraining(self):
        pd.DataFrame([self.result]).to_csv(self.run_dir / "results.csv", index=False)

        self.assertTrue(main._is_configuration_completed(self.combination))
        self.assertTrue(main._is_configuration_completed(self.combination))
        recovered = pd.read_csv(self.global_results)
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered.loc[0, "dataset"], "example")

    def test_missing_result_remains_pending(self):
        self.assertFalse(main._is_configuration_completed(self.combination))
        self.assertFalse(self.global_results.exists())

    def test_mismatched_or_incomplete_worker_result_is_rejected(self):
        for result in (
            {**self.result, "batch_size": 16},
            {key: value for key, value in self.result.items() if key != "val_loss"},
        ):
            with self.subTest(result=result):
                pd.DataFrame([result]).to_csv(self.run_dir / "results.csv", index=False)
                with self.assertRaises(ValueError):
                    main._is_configuration_completed(self.combination)
                self.assertFalse(self.global_results.exists())

    def test_completed_worker_is_saved_even_if_another_worker_fails(self):
        pd.DataFrame([self.result]).to_csv(self.run_dir / "results.csv", index=False)
        succeeded = Mock(pid=1, exitcode=0)
        succeeded.is_alive.return_value = False
        failed = Mock(pid=2, exitcode=1)
        failed.is_alive.return_value = False
        other = {**self.combination, "model": "lstm32"}

        with (
            patch.object(main, "_available_gpu_ids", return_value=["0", "1"]),
            patch.object(main, "_start_training_worker", side_effect=[succeeded, failed]),
        ):
            with self.assertRaisesRegex(RuntimeError, "exited with code 1"):
                main._train_configurations_parallel([self.combination, other])

        self.assertEqual(len(pd.read_csv(self.global_results)), 1)


if __name__ == "__main__":
    unittest.main()
