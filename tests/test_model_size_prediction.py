import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from meta_model.model_size_prediction import (
    build_model_size_targets,
    predict_ideal_model_parameters,
    run_model_size_pipeline,
)


def _result_rows():
    rows = []
    for index, dataset in enumerate(("alpha", "beta", "gamma")):
        features = {
            "nr_cases": 100 + index * 100,
            "nr_distinct_activities": 5 + index,
            "nr_variants": 20 + index * 10,
            "relative_nr_variants": 0.2 + index * 0.1,
            "mean_trace_length": 4.0 + index,
            "trace_entropy": 1.0 + index * 0.2,
            "variant_entropy": 2.0 + index * 0.3,
        }
        small_loss = 0.2 if dataset == "alpha" else 0.8 - index * 0.1
        large_loss = 0.2 if dataset == "alpha" else small_loss - 0.2
        for model, parameters, val_loss in (
            ("transformerxtiny", 100 + index * 10, small_loss),
            ("transformer", 500 + index * 10, large_loss),
        ):
            rows.append({
                "dataset": dataset,
                "model": model,
                "learning_rate": 0.001,
                "batch_size": 8,
                "epochs": 10,
                "model_parameters": parameters,
                "val_loss": val_loss,
                "training_version": "model_size_v1",
                "accuracy": 0.75,
                "precision": 0.76,
                "recall": 0.75,
                "fscore": 0.74,
                "train_loss": val_loss + 0.1,
                "train_validation_gap": -0.1,
                "best_epoch": 4,
                **features,
            })
    return pd.DataFrame(rows)


class ModelSizePredictionTests(unittest.TestCase):
    def test_selects_minimum_validation_loss_and_smaller_tie(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_path = Path(temporary_directory) / "results.csv"
            _result_rows().to_csv(results_path, index=False)

            targets, _ = build_model_size_targets(
                results_path,
                datasets=["alpha", "beta", "gamma"],
                models=["transformerxtiny", "transformer"],
            )

        alpha = targets.loc[targets["dataset"] == "alpha"].iloc[0]
        beta = targets.loc[targets["dataset"] == "beta"].iloc[0]
        self.assertEqual(alpha["ideal_model_parameters"], 100)
        self.assertEqual(alpha["ideal_model"], "transformerxtiny")
        self.assertEqual(beta["ideal_model_parameters"], 510)

    def test_pipeline_evaluates_and_saves_predictor(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            results_path = temporary_path / "results.csv"
            output_path = temporary_path / "model_size"
            _result_rows().to_csv(results_path, index=False)

            run_model_size_pipeline(
                results_csv=results_path,
                datasets=["alpha", "beta", "gamma"],
                models=["transformerxtiny", "transformer"],
                output_dir=output_path,
            )

            predictions = pd.read_csv(
                output_path / "leave_one_dataset_out_predictions.csv"
            )
            metrics = pd.read_csv(
                output_path / "leave_one_dataset_out_metrics.csv"
            )
            targets = pd.read_csv(output_path / "ideal_model_size_targets.csv")
            model_path = output_path / "ideal_model_size_model.joblib"
            features = targets.iloc[0].to_dict()
            predicted_parameters = predict_ideal_model_parameters(
                features,
                model_path,
            )

            self.assertEqual(len(predictions), 3)
            self.assertEqual(metrics.loc[0, "evaluation_dataset"], "ALL")
            self.assertIn("selected_learning_rate", predictions.columns)
            self.assertIn("selected_batch_size", predictions.columns)
            self.assertIn("selected_fscore", predictions.columns)
            self.assertIn("oracle_epochs", predictions.columns)
            self.assertTrue(model_path.is_file())
            self.assertTrue(np.isfinite(predicted_parameters))
            self.assertGreater(predicted_parameters, 0)


if __name__ == "__main__":
    unittest.main()
