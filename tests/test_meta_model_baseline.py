import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from meta_model import evaluation_dataset_complexity as evaluation


class FakeExplainer:
    def shap_values(self, data):
        return np.zeros(data.shape)

    def shap_interaction_values(self, data):
        return np.zeros((len(data), data.shape[1], data.shape[1]))


class MeanPredictorTests(unittest.TestCase):
    def test_leave_one_dataset_out_baseline(self):
        targets = {"a": [1.0, 3.0, 7.0], "b": [10.0, 20.0, 40.0], "c": [100.0]}
        expected_means = {"a": 50.0, "b": 36.0, "c": 19.25}
        rows = []
        for dataset, values in targets.items():
            for index, value in enumerate(values):
                rows.append({
                    "dataset": dataset,
                    "model": "transformer",
                    "learning_rate": 0.001,
                    "batch_size": index + 1,
                    "epochs": 10,
                    "model_parameters": 100 + index,
                    "nr_cases": 10 + value,
                    "nr_distinct_activities": 3,
                    "nr_variants": 2 + value,
                    "relative_nr_variants": 0.5,
                    "mean_trace_length": 2 + value,
                    "trace_entropy": value / 100,
                    "variant_entropy": value / 50,
                    evaluation.TARGET_COLUMN: value,
                })

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            results_path = temporary_path / "results.csv"
            pd.DataFrame(rows).to_csv(results_path, index=False)
            with (
                patch.object(evaluation, "__file__", str(temporary_path / "evaluation.py")),
                patch.object(evaluation, "META_MODEL_DEFAULT_FEATURES", []),
                patch.object(evaluation.shap, "TreeExplainer", return_value=FakeExplainer()),
                patch.object(evaluation.shap, "summary_plot"),
                patch.object(evaluation.sns, "heatmap"),
                patch.object(evaluation.plt, "savefig"),
            ):
                evaluation.run_meta_model_pipeline(results_path, list(targets))

            fold_root = temporary_path / "outputs" / "leave_one_dataset_out"
            predictions = pd.read_csv(fold_root / "leave_one_dataset_out_predictions.csv")
            metrics = pd.read_csv(fold_root / "leave_one_dataset_out_metrics.csv").set_index(
                "evaluation_dataset"
            )
            for dataset, expected_mean in expected_means.items():
                with self.subTest(dataset=dataset):
                    fold = predictions[predictions["dataset"] == dataset]
                    np.testing.assert_allclose(
                        fold["mean_predicted_train_validation_gap"], expected_mean
                    )
                    saved_fold = pd.read_csv(fold_root / dataset / f"evaluation_{dataset}.csv")
                    np.testing.assert_allclose(
                        saved_fold["mean_predicted_train_validation_gap"], expected_mean
                    )
                    self.assertAlmostEqual(
                        metrics.loc[dataset, "mean_predictor_mae"],
                        mean_absolute_error(fold[evaluation.TARGET_COLUMN], np.full(len(fold), expected_mean)),
                    )
                    if len(fold) > 1:
                        self.assertAlmostEqual(
                            metrics.loc[dataset, "mean_predictor_r2"],
                            r2_score(fold[evaluation.TARGET_COLUMN], np.full(len(fold), expected_mean)),
                        )
                    else:
                        self.assertTrue(np.isnan(metrics.loc[dataset, "mean_predictor_r2"]))

            self.assertAlmostEqual(
                metrics.loc["ALL", "mean_predictor_mae"],
                mean_absolute_error(
                    predictions[evaluation.TARGET_COLUMN],
                    predictions["mean_predicted_train_validation_gap"],
                ),
            )
            self.assertAlmostEqual(
                metrics.loc["ALL", "mean_predictor_r2"],
                r2_score(
                    predictions[evaluation.TARGET_COLUMN],
                    predictions["mean_predicted_train_validation_gap"],
                ),
            )


if __name__ == "__main__":
    unittest.main()
