import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from meta_model.model_size_prediction import (
    build_candidate_configurations,
    build_configuration_dataset,
    recommend_configuration,
    run_model_size_pipeline,
)


DATASET_FEATURES = {
    "nr_cases": 100,
    "nr_prefix_target_pairs": 500,
    "nr_distinct_activities": 5,
    "nr_variants": 20,
    "relative_nr_variants": 0.2,
    "mean_trace_length": 4.0,
    "trace_entropy": 1.0,
    "conditional_next_activity_entropy": 0.7,
    "variant_entropy": 2.0,
}


def _result_rows():
    rows = []
    model_parameters = {
        "transformerxtiny": 100,
        "transformer": 500,
        "lstm16": 300,
        "rnn16": 200,
    }
    for dataset_index, dataset in enumerate(("alpha", "beta", "gamma")):
        features = {
            **DATASET_FEATURES,
            "nr_cases": 100 + dataset_index * 100,
            "nr_prefix_target_pairs": 500 + dataset_index * 250,
            "nr_distinct_activities": 5 + dataset_index,
            "nr_variants": 20 + dataset_index * 10,
            "mean_trace_length": 4.0 + dataset_index,
        }
        for model_index, (model, parameter_count) in enumerate(
            model_parameters.items()
        ):
            for learning_rate_index, learning_rate in enumerate((0.001, 0.0001)):
                for batch_index, batch_size in enumerate((8, 16)):
                    val_loss = (
                        0.5
                        + model_index * 0.1
                        + dataset_index * 0.05
                        + learning_rate_index * 0.02
                        + batch_index * 0.01
                    )
                    rows.append({
                        "dataset": dataset,
                        "model": model,
                        "learning_rate": learning_rate,
                        "batch_size": batch_size,
                        "epochs": 10,
                        "model_parameters": parameter_count + dataset_index * 10,
                        "val_loss": val_loss,
                        "train_validation_gap": -0.1 + model_index * 0.01,
                        "training_version": "run_configuration_meta_v2",
                        "accuracy": 0.75 - model_index * 0.01,
                        "precision": 0.76,
                        "recall": 0.75,
                        "fscore": 0.74 - model_index * 0.01,
                        "best_epoch": 4,
                        **features,
                    })
    return pd.DataFrame(rows)


class ConfigurationMetaModelTests(unittest.TestCase):
    def test_builds_sized_candidates_with_exact_parameter_counts(self):
        candidates = build_candidate_configurations(
            models=["lstm16", "transformerxtiny"],
            learning_rates=[0.001],
            batch_sizes=[8],
            epochs=10,
            vocab_size=10,
            num_output=5,
            max_case_length=6,
        )

        self.assertEqual(len(candidates), 2)
        self.assertTrue(candidates["model_parameters"].gt(0).all())
        self.assertNotEqual(
            candidates.loc[0, "model_parameters"],
            candidates.loc[1, "model_parameters"],
        )

    def test_dataset_keeps_every_configuration_as_a_training_row(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_path = Path(temporary_directory) / "results.csv"
            _result_rows().to_csv(results_path, index=False)

            configurations = build_configuration_dataset(
                results_path,
                datasets=["alpha", "beta", "gamma"],
            )

        self.assertEqual(len(configurations), 3 * 4 * 2 * 2)
        self.assertEqual(configurations["dataset"].nunique(), 3)
        self.assertEqual(configurations["model"].nunique(), 4)
        self.assertIn("conditional_next_activity_entropy", configurations.columns)
        self.assertIn("nr_prefix_target_pairs", configurations.columns)

    def test_pipeline_evaluates_recommendations_and_saves_predictor(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            results_path = temporary_path / "results.csv"
            output_path = temporary_path / "configuration_meta"
            source_rows = _result_rows()
            source_rows.to_csv(results_path, index=False)

            run_model_size_pipeline(
                results_csv=results_path,
                datasets=["alpha", "beta", "gamma"],
                models=["transformerxtiny", "transformer", "lstm16", "rnn16"],
                output_dir=output_path,
            )

            candidate_predictions = pd.read_csv(
                output_path / "leave_one_dataset_out_candidate_predictions.csv"
            )
            recommendations = pd.read_csv(
                output_path / "leave_one_dataset_out_recommendations.csv"
            )
            ranking = pd.read_csv(
                output_path / "leave_one_dataset_out_configuration_ranking.csv"
            )
            metrics = pd.read_csv(
                output_path / "leave_one_dataset_out_metrics.csv"
            )
            alpha_search = pd.read_csv(
                output_path / "meta_model_hyperparameter_search.csv"
            )
            model_path = output_path / "configuration_meta_model.joblib"

            new_dataset_candidates = source_rows.loc[
                source_rows["dataset"] == "alpha",
                [
                    "model",
                    "learning_rate",
                    "batch_size",
                    "epochs",
                    "model_parameters",
                ],
            ].drop_duplicates()
            recommendation = recommend_configuration(
                DATASET_FEATURES,
                new_dataset_candidates,
                model_path,
            )

            self.assertEqual(len(candidate_predictions), len(source_rows))
            self.assertEqual(len(recommendations), 3)
            self.assertEqual(len(ranking), len(source_rows))
            self.assertEqual(metrics.iloc[-1]["evaluation_dataset"], "ALL")
            self.assertIn("recommended_learning_rate", recommendations.columns)
            self.assertIn("recommended_batch_size", recommendations.columns)
            self.assertIn("recommended_fscore", recommendations.columns)
            self.assertIn("oracle_model", recommendations.columns)
            self.assertTrue(model_path.is_file())
            self.assertEqual(len(alpha_search), (3 + 1) * (9 + 10))
            self.assertTrue(
                alpha_search.groupby(
                    ["evaluation_dataset", "target"]
                )["selected"].sum().eq(1).all()
            )
            gap_search = alpha_search.loc[
                alpha_search["target"] == "train_validation_gap"
            ]
            selected_gap = gap_search.loc[gap_search["selected"]]
            self.assertTrue(selected_gap["selection_threshold"].notna().all())
            self.assertTrue(
                selected_gap["mean_inner_score"].le(
                    selected_gap["selection_threshold"]
                ).all()
            )
            self.assertIn("gap_model_type", candidate_predictions.columns)
            self.assertIn("model_type", alpha_search.columns)
            self.assertIn("validation_loss_ridge_alpha", metrics.columns)
            self.assertIn("gap_ridge_alpha", metrics.columns)
            self.assertIn("baseline_rank", recommendations.columns)
            self.assertIn("is_baseline", ranking.columns)
            for _, recommendation_row in recommendations.iterrows():
                recommended = ranking.loc[
                    ranking["dataset"].eq(recommendation_row["dataset"])
                    & ranking["is_recommended"]
                ]
                self.assertEqual(len(recommended), 1)
                self.assertEqual(
                    int(recommended.iloc[0]["rank"]),
                    int(recommendation_row["recommended_rank"]),
                )
                baseline = ranking.loc[
                    ranking["dataset"].eq(recommendation_row["dataset"])
                    & ranking["is_baseline"]
                ]
                self.assertEqual(len(baseline), 1)
                self.assertEqual(
                    int(baseline.iloc[0]["rank"]),
                    int(recommendation_row["baseline_rank"]),
                )
            for _, dataset_ranking in ranking.groupby("dataset"):
                self.assertEqual(
                    dataset_ranking["rank"].tolist(),
                    list(range(1, len(dataset_ranking) + 1)),
                )
                self.assertTrue(dataset_ranking["val_loss"].is_monotonic_increasing)
            self.assertIn("model", recommendation)
            self.assertIn("predicted_val_loss", recommendation)
            self.assertTrue(np.isfinite(recommendation["predicted_val_loss"]))


if __name__ == "__main__":
    unittest.main()
