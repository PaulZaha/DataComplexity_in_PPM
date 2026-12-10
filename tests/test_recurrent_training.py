import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import tensorflow as tf

from src.models.processtransformer.models import recurrent
from src.train import (
    _get_recurrent_variant_config,
    _prepare_data_next_activity,
    _training_complexity_metrics,
    train_and_evaluate,
)


class RecurrentTrainingTests(unittest.TestCase):
    def test_training_and_padding_mask(self):
        x_word_dict = {"[PAD]": 0, "[UNK]": 1, "a": 2, "b": 3}
        y_word_dict = {"a": 0, "b": 1}
        train = pd.DataFrame([
            {"case_id": 1, "k": 1, "prefix": "a", "next_act": "b"},
            {"case_id": 1, "k": 2, "prefix": "a b", "next_act": "a"},
            {"case_id": 2, "k": 1, "prefix": "b", "next_act": "a"},
            {"case_id": 2, "k": 2, "prefix": "b a", "next_act": "b"},
        ])
        validation = train.iloc[:2].copy()
        complexity = _training_complexity_metrics(train)
        self.assertEqual(complexity["nr_prefix_target_pairs"], len(train))
        self.assertAlmostEqual(complexity["conditional_next_activity_entropy"], 0.0)

        with tempfile.TemporaryDirectory() as temporary_directory:
            for name in ("lstm", "rnn", "lstm16", "rnn16", "transformer"):
                with self.subTest(model=name):
                    artifact_dir = Path(temporary_directory) / name
                    with (
                        patch(
                            "src.train.tf.config.threading."
                            "set_intra_op_parallelism_threads"
                        ),
                        patch(
                            "src.train.tf.config.threading."
                            "set_inter_op_parallelism_threads"
                        ),
                    ):
                        train_and_evaluate(
                            train_df=train,
                            val_df=validation,
                            test_df=validation,
                            x_word_dict=x_word_dict,
                            y_word_dict=y_word_dict,
                            vocab_size=len(x_word_dict),
                            num_output=len(y_word_dict),
                            dataset_name="synthetic",
                            model_name=name,
                            learning_rate=0.001,
                            batch_size=2,
                            artifact_dir=str(artifact_dir),
                            parameters={
                                "epochs": 1,
                                "cpu_threads": 1,
                                "inter_op_threads": 1,
                                "parallel_gpus": 0,
                            },
                        )
                    result = pd.read_csv(artifact_dir / "results.csv").iloc[0]
                    self.assertEqual(result["model"], name)
                    self.assertTrue(np.isfinite(result["train_validation_gap"]))
                    self.assertGreater(result["model_parameters"], 0)
                    self.assertTrue((artifact_dir / "history.csv").is_file())
                    self.assertTrue((artifact_dir / "loss.png").is_file())

                    if name != "transformer":
                        variant = _get_recurrent_variant_config(name)
                        model = recurrent.get_next_activity_model(
                            4,
                            4,
                            2,
                            variant["model_type"],
                            units=variant["units"],
                            embed_dim=variant["embed_dim"],
                            dense_units=variant["dense_units"],
                        )
                        logits = model(
                            tf.constant([[0, 0, 2, 3], [0, 2, 3, 0]])
                        ).numpy()
                        self.assertEqual(logits.shape, (2, 2))
                        np.testing.assert_allclose(logits[0], logits[1], atol=1e-6)

    def test_recurrent_model_sizes_scale_parameter_count(self):
        for model_type in ("lstm", "rnn"):
            parameter_counts = []
            for units in (16, 32, 64, 128):
                variant = _get_recurrent_variant_config(f"{model_type}{units}")
                model = recurrent.get_next_activity_model(
                    4,
                    100,
                    3,
                    variant["model_type"],
                    units=variant["units"],
                    embed_dim=variant["embed_dim"],
                    dense_units=variant["dense_units"],
                )
                parameter_counts.append(model.count_params())
            self.assertEqual(parameter_counts, sorted(parameter_counts))
            self.assertEqual(len(set(parameter_counts)), 4)

    def test_unknown_recurrent_model_is_rejected(self):
        with self.assertRaises(ValueError):
            recurrent.get_next_activity_model(2, 4, 2, "unknown")

    def test_post_padding_preserves_existing_truncation(self):
        frame = pd.DataFrame([
            {"prefix": "a", "next_act": "a"},
            {"prefix": "a b a", "next_act": "b"},
        ])
        tokens, _ = _prepare_data_next_activity(
            frame, {"a": 2, "b": 3}, {"a": 0, "b": 1}, 2, padding="post"
        )
        np.testing.assert_array_equal(tokens, [[2, 0], [3, 2]])

if __name__ == "__main__":
    unittest.main()
