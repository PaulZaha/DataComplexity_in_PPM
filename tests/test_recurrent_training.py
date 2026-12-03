import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.models.processtransformer.models import recurrent
from src.train import _prepare_data_next_activity, train_and_evaluate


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

        with tempfile.TemporaryDirectory() as temporary_directory:
            for name in ("lstm", "rnn", "transformer"):
                with self.subTest(model=name):
                    artifact_dir = Path(temporary_directory) / name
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
                        model = recurrent.get_next_activity_model(4, 4, 2, name)
                        logits = model(
                            tf.constant([[0, 0, 2, 3], [0, 2, 3, 0]])
                        ).numpy()
                        self.assertEqual(logits.shape, (2, 2))
                        np.testing.assert_allclose(logits[0], logits[1], atol=1e-6)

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
