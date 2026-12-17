import unittest
from unittest.mock import patch

import main


class MetaOnlyArgumentTests(unittest.TestCase):
    def test_metaonly_skips_training_and_runs_meta_pipeline_unfiltered(self):
        with (
            patch("main.read_config", side_effect=AssertionError("training started")),
            patch("meta_model.model_size_prediction.run_model_size_pipeline") as pipeline,
        ):
            main.main(["--metaonly"])

        pipeline.assert_called_once_with(
            results_csv=main.GLOBAL_RESULTS_CSV,
            datasets=None,
            models=None,
            training_version=main.TRAINING_VERSION,
        )

    def test_meta_only_alias_runs_meta_pipeline(self):
        with patch(
            "meta_model.model_size_prediction.run_model_size_pipeline"
        ) as pipeline:
            main.main(["--meta-only"])

        pipeline.assert_called_once()


if __name__ == "__main__":
    unittest.main()
