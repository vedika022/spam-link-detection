import os
import tempfile
import unittest
from pathlib import Path

from src.train.train import save_models


class FixedPredictions:
    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, _features):
        return self.predictions


class SaveModelsTests(unittest.TestCase):
    def setUp(self):
        self.original_directory = Path.cwd()
        self.temp_directory = tempfile.TemporaryDirectory()
        os.chdir(self.temp_directory.name)

    def tearDown(self):
        os.chdir(self.original_directory)
        self.temp_directory.cleanup()

    def test_saves_at_most_three_models_with_f1_at_least_point_nine(self):
        output_dir = Path("models/baseline")
        output_dir.mkdir(parents=True)
        (output_dir / "stale.joblib").write_text("stale")

        y_val = [0] * 50 + [1] * 50
        one_error = y_val.copy()
        one_error[0] = 1
        two_errors = y_val.copy()
        two_errors[:2] = [1, 1]
        three_errors = y_val.copy()
        three_errors[:3] = [1, 1, 1]
        models = {
            "Fourth Best": FixedPredictions(three_errors),
            "Best": FixedPredictions(y_val),
            "Second Best": FixedPredictions(one_error),
            "Third Best": FixedPredictions(two_errors),
            "Below Threshold": FixedPredictions([0] * 100),
        }

        save_models(models, [None] * 100, y_val)

        saved_models = list(output_dir.glob("*.joblib"))
        self.assertEqual(len(saved_models), 3)
        self.assertEqual(
            {path.name for path in saved_models},
            {"best.joblib", "second_best.joblib", "third_best.joblib"}
        )

    def test_removes_stale_models_when_none_meet_threshold(self):
        output_dir = Path("models/baseline")
        output_dir.mkdir(parents=True)
        (output_dir / "stale.joblib").write_text("stale")

        save_models(
            {"Weak Model": FixedPredictions([0, 0, 0, 1])},
            [None] * 4,
            [0, 0, 1, 1]
        )

        self.assertEqual(list(output_dir.glob("*.joblib")), [])


if __name__ == "__main__":
    unittest.main()
