import unittest

import joblib
import pandas as pd

from config import MODELS_DIR
from src.features import add_score_state_features, compute_live_features


class ModelArtifactTests(unittest.TestCase):
    def setUp(self):
        required = [
            MODELS_DIR / "winner_model.joblib",
            MODELS_DIR / "score_model.joblib",
            MODELS_DIR / "live_match_win_model.joblib",
        ]
        if not all(path.exists() for path in required):
            self.skipTest("Trained model artifacts are not available locally.")

    def test_models_exist_and_expose_expected_metadata(self):
        winner = joblib.load(MODELS_DIR / "winner_model.joblib")
        score = joblib.load(MODELS_DIR / "score_model.joblib")
        live = joblib.load(MODELS_DIR / "live_match_win_model.joblib")

        self.assertIn("pipeline", winner)
        self.assertIn("feature_columns", winner)
        self.assertIn("pipeline", score)
        self.assertIn("feature_columns", score)
        self.assertIn("model", live)
        self.assertIn("features", live)

    def test_score_and_live_models_accept_a_valid_snapshot(self):
        score = joblib.load(MODELS_DIR / "score_model.joblib")
        raw_score = pd.DataFrame(
            [
                {
                    "innings": 1,
                    "batting_team": "Mumbai Indians",
                    "bowling_team": "Chennai Super Kings",
                    "venue": "Unknown",
                    "current_runs": 80,
                    "wickets_lost": 2,
                    "legal_balls": 60,
                    "target_score": 0,
                }
            ]
        )
        score_input = add_score_state_features(raw_score)[score["feature_columns"]]
        self.assertEqual(len(score["pipeline"].predict(score_input)), 1)

        live = joblib.load(MODELS_DIR / "live_match_win_model.joblib")
        raw_live = pd.DataFrame(
            [
                {
                    "innings": 2,
                    "legal_ball_number": 60,
                    "innings_runs_so_far": 80,
                    "innings_wickets_so_far": 2,
                    "target": 181,
                }
            ]
        )
        values = compute_live_features(raw_live).iloc[0].to_dict()
        values.update(
            {
                "innings": 2,
                "legal_ball_number": 60,
                "innings_wickets_so_far": 2,
            }
        )
        live_input = pd.DataFrame(
            [[values[column] for column in live["features"]]],
            columns=live["features"],
        )
        self.assertEqual(len(live["model"].predict_proba(live_input)), 1)


if __name__ == "__main__":
    unittest.main()
