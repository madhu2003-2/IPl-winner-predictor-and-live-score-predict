import unittest

import pandas as pd

from src.features import (
    MAX_LEGAL_BALLS,
    WinnerFeatureState,
    add_score_state_features,
    compute_live_features,
)


class WinnerFeatureStateTests(unittest.TestCase):
    def test_initial_history_is_neutral(self):
        state = WinnerFeatureState()

        features = state.features_for("Team A", "Team B", "Venue A")

        self.assertEqual(features["team1_played"], 0)
        self.assertEqual(features["team2_played"], 0)
        self.assertEqual(features["team1_win_rate"], 0.5)
        self.assertEqual(features["team2_win_rate"], 0.5)
        self.assertEqual(features["elo_diff"], 0.0)

    def test_update_affects_only_subsequent_matches(self):
        state = WinnerFeatureState()
        before = state.features_for("Team A", "Team B", "Venue A")
        state.update("Team A", "Team B", "Venue A", "Team A")
        after = state.features_for("Team A", "Team B", "Venue A")

        self.assertEqual(before["team1_played"], 0)
        self.assertEqual(after["team1_played"], 1)
        self.assertEqual(after["team1_win_rate"], 1.0)
        self.assertGreater(after["elo_diff"], 0.0)


class ScoreFeatureTests(unittest.TestCase):
    def test_score_features_for_a_chase(self):
        frame = pd.DataFrame(
            [
                {
                    "innings": 2,
                    "current_runs": 80,
                    "wickets_lost": 2,
                    "legal_balls": 60,
                    "target_score": 181,
                }
            ]
        )

        features = add_score_state_features(frame).iloc[0]

        self.assertEqual(features["balls_left"], 60)
        self.assertEqual(features["wickets_in_hand"], 8)
        self.assertEqual(features["runs_needed"], 101)
        self.assertAlmostEqual(features["current_run_rate"], 8.0)
        self.assertGreater(features["required_rate"], 0.0)

    def test_live_features_cap_final_ball_state(self):
        frame = pd.DataFrame(
            [
                {
                    "innings": 2,
                    "legal_ball_number": MAX_LEGAL_BALLS,
                    "innings_runs_so_far": 170,
                    "innings_wickets_so_far": 9,
                    "target": 181,
                }
            ]
        )

        features = compute_live_features(frame).iloc[0]

        self.assertEqual(features["balls_remaining"], 0)
        self.assertEqual(features["wickets_in_hand"], 1)
        self.assertEqual(features["runs_required"], 11)
        self.assertGreater(features["required_run_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
