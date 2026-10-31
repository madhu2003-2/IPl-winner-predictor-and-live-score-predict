

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_VERSION = 2

MAX_LEGAL_BALLS = 120
MAX_REQUIRED_RATE = 36.0  # 6 runs x 6 balls

# ======================================================================
# 1. PRE-MATCH WINNER MODEL
# ======================================================================

WINNER_CATEGORICAL = ["team1", "team2", "venue", "toss_winner", "toss_decision"]
WINNER_NUMERIC = [
    "team1_played",
    "team2_played",
    "team1_win_rate",
    "team2_win_rate",
    "team1_recent5_win_rate",
    "team2_recent5_win_rate",
    "team1_venue_played",
    "team2_venue_played",
    "team1_venue_win_rate",
    "team2_venue_win_rate",
    "team1_elo",
    "team2_elo",
    "elo_diff",
    "win_rate_diff",
    "recent5_diff",
    "venue_win_rate_diff",
    "h2h_played",
    "h2h_team1_win_rate",
    "team1_won_toss",
]
WINNER_FEATURES = WINNER_CATEGORICAL + WINNER_NUMERIC


def prepare_completed_matches(matches: pd.DataFrame, normalize_team_name) -> pd.DataFrame:
    """
    Completed matches with a valid winner, in chronological order.

    Used by training AND by the app, so both replay exactly the same history.
    `normalize_team_name` maps aliases (e.g. Delhi Daredevils -> Delhi Capitals).
    """
    df = matches.dropna(subset=["date", "team1", "team2", "winner"]).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    for col in ["team1", "team2", "winner"]:
        df[col] = df[col].map(normalize_team_name)

    df = df[df["winner"].astype(str).str.strip().str.lower() != "no result"]

    # Exclude malformed records where the winner is not one of the two teams.
    valid_winner = df["winner"].eq(df["team1"]) | df["winner"].eq(df["team2"])
    df = df[valid_winner].copy()

    df = df.drop_duplicates("match_id")
    return df.sort_values(["date", "match_id"]).reset_index(drop=True)


def clean_venue(value) -> str:
    return str(value).strip() if pd.notna(value) and str(value).strip() else "Unknown"


class WinnerFeatureState:
    """
    Running team / venue / head-to-head / Elo statistics.

    Training:  for each match -> features_for(...) THEN update(...)
    App:       replay every completed match with update(), then call
               features_for(...) for the upcoming fixture.

    Features therefore only ever use matches played BEFORE the fixture.
    """

    ELO_START = 1500.0
    ELO_K = 20.0

    def __init__(self):
        self.team: dict[str, dict] = {}
        self.venue: dict[tuple[str, str], dict] = {}
        self.h2h: dict[tuple[str, str], dict] = {}
        self.elo: dict[str, float] = {}

    # -- small helpers ---------------------------------------------------
    @staticmethod
    def _new():
        return {"played": 0, "wins": 0, "recent": []}

    @staticmethod
    def _rate(stats):
        return stats["wins"] / stats["played"] if stats["played"] else 0.5

    @staticmethod
    def _recent_rate(stats):
        last5 = stats["recent"][-5:]
        return sum(last5) / len(last5) if last5 else 0.5

    # -- features for a fixture (does NOT change the state) ---------------
    def features_for(
        self,
        team1: str,
        team2: str,
        venue: str = "Unknown",
        toss_winner: str = "Unknown",
        toss_decision: str = "Unknown",
    ) -> dict:
        venue = clean_venue(venue)
        s1 = self.team.get(team1, self._new())
        s2 = self.team.get(team2, self._new())
        v1 = self.venue.get((team1, venue), self._new())
        v2 = self.venue.get((team2, venue), self._new())
        h2h = self.h2h.get(tuple(sorted((team1, team2))), {"played": 0, "wins": {}})
        e1 = self.elo.get(team1, self.ELO_START)
        e2 = self.elo.get(team2, self.ELO_START)

        return {
            "team1": team1,
            "team2": team2,
            "venue": venue,
            "toss_winner": toss_winner or "Unknown",
            "toss_decision": toss_decision or "Unknown",
            "team1_played": s1["played"],
            "team2_played": s2["played"],
            "team1_win_rate": self._rate(s1),
            "team2_win_rate": self._rate(s2),
            "team1_recent5_win_rate": self._recent_rate(s1),
            "team2_recent5_win_rate": self._recent_rate(s2),
            "team1_venue_played": v1["played"],
            "team2_venue_played": v2["played"],
            "team1_venue_win_rate": self._rate(v1),
            "team2_venue_win_rate": self._rate(v2),
            "team1_elo": e1,
            "team2_elo": e2,
            "elo_diff": e1 - e2,
            "win_rate_diff": self._rate(s1) - self._rate(s2),
            "recent5_diff": self._recent_rate(s1) - self._recent_rate(s2),
            "venue_win_rate_diff": self._rate(v1) - self._rate(v2),
            "h2h_played": h2h["played"],
            "h2h_team1_win_rate": (
                h2h["wins"].get(team1, 0) / h2h["played"] if h2h["played"] else 0.5
            ),
            "team1_won_toss": int(toss_winner == team1),
        }

    # -- learn from a finished match ------------------------------------
    def update(self, team1: str, team2: str, venue: str, winner: str) -> None:
        venue = clean_venue(venue)
        e1 = self.elo.get(team1, self.ELO_START)
        e2 = self.elo.get(team2, self.ELO_START)

        for team in (team1, team2):
            won = int(team == winner)

            stats = self.team.setdefault(team, self._new())
            stats["played"] += 1
            stats["wins"] += won
            stats["recent"] = (stats["recent"] + [won])[-5:]

            vstats = self.venue.setdefault((team, venue), self._new())
            vstats["played"] += 1
            vstats["wins"] += won

        key = tuple(sorted((team1, team2)))
        h2h = self.h2h.setdefault(key, {"played": 0, "wins": {}})
        h2h["played"] += 1
        h2h["wins"][winner] = h2h["wins"].get(winner, 0) + 1

        expected1 = 1.0 / (1.0 + 10 ** ((e2 - e1) / 400.0))
        actual1 = 1.0 if winner == team1 else 0.0
        self.elo[team1] = e1 + self.ELO_K * (actual1 - expected1)
        self.elo[team2] = e2 + self.ELO_K * ((1.0 - actual1) - (1.0 - expected1))


def replay_winner_state(matches: pd.DataFrame) -> WinnerFeatureState:
    """Replay all (already prepared) matches and return the final state."""
    state = WinnerFeatureState()
    for row in matches.itertuples(index=False):
        state.update(row.team1, row.team2, clean_venue(getattr(row, "venue", None)), row.winner)
    return state


def build_winner_training_frame(matches: pd.DataFrame, normalize_team_name) -> pd.DataFrame:
    """One row per completed match with strictly pre-match features."""
    state = WinnerFeatureState()
    records = []

    for _, row in matches.iterrows():
        team1 = normalize_team_name(row["team1"])
        team2 = normalize_team_name(row["team2"])
        winner = normalize_team_name(row["winner"])
        venue = clean_venue(row.get("venue"))

        toss_winner = (
            normalize_team_name(row["toss_winner"])
            if pd.notna(row.get("toss_winner"))
            else "Unknown"
        )
        toss_decision = (
            str(row["toss_decision"]) if pd.notna(row.get("toss_decision")) else "Unknown"
        )

        record = state.features_for(team1, team2, venue, toss_winner, toss_decision)
        record.update(
            {
                "target": winner,
                "date": row["date"],
                "match_id": row["match_id"],
            }
        )
        records.append(record)

        # Update only AFTER the features were recorded.
        state.update(team1, team2, venue, winner)

    return pd.DataFrame(records)


# ======================================================================
# 2. FINAL-SCORE MODEL
# ======================================================================

SCORE_CATEGORICAL = ["innings_type", "batting_team", "bowling_team", "venue"]
SCORE_NUMERIC = [
    "current_runs",
    "wickets_lost",
    "legal_balls",
    "overs_completed",
    "balls_in_over",
    "target_score",
    "balls_left",
    "wickets_in_hand",
    "current_run_rate",
    "projected_score",
    "runs_needed",
    "required_rate",
]
SCORE_FEATURES = SCORE_CATEGORICAL + SCORE_NUMERIC


def add_score_state_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the derived score-model columns.

    Needs: innings, current_runs, wickets_lost, legal_balls and target_score
    (target_score must be 0 in innings 1).
    """
    out = df.copy()
    legal_balls = pd.to_numeric(out["legal_balls"], errors="coerce")
    runs = pd.to_numeric(out["current_runs"], errors="coerce")
    wickets = pd.to_numeric(out["wickets_lost"], errors="coerce")
    target = pd.to_numeric(out["target_score"], errors="coerce")
    is_chase = pd.to_numeric(out["innings"], errors="coerce") == 2
    safe_balls = legal_balls.clip(lower=1)

    out["overs_completed"] = legal_balls // 6
    out["balls_in_over"] = legal_balls % 6
    out["innings_type"] = out["innings"].astype(int).astype(str)
    out["balls_left"] = MAX_LEGAL_BALLS - legal_balls
    out["wickets_in_hand"] = 10 - wickets
    out["current_run_rate"] = runs / safe_balls * 6
    out["projected_score"] = runs / safe_balls * MAX_LEGAL_BALLS
    out["runs_needed"] = np.where(is_chase, (target - runs).clip(lower=0), 0.0)
    out["required_rate"] = np.where(
        is_chase,
        out["runs_needed"] / out["balls_left"].clip(lower=1) * 6,
        0.0,
    )
    return out


# ======================================================================
# 3. LIVE MATCH-WIN MODEL
# ======================================================================

LIVE_FEATURES = [
    "is_chasing",
    "balls_remaining",
    "innings_runs_so_far",
    "wickets_in_hand",
    "current_run_rate",
    "projected_score",
    "resources_left",
    "chase_target",
    "runs_required",
    "required_run_rate",
    "rate_gap",
    "target_progress",
    "runs_per_wicket_in_hand",
    "projected_margin",
]

# Direction in which a feature may move the win probability (+1 up, -1 down, 0 free).
LIVE_MONOTONIC = {
    "wickets_in_hand": 1,
    "resources_left": 1,
    "runs_required": -1,
    "required_run_rate": -1,
    "rate_gap": -1,
    "runs_per_wicket_in_hand": -1,
    "target_progress": 1,
    "projected_margin": 1,
}


def compute_live_features(state: pd.DataFrame) -> pd.DataFrame:
    """
    Turn raw scoreboard columns into the live-model features.

    Required columns: innings, legal_ball_number, innings_runs_so_far,
    innings_wickets_so_far, target (chase target; ignored in innings 1).
    Only information visible at that moment is used.
    """
    innings = pd.to_numeric(state["innings"], errors="coerce")
    balls_faced = pd.to_numeric(state["legal_ball_number"], errors="coerce").clip(
        lower=1, upper=MAX_LEGAL_BALLS
    )
    runs = pd.to_numeric(state["innings_runs_so_far"], errors="coerce")
    wickets = pd.to_numeric(state["innings_wickets_so_far"], errors="coerce").clip(
        lower=0, upper=10
    )
    target = pd.to_numeric(state["target"], errors="coerce")

    is_chasing = innings == 2

    if (is_chasing & ~(target > 0)).any():
        raise ValueError("Chase rows need a positive target (first-innings score + 1).")

    balls_remaining = MAX_LEGAL_BALLS - balls_faced
    wickets_in_hand = 10 - wickets

    current_run_rate = runs * 6 / balls_faced
    projected_score = runs + current_run_rate * balls_remaining / 6
    resources_left = balls_remaining * wickets_in_hand / (MAX_LEGAL_BALLS * 10)

    # ---- chase-only features (0 in the first innings) ----
    chase_target = target.where(is_chasing, 0.0)
    runs_required = (chase_target - runs).clip(lower=0)

    safe_balls = balls_remaining.where(balls_remaining > 0, 1.0)
    required_rate = runs_required * 6 / safe_balls
    # No balls left but runs needed: an (almost) lost chase, never an easy one.
    required_rate = required_rate.where(
        balls_remaining > 0, np.where(runs_required > 0, MAX_REQUIRED_RATE, 0.0)
    )
    required_rate = required_rate.clip(upper=MAX_REQUIRED_RATE)

    rate_gap = (required_rate - current_run_rate).where(is_chasing, 0.0)
    target_progress = (
        (runs / chase_target.where(chase_target > 0)).where(is_chasing, 0.0).fillna(0.0)
    )
    runs_per_wicket_in_hand = runs_required / wickets_in_hand.clip(lower=1)
    projected_margin = (projected_score - chase_target).where(is_chasing, 0.0)

    features = pd.DataFrame(
        {
            "is_chasing": is_chasing.astype(int),
            "balls_remaining": balls_remaining,
            "innings_runs_so_far": runs,
            "wickets_in_hand": wickets_in_hand,
            "current_run_rate": current_run_rate,
            "projected_score": projected_score,
            "resources_left": resources_left,
            "chase_target": chase_target,
            "runs_required": runs_required,
            "required_run_rate": required_rate,
            "rate_gap": rate_gap,
            "target_progress": target_progress,
            "runs_per_wicket_in_hand": runs_per_wicket_in_hand,
            "projected_margin": projected_margin,
        },
        index=state.index,
    )
    return features[LIVE_FEATURES].astype(float)