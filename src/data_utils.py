from __future__ import annotations

import pandas as pd

from config import MATCHES_FILE, BALLS_FILE


# Standardize historical franchise names.
# The original CSV files remain unchanged.
TEAM_ALIASES = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Kings XI Punjab": "Punjab Kings",
    "Delhi Daredevils": "Delhi Capitals",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
}
# Current IPL teams available for prediction.
# Historical teams remain in the datasets for training.
CURRENT_IPL_TEAMS = [
    "Chennai Super Kings",
    "Delhi Capitals",
    "Gujarat Titans",
    "Kolkata Knight Riders",
    "Lucknow Super Giants",
    "Mumbai Indians",
    "Punjab Kings",
    "Rajasthan Royals",
    "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad",
]

def normalize_team_name(value):
    """Return a standardized team name while preserving missing values."""
    if pd.isna(value):
        return value

    name = str(value).strip()
    return TEAM_ALIASES.get(name, name)


def load_matches() -> pd.DataFrame:
    """Load and validate the match-level dataset."""
    if not MATCHES_FILE.exists():
        raise FileNotFoundError(
            f"Matches dataset not found: {MATCHES_FILE}"
        )

    df = pd.read_csv(MATCHES_FILE)

    required_columns = {
        "match_id",
        "date",
        "venue",
        "team1",
        "team2",
        "winner",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Matches dataset is missing columns: {sorted(missing)}"
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    for column in ["team1", "team2", "winner", "toss_winner"]:
        if column in df.columns:
            df[column] = df[column].map(normalize_team_name)

    return df


def load_balls() -> pd.DataFrame:
    """Load and validate the ball-by-ball dataset."""
    if not BALLS_FILE.exists():
        raise FileNotFoundError(
            f"Ball-by-ball dataset not found: {BALLS_FILE}"
        )

    df = pd.read_csv(BALLS_FILE, low_memory=False)

    required_columns = {
        "match_id",
        "innings",
        "legal_ball",
        "batting_team",
        "bowling_team",
        "total_runs",
        "is_wicket",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Ball-by-ball dataset is missing columns: {sorted(missing)}"
        )

    for column in ["team1", "team2", "batting_team", "bowling_team",
                   "toss_winner", "match_winner"]:
        if column in df.columns:
            df[column] = df[column].map(normalize_team_name)

    return df


def dataset_summary() -> dict:
    """Return basic quality information about both datasets."""
    matches = load_matches()
    balls = load_balls()

    return {
        "matches_rows": len(matches),
        "matches_columns": len(matches.columns),
        "unique_match_ids": matches["match_id"].nunique(),
        "duplicate_match_ids": int(matches["match_id"].duplicated().sum()),
        "missing_match_dates": int(matches["date"].isna().sum()),
        "ball_rows": len(balls),
        "ball_columns": len(balls.columns),
        "ball_match_ids": balls["match_id"].nunique(),
        "missing_ball_match_ids": int(balls["match_id"].isna().sum()),
        "missing_match_winners": int(
            matches["winner"].isna().sum()
        ),
    }


if __name__ == "__main__":
    print("Loading IPL datasets...")

    summary = dataset_summary()

    print("\nDataset summary")
    print("-" * 40)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nTeam names are standardized in memory only.")
    print("Original CSV files have not been modified.")