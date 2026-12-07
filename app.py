from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config import BALLS_FILE, MODELS_DIR, REPORTS_DIR
from src.data_utils import (
    load_matches,
    load_balls,
    normalize_team_name,
    CURRENT_IPL_TEAMS,
)

# Feature engineering is shared with the training notebooks (src/features.py),
# so the app always builds exactly the inputs the models were trained on.
from src.features import (
    FEATURE_VERSION,
    add_score_state_features,
    compute_live_features,
    prepare_completed_matches,
    replay_winner_state,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="IPL Match Intelligence System",
    page_icon="🏏",
    layout="wide",
)

st.title("🏏 IPL Match Intelligence System")
st.caption(
    "Machine Learning • Live Match Analysis • Historical Head-to-Head"
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(max_entries=1, show_spinner="Loading IPL match data...")
def get_matches():
    df = load_matches().copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    for col in ["team1", "team2", "winner", "toss_winner"]:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: normalize_team_name(x)
                if pd.notna(x) and str(x).strip()
                else x
            )

    return df


@st.cache_data(max_entries=1, show_spinner="Loading ball-by-ball data...")
def get_balls():
    # The dashboard only needs these four columns. Avoid loading the entire
    # training dataset into the free hosting instance's limited memory.
    if not BALLS_FILE.exists():
        raise FileNotFoundError(f"Ball-by-ball dataset not found: {BALLS_FILE}")
    columns = set(pd.read_csv(BALLS_FILE, nrows=0).columns)
    required = {"match_id", "innings", "legal_ball", "batting_team", "bowling_team", "total_runs", "is_wicket"}
    missing = required - columns
    if missing:
        raise ValueError(f"Ball-by-ball dataset is missing columns: {sorted(missing)}")
    df = pd.read_csv(BALLS_FILE, usecols=["match_id", "innings", "batting_team", "total_runs"])
    df["batting_team"] = df["batting_team"].map(normalize_team_name)
    return df


@st.cache_resource(show_spinner=False)
def _load_model_cached(path_str, modified_time):
    """Cached by file path + modification time, so retraining reloads the model."""
    return joblib.load(path_str)


def load_model_file(filename):
    """Load a saved model, returning None when it is unavailable."""
    path = MODELS_DIR / filename

    if not path.exists():
        return None

    try:
        return _load_model_cached(str(path), path.stat().st_mtime)
    except Exception as exc:
        st.warning(f"Could not load {filename}: {exc}")
        return None


def show_missing_model(filename, training_notebook):
    st.warning(
        f"Model file not found: models/{filename}. "
        f"To create it, open `{training_notebook}` and run its cells in order. "
        "See the README for dataset and environment setup."
    )


def clean_result(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


def format_percentage(value):
    return f"{value:.1f}%"


def build_model_input(values, feature_columns, model_label):
    """
    One-row DataFrame in the exact column order the saved model expects.
    Raises a clear error if the model needs a column this app cannot build.
    """
    missing = [col for col in feature_columns if col not in values]

    if missing:
        raise ValueError(
            f"The saved {model_label} model needs inputs this app does not "
            f"provide: {missing}. Retrain the models with the updated notebooks."
        )

    return pd.DataFrame(
        [[values[col] for col in feature_columns]],
        columns=feature_columns,
    )


def check_feature_version(artifact, label):
    """Tell the user when a saved model predates the shared feature code."""
    version = artifact.get("feature_version")

    if version != FEATURE_VERSION:
        st.info(
            f"This {label} model was saved by an older training notebook "
            f"(feature version {version or 'unknown'}). It still works, but "
            "retrain it with the updated notebooks to use the improved features."
        )


def read_metric(filename, key):
    """Read one value from a saved JSON metrics report, or None."""
    try:
        with (REPORTS_DIR / filename).open("r", encoding="utf-8") as file:
            return json.load(file).get(key)
    except Exception:
        return None


def read_report(filename):
    """Load an optional JSON model report without interrupting the app."""
    try:
        with (REPORTS_DIR / filename).open("r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return None


def load_balls_for_page():
    """Load the large ball-by-ball data only on pages that need it."""
    try:
        return get_balls()
    except Exception as exc:
        st.warning(
            "Ball-by-ball data could not be loaded. Features that depend on it "
            f"are unavailable. Details: {exc}"
        )
        return None


# ============================================================
# LOAD DATA
# ============================================================

try:
    matches = get_matches()
except Exception as exc:
    st.error(
        "The IPL datasets could not be loaded. Check the paths in "
        f"config.py and the files inside your data folder.\n\nDetails: {exc}"
    )
    st.stop()


if matches.empty:
    st.error("The match dataset is empty.")
    st.stop()


TEAM_COLUMNS = ["team1", "team2"]

# Show only current IPL teams in prediction dropdowns.
all_teams = CURRENT_IPL_TEAMS.copy()

all_teams = [team for team in all_teams if team.strip()]

venues = sorted(
    matches["venue"].dropna().astype(str).unique().tolist()
) if "venue" in matches.columns else []

if not all_teams:
    st.error("No team names were found in the match dataset.")
    st.stop()


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Home Dashboard",
        "Match Winner Prediction",
        "Final Score Prediction",
        "Live Win Probability",
        "Head-to-Head Analysis",
        "Model Performance",
    ],
)


# ============================================================
# HOME DASHBOARD
# ============================================================

if page == "Home Dashboard":
    st.header("Welcome to IPL Match Intelligence")

    st.write(
        "Explore historical IPL results, compare teams, estimate "
        "match outcomes, predict innings scores and analyse live "
        "win probability using machine learning."
    )

    # Count distinct teams actually present in the match dataset, rather
    # than counting only the current-team prediction dropdown options.
    team_values = []
    for column in ["team1", "team2"]:
        if column in matches.columns:
            team_values.extend(
                matches[column].dropna().astype(str).str.strip().tolist()
            )
    dataset_teams = sorted({team for team in team_values if team})

    # Use the dataset's season column when available. Otherwise, derive
    # seasons from match dates so the dashboard still works with datasets
    # that do not have an explicit season field.
    if "season" in matches.columns and matches["season"].notna().any():
        season_values = matches["season"].dropna().astype(str).str.strip()
        season_counts = season_values[season_values != ""].value_counts()
        season_counts = season_counts.sort_index()
        season_count = int(season_values[season_values != ""].nunique())
        season_label = "Season"
    elif "date" in matches.columns and matches["date"].notna().any():
        season_values = matches.loc[matches["date"].notna(), "date"].dt.year
        season_counts = season_values.value_counts().sort_index()
        season_count = int(season_values.nunique())
        season_label = "Year"
    else:
        season_counts = pd.Series(dtype="int64")
        season_count = 0
        season_label = "Season"

    # Count matches with an actual winner, excluding no-result/abandoned rows.
    if "winner" in matches.columns:
        winner_text = matches["winner"].fillna("").astype(str).str.strip()
        invalid_winner_values = {
            "", "no result", "nan", "none", "abandoned", "cancelled", "tie", "tied"
        }
        valid_winner_mask = ~winner_text.str.lower().isin(invalid_winner_values)
        valid_winner_mask &= winner_text.isin(dataset_teams)
        valid_matches = matches.loc[valid_winner_mask].copy()
        winner_counts = winner_text.loc[valid_winner_mask].value_counts().head(15)
    else:
        valid_matches = matches.iloc[0:0].copy()
        winner_counts = pd.Series(dtype="int64")

    home_balls = load_balls_for_page()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Matches", f"{len(matches):,}")
    col2.metric("Total Teams", f"{len(dataset_teams):,}")
    col3.metric("Seasons Covered", f"{season_count:,}")
    col4.metric(
        "Ball-by-ball records",
        f"{len(home_balls):,}" if home_balls is not None else "Unavailable",
    )

    st.caption(f"Matches with a recorded winner: {len(valid_matches):,}")

    st.divider()

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("🏆 Most Frequent Match Winners")
        if not winner_counts.empty:
            winner_chart = winner_counts.rename_axis("Team").rename("Matches Won")
            st.bar_chart(winner_chart)
        else:
            st.info("No valid match-winner records were found in the dataset.")

    with chart_col2:
        st.subheader("📅 Matches by Season")
        if not season_counts.empty:
            season_chart = season_counts.rename_axis(season_label).rename("Matches")
            st.bar_chart(season_chart)
        else:
            st.info("Season or date information is not available in the dataset.")

    st.divider()
    st.subheader("Available Features")

    feature_data = pd.DataFrame(
        {
            "Feature": [
                "Match Winner Prediction",
                "Final Score Prediction",
                "Live Win Probability",
                "Head-to-Head Analysis",
            ],
            "Purpose": [
                "Estimate which team is more likely to win before the match.",
                "Estimate the final innings score from the current match situation.",
                "Estimate the current batting team's chance of winning.",
                "Compare historical results between two teams.",
            ],
        }
    )
    st.dataframe(feature_data, hide_index=True)

    if "date" in matches.columns and matches["date"].notna().any():
        min_date = matches["date"].min().date()
        max_date = matches["date"].max().date()
        st.caption(f"Dataset date range: {min_date} to {max_date}")


# ============================================================
# MATCH WINNER PREDICTION
# ============================================================

elif page == "Match Winner Prediction":
    st.header("🏆 Experimental pre-match winner estimate")

    artifact = load_model_file("winner_model.joblib")

    if artifact is None:
        show_missing_model(
            "winner_model.joblib",
            "src/train_models_notebook.ipynb",
        )
        st.stop()

    pipeline = artifact["pipeline"]
    feature_columns = artifact["feature_columns"]
    check_feature_version(artifact, "match-winner")

    # Same cleaning and ordering as training (src/features.py).
    completed = prepare_completed_matches(matches, normalize_team_name)

    if completed.empty:
        st.error("No completed matches are available.")
        st.stop()

    st.write(
        "Choose the teams and venue. Team form, venue record, Elo rating "
        "and head-to-head statistics are calculated from every completed "
        "match in the dataset."
    )

    c1, c2 = st.columns(2)

    with c1:
        team1 = st.selectbox(
            "Team 1",
            all_teams,
            key="winner_team1",
        )

    with c2:
        possible_team2 = [t for t in all_teams if t != team1]

        team2 = st.selectbox(
            "Team 2",
            possible_team2,
            key="winner_team2",
        )

    venue = st.selectbox(
        "Venue",
        ["Unknown"] + venues,
        key="winner_venue",
    )

    toss_winner = st.selectbox(
        "Toss winner",
        ["Unknown", team1, team2],
        key="winner_toss",
    )

    toss_decision = st.selectbox(
        "Toss decision",
        ["Unknown", "bat", "field"],
        key="winner_toss_decision",
    )

    if team1 == team2:
        st.error("Please select two different teams.")
    elif st.button("Predict Match Winner", type="primary"):
        # Replay every completed match so the statistics are exactly what the
        # model saw in training (shared code in src/features.py).
        state = replay_winner_state(completed)

        def team1_win_probability(first, second):
            """Model probability that `first` wins when listed as Team 1."""
            values = state.features_for(
                first, second, venue, toss_winner, toss_decision
            )
            frame = build_model_input(values, feature_columns, "match-winner")
            probabilities = pipeline.predict_proba(frame)[0]
            classes = list(pipeline.classes_)
            return float(probabilities[classes.index(1)])

        try:
            # Predict in both team orders and average the two, so the result
            # does not depend on which team happens to be listed first.
            p_as_first = team1_win_probability(team1, team2)
            p_as_second = 1.0 - team1_win_probability(team2, team1)

            team1_probability = (p_as_first + p_as_second) / 2
            team2_probability = 1 - team1_probability

            left, right = st.columns(2)

            left.metric(
                team1,
                format_percentage(team1_probability * 100),
            )
            right.metric(
                team2,
                format_percentage(team2_probability * 100),
            )

            st.progress(
                max(0.0, min(1.0, team1_probability))
            )

            st.caption(
                f"{team1}: {team1_probability:.1%} estimated probability "
                f"of winning, according to this model (averaged over both "
                f"team orders)."
            )

            accuracy = read_metric("winner_metrics.json", "accuracy")
            if accuracy is not None:
                baseline = read_metric("winner_metrics.json", "majority_baseline_accuracy")
                message = (
                    f"On recent held-out matches, this model picked the winner "
                    f"{accuracy:.0%} of the time."
                )
                if baseline is not None:
                    message += f" The simple majority baseline was {baseline:.0%}."
                st.caption(message + " Treat this as a rough guide, not a match forecast.")

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


# ============================================================
# FINAL SCORE PREDICTION
# ============================================================

elif page == "Final Score Prediction":
    st.header("📊 Final Innings Score Prediction")

    artifact = load_model_file("score_model.joblib")

    if artifact is None:
        show_missing_model(
            "score_model.joblib",
            "src/train_models_notebook.ipynb",
        )
        st.stop()

    pipeline = artifact["pipeline"]
    feature_columns = artifact["feature_columns"]
    check_feature_version(artifact, "final-score")

    c1, c2 = st.columns(2)

    with c1:
        innings = st.selectbox("Innings", [1, 2])
        batting_team = st.selectbox(
            "Batting team",
            all_teams,
            key="score_batting",
        )
        current_runs = st.number_input(
            "Current score",
            min_value=0,
            max_value=500,
            value=80,
        )
        wickets = st.number_input(
            "Wickets lost",
            min_value=0,
            max_value=10,
            value=2,
        )

    with c2:
        bowling_options = [t for t in all_teams if t != batting_team]
        bowling_team = st.selectbox(
            "Bowling team",
            bowling_options,
            key="score_bowling",
        )
        venue = st.selectbox(
            "Venue",
            ["Unknown"] + venues,
            key="score_venue",
        )
        overs = st.number_input(
            "Completed overs",
            min_value=0,
            max_value=19,
            value=10,
        )
        balls_in_over = st.number_input(
            "Legal balls completed in current over",
            min_value=0,
            max_value=5,
            value=0,
        )

    target_score = 0

    if innings == 2:
        target_score = st.number_input(
            "Target score",
            min_value=1,
            max_value=500,
            value=180,
        )

    legal_balls = int(overs * 6 + balls_in_over)

    if legal_balls > 120:
        st.error("Legal balls cannot exceed 120 for a standard innings.")
    elif legal_balls < 6:
        st.info(
            "Enter at least one completed over (6 legal balls). The model "
            "was trained on match situations from the end of the first over."
        )
    elif wickets >= 10:
        st.warning("All ten wickets are lost; the innings is complete.")
    elif st.button("Predict Final Score", type="primary"):
        try:
            # Models saved by the updated notebook use 0 as the "no target"
            # value in innings 1; older models used a missing value.
            no_target = 0.0 if artifact.get("feature_version") == FEATURE_VERSION else np.nan

            raw_state = pd.DataFrame(
                [
                    {
                        "innings": innings,
                        "batting_team": batting_team,
                        "bowling_team": bowling_team,
                        "venue": venue,
                        "current_runs": int(current_runs),
                        "wickets_lost": int(wickets),
                        "legal_balls": legal_balls,
                        "target_score": int(target_score) if innings == 2 else no_target,
                    }
                ]
            )

            # Derived columns (run rates, runs needed, ...) come from the same
            # function used in training.
            values = add_score_state_features(raw_state).to_dict("records")[0]
            input_df = build_model_input(values, feature_columns, "final-score")

            prediction = float(pipeline.predict(input_df)[0])
            prediction = max(float(current_runs), prediction)

            st.metric(
                "Estimated final innings score",
                f"{prediction:.0f} runs",
            )

            st.write(
                f"Current run rate: "
                f"{current_runs * 6 / legal_balls:.2f}"
            )

            if legal_balls < 30:
                st.warning(
                    "Fewer than 30 legal balls have been completed. "
                    "Early-innings score estimates can be less reliable."
                )

            score_metrics = artifact.get("metrics") or {}
            if "mae" in score_metrics:
                st.caption(
                    "Typical error on recent held-out matches: about "
                    f"{score_metrics['mae']:.0f} runs (averaged over all "
                    "stages of an innings; smaller late in the innings)."
                )

            st.info(
                "This model was trained on historical IPL matches. "
                "a calibrated prediction interval."
            )

        except Exception as exc:
            st.error(f"Score prediction failed: {exc}")


# ============================================================
# LIVE WIN PROBABILITY
# ============================================================

elif page == "Live Win Probability":
    st.header("⚡ Live Match-Win Probability")

    artifact = load_model_file("live_match_win_model.joblib")

    if artifact is None:
        show_missing_model(
            "live_match_win_model.joblib",
            "src/train_live_model_notebook.ipynb",
        )
        st.stop()

    pipeline = artifact["model"]
    feature_columns = artifact["features"]
    check_feature_version(artifact, "live win-probability")

    c1, c2 = st.columns(2)

    with c1:
        team1 = st.selectbox(
            "Team 1",
            all_teams,
            key="live_team1",
        )
        team2_options = [t for t in all_teams if t != team1]
        team2 = st.selectbox(
            "Team 2",
            team2_options,
            key="live_team2",
        )
        batting_first = st.selectbox(
            "Team batting first",
            [team1, team2],
            key="live_batting_first",
        )
        innings = st.selectbox(
            "Current innings",
            [1, 2],
            key="live_innings",
        )

    with c2:
        current_batting_team = (
            batting_first if innings == 1
            else team2 if batting_first == team1
            else team1
        )

        st.write("**Current batting team:**", current_batting_team)

        current_runs = st.number_input(
            "Current score",
            min_value=0,
            max_value=500,
            value=80,
            key="live_runs",
        )

        wickets = st.number_input(
            "Wickets lost",
            min_value=0,
            max_value=10,
            value=2,
            key="live_wickets",
        )

        overs = st.number_input(
            "Completed overs",
            min_value=0,
            max_value=19,
            value=10,
            key="live_overs",
        )

        balls_in_over = st.number_input(
            "Legal balls completed in current over",
            min_value=0,
            max_value=5,
            value=0,
            key="live_balls_in_over",
        )

        target_score = 0

        if innings == 2:
            target_score = st.number_input(
                "Target score",
                min_value=1,
                max_value=500,
                value=180,
                key="live_target",
            )

    legal_balls = int(overs * 6 + balls_in_over)

    if legal_balls > 120:
        st.error("Legal balls cannot exceed 120.")
    elif legal_balls < 6:
        st.info(
            "Enter at least one completed over (6 legal balls). The model "
            "was trained on match situations from the end of the first over."
        )
    elif wickets >= 10:
        st.warning(
            "All wickets are lost. The innings has ended, so this "
            "input should not be treated as a live state."
        )
    elif innings == 2 and target_score <= current_runs:
        st.info(
            "The target has already been reached or passed. "
            "Check the score and target."
        )
    elif st.button("Calculate Live Win Probability", type="primary"):
        try:
            # Same feature code as training (src/features.py).
            raw_state = pd.DataFrame(
                [
                    {
                        "innings": innings,
                        "legal_ball_number": legal_balls,
                        "innings_runs_so_far": int(current_runs),
                        "innings_wickets_so_far": int(wickets),
                        "target": int(target_score) if innings == 2 else np.nan,
                    }
                ]
            )

            values = compute_live_features(raw_state).iloc[0].to_dict()

            # Raw columns that models saved by the older notebook also used.
            values.update(
                {
                    "innings": innings,
                    "legal_ball_number": legal_balls,
                    "innings_wickets_so_far": int(wickets),
                }
            )

            input_df = build_model_input(
                values, feature_columns, "live win-probability"
            )

            probabilities = pipeline.predict_proba(input_df)[0]
            classes = list(pipeline.classes_)

            # Model probability for the CURRENT BATTING team (shown as-is,
            # with no display adjustment).
            batting_pct = float(probabilities[classes.index(1)]) * 100
            other_pct = 100.0 - batting_pct

            balls_remaining = int(values["balls_remaining"])
            runs_required = int(values["runs_required"])
            current_run_rate = float(values["current_run_rate"])
            required_run_rate = float(values["required_run_rate"])

            st.subheader(
                f"{current_batting_team} — estimated win probability"
            )

            left, right = st.columns(2)

            left.metric(
                f"{current_batting_team} (batting)",
                f"{batting_pct:.1f}%"
            )

            other_team = (
                team2 if current_batting_team == team1 else team1
            )

            right.metric(
                f"{other_team} (opposition)",
                f"{other_pct:.1f}%"
            )

            st.progress(
                max(0.0, min(1.0, batting_pct / 100))
            )

            st.caption(
                f"Current run rate: {current_run_rate:.2f} runs per over"
            )

            if innings == 2:
                st.caption(
                    f"Runs required: {runs_required} | "
                    f"Balls remaining: {balls_remaining} | "
                    f"Required run rate: {required_run_rate:.2f}"
                )

            st.warning(
                "This model uses the historical match situation only. It does not "
                "account for player availability, injuries or weather."
            )

        except Exception as exc:
            st.error(f"Live prediction failed: {exc}")


# ============================================================
# HEAD-TO-HEAD ANALYSIS
# ============================================================

elif page == "Head-to-Head Analysis":
    st.header("⚔️ Head-to-Head Team Analysis")

    st.write(
        "Compare historical meetings between two IPL teams using "
        "your existing match and ball-by-ball datasets."
    )

    balls = load_balls_for_page()

    col1, col2 = st.columns(2)

    with col1:
        team_a = st.selectbox(
            "Select Team A",
            all_teams,
            key="h2h_team_a",
        )

    with col2:
        team_b = st.selectbox(
            "Select Team B",
            [t for t in all_teams if t != team_a],
            key="h2h_team_b",
        )

    dated_matches = matches.dropna(subset=["date"]).copy()

    seasons = sorted(
        dated_matches["date"].dt.year.dropna().astype(int).unique().tolist()
    )

    selected_seasons = st.multiselect(
        "Filter by season (leave empty for all seasons)",
        seasons,
        default=[],
        key="h2h_seasons",
    )

    available_h2h_venues = sorted(
        dated_matches["venue"].dropna().astype(str).unique().tolist()
    )

    selected_venue = st.selectbox(
        "Filter by venue",
        ["All venues"] + available_h2h_venues,
        key="h2h_venue",
    )

    if team_a == team_b:
        st.error("Select two different teams.")
        st.stop()

    pair_matches = dated_matches[
        (
            (dated_matches["team1"] == team_a)
            & (dated_matches["team2"] == team_b)
        )
        | (
            (dated_matches["team1"] == team_b)
            & (dated_matches["team2"] == team_a)
        )
    ].copy()

    if selected_seasons:
        pair_matches = pair_matches[
            pair_matches["date"].dt.year.isin(selected_seasons)
        ]

    if selected_venue != "All venues":
        pair_matches = pair_matches[
            pair_matches["venue"].astype(str) == selected_venue
        ]

    pair_matches = pair_matches.sort_values(
        ["date", "match_id"], ascending=False
    )

    result_text = pair_matches["winner"].astype(str).str.strip().str.lower()

    no_result_mask = (
        pair_matches["winner"].isna()
        | result_text.isin(
            ["", "no result", "nan", "none", "abandoned", "cancelled"]
        )
    )

    completed_h2h = pair_matches[~no_result_mask].copy()
    no_result_count = int(no_result_mask.sum())

    wins_a = int((completed_h2h["winner"] == team_a).sum())
    wins_b = int((completed_h2h["winner"] == team_b).sum())
    decisive_count = len(completed_h2h)

    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total meetings", len(pair_matches))
    c2.metric(f"{team_a} wins", wins_a)
    c3.metric(f"{team_b} wins", wins_b)
    c4.metric("No result / unresolved", no_result_count)

    if decisive_count:
        a_percentage = wins_a / decisive_count * 100
        b_percentage = wins_b / decisive_count * 100

        st.subheader("Win percentage in decisive matches")

        pct1, pct2 = st.columns(2)
        pct1.metric(team_a, format_percentage(a_percentage))
        pct2.metric(team_b, format_percentage(b_percentage))

        chart = pd.DataFrame(
            {
                "Team": [team_a, team_b],
                "Wins": [wins_a, wins_b],
            }
        ).set_index("Team")

        st.bar_chart(chart)

    else:
        st.info("No decisive meetings were found for these filters.")

    # Historical average innings scores from ball-by-ball data.
    if balls is not None and not balls.empty and not pair_matches.empty:
        if "match_id" in balls.columns and "innings" in balls.columns:
            selected_ids = pair_matches["match_id"].unique()

            pair_balls = balls[
                balls["match_id"].isin(selected_ids)
                & balls["innings"].isin([1, 2])
            ].copy()

            if not pair_balls.empty:
                pair_balls["total_runs"] = pd.to_numeric(
                    pair_balls["total_runs"], errors="coerce"
                ).fillna(0)

                innings_scores = (
                    pair_balls.groupby(
                        ["match_id", "innings", "batting_team"],
                        as_index=False,
                    )
                    .agg(innings_score=("total_runs", "sum"))
                )

                innings_scores = innings_scores[
                    innings_scores["batting_team"].isin([team_a, team_b])
                ]

                st.subheader("Average innings scores")

                score_rows = []

                for team in [team_a, team_b]:
                    team_scores = innings_scores[
                        innings_scores["batting_team"] == team
                    ]

                    first_scores = team_scores[
                        team_scores["innings"] == 1
                    ]["innings_score"]

                    second_scores = team_scores[
                        team_scores["innings"] == 2
                    ]["innings_score"]

                    score_rows.append(
                        {
                            "Team": team,
                            "Avg score batting first": (
                                round(first_scores.mean(), 1)
                                if not first_scores.empty else np.nan
                            ),
                            "Avg score batting second": (
                                round(second_scores.mean(), 1)
                                if not second_scores.empty else np.nan
                            ),
                            "Innings observed": len(team_scores),
                        }
                    )

                st.dataframe(
                    pd.DataFrame(score_rows),
                    hide_index=True,
                )

    st.subheader("Latest five meetings")

    if pair_matches.empty:
        st.info("No matches found for this team pair and filter selection.")
    else:
        display_columns = [
            col for col in [
                "date",
                "season",
                "team1",
                "team2",
                "venue",
                "winner",
                "result",
                "result_margin",
            ]
            if col in pair_matches.columns
        ]

        recent = pair_matches[display_columns].head(5).copy()

        if "date" in recent.columns:
            recent["date"] = recent["date"].dt.strftime("%Y-%m-%d")

        st.dataframe(
            recent,
            hide_index=True,
        )

    st.caption(
        "Head-to-head records describe historical outcomes. They do not "
        "guarantee the result of a future match. Average scores are based "
        "on available ball-by-ball innings records."
    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":
    st.header("📈 Model performance")
    st.caption("All figures are chronological held-out test results, not live-match guarantees.")

    winner_metrics = read_report("winner_metrics.json")
    st.subheader("Pre-match winner estimate")
    if winner_metrics:
        accuracy = winner_metrics.get("accuracy")
        baseline = winner_metrics.get("majority_baseline_accuracy")
        validation = winner_metrics.get("validation_accuracy")
        c1, c2, c3 = st.columns(3)
        c1.metric("Test accuracy", format_percentage(accuracy * 100))
        c2.metric("Majority baseline", format_percentage(baseline * 100))
        c3.metric("Improvement over baseline", f"{(accuracy - baseline) * 100:.2f} percentage points")
        st.warning(
            "The pre-match model improves only slightly on the majority baseline. "
            "Use its probability as an experimental estimate."
        )
        st.caption(
            f"Validation accuracy: {validation:.1%} · "
            f"Held-out matches: {winner_metrics.get('test_matches', 'unknown')} · "
            f"Test period: {winner_metrics.get('test_start_date', '?')} to "
            f"{winner_metrics.get('test_end_date', '?')}"
        )
        with st.expander("View full winner-model report"):
            st.json(winner_metrics)
    else:
        st.info("No saved winner-model report was found.")

    score_metrics = read_report("score_metrics.json")
    st.subheader("Final-score estimate")
    if score_metrics:
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean absolute error", f"{score_metrics.get('mae', 0):.1f} runs")
        c2.metric("Baseline error", f"{score_metrics.get('baseline_projection_mae', 0):.1f} runs")
        c3.metric("R²", f"{score_metrics.get('r2', 0):.2f}")
        st.caption(
            f"Held-out snapshots: {score_metrics.get('test_snapshots', 'unknown')} · "
            f"Held-out matches: {score_metrics.get('test_matches', 'unknown')}"
        )
        with st.expander("View full score-model report"):
            st.json(score_metrics)
    else:
        st.info("No saved score-model report was found.")

    live_report = REPORTS_DIR / "live_match_win_metrics.txt"

    st.subheader("Live win-probability model")

    if live_report.exists():
        st.code(
            live_report.read_text(encoding="utf-8"),
            language="text",
        )
    else:
        st.info(
            "The live model report is not available yet. Train the model "
            "using `src/train_live_model_notebook.ipynb`. See the README for setup."
        )

    st.caption(
        "Review chronological test metrics before relying on any model. "
        "Accuracy and predicted probabilities are not guarantees."
    )
