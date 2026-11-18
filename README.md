# IPL Match Intelligence System

A Python and Streamlit project for exploring IPL history and estimating match
outcomes from historical data. It combines a pre-match winner model, an
innings-score model, and a win-probability model driven by a scoreboard you enter.

**Project status:** an educational ML application with local trained models.
The pre-match model is experimental: its recorded accuracy is only slightly
above the majority baseline. “Live” means updating the scoreboard manually;
the application does not connect to a live cricket feed.

[Setup](#run-locally) · [Data and models](#data-and-saved-models) ·
[Results](#recorded-model-results) · [Training](#training-workflow) ·
[Model card](MODEL_CARD.md)

## Features

| Section | What you can do |
| --- | --- |
| Home dashboard | Explore match totals, seasons, team wins, and dataset coverage. |
| Match winner prediction | Compare two teams using venue, optional toss information, historical form, head-to-head records, and Elo ratings. |
| Final score prediction | Estimate an innings total from runs, wickets, balls completed, teams, venue, and the target during a chase. |
| Live win probability | Estimate the current batting team's chance of winning from the entered match state. |
| Head-to-head analysis | Compare historical meetings, venue results, recent matches, and innings scores. |
| Model performance | Inspect saved evaluation reports and compare results with baselines. |

Historical franchise names are normalized in memory. Feature engineering is
shared between the training notebooks and the app in [src/features.py](src/features.py).
The larger ball-by-ball dataset is loaded only by pages that need it.

## Recorded model results

These figures come from the reports committed to this repository. They are
historical evaluation results, not a new benchmark or a guarantee for future IPL
matches. A match snapshot is one recorded scoreboard state; several snapshots
can belong to the same match.

| Task | Selected model | Held-out result | Baseline and test scope |
| --- | --- | --- | --- |
| Pre-match winner | Extra Trees classifier | **52.94% accuracy**, 0.3708 F1 | 51.68% majority accuracy; 238 matches |
| Final innings score | Random Forest regressor | **21.79-run MAE**, 29.64-run RMSE | 39.46-run projection MAE; 4,301 snapshots from 243 matches |
| Match-state win probability | Random Forest classifier | **69.92% accuracy**, 0.7839 ROC-AUC | Brier score 0.1899 versus 0.2499 no-skill; 7,866 snapshots |

MAE is the average absolute score error in runs; lower is better. Winner accuracy
is about **1.26 percentage points** above its baseline. The three tasks use
different test sets, so their accuracy numbers are not directly comparable.

The notebooks select models using a validation period within earlier data, then
evaluate on later held-out matches. See the [winner report](reports/winner_metrics.json),
[score report](reports/score_metrics.json), [live-model report](reports/live_match_win_metrics.txt),
and [model card](MODEL_CARD.md) for scope and limitations.

## Run locally

The existing environment was checked with **Python 3.14.6**, Streamlit 1.66.1,
and scikit-learn 1.9.1. The application dependencies are pinned in
[requirements.txt](requirements.txt). Other Python or package versions have
not been verified against the saved model artifacts.

### 1. Clone and create an environment

Windows PowerShell:

```powershell
git clone https://github.com/madhu2003-2/IPl-winner-predictor-and-live-score-predict.git
cd IPl-winner-predictor-and-live-score-predict
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS/Linux, create the environment with `python3.14 -m venv .venv` and use
`.venv/bin/python` in place of `.\.venv\Scripts\python.exe` below.

### 2. Supply the local assets

Follow [Data and saved models](#data-and-saved-models) before starting the app.
The repository does **not** include the CSV datasets or trained `.joblib` files.
A fresh clone can run the feature tests, but it cannot make predictions until
the required assets are present.

### 3. Start Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal. Select a section in the sidebar.
For score and live-win estimates, enter at least one completed over. For a
chase, the target is the first-innings total **plus one**.

## Data and saved models

Place your prepared datasets and trusted saved models in these locations:

```text
data/
  ipl_matches_clean.csv
  ipl_ball_by_ball_clean.csv
models/
  winner_model.joblib
  score_model.joblib
  live_match_win_model.joblib
```

The match CSV is required at startup. The ball CSV supplies dashboard counts
and head-to-head innings analysis; those features report when it is unavailable.
Each prediction page requires its own model artifact. The notebooks save more
than an estimator: their artifacts include feature-column metadata needed by
the app. An arbitrary downloaded model is not a compatible replacement.

See [data/README.md](data/README.md) for required columns, delivery ordering,
training-only fields, and provenance requirements. The original dataset source
and redistribution license have not been documented in this repository, so no
unverified download link is provided. CSVs and model binaries remain excluded
by [.gitignore](.gitignore).

## Training workflow

Training is manual. Launching the app or running the tests does not train models.
Use a notebook editor with the project's `.venv` selected as the Python kernel.
Open notebooks from the repository root or its `src/` directory.

1. Supply the cleaned CSVs described in [data/README.md](data/README.md).
2. Open [src/train_models_notebook.ipynb](src/train_models_notebook.ipynb)
   and run its cells in order when ready to train the winner and final-score models.
3. Open [src/train_live_model_notebook.ipynb](src/train_live_model_notebook.ipynb)
   to train the match-state win model separately.
4. Review the generated reports in `reports/` against their baselines before
   using new artifacts. Keep model, data, package, and feature versions together.

The final cells perform training and write model/report files; preserve any
artifacts you want to keep before running them. Jupyter/editor tooling is
separate from the app dependencies. [src/data.ipynb](src/data.ipynb) is an earlier
exploratory notebook with machine-specific paths, not the supported entry point
for reproducing the three application models.

## Checks

From the project root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.data_utils
```

Feature tests cover historical-state updates and scoreboard calculations.
Artifact checks load saved models and make sample predictions; they are skipped
when the required models are absent. The second command validates local data
columns and prints a dataset summary; it requires both CSVs. Neither command
reproduces the saved benchmark results.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| Missing match dataset at startup | Place `ipl_matches_clean.csv` under `data/` and verify its required columns. |
| Missing model warning | Use the corresponding training notebook, or restore its compatible trusted artifact to `models/`. |
| Missing input columns or feature-version warning | Keep the app, shared features, and artifacts from a compatible version together. |
| Model cannot be loaded after a package change | Recreate the pinned environment used by the artifact, or retrain and evaluate it with the new environment. |
| Dataset edits do not appear | Clear Streamlit's cache or restart the app; the CSV loaders cache their results. |

## Limitations

- Predictions use historical data and manually entered match states. There is
  no automatic score feed, player-availability check, weather feed, or pitch report.
- The state features assume 120 legal balls per innings. Rain-reduced matches,
  revised targets, and Super Overs need separate handling.
- Upcoming-match team statistics use all completed matches in the supplied
  dataset. The interface does not provide an as-of-date historical backtest.
- The score display is an estimate; its shown range is not a calibrated
  prediction interval. Live win probabilities also have calibration error.
- The pre-match result is close to its baseline. Treat it as an experimental
  portfolio feature, not a dependable forecast.

## Repository layout

```text
app.py                              Streamlit interface
config.py                           Project-relative file paths
requirements.txt                    Pinned application dependencies
MODEL_CARD.md                       Evaluation evidence and limitations
data/README.md                      Local dataset contract
src/data_utils.py                   CSV loading and team-name normalization
src/features.py                     Shared historical and scoreboard features
src/train_models_notebook.ipynb      Winner and score training
src/train_live_model_notebook.ipynb  Match-state win training
src/data.ipynb                      Earlier exploratory analysis
reports/                            Saved evaluation reports
tests/                              Feature and optional artifact checks
```

## Author

[A. Madhusudhan Reddy](https://github.com/madhu2003-2)
