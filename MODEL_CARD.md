# IPL Match Intelligence model card

## Purpose

This project estimates IPL outcomes from historical match and ball-by-ball
data. It is an educational analytics project, not a betting or decision-making
system.

The app accepts manually entered scoreboard states. It does not fetch live
scores. Its pre-match history is replayed from all completed matches in the
local dataset, so the UI is intended for upcoming fixtures, not retrospective
predictions at an arbitrary historical date.

## Models and evidence

| Model | Latest held-out result | Comparison |
| --- | ---: | --- |
| Pre-match winner | 52.94% accuracy | Majority baseline: 51.68% |
| Final innings score | 21.79-run MAE | Baseline: 39.46-run MAE |
| Live match win probability | 69.92% accuracy, 0.7839 ROC-AUC | Brier score: 0.1899 vs 0.2499 no-skill |

Evidence is stored in [winner_metrics.json](reports/winner_metrics.json),
[score_metrics.json](reports/score_metrics.json), and
[live_match_win_metrics.txt](reports/live_match_win_metrics.txt). These are saved
reports; the documentation update does not rerun their evaluations.

- Winner: Extra Trees classifier; 238 test matches dated 2023-04-13 through
  2026-05-01 in the recorded report. Improvement over baseline is 1.26 percentage points.
- Score: Random Forest regressor; 4,301 test snapshots from 243 matches.
  RMSE is 29.64 runs and R² is 0.3397.
- Live: Random Forest classifier; 7,866 test snapshots, with the test period
  starting 2023-04-26. Multiple snapshots can belong to one match.

The three reported test populations differ. These results do not measure the
same task and should not be ranked by accuracy alone.

Training notebooks use chronological splits: earlier matches train the model
and later matches test it. Candidate models are selected on a validation tail
of the training period before final fitting. Score snapshots from one match
stay in the same split; the live notebook splits by date. Winner-history
features are recorded before each match result updates the running state.

## Important limitations

- Pre-match winner performance is close to its simple baseline. Present it as
  experimental and never as a confident forecast.
- The data does not include confirmed playing XIs, injuries, player form,
  weather, pitch reports, or real-time events.
- The live model becomes more useful later in a match. Its historical phase
  accuracy ranges from 58.2% early in the first innings to 86.8% late in a
  chase.
- Results apply to the dataset's period and can change as teams, rules and
  playing conditions change.
- Score and live features assume 120 legal balls per innings. Reduced-over
  games, revised targets, and Super Overs are outside the supported UI assumptions.
- The score range shown in the app is not a calibrated prediction interval.
  Live-model reliability also varies: inspect the probability-bin table in
  the saved report instead of treating probabilities as exact frequencies.
- Dataset provenance and artifact checksums are not recorded in Git. A fresh
  clone does not contain the CSVs or models, and cannot independently reproduce
  these results until compatible assets are supplied.

## Reproduction

Follow the [README training workflow](README.md#training-workflow) using the
pinned application dependencies. The current shared feature version is 2.
`train_models_notebook.ipynb` creates the winner and score artifacts;
`train_live_model_notebook.ipynb` creates the live artifact. Preserve the data,
model metadata, environment, and reports from the same run. Application tests
check feature calculations and sample inference, not benchmark accuracy.

## Recommended next data for the pre-match model

1. Confirmed playing XI and player availability.
2. Batting and bowling form measured with a recency window.
3. Venue, pitch and weather information recorded before a match begins.
4. A separate untouched season for final evaluation after feature selection.

Any change must be retrained and evaluated against the current model and the
majority baseline before being adopted.
