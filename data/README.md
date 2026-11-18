# Local dataset contract

The CSV files are supplied locally and excluded from Git. The repository does
not currently document a verified original source URL or redistribution license.
Use a dataset you are authorized to use; record its source and preparation steps.

## Match-level file

Path: `data/ipl_matches_clean.csv`. One row represents a match.

| Column | Meaning |
| --- | --- |
| `match_id` | Stable identifier shared with the ball file. |
| `date` | Parseable match date; ISO `YYYY-MM-DD` is preferred. |
| `venue` | Venue name. |
| `team1`, `team2` | Participating teams. |
| `winner` | Winning team; unfinished/no-result matches must not be assigned an invented winner. |

Optional `season` enriches the dashboard. Optional `toss_winner` and
`toss_decision` enrich the winner model; decisions use `bat` or `field`.
The loader normalizes historical franchise aliases in memory without rewriting
the CSV. Completed-match training removes duplicate match IDs, missing dates,
and records whose winner is neither participating team.

## Ball-by-ball file

Path: `data/ipl_ball_by_ball_clean.csv`. One row represents a delivery.

The loader requires `match_id`, `innings`, `legal_ball`, `batting_team`,
`bowling_team`, `total_runs`, and `is_wicket`. Keep deliveries in their original
chronological order within each match and innings. Wides and no-balls remain
in the data so innings totals include their runs.

| Additional column | Needed by | Meaning |
| --- | --- | --- |
| `venue` | Score training | Venue for the innings snapshot. |
| `legal_ball_number` | Score and live training | Cumulative count of legal deliveries, not decimal over notation. |
| `innings_runs_so_far` | Score and live training | Cumulative runs after the delivery, including extras. |
| `innings_wickets_so_far` | Score and live training | Cumulative wickets after the delivery. |
| `date` | Live training | Match date used for chronological splits. |
| `match_winner` | Live training | Final winning team; used to construct the label, not as a prediction input. |
| `target` | Live training | Positive chase target in innings 2; ordinarily first-innings runs plus one. |

`legal_ball` uses 1 for a legal delivery and 0 otherwise. Regulation innings
use 1 and 2. The live notebook may use `batting_team_won` if provided; otherwise
it derives the label from `batting_team` and `match_winner`.

The score notebook derives its chase target from first-innings totals. The live
notebook expects an existing `target` column. Both use the shared 120-ball
feature assumptions, which do not implement revised DLS targets or Super Overs.

Passing the loader's minimum column checks does **not** prove that every
training field is present or that cumulative values are correct. Keep these
checks separate from a full data-quality audit.

## Validate local files

From the project root, with the project environment selected:

```powershell
python -m src.data_utils
```

This checks the loader-required columns and reports row counts, duplicate IDs,
missing dates, and missing winners. It neither repairs data nor trains models.

## Record each dataset version

Keep the source URL, retrieval date, license, covered seasons, checksums, and
cleaning steps with each version. Match-level and delivery-level files must
describe the same match IDs and team naming scheme. Preserve the datasets and
package versions used to produce each saved model and evaluation report.
